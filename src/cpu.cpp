#include "venant/adjoint.hpp"
#include "venant/muscl.hpp"
#include "venant/physics.hpp"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#else
#include <memory>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace venant {
namespace {

unsigned default_cpu_threads() {
    for (const char* var : {"VENANT_CPU_THREADS", "SLURM_CPUS_PER_TASK"}) {
        if (const char* raw = std::getenv(var); raw != nullptr && *raw != '\0') {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(raw, &end, 10);
            if (end != raw && parsed > 0 && parsed <= 4096) {
                return static_cast<unsigned>(parsed);
            }
        }
    }
#ifdef __APPLE__
    unsigned fast = 0;
    std::size_t bytes = sizeof(fast);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &fast, &bytes, nullptr, 0) == 0 && fast)
        return fast;
#elif defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int active = CPU_COUNT(&mask);
        if (active > 0) return static_cast<unsigned>(active);
    }
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

#ifdef __APPLE__

template<class Function>
void run_tiles(std::size_t count, Function function) {
    if (count == 1) {
        function(0);
        return;
    }
    struct DispatchContext {
        Function* fn;
        std::mutex err_mutex;
        std::exception_ptr first_error;
    } ctx{&function, {}, nullptr};
    dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &ctx, [](void* raw, std::size_t tile) {
                         auto* c = static_cast<DispatchContext*>(raw);
                         try {
                             (*c->fn)(tile);
                         } catch (...) {
                             std::lock_guard<std::mutex> lock(c->err_mutex);
                             if (!c->first_error) c->first_error = std::current_exception();
                         }
                     });
    if (ctx.first_error) {
        std::rethrow_exception(ctx.first_error);
    }
}

#else

// One producer and one consumer per cache line. Separate parked flags for
// worker and caller avoid unconditional atomic::notify_one() waiter-pool
// contention while active solve steps spin in user space.
class WorkerPool {
    enum : unsigned { idle, running, stop };
    static constexpr unsigned kSpinBeforePark = 262144;

    struct alignas(64) Worker {
        std::atomic<unsigned> phase{idle};
        std::atomic<bool> worker_parked{false};
        std::atomic<bool> main_parked{false};
        std::exception_ptr error;
        std::thread thread;

        void signal_worker(unsigned next) {
            phase.store(next, std::memory_order_seq_cst);
            if (worker_parked.load(std::memory_order_seq_cst)) {
                phase.notify_one();
            }
        }

        unsigned await_work() {
            for (unsigned spin = 0; spin < kSpinBeforePark; ++spin) {
                const unsigned cur = phase.load(std::memory_order_acquire);
                if (cur != idle) return cur;
#if defined(__x86_64__)
                __builtin_ia32_pause();
#elif defined(__aarch64__)
                asm volatile("yield");
#endif
            }
            worker_parked.store(true, std::memory_order_seq_cst);
            if (phase.load(std::memory_order_seq_cst) == idle) {
                phase.wait(idle, std::memory_order_acquire);
            }
            worker_parked.store(false, std::memory_order_relaxed);
            return phase.load(std::memory_order_acquire);
        }

        void signal_done() {
            phase.store(idle, std::memory_order_seq_cst);
            if (main_parked.load(std::memory_order_seq_cst)) {
                phase.notify_one();
            }
        }

        void await_done() {
            for (unsigned spin = 0; spin < kSpinBeforePark; ++spin) {
                if (phase.load(std::memory_order_acquire) != running) return;
#if defined(__x86_64__)
                __builtin_ia32_pause();
#elif defined(__aarch64__)
                asm volatile("yield");
#endif
            }
            main_parked.store(true, std::memory_order_seq_cst);
            if (phase.load(std::memory_order_seq_cst) == running) {
                phase.wait(running, std::memory_order_acquire);
            }
            main_parked.store(false, std::memory_order_relaxed);
        }
    };

public:
    static WorkerPool& instance() {
        // Intentionally leaked at process exit so daemon host threads never
        // race ~WorkerPool() during interpreter shutdown.
        static WorkerPool* pool = new WorkerPool();
        return *pool;
    }

    template<class Function>
    void dispatch(std::size_t count, Function& function) {
        std::lock_guard<std::mutex> serial(dispatch_mutex_);
        const pid_t current_pid = getpid();
        if (current_pid != owner_pid_) {
            // After fork(), inherited std::thread handles remain joinable()
            // even though their OS threads do not exist in the child. Leak
            // the dead shells without invoking ~std::thread() and respawn.
            (void)new std::vector<std::unique_ptr<Worker>>(std::move(workers_));
            workers_.clear();
            owner_pid_ = current_pid;
        }
        while (workers_.size() < count - 1) {
            const auto index = workers_.size() + 1;
            workers_.push_back(std::make_unique<Worker>());
            auto* w = workers_.back().get();
            try {
                w->thread = std::thread([this, w, index] {
                    for (;;) {
                        if (w->await_work() == stop) return;
                        try {
                            call_(context_, index);
                        } catch (...) {
                            w->error = std::current_exception();
                        }
                        w->signal_done();
                    }
                });
            } catch (...) {
                workers_.pop_back();
                throw;
            }
        }
        context_ = &function;
        call_ = [](void* ctx, std::size_t tile) { (*static_cast<Function*>(ctx))(tile); };
        for (std::size_t i = 0; i < count - 1; ++i) {
            workers_[i]->error = nullptr;
            workers_[i]->signal_worker(running);
        }
        std::exception_ptr first_error;
        try {
            function(0);
        } catch (...) {
            first_error = std::current_exception();
        }
        for (std::size_t i = 0; i < count - 1; ++i) {
            workers_[i]->await_done();
            if (!first_error && workers_[i]->error) {
                first_error = workers_[i]->error;
            }
            workers_[i]->error = nullptr;
        }
        if (first_error) {
            std::rethrow_exception(first_error);
        }
    }

private:
    std::mutex dispatch_mutex_;
    pid_t owner_pid_ = getpid();
    std::vector<std::unique_ptr<Worker>> workers_;
    void (*call_)(void*, std::size_t) = nullptr;
    void* context_ = nullptr;
};

template<class Function>
void run_tiles(std::size_t count, Function function) {
    if (count == 1) {
        function(0);
        return;
    }
    WorkerPool::instance().dispatch(count, function);
}

#endif

bool is_port(Index link) { return (link & port_bit) != 0; }

// The discharge half of each sample is written later, from the face fluxes of the same state.
template<class T, class SecFn>
void sample_stage(const Case& input, const std::vector<Cell<T>>& cells,
                  const std::vector<State<T>>& state, Result& output, SecFn sec) {
    for (const Index i : input.gauges) {
        output.samples.push_back({cells[i].bed + depth(cells[i], state[i].area, sec(i)), 0.0});
    }
}

template<class T, class Sec = NoSection>
std::pair<State<T>, detail::LateralIncrement<T>> advance_inviscid_lateral(
        const Cell<T>& cell, State<T> state, PortFlux<T> left, PortFlux<T> right,
        T q_lat, T dt, Sec sec = NoSection{}) {
    const T ratio = dt / cell.dx;
    const T delta_a_face = ratio * (left.mass - right.mass);
    const T delta_q_face = ratio * (left.momentum - right.momentum);
    const T u = detail::water(cell, state, sec).u;
    const T a_avail = std::max(T(0), state.area + delta_a_face);
    const auto lat = detail::resolve_lateral(cell, u, a_avail, q_lat, dt);
    const T a = lat.clamped_to_dry ? T(0) : (state.area + delta_a_face + lat.delta_area);
    T q = state.discharge + delta_q_face + lat.delta_discharge;
    if (a >= T(0) && a <= area(cell, detail::dry_depth<T>(), sec)) {
        q = T(0);
    }
    return {{a, q}, lat};
}

template<class T, bool HasTables>
struct SectionLookup {
    const SectionTableHeader<T>* tables = nullptr;
    const SectionBin<T>* bins = nullptr;
    const CellSection<T>* cell_sections = nullptr;
    Index table_count = 0;

    Section<T> operator()(std::size_t i) const {
        return make_section<T>(tables, bins, table_count, cell_sections[i]);
    }
};

template<class T>
struct SectionLookup<T, false> {
    NoSection operator()(std::size_t) const { return NoSection{}; }
};

template<class T, bool HasTables>
Result solve(const Case& input, const Options& options, Scheme scheme,
             const std::vector<Cell<T>>& cells, std::vector<State<T>> current,
             const std::vector<Boundary<T>>& boundaries,
             const std::vector<BoundarySample<T>>& boundary_samples,
             const std::vector<LateralSource<T>>& sources,
             const std::vector<Structure<T>>& structures,
             const std::vector<CellSection<T>>& cell_sections,
             const std::vector<SectionTableHeader<T>>& section_tables,
             const std::vector<SectionBin<T>>& section_bins,
             const std::vector<StorageCell<T>>& storage_cells,
             const std::vector<StorageLink<T>>& storage_links) {
    SectionLookup<T, HasTables> sec;
    if constexpr (HasTables) {
        sec = {section_tables.empty() ? nullptr : section_tables.data(),
               section_bins.empty() ? nullptr : section_bins.data(),
               cell_sections.data(),
               static_cast<Index>(section_tables.size())};
    }
    const BoundarySample<T>* samples_ptr =
        boundary_samples.empty() ? nullptr : boundary_samples.data();
    const CellSection<T>* cell_sections_ptr =
        cell_sections.empty() ? nullptr : cell_sections.data();
    const SectionTableHeader<T>* section_tables_ptr =
        section_tables.empty() ? nullptr : section_tables.data();
    const SectionBin<T>* section_bins_ptr =
        section_bins.empty() ? nullptr : section_bins.data();
    const Index sec_table_count =
        cell_sections.empty() ? Index{0} : static_cast<Index>(section_tables.size());
    const auto times = sample_times(options);
    const auto count = cells.size();
    const bool second_order = scheme == Scheme::second_order;
    const double effective_cfl = second_order ? std::min(options.cfl, second_order_cfl(input)) : options.cfl;
    const auto requested = options.cpu_threads == 0 ? default_cpu_threads() :
                                                      options.cpu_threads;
    // Small networks run inline to keep dispatch overhead out of the time loop.
    const std::size_t tiles = std::min<std::size_t>(std::max(1u, requested),
                                                   (count + 1023) / 1024);
    std::vector<State<T>> next(count);
    std::vector<InterfaceFlux<T>> faces(count); // Each cell owns its right face.
    std::vector<PortFlux<T>> ports(input.ports.size());
    std::vector<State<T>> stage;
    std::vector<RKCarry<T>> carries;
    std::vector<CellReconstruction<T>> reconstructions;
    std::vector<detail::Water<T>> primitives;
    if (second_order) {
        stage.resize(count);
        carries.resize(count);
        reconstructions.resize(count);
        primitives.resize(count);
    }
    std::vector<std::uint32_t> source_bits;
    std::vector<SourceSpan> source_spans;
    std::vector<LateralSource<T>> sorted_sources;
    if (!sources.empty()) {
        source_bits.assign((count + 31) / 32, 0);
        source_spans.assign(count, {0, 0, 0});
        for (const auto& src : sources) {
            source_spans[src.cell].count += 1;
            source_bits[src.cell >> 5] |= (1u << (src.cell & 31u));
        }
        Index offset = 0;
        Index active_source_cells = 0;
        for (std::size_t c = 0; c < count; ++c) {
            if (source_spans[c].count != 0) {
                source_spans[c].first = offset;
                source_spans[c].volume_slot = active_source_cells++;
                offset += source_spans[c].count;
                source_spans[c].count = 0;
            }
        }
        sorted_sources.resize(sources.size());
        for (const auto& src : sources) {
            auto& span = source_spans[src.cell];
            sorted_sources[span.first + span.count] = src;
            span.count += 1;
        }
    }
    std::vector<double> tile_lat_net(tiles, 0.0);
    std::vector<double> tile_lat_gross(tiles, 0.0);
    std::vector<T> max_rates(tiles);
    std::vector<std::size_t> invalid_cells(tiles, count);
    std::vector<unsigned char> invalid_ports(tiles, 0);
    std::vector<unsigned char> invalid_rk_cells(second_order ? tiles : 0, 0);

    const std::size_t storage_count = storage_cells.size();
    const bool has_storage = storage_count > 0;
    std::vector<T> s_vol(storage_count);
    std::vector<T> s_mid(storage_count);
    std::vector<T> s_next(storage_count);
    std::vector<T> s_q0(storage_count);
    std::vector<T> s_q1(storage_count);
    std::vector<T> river_storage_lat(has_storage ? count : 0, T(0));
    for (std::size_t s = 0; s < storage_count; ++s) {
        s_vol[s] = storage_cells[s].initial_volume;
    }

    Result output;
    output.device = (std::is_same_v<T, double> ? "CPU FP64 (" : "CPU FP32 (") +
                    std::to_string(tiles) + " tiles)";
    if (second_order) {
        output.device += " (MUSCL SSPRK2)";
    }
    output.samples.reserve(times.size() * input.gauges.size());
    output.storage_samples.reserve(times.size() * storage_count);
    sample_stage(input, cells, current, output, sec);

    const auto sample_storage = [&]() {
        if (!has_storage) return;
        for (std::size_t s = 0; s < storage_count; ++s) {
            const auto& sc = storage_cells[s];
            const auto sh = storage_stage_and_area(sc.first_sample, sc.sample_count,
                                                   s_vol[s], samples_ptr);
            output.storage_samples.push_back({static_cast<double>(sh.stage),
                                              static_cast<double>(s_vol[s])});
        }
    };
    sample_storage();

    const auto eval_storage_links = [&](const std::vector<State<T>>& state_in,
                                        const std::vector<T>& vol_in,
                                        T stage_time, T state_dt,
                                        std::vector<T>& q_out_storage) {
        std::fill(q_out_storage.begin(), q_out_storage.end(), T(0));
        for (const auto& sl : storage_links) {
            if (sl.mode == storage_link_river) {
                river_storage_lat[sl.source_idx] = T(0);
            }
        }
        for (std::size_t li = 0; li < storage_links.size(); ++li) {
            const auto& sl = storage_links[li];
            T za, surf_a, avail_a;
            if (sl.mode == storage_link_river) {
                const auto& cell = cells[sl.source_idx];
                const auto st = state_in[sl.source_idx];
                const auto s = sec(sl.source_idx);
                const T h = depth(cell, st.area, s);
                za = cell.bed + h;
                surf_a = river_cell_surface_area(cell, h, s);
                avail_a = st.area * cell.dx;
            } else {
                const auto& sc_a = storage_cells[sl.source_idx];
                const T va = vol_in[sl.source_idx];
                const auto sha = storage_stage_and_area(sc_a.first_sample, sc_a.sample_count,
                                                        va, samples_ptr);
                za = sha.stage;
                surf_a = sha.area;
                avail_a = va;
            }
            const auto& sc_b = storage_cells[sl.target_idx];
            const T vb = vol_in[sl.target_idx];
            const auto shb = storage_stage_and_area(sc_b.first_sample, sc_b.sample_count,
                                                    vb, samples_ptr);
            const T q = storage_link_discharge(sl, za, surf_a, avail_a,
                                               shb.stage, shb.area, vb,
                                               stage_time, state_dt);
            if (!std::isfinite(q)) {
                throw std::runtime_error(
                    "CPU storage link " + std::to_string(li) + " produced a nonfinite discharge");
            }
            if (sl.mode == storage_link_river) {
                river_storage_lat[sl.source_idx] -= q;
            } else {
                q_out_storage[sl.source_idx] -= q;
            }
            q_out_storage[sl.target_idx] += q;
        }
    };

    const auto is_finite_flux = [](PortFlux<T> flux) {
        return std::isfinite(flux.mass) && std::isfinite(flux.momentum);
    };

    const auto throw_flux_failure = [&](const std::vector<State<T>>& state_in,
                                        double failure_time) -> void {
        std::vector<State<double>> state_double;
        const std::vector<State<double>>* state_ptr = nullptr;
        if constexpr (std::is_same_v<T, double>) {
            state_ptr = &state_in;
        } else {
            state_double.reserve(state_in.size());
            for (const auto& s : state_in) {
                state_double.push_back({static_cast<double>(s.area),
                                        static_cast<double>(s.discharge)});
            }
            state_ptr = &state_double;
        }
        throw std::runtime_error(
            "CPU solver found an unsupported or nonfinite boundary or junction flux (" +
            describe_flux_failure(input, *state_ptr, failure_time) + ")");
    };

    const auto cell_fluxes = [&](std::size_t i) -> std::pair<PortFlux<T>, PortFlux<T>> {
        const auto links = input.links[i];
        const auto left = is_port(links.left) ? ports[links.left & ~port_bit] :
            PortFlux<T>{faces[links.left].mass, faces[links.left].right_momentum};
        const auto right = is_port(links.right) ? ports[links.right & ~port_bit] :
            PortFlux<T>{faces[i].mass, faces[i].left_momentum};
        return {left, right};
    };

    const auto has_source = [&](std::size_t cell_idx) -> bool {
        return !sorted_sources.empty() &&
               (source_bits[cell_idx >> 5] & (1u << (cell_idx & 31u))) != 0u;
    };

    const auto cell_lateral_q = [&](std::size_t cell_idx, T forcing_time) -> T {
        if (!has_source(cell_idx)) {
            return T(0);
        }
        const auto span = source_spans[cell_idx];
        T q_lat = T(0);
        for (Index k = 0; k < span.count; ++k) {
            q_lat += detail::lateral_discharge(sorted_sources[span.first + k], forcing_time,
                                               boundary_samples.data());
        }
        return q_lat;
    };

    const auto accumulate_volumes = [&](double weight) {
        double inward = 0;
        double gross = 0;
        for (const auto& boundary : input.boundaries) {
            const auto mass = ports[boundary.port].mass;
            inward += input.ports[boundary.port].end == left_end ? mass : -mass;
            gross += std::abs(mass);
        }
        output.boundary_volume += weight * inward;
        output.gross_boundary_volume += weight * gross;
    };

    const auto choose_dt = [&](double time, double target) -> double {
        const double max_rate = *std::max_element(max_rates.begin(), max_rates.end());
        const double remaining = target - time;
        double dt = std::min(remaining, options.max_step);
        if (max_rate > 0) {
            dt = std::min(dt, effective_cfl / max_rate);
        }
        if (!(dt > 0 && time + dt > time)) {
            throw std::runtime_error("CPU time step underflow at t=" + std::to_string(time));
        }
        return dt;
    };

    const auto compute_reconstructions = [&](const std::vector<State<T>>& state_in) {
        run_tiles(tiles, [&](std::size_t tile) {
            const auto begin = tile * count / tiles;
            const auto end = (tile + 1) * count / tiles;
            // Each tile owns its primitive cache. Recompute cross-tile
            // neighbors from the immutable stage instead of adding a barrier.
            for (auto i = begin; i < end; ++i) {
                primitives[i] = detail::water(cells[i], state_in[i], sec(i));
            }
            const auto primitive = [&](std::size_t j) {
                return j >= begin && j < end ? primitives[j] : detail::water(cells[j], state_in[j], sec(j));
            };
            for (auto i = begin; i < end; ++i) {
                const auto link = input.links[i];
                const bool has_left = !is_port(link.left);
                const bool has_right = !is_port(link.right);
                auto l = has_left ? link.left : i;
                auto r = has_right ? link.right : i;
                // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot
                // of its port side.
                bool has_far = false;
                if (reach_end(link)) {
                    const Index far = far_cell(link, input.links[lone_neighbour(link)]);
                    has_far = !is_port(far);
                    if (has_far && has_left) r = far;
                    if (has_far && has_right) l = far;
                }
                reconstructions[i] = reconstruct_water(
                    cells[i], state_in[i], has_left, cells[l], state_in[l],
                    has_right, cells[r], state_in[r], primitives[i], primitive(l), primitive(r),
                    has_far, sec(i));
            }
        });
    };

    const auto compute_muscl_fluxes = [&](const std::vector<State<T>>& state_in,
                                            T forcing_time, double forcing_time_d) {
        std::fill(invalid_ports.begin(), invalid_ports.end(), 0);
        run_tiles(tiles, [&](std::size_t tile) {
            const auto begin = tile * count / tiles;
            const auto end = (tile + 1) * count / tiles;
            for (auto i = begin; i < end; ++i) {
                const Index right = input.links[i].right;
                if (!is_port(right)) {
                    faces[i] = muscl_flux(reconstructions[i].right, reconstructions[right].left,
                                          sec(i), sec(right));
                }
            }

            const auto boundary_count = boundaries.size();
            for (auto i = tile * boundary_count / tiles;
                 i < (tile + 1) * boundary_count / tiles; ++i) {
                const auto boundary = boundaries[i];
                const auto port = input.ports[boundary.port];
                const auto face = endpoint_face(port, reconstructions[port.cell]);
                const auto s = sec(port.cell);
                auto flux = boundary_flux(face_geometry(face, cells[port.cell].manning),
                                          face_state(face, s), port,
                                          boundary, forcing_time, boundary_samples.data(), s);
                flux.momentum += face.pressure_correction;
                if (!is_finite_flux(flux)) {
                    invalid_ports[tile] = 1;
                }
                ports[boundary.port] = flux;
            }

            const auto junction_count = input.junctions.size();
            for (auto i = tile * junction_count / tiles;
                 i < (tile + 1) * junction_count / tiles; ++i) {
                const auto junction = input.junctions[i];
                const auto first = input.ports[junction.ports[0]];
                const auto second = input.ports[junction.ports[1]];
                const auto third = input.ports[junction.ports[2]];
                const auto f1 = endpoint_face(first, reconstructions[first.cell]);
                const auto f2 = endpoint_face(second, reconstructions[second.cell]);
                const auto f3 = endpoint_face(third, reconstructions[third.cell]);
                const auto s1 = sec(first.cell);
                const auto s2 = sec(second.cell);
                const auto s3 = sec(third.cell);
                auto flux = junction_flux(face_geometry(f1), face_state(f1, s1), first,
                                          face_geometry(f2), face_state(f2, s2), second,
                                          face_geometry(f3), face_state(f3, s3), third,
                                          s1, s2, s3);
                flux.first.momentum += f1.pressure_correction;
                flux.second.momentum += f2.pressure_correction;
                flux.third.momentum += f3.pressure_correction;
                if (!is_finite_flux(flux.first) || !is_finite_flux(flux.second) ||
                    !is_finite_flux(flux.third)) {
                    invalid_ports[tile] = 1;
                }
                ports[junction.ports[0]] = flux.first;
                ports[junction.ports[1]] = flux.second;
                ports[junction.ports[2]] = flux.third;
            }

            const auto structure_count = structures.size();
            for (auto i = tile * structure_count / tiles;
                 i < (tile + 1) * structure_count / tiles; ++i) {
                const auto st = structures[i];
                if (st.group_count == 0) continue;
                const auto first = input.ports[st.ports[0]];
                const auto second = input.ports[st.ports[1]];
                const auto f1 = endpoint_face(first, reconstructions[first.cell]);
                const auto f2 = endpoint_face(second, reconstructions[second.cell]);
                const auto s1 = sec(first.cell);
                const auto s2 = sec(second.cell);
                auto flux = structure_group_flux(
                    face_geometry(f1), face_state(f1, s1), first,
                    face_geometry(f2), face_state(f2, s2), second,
                    structures.data(), static_cast<Index>(i), forcing_time,
                    cells.data(), state_in.data(), samples_ptr,
                    cell_sections_ptr, section_tables_ptr, section_bins_ptr, sec_table_count,
                    s1, s2);
                flux.first.momentum += f1.pressure_correction;
                flux.second.momentum += f2.pressure_correction;
                if (!is_finite_flux(flux.first) || !is_finite_flux(flux.second)) {
                    invalid_ports[tile] = 1;
                }
                ports[st.ports[0]] = flux.first;
                ports[st.ports[1]] = flux.second;
            }
        });
        if (std::any_of(invalid_ports.begin(), invalid_ports.end(),
                        [](unsigned char v) { return v != 0; })) {
            throw_flux_failure(state_in, forcing_time_d);
        }
    };

    // First order: the face and endpoint fluxes of a state, and each tile's CFL rate.
    const auto compute_first_order_fluxes = [&](const std::vector<State<T>>& state_in, double forcing_time) {
        run_tiles(tiles, [&](std::size_t tile) {
            const auto begin = tile * count / tiles;
            const auto end = (tile + 1) * count / tiles;
            T max_rate = 0;
            Index cached_index = port_bit;
            detail::Water<T> cached_water{};
            for (auto i = begin; i < end; ++i) {
                const auto& cell = cells[i];
                const auto si = sec(i);
                const auto water = i == cached_index ? cached_water : detail::water(cell, state_in[i], si);
                max_rate = std::max(max_rate, detail::rate(cell, water, si));
                const Index right = input.links[i].right;
                if (!is_port(right)) {
                    const auto& neighbor = cells[right];
                    const auto sr = sec(right);
                    cached_water = detail::water(neighbor, state_in[right], sr);
                    faces[i] = detail::reconstructed_flux(cell, water, neighbor, cached_water, si, sr);
                }
                cached_index = right;
            }
            max_rates[tile] = max_rate;

            const auto boundary_count = boundaries.size();
            for (auto i = tile * boundary_count / tiles;
                 i < (tile + 1) * boundary_count / tiles; ++i) {
                const auto boundary = boundaries[i];
                const auto port = input.ports[boundary.port];
                const auto flux = boundary_flux(cells[port.cell], state_in[port.cell],
                    port, boundary, static_cast<T>(forcing_time), boundary_samples.data(), sec(port.cell));
                if (!is_finite_flux(flux)) {
                    invalid_ports[tile] = 1;
                }
                ports[boundary.port] = flux;
            }

            const auto junction_count = input.junctions.size();
            for (auto i = tile * junction_count / tiles;
                 i < (tile + 1) * junction_count / tiles; ++i) {
                const auto junction = input.junctions[i];
                const auto first = input.ports[junction.ports[0]];
                const auto second = input.ports[junction.ports[1]];
                const auto third = input.ports[junction.ports[2]];
                const auto flux = junction_flux(cells[first.cell], state_in[first.cell], first,
                                                cells[second.cell], state_in[second.cell], second,
                                                cells[third.cell], state_in[third.cell], third,
                                                sec(first.cell), sec(second.cell), sec(third.cell));
                if (!is_finite_flux(flux.first) || !is_finite_flux(flux.second) ||
                    !is_finite_flux(flux.third)) {
                    invalid_ports[tile] = 1;
                }
                ports[junction.ports[0]] = flux.first;
                ports[junction.ports[1]] = flux.second;
                ports[junction.ports[2]] = flux.third;
            }

            const auto structure_count = structures.size();
            for (auto i = tile * structure_count / tiles;
                 i < (tile + 1) * structure_count / tiles; ++i) {
                const auto st = structures[i];
                if (st.group_count == 0) continue;
                const auto first = input.ports[st.ports[0]];
                const auto second = input.ports[st.ports[1]];
                const auto flux = structure_group_flux(
                    cells[first.cell], state_in[first.cell], first,
                    cells[second.cell], state_in[second.cell], second,
                    structures.data(), static_cast<Index>(i), static_cast<T>(forcing_time),
                    cells.data(), state_in.data(), samples_ptr,
                    cell_sections_ptr, section_tables_ptr, section_bins_ptr, sec_table_count,
                    sec(first.cell), sec(second.cell));
                if (!is_finite_flux(flux.first) || !is_finite_flux(flux.second)) {
                    invalid_ports[tile] = 1;
                }
                ports[st.ports[0]] = flux.first;
                ports[st.ports[1]] = flux.second;
            }
        });

        if (std::any_of(invalid_ports.begin(), invalid_ports.end(),
                        [](unsigned char v) { return v != 0; })) {
            throw_flux_failure(state_in, forcing_time);
        }
    };

    // A sample's discharge is the face mass flux at each gauge's position in its cell, evaluated
    // from the sampled state. The step that starts at a sample computes exactly those fluxes
    // first, so the sample waits for it; the last sample waits for a pass after the last step.
    const std::size_t no_frame = times.size();
    std::size_t pending_frame = 0;
    const auto sample_discharge = [&]() {
        const auto gauge_count = input.gauges.size();
        for (std::size_t k = 0; k < gauge_count; ++k) {
            const auto [left, right] = cell_fluxes(input.gauges[k]);
            output.samples[pending_frame * gauge_count + k].discharge = static_cast<double>(
                gauge_discharge(left.mass, right.mass, static_cast<T>(input.gauge_positions[k])));
        }
        pending_frame = no_frame;
    };

    if (second_order) {
        run_tiles(tiles, [&](std::size_t tile) {
            const auto begin = tile * count / tiles;
            const auto end = (tile + 1) * count / tiles;
            T max_rate = 0;
            for (auto i = begin; i < end; ++i) {
                max_rate = std::max(max_rate, cfl_rate(cells[i], current[i], sec(i)));
            }
            max_rates[tile] = max_rate;
        });
    }

    double time = 0;
    for (std::size_t frame = 1; frame < times.size(); ++frame) {
        const double target = times[frame];
        while (time < target) {
            const double remaining = target - time;
            double dt = 0;
            if (second_order) {
                dt = choose_dt(time, target);
                const T state_dt = static_cast<T>(dt);

                compute_reconstructions(current);
                compute_muscl_fluxes(current, static_cast<T>(time), time);
                accumulate_volumes(0.5 * state_dt);
                if (pending_frame != no_frame) {
                    sample_discharge();
                }
                if (has_storage) {
                    eval_storage_links(current, s_vol, static_cast<T>(time), state_dt, s_q0);
                }

                std::fill(invalid_rk_cells.begin(), invalid_rk_cells.end(), 0);
                run_tiles(tiles, [&](std::size_t tile) {
                    const auto begin = tile * count / tiles;
                    const auto end = (tile + 1) * count / tiles;
                    double lat_net = 0.0;
                    double lat_gross = 0.0;
                    for (auto i = begin; i < end; ++i) {
                        const auto& cell = cells[i];
                        const auto s = sec(i);
                        const auto u0 = current[i];
                        const auto [left, right] = cell_fluxes(i);
                        const T ratio = state_dt / cell.dx;
                        const T delta_a_face = ratio * (left.mass - right.mass);
                        const T dq1_face = ratio * (left.momentum - right.momentum);
                        detail::LateralIncrement<T> lat1{};
                        const bool src_i = has_source(i);
                        const T q_st1 = has_storage ? river_storage_lat[i] : T(0);
                        if (src_i || q_st1 != T(0)) {
                            const T q_src1 = src_i ? cell_lateral_q(i, static_cast<T>(time)) : T(0);
                            const T q_lat = q_src1 + q_st1;
                            const T a_avail = std::max(T(0), u0.area + delta_a_face);
                            const T u = detail::water(cell, u0, s).u;
                            lat1 = detail::resolve_lateral(cell, u, a_avail, q_lat, state_dt);
                            const double ext_vol = lat1.clamped_to_dry
                                ? (static_cast<double>(lat1.volume) -
                                   static_cast<double>(state_dt) * static_cast<double>(q_st1))
                                : (static_cast<double>(state_dt) * static_cast<double>(q_src1));
                            lat_net += 0.5 * ext_vol;
                            lat_gross += 0.5 * std::abs(ext_vol);
                        }
                        const T a1 = lat1.clamped_to_dry ? T(0) : (u0.area + delta_a_face + lat1.delta_area);
                        const T dq1 = dq1_face + lat1.delta_discharge;
                        const auto s1 = imex_stage1(cell, u0, a1, dq1, state_dt, s);
                        const State<T> updated{a1, s1.q1};
                        if (!valid_state(updated)) {
                            invalid_rk_cells[tile] = 1;
                            return;
                        }
                        stage[i] = updated;
                        carries[i] = {T(0), s1.q_part, s1.theta};
                    }
                    tile_lat_net[tile] += lat_net;
                    tile_lat_gross[tile] += lat_gross;
                });
                if (std::any_of(invalid_rk_cells.begin(), invalid_rk_cells.end(),
                                [](unsigned char v) { return v != 0; })) {
                    throw std::runtime_error("CPU SSPRK2 stage produced a nonfinite hydraulic state or negative area");
                }
                if (has_storage) {
                    for (std::size_t s = 0; s < storage_count; ++s) {
                        const T v_mid = detail::larger(
                            T(0), s_vol[s] + state_dt * (s_q0[s] + storage_cells[s].rainfall));
                        if (!std::isfinite(v_mid) || v_mid < T(0)) {
                            throw std::runtime_error(
                                "Invalid CPU storage volume at cell " + std::to_string(s) +
                                ", t=" + std::to_string(time + dt));
                        }
                        s_mid[s] = v_mid;
                    }
                }

                compute_reconstructions(stage);
                compute_muscl_fluxes(stage, static_cast<T>(time + dt), time + dt);
                accumulate_volumes(0.5 * state_dt);
                if (has_storage) {
                    eval_storage_links(stage, s_mid, static_cast<T>(time + dt), state_dt, s_q1);
                }

                std::fill(invalid_rk_cells.begin(), invalid_rk_cells.end(), 0);
                std::fill(invalid_cells.begin(), invalid_cells.end(), count);
                run_tiles(tiles, [&](std::size_t tile) {
                    const auto begin = tile * count / tiles;
                    const auto end = (tile + 1) * count / tiles;
                    T max_rate = 0;
                    double lat_net = 0.0;
                    double lat_gross = 0.0;
                    for (auto i = begin; i < end; ++i) {
                        const auto& cell = cells[i];
                        const auto s = sec(i);
                        const auto u0 = current[i];
                        const auto u1 = stage[i];
                        const auto carry = carries[i];
                        const auto [left, right] = cell_fluxes(i);
                        const T ratio = state_dt / cell.dx;
                        const T delta_a_face2 = ratio * (left.mass - right.mass);
                        detail::LateralIncrement<T> lat2{};
                        const bool src_i = has_source(i);
                        const T q_st2 = has_storage ? river_storage_lat[i] : T(0);
                        if (src_i || q_st2 != T(0)) {
                            const T q_src2 = src_i ? cell_lateral_q(i, static_cast<T>(time + dt)) : T(0);
                            const T q_lat2 = q_src2 + q_st2;
                            const T a_avail2 = std::max(T(0), u1.area + delta_a_face2);
                            const T u2 = detail::water(cell, u1, s).u;
                            lat2 = detail::resolve_lateral(cell, u2, a_avail2, q_lat2, state_dt);
                            const double ext_vol = lat2.clamped_to_dry
                                ? (static_cast<double>(lat2.volume) -
                                   static_cast<double>(state_dt) * static_cast<double>(q_st2))
                                : (static_cast<double>(state_dt) * static_cast<double>(q_src2));
                            lat_net += 0.5 * ext_vol;
                            lat_gross += 0.5 * std::abs(ext_vol);
                        }
                        const T euler_area = lat2.clamped_to_dry ? T(0) : (u1.area + delta_a_face2 + lat2.delta_area);
                        const T dq2 = ratio * (left.momentum - right.momentum) + lat2.delta_discharge;
                        if (!(euler_area >= T(0) && std::isfinite(euler_area) && std::isfinite(dq2))) {
                            invalid_rk_cells[tile] = 1;
                            return;
                        }
                        const T a2 = T(0.5) * u0.area + T(0.5) * euler_area;
                        const auto upd2 = imex_stage2<true>(
                            cell, u0, carry.q_part, carry.theta, a2, euler_area, dq2, state_dt, s);
                        const State<T> updated = upd2.state;
                        const T rate = detail::rate(cell, detail::water(cell, upd2.h, updated, s), s);
                        if (!valid_state(updated) || !std::isfinite(rate) || rate < T(0)) {
                            invalid_cells[tile] = i;
                            return;
                        }
                        max_rate = std::max(max_rate, rate);
                        next[i] = updated;
                    }
                    max_rates[tile] = max_rate;
                    tile_lat_net[tile] += lat_net;
                    tile_lat_gross[tile] += lat_gross;
                });
                if (std::any_of(invalid_rk_cells.begin(), invalid_rk_cells.end(),
                                [](unsigned char v) { return v != 0; })) {
                    throw std::runtime_error("CPU SSPRK2 stage produced a nonfinite hydraulic state or negative area");
                }
                const auto invalid = *std::min_element(invalid_cells.begin(), invalid_cells.end());
                if (invalid != count) {
                    throw std::runtime_error("Invalid CPU state at cell " + std::to_string(invalid) +
                                             ", t=" + std::to_string(time + dt));
                }
                if (has_storage) {
                    for (std::size_t s = 0; s < storage_count; ++s) {
                        const T r = storage_cells[s].rainfall;
                        const T v_new = detail::larger(
                            T(0), s_vol[s] + T(0.5) * state_dt * (s_q0[s] + s_q1[s] + T(2) * r));
                        if (!std::isfinite(v_new) || v_new < T(0)) {
                            throw std::runtime_error(
                                "Invalid CPU storage volume at cell " + std::to_string(s) +
                                ", t=" + std::to_string(time + dt));
                        }
                        s_next[s] = v_new;
                        output.boundary_volume += dt * static_cast<double>(r);
                        output.gross_boundary_volume += dt * std::abs(static_cast<double>(r));
                    }
                }
            } else {
                compute_first_order_fluxes(current, time);
                if (pending_frame != no_frame) {
                    sample_discharge();
                }

                dt = choose_dt(time, target);
                const T state_dt = static_cast<T>(dt);
                if (has_storage) {
                    eval_storage_links(current, s_vol, static_cast<T>(time), state_dt, s_q0);
                }

                run_tiles(tiles, [&](std::size_t tile) {
                    const auto begin = tile * count / tiles;
                    const auto end = (tile + 1) * count / tiles;
                    double lat_net = 0.0;
                    double lat_gross = 0.0;
                    for (auto i = begin; i < end; ++i) {
                        const auto [left, right] = cell_fluxes(i);
                        const auto s = sec(i);
                        State<T> updated;
                        const bool src_i = has_source(i);
                        const T q_st = has_storage ? river_storage_lat[i] : T(0);
                        if (src_i || q_st != T(0)) {
                            const auto& cell = cells[i];
                            const T q_src = src_i ? cell_lateral_q(i, static_cast<T>(time)) : T(0);
                            const T q_lat = q_src + q_st;
                            auto [st, lat] = advance_inviscid_lateral(
                                cell, current[i], left, right, q_lat, state_dt, s);
                            if (detail::has_friction(cell, s) && st.discharge != T(0) && st.area > T(0)) {
                                st.discharge = detail::manning_discharge(
                                    cell, st.discharge, depth(cell, st.area, s), state_dt, s);
                            }
                            updated = st;
                            const double ext_vol = lat.clamped_to_dry
                                ? (static_cast<double>(lat.volume) -
                                   static_cast<double>(state_dt) * static_cast<double>(q_st))
                                : (static_cast<double>(state_dt) * static_cast<double>(q_src));
                            lat_net += ext_vol;
                            lat_gross += std::abs(ext_vol);
                        } else {
                            updated = advance(cells[i], current[i], left, right, state_dt, s);
                        }
                        if (!valid_state(updated)) {
                            invalid_cells[tile] = i;
                            return;
                        }
                        next[i] = updated;
                    }
                    tile_lat_net[tile] += lat_net;
                    tile_lat_gross[tile] += lat_gross;
                });
                const auto invalid = *std::min_element(invalid_cells.begin(), invalid_cells.end());
                if (invalid != count) {
                    throw std::runtime_error("Invalid CPU state at cell " + std::to_string(invalid) +
                                             ", t=" + std::to_string(time + dt));
                }
                if (has_storage) {
                    for (std::size_t s = 0; s < storage_count; ++s) {
                        const T r = storage_cells[s].rainfall;
                        const T v_new = detail::larger(T(0), s_vol[s] + state_dt * (s_q0[s] + r));
                        if (!std::isfinite(v_new) || v_new < T(0)) {
                            throw std::runtime_error(
                                "Invalid CPU storage volume at cell " + std::to_string(s) +
                                ", t=" + std::to_string(time + dt));
                        }
                        s_next[s] = v_new;
                        output.boundary_volume += dt * static_cast<double>(r);
                        output.gross_boundary_volume += dt * std::abs(static_cast<double>(r));
                    }
                }

                accumulate_volumes(state_dt);
            }

            if (auto* trace = options.trace) {
                if (trace->steps.size() % Trajectory::window == 0) {
                    auto& checkpoint = trace->checkpoints.emplace_back();
                    checkpoint.reserve(count);
                    for (auto u : current) checkpoint.push_back({u.area, u.discharge});
                    if (has_storage) {
                        trace->storage_checkpoints.emplace_back(s_vol.begin(), s_vol.end());
                    }
                }
                trace->steps.push_back({time, dt, dt == remaining ? frame : 0});
            }
            time = dt == remaining ? target : time + dt;
            ++output.steps;
            current.swap(next);
            if (has_storage) {
                s_vol.swap(s_next);
            }
        }
        sample_stage(input, cells, current, output, sec);
        pending_frame = frame;
        sample_storage();
    }

    // The fluxes of the final state: the last sample's discharge and each cell's face-mean flux.
    if (second_order) {
        compute_reconstructions(current);
        compute_muscl_fluxes(current, static_cast<T>(time), time);
    } else {
        compute_first_order_fluxes(current, time);
    }
    sample_discharge();
    output.final_flux.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto [left, right] = cell_fluxes(i);
        output.final_flux.push_back(static_cast<double>(gauge_discharge(left.mass, right.mass, T(0.5))));
    }

    for (std::size_t tile = 0; tile < tiles; ++tile) {
        output.boundary_volume += tile_lat_net[tile];
        output.gross_boundary_volume += tile_lat_gross[tile];
    }

    if constexpr (std::is_same_v<T, double>) {
        output.final = std::move(current);
    } else {
        output.final.reserve(count);
        for (const auto state : current) output.final.push_back({state.area, state.discharge});
    }
    if (has_storage) {
        output.storage_final.assign(s_vol.begin(), s_vol.end());
    }
    return output;
}

template<class T>
Result solve_dispatch(const Case& input, const Options& options, Scheme scheme,
                      const std::vector<Cell<T>>& cells, std::vector<State<T>> current,
                      const std::vector<Boundary<T>>& boundaries,
                      const std::vector<BoundarySample<T>>& boundary_samples,
                      const std::vector<LateralSource<T>>& sources,
                      const std::vector<Structure<T>>& structures,
                      const std::vector<CellSection<T>>& cell_sections,
                      const std::vector<SectionTableHeader<T>>& section_tables,
                      const std::vector<SectionBin<T>>& section_bins,
                      const std::vector<StorageCell<T>>& storage_cells,
                      const std::vector<StorageLink<T>>& storage_links) {
    if (cell_sections.empty()) {
        return solve<T, false>(input, options, scheme, cells, std::move(current), boundaries,
                               boundary_samples, sources, structures, cell_sections,
                               section_tables, section_bins, storage_cells, storage_links);
    }
    return solve<T, true>(input, options, scheme, cells, std::move(current), boundaries,
                          boundary_samples, sources, structures, cell_sections,
                          section_tables, section_bins, storage_cells, storage_links);
}

} // namespace

Result solve_cpu(const Case& input, const Options& options, Scheme scheme) {
    return solve_dispatch<double>(input, options, scheme, input.cells, input.initial,
                                  input.boundaries, input.boundary_samples, input.sources,
                                  input.structures, input.cell_sections, input.section_tables,
                                  input.section_bins, input.storage_cells, input.storage_links);
}

Result solve_cpu_fp32(const Case& input, const Options& options, Scheme scheme) {
    std::vector<Cell<float>> cells;
    std::vector<State<float>> initial;
    std::vector<Boundary<float>> boundaries;
    std::vector<BoundarySample<float>> samples;
    std::vector<LateralSource<float>> sources;
    std::vector<Structure<float>> structures;
    cells.reserve(input.cells.size());
    initial.reserve(input.initial.size());
    boundaries.reserve(input.boundaries.size());
    sources.reserve(input.sources.size());
    structures.reserve(input.structures.size());
    auto as_float = [](double value, const char* label) {
        const float out = static_cast<float>(value);
        if (!std::isfinite(out)) {
            throw std::invalid_argument(std::string(label) + " exceeds FP32 range");
        }
        return out;
    };
    auto positive_float = [&](double value, const char* label) {
        const float out = as_float(value, label);
        if (!(out > 0.0f)) {
            throw std::invalid_argument(std::string(label) + " is too small for FP32");
        }
        return out;
    };
    for (const auto cell : input.cells) {
        cells.emplace_back(as_float(cell.bed, "cell bed"),
                           positive_float(cell.width, "cell width"),
                           as_float(cell.side_slope, "cell side_slope"),
                           positive_float(cell.dx, "cell dx"),
                           as_float(cell.manning, "cell manning"),
                           positive_float(cell.cfl_dx, "cell cfl_dx"),
                           as_float(cell.storage_depth, "cell storage_depth"),
                           as_float(cell.storage_slope, "cell storage_slope"));
    }
    for (const auto state : input.initial) {
        initial.emplace_back(as_float(state.area, "initial area"),
                             as_float(state.discharge, "initial discharge"));
    }
    for (const auto bc : input.boundaries) {
        boundaries.emplace_back(bc.port, bc.kind,
                                as_float(bc.base, "boundary base"),
                                as_float(bc.amplitude, "boundary amplitude"),
                                as_float(bc.start, "boundary start"),
                                as_float(bc.duration, "boundary duration"),
                                bc.first_sample, bc.sample_count);
    }
    for (const auto src : input.sources) {
        sources.push_back({src.cell, src.reserved, static_cast<float>(src.base),
                           static_cast<float>(src.amplitude), static_cast<float>(src.start),
                           static_cast<float>(src.duration), static_cast<float>(src.scale),
                           src.first_sample, src.sample_count});
        if (!std::isfinite(sources.back().base) || !std::isfinite(sources.back().amplitude) ||
            !std::isfinite(sources.back().start) || !std::isfinite(sources.back().duration) ||
            !std::isfinite(sources.back().scale)) {
            throw std::invalid_argument("lateral source exceeds FP32 range");
        }
    }
    samples.reserve(input.boundary_samples.size());
    for (const auto point : input.boundary_samples) {
        const BoundarySample<float> sample{static_cast<float>(point.time), static_cast<float>(point.value)};
        if (!std::isfinite(sample.time) || !std::isfinite(sample.value)) {
            throw std::invalid_argument("boundary series exceeds FP32 range");
        }
        samples.push_back(sample);
    }
    for (const auto bc : boundaries) {
        for (Index j = 1; j < bc.sample_count; ++j) {
            const Index i = bc.first_sample + j;
            if (!(samples[i].time > samples[i - 1].time)) {
                throw std::invalid_argument("boundary series times are indistinguishable in FP32");
            }
        }
    }
    for (const auto src : sources) {
        for (Index j = 1; j < src.sample_count; ++j) {
            const Index i = src.first_sample + j;
            if (!(samples[i].time > samples[i - 1].time)) {
                throw std::invalid_argument("lateral source series times are indistinguishable in FP32");
            }
        }
    }
    for (const auto& st : input.structures) {
        structures.push_back({{st.ports[0], st.ports[1]}, st.kind, st.first_sample, st.sample_count,
                              st.sensor_cell, st.rtc_first_sample, st.rtc_sample_count,
                              st.flags, st.group_count,
                              as_float(st.crest, "structure crest"),
                              positive_float(st.width, "structure width"),
                              positive_float(st.discharge_coeff, "structure discharge_coeff"),
                              as_float(st.base, "structure base"),
                              as_float(st.amplitude, "structure amplitude"),
                              as_float(st.start, "structure start"),
                              as_float(st.duration, "structure duration"),
                              as_float(st.aux0, "structure aux0"),
                              as_float(st.aux1, "structure aux1"),
                              as_float(st.aux2, "structure aux2"),
                              as_float(st.aux3, "structure aux3"),
                              as_float(st.aux4, "structure aux4")});
        for (Index j = 1; j < st.sample_count; ++j) {
            const Index i = st.first_sample + j;
            if (!(samples[i].time > samples[i - 1].time)) {
                throw std::invalid_argument("structure series abscissae are indistinguishable in FP32");
            }
        }
        for (Index j = 1; j < st.rtc_sample_count; ++j) {
            const Index i = st.rtc_first_sample + j;
            if (!(samples[i].time > samples[i - 1].time)) {
                throw std::invalid_argument("structure RTC curve stages are indistinguishable in FP32");
            }
        }
    }
    std::vector<CellSection<float>> cell_sections;
    std::vector<SectionTableHeader<float>> section_tables;
    std::vector<SectionBin<float>> section_bins;
    cell_sections.reserve(input.cell_sections.size());
    section_tables.reserve(input.section_tables.size());
    section_bins.reserve(input.section_bins.size());
    for (const auto& cs : input.cell_sections) {
        cell_sections.push_back({cs.table_id, cs.reserved,
                                 as_float(cs.n_left, "cell section n_left"),
                                 as_float(cs.n_main, "cell section n_main"),
                                 as_float(cs.n_right, "cell section n_right")});
        if (cs.table_id != invalid_section) {
            const bool any_viscous = cs.n_left > 0.0 || cs.n_main > 0.0 || cs.n_right > 0.0;
            const auto& out = cell_sections.back();
            if (any_viscous && !(out.n_left > 0.0f && out.n_main > 0.0f && out.n_right > 0.0f)) {
                throw std::invalid_argument("cell section Manning value is too small for FP32");
            }
        }
    }
    for (const auto& hdr : input.section_tables) {
        section_tables.push_back({hdr.bin_offset, hdr.bin_count,
                                  positive_float(hdr.dh, "section table dh"),
                                  positive_float(hdr.inv_dh, "section table inv_dh")});
    }
    for (const auto& bin : input.section_bins) {
        section_bins.push_back({as_float(bin.area, "section bin area"),
                                as_float(bin.top_width, "section bin top_width"),
                                as_float(bin.i1_over_g, "section bin i1_over_g"),
                                as_float(bin.a_left, "section bin a_left"),
                                as_float(bin.a_right, "section bin a_right"),
                                as_float(bin.k0_left, "section bin k0_left"),
                                as_float(bin.k0_main, "section bin k0_main"),
                                as_float(bin.k0_right, "section bin k0_right")});
    }
    std::vector<StorageCell<float>> storage_cells;
    std::vector<StorageLink<float>> storage_links;
    storage_cells.reserve(input.storage_cells.size());
    storage_links.reserve(input.storage_links.size());
    for (const auto& sc : input.storage_cells) {
        storage_cells.push_back({sc.first_sample, sc.sample_count,
                                 as_float(sc.initial_volume, "storage cell initial_volume"),
                                 as_float(sc.rainfall, "storage cell rainfall")});
        for (Index j = 1; j < sc.sample_count; ++j) {
            const Index i = sc.first_sample + j;
            if (!(samples[i].time > samples[i - 1].time) ||
                !(samples[i].value > samples[i - 1].value)) {
                throw std::invalid_argument(
                    "storage cell curve elevations or volumes are indistinguishable in FP32");
            }
        }
    }
    for (const auto& sl : input.storage_links) {
        const float width = sl.law == storage_law_breach
            ? as_float(sl.width, "storage link width")
            : positive_float(sl.width, "storage link width");
        const float aux0 = (sl.law == storage_law_orifice || sl.law == storage_law_culvert)
            ? positive_float(sl.aux0, "storage link aux0")
            : as_float(sl.aux0, "storage link aux0");
        const float aux1 = as_float(sl.aux1, "storage link aux1");
        if (sl.law == storage_law_breach && !(width + aux1 > 0.0f)) {
            throw std::invalid_argument("breach storage link width is too small for FP32");
        }
        storage_links.push_back({sl.mode, sl.law, sl.source_idx, sl.target_idx,
                                 sl.src_deg, sl.tgt_deg,
                                 as_float(sl.crest, "storage link crest"),
                                 width,
                                 positive_float(sl.discharge_coeff, "storage link discharge_coeff"),
                                 aux0, aux1,
                                 as_float(sl.aux2, "storage link aux2"),
                                 as_float(sl.aux3, "storage link aux3")});
    }
    return solve_dispatch<float>(input, options, scheme, cells, std::move(initial), boundaries,
                                 samples, sources, structures, cell_sections, section_tables,
                                 section_bins, storage_cells, storage_links);
}

namespace {

template<class Vec>
std::size_t per_member_count(const Vec& table, std::size_t members) {
    if (table.size() % members != 0) {
        throw std::invalid_argument("unequal sweep table lengths");
    }
    return table.size() / members;
}

Index shift_index(Index value, Index offset, const char* label) {
    if (value < offset) {
        throw std::invalid_argument(std::string("ensemble member edge crosses boundary: ") + label);
    }
    return value - offset;
}

Case slice_member_case(const Case& input, std::size_t members, std::size_t member_idx) {
    const std::size_t c_per = per_member_count(input.cells, members);
    const std::size_t i_per = per_member_count(input.initial, members);
    const std::size_t l_per = per_member_count(input.links, members);
    const std::size_t p_per = per_member_count(input.ports, members);
    const std::size_t j_per = per_member_count(input.junctions, members);
    const std::size_t b_per = per_member_count(input.boundaries, members);
    const std::size_t g_per = per_member_count(input.gauges, members);
    const std::size_t s_per = per_member_count(input.boundary_samples, members);
    const std::size_t src_per = per_member_count(input.sources, members);
    const std::size_t st_per = per_member_count(input.structures, members);
    const std::size_t sc_per = per_member_count(input.storage_cells, members);
    const std::size_t sl_per = per_member_count(input.storage_links, members);
    const std::size_t cs_per = input.cell_sections.empty()
        ? 0
        : per_member_count(input.cell_sections, members);

    const Index cell_off = static_cast<Index>(member_idx * c_per);
    const Index port_off = static_cast<Index>(member_idx * p_per);
    const Index sample_off = static_cast<Index>(member_idx * s_per);
    const Index sc_off = static_cast<Index>(member_idx * sc_per);

    auto slice = [&](const auto& table, std::size_t per) {
        const auto first = table.begin() + static_cast<std::ptrdiff_t>(member_idx * per);
        return std::vector<typename std::decay_t<decltype(table)>::value_type>(
            first, first + static_cast<std::ptrdiff_t>(per));
    };

    Case shard;
    shard.cells = slice(input.cells, c_per);
    shard.initial = slice(input.initial, i_per);
    shard.links = slice(input.links, l_per);
    shard.ports = slice(input.ports, p_per);
    shard.junctions = slice(input.junctions, j_per);
    shard.boundaries = slice(input.boundaries, b_per);
    shard.gauges = slice(input.gauges, g_per);
    shard.gauge_positions = slice(input.gauge_positions, g_per);
    shard.boundary_samples = slice(input.boundary_samples, s_per);
    shard.sources = slice(input.sources, src_per);
    shard.structures = slice(input.structures, st_per);
    if (!input.cell_sections.empty()) {
        shard.cell_sections = slice(input.cell_sections, cs_per);
    }
    shard.section_tables = input.section_tables;
    shard.section_bins = input.section_bins;
    shard.storage_cells = slice(input.storage_cells, sc_per);
    shard.storage_links = slice(input.storage_links, sl_per);

    for (auto& link : shard.links) {
        link.left = is_port(link.left)
            ? (port_bit | shift_index(link.left & ~port_bit, port_off, "link.left port"))
            : shift_index(link.left, cell_off, "link.left cell");
        link.right = is_port(link.right)
            ? (port_bit | shift_index(link.right & ~port_bit, port_off, "link.right port"))
            : shift_index(link.right, cell_off, "link.right cell");
    }
    for (auto& port : shard.ports) {
        port.cell = shift_index(port.cell, cell_off, "port.cell");
    }
    for (auto& gauge : shard.gauges) {
        gauge = shift_index(gauge, cell_off, "gauge");
    }
    for (auto& j : shard.junctions) {
        for (auto& id : j.ports) {
            id = shift_index(id, port_off, "junction.port");
        }
    }
    for (auto& st : shard.structures) {
        st.ports[0] = shift_index(st.ports[0], port_off, "structure.ports[0]");
        st.ports[1] = shift_index(st.ports[1], port_off, "structure.ports[1]");
        if (st.sample_count) {
            st.first_sample = shift_index(st.first_sample, sample_off, "structure.first_sample");
        }
        if (st.sensor_cell != invalid_section) {
            st.sensor_cell = shift_index(st.sensor_cell, cell_off, "structure.sensor_cell");
        }
        if (st.rtc_sample_count) {
            st.rtc_first_sample = shift_index(st.rtc_first_sample, sample_off, "structure.rtc_first_sample");
        }
    }
    for (auto& b : shard.boundaries) {
        b.port = shift_index(b.port, port_off, "boundary.port");
        if (b.sample_count) {
            b.first_sample = shift_index(b.first_sample, sample_off, "boundary.first_sample");
        }
    }
    for (auto& src : shard.sources) {
        src.cell = shift_index(src.cell, cell_off, "source.cell");
        if (src.sample_count) {
            src.first_sample = shift_index(src.first_sample, sample_off, "source.first_sample");
        }
    }
    for (auto& sc : shard.storage_cells) {
        if (sc.sample_count) {
            sc.first_sample = shift_index(sc.first_sample, sample_off, "storage_cell.first_sample");
        }
    }
    for (auto& sl : shard.storage_links) {
        sl.source_idx = shift_index(
            sl.source_idx,
            sl.mode == storage_link_river ? cell_off : sc_off,
            "storage_link.source_idx");
        sl.target_idx = shift_index(sl.target_idx, sc_off, "storage_link.target_idx");
    }
    return shard;
}

} // namespace

Result solve_cpu_ensemble(const Case& input, const Options& options, Scheme scheme,
                          std::size_t members, bool fp32) {
    const unsigned requested = options.cpu_threads == 0 ? default_cpu_threads() : options.cpu_threads;
    if (members < 2 || requested <= 1 || options.trace != nullptr) {
        return fp32 ? solve_cpu_fp32(input, options, scheme) : solve_cpu(input, options, scheme);
    }

    // Validate uniform divisibility up front before launching workers.
    const std::size_t g_per = per_member_count(input.gauges, members);
    const std::size_t sc_per = per_member_count(input.storage_cells, members);
    (void)per_member_count(input.cells, members);
    (void)per_member_count(input.initial, members);
    (void)per_member_count(input.links, members);
    (void)per_member_count(input.ports, members);
    (void)per_member_count(input.junctions, members);
    (void)per_member_count(input.boundaries, members);
    (void)per_member_count(input.boundary_samples, members);
    (void)per_member_count(input.sources, members);
    (void)per_member_count(input.structures, members);
    (void)per_member_count(input.storage_links, members);
    if (!input.cell_sections.empty()) {
        (void)per_member_count(input.cell_sections, members);
    }

    const std::size_t workers = std::min<std::size_t>(members, requested);
    std::vector<Result> results(members);
    std::atomic<std::size_t> next_member{0};

    Options single_opts = options;
    single_opts.cpu_threads = 1;
    single_opts.trace = nullptr;

    run_tiles(workers, [&](std::size_t) {
        for (;;) {
            const std::size_t m = next_member.fetch_add(1, std::memory_order_relaxed);
            if (m >= members) break;
            Case shard = slice_member_case(input, members, m);
            validate(shard, single_opts);
            results[m] = fp32 ? solve_cpu_fp32(shard, single_opts, scheme)
                              : solve_cpu(shard, single_opts, scheme);
        }
    });

    const auto times = sample_times(options);
    const std::size_t n_times = times.size();
    Result combined;
    combined.device = (fp32 ? "CPU FP32 (" : "CPU FP64 (") +
                      std::to_string(workers) + " workers)";
    if (scheme == Scheme::second_order) {
        combined.device += " (MUSCL SSPRK2)";
    }
    combined.final.reserve(input.cells.size());
    combined.final_flux.reserve(input.cells.size());
    combined.storage_final.reserve(input.storage_cells.size());
    for (std::size_t m = 0; m < members; ++m) {
        combined.steps = std::max(combined.steps, results[m].steps);
        combined.boundary_volume += results[m].boundary_volume;
        combined.gross_boundary_volume += results[m].gross_boundary_volume;
        combined.final.insert(combined.final.end(), results[m].final.begin(), results[m].final.end());
        combined.final_flux.insert(combined.final_flux.end(), results[m].final_flux.begin(),
                                   results[m].final_flux.end());
        combined.storage_final.insert(combined.storage_final.end(),
                                      results[m].storage_final.begin(),
                                      results[m].storage_final.end());
    }
    if (g_per > 0) {
        combined.samples.reserve(n_times * input.gauges.size());
        for (std::size_t t = 0; t < n_times; ++t) {
            for (std::size_t m = 0; m < members; ++m) {
                const auto first = results[m].samples.begin() + static_cast<std::ptrdiff_t>(t * g_per);
                combined.samples.insert(combined.samples.end(),
                                        first,
                                        first + static_cast<std::ptrdiff_t>(g_per));
            }
        }
    }
    if (sc_per > 0) {
        combined.storage_samples.reserve(n_times * input.storage_cells.size());
        for (std::size_t t = 0; t < n_times; ++t) {
            for (std::size_t m = 0; m < members; ++m) {
                const auto first = results[m].storage_samples.begin() + static_cast<std::ptrdiff_t>(t * sc_per);
                combined.storage_samples.insert(combined.storage_samples.end(),
                                                first,
                                                first + static_cast<std::ptrdiff_t>(sc_per));
            }
        }
    }
    return combined;
}

} // namespace venant
