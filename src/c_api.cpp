#include "venant/c_api.h"
#include "venant/adjoint.hpp"
#include <memory>
#if VENANT_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

static_assert(sizeof(VenantCell) == 64 && sizeof(VenantCell) == sizeof(venant::Cell<double>) &&
              alignof(VenantCell) == alignof(venant::Cell<double>));
static_assert(sizeof(VenantState) == 16 && sizeof(VenantState) == sizeof(venant::State<double>) &&
              alignof(VenantState) == alignof(venant::State<double>));
static_assert(sizeof(VenantLinks) == 8 && sizeof(VenantLinks) == sizeof(venant::Links) &&
              alignof(VenantLinks) == alignof(venant::Links));
static_assert(sizeof(VenantPort) == 8 && sizeof(VenantPort) == sizeof(venant::Port) &&
              alignof(VenantPort) == alignof(venant::Port));
static_assert(sizeof(VenantJunction) == 12 && sizeof(VenantJunction) == sizeof(venant::Junction) &&
              alignof(VenantJunction) == alignof(venant::Junction));
static_assert(sizeof(VenantBoundary) == 48 && sizeof(VenantBoundary) == sizeof(venant::Boundary<double>) &&
              alignof(VenantBoundary) == alignof(venant::Boundary<double>));
static_assert(sizeof(VenantBoundarySample) == 16 &&
              sizeof(VenantBoundarySample) == sizeof(venant::BoundarySample<double>) &&
              alignof(VenantBoundarySample) == alignof(venant::BoundarySample<double>));
static_assert(sizeof(VenantLateralSource) == 56 &&
              sizeof(VenantLateralSource) == sizeof(venant::LateralSource<double>) &&
              alignof(VenantLateralSource) == alignof(venant::LateralSource<double>));
static_assert(sizeof(VenantStructure) == 136 &&
              sizeof(VenantStructure) == sizeof(venant::Structure<double>) &&
              alignof(VenantStructure) == alignof(venant::Structure<double>));
static_assert(sizeof(VenantStructureGrad) == 32 &&
              sizeof(VenantStructureGrad) == sizeof(venant::StructureGrad) &&
              alignof(VenantStructureGrad) == alignof(venant::StructureGrad));
static_assert(sizeof(VenantCellSection) == 32 &&
              sizeof(VenantCellSection) == sizeof(venant::CellSection<double>) &&
              alignof(VenantCellSection) == alignof(venant::CellSection<double>));
static_assert(sizeof(VenantSectionTable) == 24 &&
              sizeof(VenantSectionTable) == sizeof(venant::SectionTableHeader<double>) &&
              alignof(VenantSectionTable) == alignof(venant::SectionTableHeader<double>));
static_assert(sizeof(VenantSectionBin) == 64 &&
              sizeof(VenantSectionBin) == sizeof(venant::SectionBin<double>) &&
              alignof(VenantSectionBin) == alignof(venant::SectionBin<double>));
static_assert(sizeof(VenantSectionGrad) == 24 &&
              sizeof(VenantSectionGrad) == sizeof(venant::SectionGrad) &&
              alignof(VenantSectionGrad) == alignof(venant::SectionGrad));
static_assert(sizeof(VenantStorageCell) == 24 &&
              sizeof(VenantStorageCell) == sizeof(venant::StorageCell<double>) &&
              alignof(VenantStorageCell) == alignof(venant::StorageCell<double>));
static_assert(sizeof(VenantStorageLink) == 80 &&
              sizeof(VenantStorageLink) == sizeof(venant::StorageLink<double>) &&
              alignof(VenantStorageLink) == alignof(venant::StorageLink<double>));
static_assert(sizeof(VenantStorageSample) == 16 &&
              sizeof(VenantStorageSample) == sizeof(venant::StorageSample) &&
              alignof(VenantStorageSample) == alignof(venant::StorageSample));
static_assert(sizeof(VenantStorageLinkGrad) == 24 &&
              sizeof(VenantStorageLinkGrad) == sizeof(venant::StorageLinkGrad) &&
              alignof(VenantStorageLinkGrad) == alignof(venant::StorageLinkGrad));
static_assert(sizeof(VenantSample) == 16 && sizeof(VenantSample) == sizeof(venant::Sample) &&
              alignof(VenantSample) == alignof(venant::Sample));

static_assert(std::is_trivially_copyable_v<VenantCell> &&
              std::is_trivially_copyable_v<venant::Cell<double>>);
static_assert(std::is_trivially_copyable_v<VenantState> &&
              std::is_trivially_copyable_v<venant::State<double>>);
static_assert(std::is_trivially_copyable_v<VenantLinks> &&
              std::is_trivially_copyable_v<venant::Links>);
static_assert(std::is_trivially_copyable_v<VenantPort> &&
              std::is_trivially_copyable_v<venant::Port>);
static_assert(std::is_trivially_copyable_v<VenantJunction> &&
              std::is_trivially_copyable_v<venant::Junction>);
static_assert(std::is_trivially_copyable_v<VenantBoundary> &&
              std::is_trivially_copyable_v<venant::Boundary<double>>);
static_assert(std::is_trivially_copyable_v<VenantBoundarySample> &&
              std::is_trivially_copyable_v<venant::BoundarySample<double>>);
static_assert(std::is_trivially_copyable_v<VenantLateralSource> &&
              std::is_trivially_copyable_v<venant::LateralSource<double>>);
static_assert(std::is_trivially_copyable_v<VenantStructure> &&
              std::is_trivially_copyable_v<venant::Structure<double>>);
static_assert(std::is_trivially_copyable_v<VenantStructureGrad> &&
              std::is_trivially_copyable_v<venant::StructureGrad>);
static_assert(std::is_trivially_copyable_v<VenantCellSection> &&
              std::is_trivially_copyable_v<venant::CellSection<double>>);
static_assert(std::is_trivially_copyable_v<VenantSectionTable> &&
              std::is_trivially_copyable_v<venant::SectionTableHeader<double>>);
static_assert(std::is_trivially_copyable_v<VenantSectionBin> &&
              std::is_trivially_copyable_v<venant::SectionBin<double>>);
static_assert(std::is_trivially_copyable_v<VenantSectionGrad> &&
              std::is_trivially_copyable_v<venant::SectionGrad>);
static_assert(std::is_trivially_copyable_v<VenantStorageCell> &&
              std::is_trivially_copyable_v<venant::StorageCell<double>>);
static_assert(std::is_trivially_copyable_v<VenantStorageLink> &&
              std::is_trivially_copyable_v<venant::StorageLink<double>>);
static_assert(std::is_trivially_copyable_v<VenantStorageSample> &&
              std::is_trivially_copyable_v<venant::StorageSample>);
static_assert(std::is_trivially_copyable_v<VenantStorageLinkGrad> &&
              std::is_trivially_copyable_v<venant::StorageLinkGrad>);
static_assert(std::is_trivially_copyable_v<VenantSample> &&
              std::is_trivially_copyable_v<venant::Sample>);

void clear_error(char* err_buf, size_t err_cap) noexcept {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
}

void write_error(char* err_buf, size_t err_cap, const char* message) noexcept {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    const std::size_t len = message != nullptr ? std::strlen(message) : 0;
    const std::size_t copy_len = std::min(len, err_cap - 1);
    if (copy_len > 0) {
        std::memcpy(err_buf, message, copy_len);
    }
    err_buf[copy_len] = '\0';
}

template <class Dst, class Src>
void copy_array(std::vector<Dst>& dst, const Src* src, std::size_t count, const char* label) {
    static_assert(sizeof(Dst) == sizeof(Src) && alignof(Dst) == alignof(Src));
    if (count == 0) {
        dst.clear();
        return;
    }
    if (src == nullptr) {
        throw std::invalid_argument(std::string(label) + " must not be null when count > 0");
    }
    dst.resize(count);
    static_assert(std::is_trivially_copyable_v<Dst> && std::is_trivially_copyable_v<Src>);
    std::memcpy(static_cast<void*>(dst.data()), src, count * sizeof(Dst));
}

template <class Fn>
int guarded_call(char* err_buf, size_t err_cap, Fn&& fn) noexcept {
    clear_error(err_buf, err_cap);
    try {
        fn();
        return 0;
    } catch (const std::invalid_argument& e) {
        write_error(err_buf, err_cap, e.what());
        return 1;
    } catch (const std::exception& e) {
        write_error(err_buf, err_cap, e.what());
        return 2;
    } catch (...) {
        write_error(err_buf, err_cap, "unknown C++ exception");
        return 2;
    }
}

} // namespace

int venant_backend_available(int32_t backend) {
    try {
        if (backend == VENANT_BACKEND_CPU_FP64 || backend == VENANT_BACKEND_CPU_FP32) {
            return 1;
        }
        if (backend == VENANT_BACKEND_METAL) {
            return venant::metal_available() ? 1 : 0;
        }
        if (backend == VENANT_BACKEND_CUDA || backend == VENANT_BACKEND_CUDA_FP64) {
            return venant::cuda_available() ? 1 : 0;
        }
        return 0;
    } catch (...) {
        return 0;
    }
}

int venant_sample_times(double duration, double sample_interval,
                       size_t* out_count, double* out_times,
                       char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&]() {
        if (out_count == nullptr) {
            throw std::invalid_argument("out_count must not be null");
        }
        venant::Options opts;
        opts.duration = duration;
        opts.sample_interval = sample_interval;
        const auto times = venant::sample_times(opts);
        *out_count = times.size();
        if (out_times != nullptr && !times.empty()) {
            std::memcpy(out_times, times.data(), times.size() * sizeof(double));
        }
    });
}

int venant_compute_cfl_lengths(size_t cell_count, VenantCell* cells,
                              size_t link_count, const VenantLinks* links,
                              size_t port_count, const VenantPort* ports,
                              size_t junction_count, const VenantJunction* junctions,
                              size_t structure_count, const VenantStructure* structures,
                              char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&]() {
        venant::Case input;
        copy_array(input.cells, cells, cell_count, "cells");
        copy_array(input.links, links, link_count, "links");
        copy_array(input.ports, ports, port_count, "ports");
        copy_array(input.junctions, junctions, junction_count, "junctions");
        copy_array(input.structures, structures, structure_count, "structures");
        venant::set_cfl_lengths(input);
        for (std::size_t i = 0; i < cell_count; ++i) {
            cells[i].cfl_dx = input.cells[i].cfl_dx;
        }
    });
}

int venant_solve(const VenantCaseView* case_view,
                const VenantSolveOptions* options,
                VenantSample* out_samples, size_t out_sample_capacity,
                VenantState* out_final, size_t out_final_capacity,
                double* out_final_flux, size_t out_final_flux_capacity,
                VenantStorageSample* out_storage_samples, size_t out_storage_sample_capacity,
                double* out_storage_final, size_t out_storage_final_capacity,
                VenantStats* out_stats,
                char* err_buf, size_t err_cap) {
    return venant_sweep_ensemble(1, case_view, options, out_samples, out_sample_capacity, out_final,
                                 out_final_capacity, out_final_flux, out_final_flux_capacity,
                                 out_storage_samples, out_storage_sample_capacity,
                                 out_storage_final, out_storage_final_capacity, out_stats, err_buf, err_cap);
}

int venant_cuda_device_count() {
#if VENANT_HAS_CUDA
    return venant::cuda_device_count();
#else
    return 0;
#endif
}

int venant_select_cuda_device(int device, char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&] {
#if VENANT_HAS_CUDA
        const auto status = cudaSetDevice(device);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#else
        (void)device;
        throw std::runtime_error("CUDA backend is unavailable in this build");
#endif
    });
}

int venant_partition_trace(void* trajectory, const uint32_t* ends, size_t count,
                           char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&] {
        if (!trajectory || !ends || !count) throw std::invalid_argument("missing event ranges");
        auto& tape = *static_cast<venant::Trajectory*>(trajectory);
        const auto n_cells = tape.input.cells.size();
        if (ends[count - 1] != n_cells || !ends[0] ||
            std::adjacent_find(ends, ends + count, std::greater_equal<>()) != ends + count)
            throw std::invalid_argument("invalid event ranges");
        std::vector<std::size_t> cell_event(n_cells);
        std::size_t ev = 0;
        for (std::size_t c = 0; c < n_cells; ++c) {
            if (c >= ends[ev]) ++ev;
            cell_event[c] = ev;
        }
        for (std::size_t c = 0; c < n_cells; ++c) {
            const auto link = tape.input.links[c];
            for (const auto nbr : {link.left, link.right}) {
                if ((nbr & venant::port_bit) == 0 && cell_event[nbr] != cell_event[c])
                    throw std::invalid_argument("event partition cuts across connected cell link");
            }
        }
        for (const auto& j : tape.input.junctions) {
            const auto e0 = cell_event[tape.input.ports[j.ports[0]].cell];
            if (cell_event[tape.input.ports[j.ports[1]].cell] != e0 ||
                cell_event[tape.input.ports[j.ports[2]].cell] != e0)
                throw std::invalid_argument("event partition cuts across 3-way junction");
        }
        for (const auto& s : tape.input.structures) {
            const auto e0 = cell_event[tape.input.ports[s.ports[0]].cell];
            if (cell_event[tape.input.ports[s.ports[1]].cell] != e0)
                throw std::invalid_argument("event partition cuts across hydraulic structure");
            if (s.sensor_cell != venant::invalid_section && cell_event[s.sensor_cell] != e0)
                throw std::invalid_argument("event partition cuts across structure RTC sensor cell");
        }
        if (!tape.input.storage_cells.empty()) {
            std::vector<size_t> storage_event(tape.input.storage_cells.size(), std::numeric_limits<size_t>::max());
            for (const auto& l : tape.input.storage_links) {
                if (l.mode == venant::storage_link_river) {
                    const auto ev = cell_event[l.source_idx];
                    auto& se = storage_event[l.target_idx];
                    if (se == std::numeric_limits<size_t>::max()) se = ev;
                    else if (se != ev) throw std::invalid_argument("event partition cuts across levee link");
                }
            }
            for (const auto& l : tape.input.storage_links) {
                if (l.mode == venant::storage_link_basin) {
                    const auto ea = storage_event[l.source_idx];
                    const auto eb = storage_event[l.target_idx];
                    if (ea != std::numeric_limits<size_t>::max() &&
                        eb != std::numeric_limits<size_t>::max() && ea != eb)
                        throw std::invalid_argument("event partition cuts across storage link");
                }
            }
        }
        tape.event_ends.assign(ends, ends + count);
    });
}

static int dispatch_solve(void** retained, size_t members, const VenantCaseView* case_view,
                const VenantSolveOptions* options,
                VenantSample* out_samples, size_t out_sample_capacity,
                VenantState* out_final, size_t out_final_capacity,
                double* out_final_flux, size_t out_final_flux_capacity,
                VenantStorageSample* out_storage_samples, size_t out_storage_sample_capacity,
                double* out_storage_final, size_t out_storage_final_capacity,
                VenantStats* out_stats,
                char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&]() {
        if (members == 0) throw std::invalid_argument("empty sweep");
        if (case_view == nullptr) {
            throw std::invalid_argument("case_view must not be null");
        }
        if (options == nullptr) {
            throw std::invalid_argument("options must not be null");
        }
        if (out_stats == nullptr) {
            throw std::invalid_argument("out_stats must not be null");
        }

        venant::Scheme scheme;
        if (options->scheme == VENANT_SCHEME_FIRST_ORDER) {
            scheme = venant::Scheme::first_order;
        } else if (options->scheme == VENANT_SCHEME_SECOND_ORDER) {
            scheme = venant::Scheme::second_order;
        } else {
            throw std::invalid_argument("invalid solver scheme");
        }

        if (options->backend != VENANT_BACKEND_METAL &&
            options->backend != VENANT_BACKEND_CPU_FP64 &&
            options->backend != VENANT_BACKEND_CPU_FP32 &&
            options->backend != VENANT_BACKEND_CUDA &&
            options->backend != VENANT_BACKEND_CUDA_FP64) {
            throw std::invalid_argument("invalid solver backend");
        }

        venant::Case input;
        copy_array(input.cells, case_view->cells, case_view->cell_count, "cells");
        copy_array(input.initial, case_view->initial, case_view->initial_count, "initial");
        copy_array(input.links, case_view->links, case_view->link_count, "links");
        copy_array(input.ports, case_view->ports, case_view->port_count, "ports");
        copy_array(input.junctions, case_view->junctions, case_view->junction_count, "junctions");
        copy_array(input.boundaries, case_view->boundaries, case_view->boundary_count, "boundaries");
        copy_array(input.gauges, case_view->gauges, case_view->gauge_count, "gauges");
        copy_array(input.gauge_positions, case_view->gauge_positions, case_view->gauge_position_count,
                   "gauge_positions");
        copy_array(input.boundary_samples, case_view->boundary_samples,
                   case_view->boundary_sample_count, "boundary_samples");
        copy_array(input.sources, case_view->sources, case_view->source_count, "sources");
        copy_array(input.structures, case_view->structures, case_view->structure_count, "structures");
        copy_array(input.cell_sections, case_view->cell_sections, case_view->cell_section_count, "cell_sections");
        copy_array(input.section_tables, case_view->section_tables, case_view->section_table_count, "section_tables");
        copy_array(input.section_bins, case_view->section_bins, case_view->section_bin_count, "section_bins");
        copy_array(input.storage_cells, case_view->storage_cells, case_view->storage_cell_count, "storage_cells");
        copy_array(input.storage_links, case_view->storage_links, case_view->storage_link_count, "storage_links");

        venant::Options opts;
        opts.duration = options->duration;
        opts.sample_interval = options->sample_interval;
        opts.max_step = options->max_step;
        opts.cfl = options->cfl;
        opts.cpu_threads = options->cpu_threads;
        opts.batch_steps = options->batch_steps;

        std::unique_ptr<venant::Trajectory> trajectory;
        if (retained) {
            if (options->backend == VENANT_BACKEND_CPU_FP32) {
                throw std::invalid_argument(
                    "adjoint recording is not supported for backend 'cpu-fp32'; use 'cpu', 'metal', 'cuda', or 'cuda-fp64'");
            }
            trajectory = std::make_unique<venant::Trajectory>();
            using Backend = venant::Trajectory::Backend;
            if (options->backend == VENANT_BACKEND_METAL) trajectory->backend = Backend::metal;
            if (options->backend == VENANT_BACKEND_CUDA) trajectory->backend = Backend::cuda;
            if (options->backend == VENANT_BACKEND_CUDA_FP64) trajectory->backend = Backend::cuda64;
            trajectory->options = opts;
            trajectory->scheme = scheme;
            opts.trace = trajectory.get();
        }
        venant::validate(input, opts);
        const auto times = venant::sample_times(opts);
        if (!input.gauges.empty() &&
            times.size() > std::numeric_limits<std::size_t>::max() / input.gauges.size()) {
            throw std::invalid_argument("hydrograph sample buffer size overflow");
        }
        const std::size_t expected_samples = times.size() * input.gauges.size();
        if (out_sample_capacity != expected_samples) {
            throw std::invalid_argument("out_sample_capacity does not match expected sample count");
        }
        if (expected_samples > 0 && out_samples == nullptr) {
            throw std::invalid_argument("out_samples must not be null when sample count > 0");
        }
        if (out_final_capacity != input.cells.size()) {
            throw std::invalid_argument("out_final_capacity does not match cell count");
        }
        if (!input.cells.empty() && out_final == nullptr) {
            throw std::invalid_argument("out_final must not be null when cell count > 0");
        }
        if (out_final_flux_capacity != input.cells.size()) {
            throw std::invalid_argument("out_final_flux_capacity does not match cell count");
        }
        if (!input.cells.empty() && out_final_flux == nullptr) {
            throw std::invalid_argument("out_final_flux must not be null when cell count > 0");
        }
        if (!input.storage_cells.empty() &&
            times.size() > std::numeric_limits<std::size_t>::max() / input.storage_cells.size()) {
            throw std::invalid_argument("storage sample buffer size overflow");
        }
        const std::size_t expected_storage_samples = times.size() * input.storage_cells.size();
        if (out_storage_sample_capacity != expected_storage_samples) {
            throw std::invalid_argument("out_storage_sample_capacity does not match expected storage sample count");
        }
        if (expected_storage_samples > 0 && out_storage_samples == nullptr) {
            throw std::invalid_argument("out_storage_samples must not be null when storage cell count > 0");
        }
        if (out_storage_final_capacity != input.storage_cells.size()) {
            throw std::invalid_argument("out_storage_final_capacity does not match storage cell count");
        }
        if (!input.storage_cells.empty() && out_storage_final == nullptr) {
            throw std::invalid_argument("out_storage_final must not be null when storage cell count > 0");
        }

        const std::filesystem::path metallib =
            (options->metallib_path != nullptr && options->metallib_path[0] != '\0')
                ? std::filesystem::path(options->metallib_path)
                : std::filesystem::path(VENANT_DEFAULT_METALLIB);

        if (trajectory) trajectory->library = metallib;
        venant::Result result;
#if VENANT_HAS_CUDA
        if (members >= 4 && (options->backend == VENANT_BACKEND_CUDA ||
                             options->backend == VENANT_BACKEND_CUDA_FP64) && venant::cuda_device_count() >= 2) {
            result = venant::solve_cuda_pair(input, opts, scheme, members,
                                             options->backend == VENANT_BACKEND_CUDA_FP64);
        } else
#endif
        if (options->backend == VENANT_BACKEND_METAL) {
            result = venant::solve_metal(input, opts, metallib, scheme);
        } else if (options->backend == VENANT_BACKEND_CUDA) {
            result = venant::solve_cuda(input, opts, scheme);
        } else if (options->backend == VENANT_BACKEND_CUDA_FP64) {
            result = venant::solve_cuda_fp64(input, opts, scheme);
        } else if (options->backend == VENANT_BACKEND_CPU_FP64) {
            result = (!trajectory && members >= 2)
                ? venant::solve_cpu_ensemble(input, opts, scheme, members, false)
                : venant::solve_cpu(input, opts, scheme);
        } else {
            result = (!trajectory && members >= 2)
                ? venant::solve_cpu_ensemble(input, opts, scheme, members, true)
                : venant::solve_cpu_fp32(input, opts, scheme);
        }

        if (result.samples.size() != expected_samples || result.final.size() != out_final_capacity ||
            result.final_flux.size() != out_final_flux_capacity ||
            result.storage_samples.size() != expected_storage_samples ||
            result.storage_final.size() != out_storage_final_capacity) {
            throw std::runtime_error("solver returned unexpected output array sizes");
        }
        if (expected_samples > 0) {
            std::memcpy(out_samples, result.samples.data(), expected_samples * sizeof(VenantSample));
        }
        if (!result.final.empty()) {
            std::memcpy(out_final, result.final.data(), result.final.size() * sizeof(VenantState));
            std::memcpy(out_final_flux, result.final_flux.data(), result.final_flux.size() * sizeof(double));
        }
        if (expected_storage_samples > 0) {
            std::memcpy(out_storage_samples, result.storage_samples.data(),
                        expected_storage_samples * sizeof(VenantStorageSample));
        }
        if (!result.storage_final.empty()) {
            std::memcpy(out_storage_final, result.storage_final.data(),
                        result.storage_final.size() * sizeof(double));
        }

        out_stats->steps = result.steps;
        out_stats->gpu_seconds = result.gpu_seconds;
        out_stats->boundary_volume = result.boundary_volume;
        out_stats->gross_boundary_volume = result.gross_boundary_volume;
        const std::size_t dev_len = std::min(result.device.size(), sizeof(out_stats->device) - 1);
        if (dev_len > 0) {
            std::memcpy(out_stats->device, result.device.data(), dev_len);
        }
        out_stats->device[dev_len] = '\0';
        if (trajectory) {
            trajectory->input = std::move(input);
            *retained = trajectory.release();
        }
    });
}

int venant_warm_start(const VenantCell* cells, size_t count, int from_end,
                      double stage, double q_left, double q_right, const double* q,
                      double* stages, double* far_stage, char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&] {
        if (!count || !q || !stages || !far_stage || (from_end != 0 && from_end != 1)) {
            throw std::invalid_argument("empty reach or invalid warm start argument");
        }
        std::vector<venant::Cell<double>> reach;
        copy_array(reach, cells, count, "cells");
        *far_stage = venant::integrate_gvf(reach, from_end == 1, stage, q_left, q_right, q, stages);
    });
}

int venant_warm_start_tabulated(const VenantCell* cells, size_t count,
                                const VenantCellSection* cell_sections, size_t cell_section_count,
                                const VenantSectionTable* section_tables, size_t section_table_count,
                                const VenantSectionBin* section_bins, size_t section_bin_count,
                                int from_end, double stage, double q_left, double q_right,
                                const double* q, double* stages, double* far_stage,
                                char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&] {
        if (!count || !q || !stages || !far_stage || (from_end != 0 && from_end != 1)) {
            throw std::invalid_argument("empty reach or invalid warm start argument");
        }
        std::vector<venant::Cell<double>> reach;
        std::vector<venant::CellSection<double>> cs;
        std::vector<venant::SectionTableHeader<double>> st;
        std::vector<venant::SectionBin<double>> sb;
        copy_array(reach, cells, count, "cells");
        copy_array(cs, cell_sections, cell_section_count, "cell_sections");
        copy_array(st, section_tables, section_table_count, "section_tables");
        copy_array(sb, section_bins, section_bin_count, "section_bins");
        *far_stage = venant::integrate_gvf(reach, cs, st, sb, from_end == 1, stage, q_left, q_right, q, stages);
    });
}

int venant_sweep_ensemble(size_t members, const VenantCaseView* case_view,
                const VenantSolveOptions* options,
                VenantSample* out_samples, size_t out_sample_capacity,
                VenantState* out_final, size_t out_final_capacity,
                double* out_final_flux, size_t out_final_flux_capacity,
                VenantStorageSample* out_storage_samples, size_t out_storage_sample_capacity,
                double* out_storage_final, size_t out_storage_final_capacity,
                VenantStats* out_stats,
                char* err_buf, size_t err_cap) {
    return dispatch_solve(nullptr, members, case_view, options, out_samples, out_sample_capacity,
                          out_final, out_final_capacity, out_final_flux, out_final_flux_capacity,
                          out_storage_samples, out_storage_sample_capacity,
                          out_storage_final, out_storage_final_capacity, out_stats, err_buf, err_cap);
}

int venant_record(void** trajectory, const VenantCaseView* case_view,
                const VenantSolveOptions* options,
                VenantSample* out_samples, size_t out_sample_capacity,
                VenantState* out_final, size_t out_final_capacity,
                double* out_final_flux, size_t out_final_flux_capacity,
                VenantStorageSample* out_storage_samples, size_t out_storage_sample_capacity,
                double* out_storage_final, size_t out_storage_final_capacity,
                VenantStats* out_stats,
                char* err_buf, size_t err_cap) {
    if (!trajectory) {
        write_error(err_buf, err_cap, "missing trajectory output");
        return 1;
    }
    *trajectory = nullptr;
    return dispatch_solve(trajectory, 1, case_view, options, out_samples, out_sample_capacity,
                          out_final, out_final_capacity, out_final_flux, out_final_flux_capacity,
                          out_storage_samples, out_storage_sample_capacity,
                          out_storage_final, out_storage_final_capacity, out_stats, err_buf, err_cap);
}

void venant_release_trajectory(void* trajectory) {
    delete static_cast<venant::Trajectory*>(trajectory);
}

int venant_pullback(const void* trajectory, const double* stage, const double* discharge,
                    const double* final_area, const double* final_discharge,
                    const double* storage_stage, const double* storage_volume,
                    VenantCell* cells, VenantState* initial, double* boundaries, double* samples,
                    double* source_bases, double* source_scales, VenantStructureGrad* structures,
                    VenantSectionGrad* cell_sections,
                    double* storage_initial, double* storage_rainfall,
                    VenantStorageLinkGrad* storage_links,
                    char* err_buf, size_t err_cap) {
    return guarded_call(err_buf, err_cap, [&] {
        if (!trajectory || !cells || !initial) throw std::invalid_argument("missing adjoint buffers");
        const auto& tape = *static_cast<const venant::Trajectory*>(trajectory);
        if ((!tape.input.boundaries.empty() && !boundaries) || (!tape.input.boundary_samples.empty() && !samples)
            || (!tape.input.sources.empty() && (!source_bases || !source_scales))
            || (!tape.input.structures.empty() && !structures)
            || (!tape.input.cell_sections.empty() && !cell_sections)
            || (!tape.input.storage_cells.empty() && (!storage_initial || !storage_rainfall))
            || (!tape.input.storage_links.empty() && !storage_links))
            throw std::invalid_argument("missing forcing gradient buffers");
        const auto g = venant::pullback(tape, stage, discharge, final_area, final_discharge,
                                        storage_stage, storage_volume);
        if (!g.cells.empty()) std::memcpy(cells, g.cells.data(), g.cells.size() * sizeof(VenantCell));
        if (!g.initial.empty()) std::memcpy(initial, g.initial.data(), g.initial.size() * sizeof(VenantState));
        if (!g.boundaries.empty()) std::copy(g.boundaries.begin(), g.boundaries.end(), boundaries);
        if (!g.samples.empty()) std::copy(g.samples.begin(), g.samples.end(), samples);
        if (!g.bases.empty()) std::copy(g.bases.begin(), g.bases.end(), source_bases);
        if (!g.scales.empty()) std::copy(g.scales.begin(), g.scales.end(), source_scales);
        if (!g.structures.empty())
            std::memcpy(structures, g.structures.data(), g.structures.size() * sizeof(VenantStructureGrad));
        if (!g.cell_sections.empty() && cell_sections != nullptr)
            std::memcpy(cell_sections, g.cell_sections.data(), g.cell_sections.size() * sizeof(VenantSectionGrad));
        if (!g.storage_initial.empty() && storage_initial != nullptr)
            std::copy(g.storage_initial.begin(), g.storage_initial.end(), storage_initial);
        if (!g.storage_rainfall.empty() && storage_rainfall != nullptr)
            std::copy(g.storage_rainfall.begin(), g.storage_rainfall.end(), storage_rainfall);
        if (!g.storage_links.empty() && storage_links != nullptr)
            std::memcpy(storage_links, g.storage_links.data(), g.storage_links.size() * sizeof(VenantStorageLinkGrad));
    });
}
