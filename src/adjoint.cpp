#include "venant/adjoint.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Only one step of the scalar operation graph is live at a time. Index 0
// denotes a constant. The thread-local pointer permits concurrent solves.
namespace venant::ad {
struct Node {
    double da, db, bar;
    unsigned a, b;
};

struct Tape {
    std::vector<Node> nodes;
    unsigned push(Node op) {
        if (nodes.size() == 0xffffffffu) throw std::overflow_error("adjoint step is too large");
        nodes.push_back(op);
        return static_cast<unsigned>(nodes.size() - 1);
    }
    void reverse() {
        auto* p = nodes.data();
        for (auto i = nodes.size(); i-- > 1;) {
            const auto& n = p[i];
            if (n.bar == 0) continue;
            p[n.a].bar += n.da * n.bar;
            p[n.b].bar += n.db * n.bar;
        }
    }
};
thread_local Tape* active = nullptr;

struct Var {
    double v;
    unsigned id;
    Var(double x = 0, unsigned i = 0) : v(x), id(i) {}
    static Var input(double x) { return {x, active->push({})}; }
    double grad() const { return id ? active->nodes[id].bar : 0; }
    void seed(double s) const { if (id) active->nodes[id].bar += s; }
    auto operator<=>(const Var& y) const { return v <=> y.v; }
    bool operator==(const Var& y) const { return v == y.v; }
};

inline Var op(double value, Var a, double da, Var b = {}, double db = 0) {
    return {value, (a.id | b.id) ? active->push({da, db, 0, a.id, b.id}) : 0};
}
inline Var operator+(Var a, Var b) { return op(a.v+b.v, a, 1, b, 1); }
inline Var operator-(Var a, Var b) { return op(a.v-b.v, a, 1, b, -1); }
inline Var operator-(Var a) { return op(-a.v, a, -1); }
inline Var operator*(Var a, Var b) { return op(a.v*b.v, a, b.v, b, a.v); }
inline Var operator/(Var a, Var b) {
    const double v = a.v / b.v;
    return op(v, a, 1/b.v, b, -v/b.v);
}
inline Var& operator+=(Var& a, Var b) { return a = a+b; }
inline Var& operator-=(Var& a, Var b) { return a = a-b; }
inline Var sqrt(Var a) {
    const double r = std::sqrt(a.v);
    return op(r, a, r > 0 ? 0.5/r : 0);
}
inline Var fabs(Var a) { return a.v < 0 ? -a : (a.v == 0 ? Var(0) : a); }
} // namespace venant::ad

#include "venant/tangent.hpp"

namespace venant::detail {
using std::sqrt;
using std::fabs;
using ad::sqrt;
using ad::fabs;
template<class T> VENANT_HD inline tangent::Dual<T> positive_cbrt(tangent::Dual<T> a);
template<class T> VENANT_HD inline tangent::Dual<T> smaller(tangent::Dual<T> a, tangent::Dual<T> b);
template<class T> VENANT_HD inline tangent::Dual<T> larger(tangent::Dual<T> a, tangent::Dual<T> b);
}

#include "venant/muscl.hpp"

namespace venant::detail {
using ad::Var;
template<> struct AdTraits<Var> {
    using scalar = double;
    enum { active = 1 };
    static inline double value(Var x) { return x.v; }
    static inline Var implicit_root(double z, Var res, double dz) {
        return dz != 0.0 ? ad::op(z, res, -1.0 / dz) : Var(z);
    }
};
template<> inline bool isfinite_val(Var a) { return std::isfinite(a.v); }
template<> inline Var positive_cbrt(Var a) {
    const double r = std::cbrt(a.v);
    return ad::op(r, a, r > 0 ? 1/(3*r*r) : 0);
}
template<> inline Var smaller(Var a, Var b) {
    const Var x = a.v < b.v ? a : b;
    const double scale = std::max(std::abs(a.v), std::abs(b.v));
    return std::abs(a.v - b.v) <= 1e-13 * scale ? ad::op(x.v, a, 0.5, b, 0.5) : x;
}
template<> inline Var larger(Var a, Var b) {
    const Var x = a.v > b.v ? a : b;
    const double scale = std::max(std::abs(a.v), std::abs(b.v));
    return std::abs(a.v - b.v) <= 1e-13 * scale ? ad::op(x.v, a, 0.5, b, 0.5) : x;
}
template<> inline Var solve_quadratic_drag(Var rhs, Var alpha) {
    if (rhs.v == 0.0 || alpha.v <= 0.0) {
        return rhs;
    }
    const double q = solve_quadratic_drag(rhs.v, alpha.v);
    const double r = 1 / (1 + 2 * alpha.v * std::abs(q));
    return ad::op(q, rhs, r, alpha, -r * std::abs(q) * q);
}
} // namespace venant::detail

namespace venant {
// At a plateau-to-slope kink use the Clarke midpoint subgradient, matching Dual<T>.
template<> inline ad::Var limited_slope(ad::Var a, ad::Var b, ad::Var dxl, ad::Var dxr) {
    const double value = limited_slope(a.v,b.v,dxl.v,dxr.v);
    if (dxl.v == 0) return dxr.v == 0 ? ad::Var{} : b/dxr;
    if (dxr.v == 0) return a/dxl;
    const double scale = std::max(std::abs(a.v), std::abs(b.v));
    const bool flat_l = std::abs(a.v) <= 1e-13 * scale, flat_r = std::abs(b.v) <= 1e-13 * scale;
    if (flat_l != flat_r) return flat_l ? ad::op(value,a,1/dxl.v) : ad::op(value,b,1/dxr.v);
    if (flat_l || a.v*b.v <= 0) return ad::Var(value);
    const auto centered = (a+b)/(dxl+dxr);
    return a.v > 0 ? detail::smaller(centered, ad::Var(2)*detail::smaller(a/dxl,b/dxr)) :
                     detail::larger(centered, ad::Var(2)*detail::larger(a/dxl,b/dxr));
}
namespace {
using ad::Var;
template<class T> T input(double x) { return T(x); }
template<> Var input(double x) { return Var::input(x); }

// The same face, endpoint and implicit source functions are instantiated
// with real numbers for checkpoint replay and active scalars for transpose.
template<class T>
struct StepWork {
    const Case& c;
    const bool second;
    std::vector<Cell<T>> cells;
    std::vector<State<T>> start, stage, finish;
    std::vector<IMEXStage1<T>> carry;
    std::vector<CellReconstruction<T>> recon;
    std::vector<detail::Water<T>> primitives;
    std::vector<InterfaceFlux<T>> faces;
    std::vector<PortFlux<T>> ports;
    std::vector<Boundary<T>> bounds;
    std::vector<Structure<T>> structs;
    std::vector<BoundarySample<T>> samples;
    std::vector<LateralSource<T>> sources;
    std::vector<CellSection<T>> cell_sections;
    std::vector<T> lateral;

    explicit StepWork(const Trajectory& trace)
        : c(trace.input), second(trace.scheme == Scheme::second_order), cells(c.cells.size()),
          start(cells.size()), stage(cells.size()), finish(cells.size()), carry(cells.size()),
          recon(cells.size()), primitives(second ? cells.size() : 0), faces(cells.size()),
          ports(c.ports.size()), bounds(c.boundaries.size()), structs(c.structures.size()),
          samples(c.boundary_samples.size()), sources(c.sources.size()),
          cell_sections(c.cell_sections.size()), lateral(cells.size()) {}

    Section<T> sec(std::size_t i) const {
        if (cell_sections.empty()) {
            return inactive_section<T>();
        }
        return make_section<T>(
            c.section_tables.empty() ? nullptr : c.section_tables.data(),
            c.section_bins.empty() ? nullptr : c.section_bins.data(),
            static_cast<Index>(c.section_tables.size()),
            cell_sections[i]);
    }

    void parameters() {
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const auto& x = c.cells[i];
            cells[i] = {input<T>(x.bed), input<T>(x.width), input<T>(x.side_slope), T(x.dx),
                        input<T>(x.manning), T(x.cfl_dx), input<T>(x.storage_depth), input<T>(x.storage_slope)};
        }
        for (std::size_t i = 0; i < bounds.size(); ++i) {
            const auto& b = c.boundaries[i];
            bounds[i] = {b.port, b.kind, input<T>(b.base), T(b.amplitude), T(b.start), T(b.duration),
                         b.first_sample, b.sample_count};
        }
        for (std::size_t i = 0; i < structs.size(); ++i) {
            const auto& s = c.structures[i];
            structs[i] = {{s.ports[0], s.ports[1]}, s.kind, s.first_sample, s.sample_count,
                          s.sensor_cell, s.rtc_first_sample, s.rtc_sample_count,
                          s.flags, s.group_count,
                          input<T>(s.crest), input<T>(s.width),
                          input<T>(s.discharge_coeff), input<T>(s.base),
                          T(s.amplitude), T(s.start), T(s.duration),
                          T(s.aux0), T(s.aux1), T(s.aux2), T(s.aux3), T(s.aux4)};
        }
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const auto& b = c.boundary_samples[i];
            samples[i] = {T(b.time), input<T>(b.value)};
        }
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto& s = c.sources[i];
            sources[i] = {s.cell, 0, input<T>(s.base), T(s.amplitude), T(s.start), T(s.duration),
                          input<T>(s.scale), s.first_sample, s.sample_count};
        }
        for (std::size_t i = 0; i < cell_sections.size(); ++i) {
            const auto& s = c.cell_sections[i];
            if (s.table_id != invalid_section) {
                cell_sections[i] = {s.table_id, s.reserved, input<T>(s.n_left),
                                    input<T>(s.n_main), input<T>(s.n_right)};
            } else {
                cell_sections[i] = {s.table_id, s.reserved, T(s.n_left),
                                    T(s.n_main), T(s.n_right)};
            }
        }
    }

    void advance_stage(T time, T dt, bool correct) {
        const auto& u = correct ? stage : start;
        if (second) {
            for (std::size_t i = 0; i < u.size(); ++i) {
                primitives[i] = detail::water(cells[i], u[i], sec(i));
            }
            for (std::size_t i = 0; i < u.size(); ++i) {
                const auto [l,r] = c.links[i];
                const auto a = l & port_bit ? i : l, b = r & port_bit ? i : r;
                recon[i] = reconstruct_water(cells[i], u[i], a != i, cells[a], u[a], b != i, cells[b], u[b],
                                             primitives[i], primitives[a], primitives[b], sec(i));
            }
        }
        for (std::size_t i = 0; i < u.size(); ++i) {
            const auto r = c.links[i].right;
            if (!(r & port_bit))
                faces[i] = second ? muscl_flux(recon[i].right, recon[r].left, sec(i), sec(r)) :
                                    interior_flux(cells[i], u[i], cells[r], u[r], sec(i), sec(r));
        }
        struct End { Cell<T> geom; State<T> state; T correction; Section<T> section; };
        auto endpoint = [&](Port p) -> End {
            const auto s = sec(p.cell);
            if (!second) return {cells[p.cell], u[p.cell], T(0), s};
            const auto f = endpoint_face(p, recon[p.cell]);
            return {face_geometry(f, cells[p.cell].manning), face_state(f, s), f.pressure_correction, s};
        };
        for (const auto& b : bounds) {
            auto p = c.ports[b.port];
            auto e = endpoint(p);
            auto f = boundary_flux(e.geom, e.state, p, b, time, samples.data(), e.section);
            ports[b.port] = {f.mass, f.momentum + e.correction};
        }
        for (const auto& j : c.junctions) {
            const auto [i,k,l] = j.ports;
            auto p = c.ports[i], q = c.ports[k], r = c.ports[l];
            auto a = endpoint(p), b = endpoint(q), d = endpoint(r);
            const auto f = junction_flux(a.geom, a.state, p, b.geom, b.state, q, d.geom, d.state, r,
                                         a.section, b.section, d.section);
            ports[i] = {f.first.mass, f.first.momentum + a.correction};
            ports[k] = {f.second.mass, f.second.momentum + b.correction};
            ports[l] = {f.third.mass, f.third.momentum + d.correction};
        }
        const BoundarySample<T>* samples_ptr = samples.empty() ? nullptr : samples.data();
        const CellSection<T>* cell_sections_ptr =
            cell_sections.empty() ? nullptr : cell_sections.data();
        const SectionTableHeader<double>* section_tables_ptr =
            c.section_tables.empty() ? nullptr : c.section_tables.data();
        const SectionBin<double>* section_bins_ptr =
            c.section_bins.empty() ? nullptr : c.section_bins.data();
        const Index sec_table_count =
            cell_sections.empty() ? Index{0} : static_cast<Index>(c.section_tables.size());
        for (std::size_t idx = 0; idx < structs.size(); ++idx) {
            const auto& s = structs[idx];
            if (s.group_count == 0) continue;
            const auto [i, k] = s.ports;
            auto p = c.ports[i], q = c.ports[k];
            auto a = endpoint(p), b = endpoint(q);
            const auto f = structure_group_flux(
                a.geom, a.state, p, b.geom, b.state, q,
                structs.data(), static_cast<Index>(idx), time,
                cells.data(), u.data(), samples_ptr,
                cell_sections_ptr, section_tables_ptr, section_bins_ptr, sec_table_count,
                a.section, b.section);
            ports[i] = {f.first.mass, f.first.momentum + a.correction};
            ports[k] = {f.second.mass, f.second.momentum + b.correction};
        }
        if (!sources.empty()) {
            std::fill(lateral.begin(), lateral.end(), T(0));
            for (auto source : sources)
                lateral[source.cell] += detail::lateral_discharge(source, time, samples.data());
        }
        for (std::size_t i = 0; i < u.size(); ++i) {
            const auto [l,r] = c.links[i];
            const auto left = l & port_bit ? ports[l & ~port_bit] : PortFlux<T>{faces[l].mass,faces[l].right_momentum};
            const auto right = r & port_bit ? ports[r & ~port_bit] : PortFlux<T>{faces[i].mass,faces[i].left_momentum};
            const auto& cell = cells[i];
            const auto s = sec(i);
            const T ratio = dt / cell.dx;
            T a = u[i].area + ratio * (left.mass - right.mass);
            T dq = ratio * (left.momentum - right.momentum);
            if (!sources.empty() && lateral[i] != T(0)) {
                const auto lat = detail::resolve_lateral(cell, detail::water(cell, u[i], s).u,
                                                        detail::larger(T(0), a), lateral[i], dt);
                a = lat.clamped_to_dry ? T(0) : a + lat.delta_area;
                dq += lat.delta_discharge;
            }
            if (!second) {
                T q = u[i].discharge + dq;
                if (a <= area(cell, detail::dry_depth<T>(), s)) q = T(0);
                else if (detail::has_friction(cell, s) && q != T(0))
                    q = detail::manning_discharge(cell, q, depth(cell, a, s), dt, s);
                finish[i] = {a, q};
            } else if (!correct) {
                carry[i] = imex_stage1(cell, start[i], a, dq, dt, s);
                stage[i] = {a, carry[i].q1};
            } else {
                const auto a2 = T(0.5) * (start[i].area + a);
                finish[i] = imex_stage2<false>(cell, start[i], carry[i].q_part, carry[i].theta, a2, a, dq, dt, s).state;
            }
        }
    }
    void step(T t, T dt) {
        advance_stage(t,dt,false);
        if (second) advance_stage(t+dt,dt,true);
    }
};

Section<double> case_section(const Case& c, std::size_t i) {
    if (c.cell_sections.empty()) {
        return inactive_section<double>();
    }
    return make_section<double>(
        c.section_tables.empty() ? nullptr : c.section_tables.data(),
        c.section_bins.empty() ? nullptr : c.section_bins.data(),
        static_cast<Index>(c.section_tables.size()),
        c.cell_sections[i]);
}

void inject(const Case& c, const std::vector<State<double>>& u, Adjoint& g, std::size_t frame,
            const double* stage, const double* discharge) {
    for (std::size_t k = 0; k < c.gauges.size(); ++k) {
        const auto i = c.gauges[k];
        const auto j = frame * c.gauges.size() + k;
        if (discharge) g.initial[i].discharge += discharge[j];
        if (!stage || stage[j] == 0.) continue;
        const auto& cell = c.cells[i];
        const auto s = case_section(c, i);
        if (s.active()) {
            const double h = depth(cell, u[i].area, s);
            const double b = detail::table_top_width(s, h);
            const double w = b > 0.0 ? stage[j] / b : 0.0;
            g.cells[i].bed += stage[j];
            g.initial[i].area += w;
            continue;
        }
        const double h = depth(cell,u[i].area);
        const double over = std::max(0.,h-cell.storage_depth);
        const double w = stage[j] / (cell.width + 2*(cell.side_slope*h + cell.storage_slope*over));
        auto& d = g.cells[i];
        d.bed += stage[j];
        g.initial[i].area += w;
        d.width -= w*h;
        d.side_slope -= w*h*h;
        d.storage_slope -= w*over*over;
        d.storage_depth += 2*w*cell.storage_slope*over;
    }
}

void accumulate(const StepWork<Var>& work, Adjoint& g) {
    for (std::size_t i = 0; i < work.cells.size(); ++i) {
        const auto& c = work.cells[i];
        auto& d = g.cells[i];
        d.bed += c.bed.grad();
        d.width += c.width.grad();
        d.side_slope += c.side_slope.grad();
        d.manning += c.manning.grad();
        d.storage_depth += c.storage_depth.grad();
        d.storage_slope += c.storage_slope.grad();
        g.initial[i] = {work.start[i].area.grad(), work.start[i].discharge.grad()};
    }
    for (std::size_t i = 0; i < work.bounds.size(); ++i) g.boundaries[i] += work.bounds[i].base.grad();
    for (std::size_t i = 0; i < work.samples.size(); ++i) g.samples[i] += work.samples[i].value.grad();
    for (std::size_t i = 0; i < work.sources.size(); ++i) {
        g.bases[i] += work.sources[i].base.grad();
        g.scales[i] += work.sources[i].scale.grad();
    }
    for (std::size_t i = 0; i < work.structs.size(); ++i) {
        g.structures[i].crest += work.structs[i].crest.grad();
        g.structures[i].width += work.structs[i].width.grad();
        g.structures[i].discharge_coeff += work.structs[i].discharge_coeff.grad();
        g.structures[i].base += work.structs[i].base.grad();
    }
    for (std::size_t i = 0; i < work.cell_sections.size(); ++i) {
        g.cell_sections[i].n_left += work.cell_sections[i].n_left.grad();
        g.cell_sections[i].n_main += work.cell_sections[i].n_main.grad();
        g.cell_sections[i].n_right += work.cell_sections[i].n_right.grad();
    }
}
} // namespace

Adjoint pullback(const Trajectory& trace, const double* stage, const double* discharge,
                 const double* area_end, const double* discharge_end) {
    const auto& c = trace.input;
    const auto n = c.cells.size();
    Adjoint g;
    g.cells.resize(n);
    g.initial.resize(n);
    g.boundaries.resize(c.boundaries.size());
    g.samples.resize(c.boundary_samples.size());
    g.bases.resize(c.sources.size());
    g.scales.resize(c.sources.size());
    g.structures.resize(c.structures.size());
    g.cell_sections.assign(c.cell_sections.size(), {});
    for (std::size_t i = 0; i < n; ++i)
        g.initial[i] = {area_end ? area_end[i] : 0., discharge_end ? discharge_end[i] : 0.};

    if (trace.backend != Trajectory::Backend::cpu) {
        if (trace.backend == Trajectory::Backend::metal) {
#if VENANT_HAS_METAL
            reverse_metal(trace, g, stage, discharge);
#else
            throw std::runtime_error("Metal adjoint backend is unavailable in this build");
#endif
        } else {
#if VENANT_HAS_CUDA
            reverse_cuda(trace, g, stage, discharge);
#else
            throw std::runtime_error("CUDA adjoint backend is unavailable in this build");
#endif
        }
        inject(c, c.initial, g, 0, stage, discharge);
        return g;
    }
    ad::Tape tape;
    struct Reset { ~Reset() { ad::active = nullptr; } } reset;
    ad::active = &tape;
    StepWork<double> replay(trace);
    replay.parameters();
    StepWork<Var> work(trace);
    const auto& opts = trace.options;
    const double cfl = work.second ? std::min(opts.cfl,second_order_cfl(c)) : opts.cfl;
    std::vector<std::vector<State<double>>> window(Trajectory::window + 1);
    double time_bar = 0.;
    for (auto block = trace.checkpoints.size(); block-- > 0;) {
        const auto start = block * Trajectory::window;
        const auto length = std::min<std::size_t>(Trajectory::window, trace.steps.size() - start);
        window[0] = trace.checkpoints[block];
        for (std::size_t k = 0; k < length; ++k) {
            const auto& step = trace.steps[start+k];
            replay.start = window[k];
            replay.step(step.time,step.dt);
            window[k+1] = replay.finish;
        }
        for (auto k = length; k-- > 0;) {
            const auto& step = trace.steps[start+k];
            if (step.sample) inject(c,window[k+1],g,step.sample,stage,discharge);
            tape.nodes.clear();
            tape.push({});
            work.parameters();
            const auto& u = window[k];
            double fastest = 0.;
            std::size_t index = 0;
            for (std::size_t i = 0; i < n; ++i) {
                work.start[i] = {Var::input(u[i].area),Var::input(u[i].discharge)};
                const auto rate = cfl_rate(c.cells[i], u[i], replay.sec(i));
                if (rate > fastest) { fastest = rate; index = i; }
            }
            const Var t = Var::input(step.time);
            Var dt(step.dt);
            if (step.sample) dt = ad::op(step.dt,t,-1);
            else if (fastest > 0 && step.dt < opts.max_step)
                dt = Var(cfl) / cfl_rate(work.cells[index], work.start[index], work.sec(index));
            work.step(t,dt);
            for (std::size_t i = 0; i < n; ++i) {
                work.finish[i].area.seed(g.initial[i].area);
                work.finish[i].discharge.seed(g.initial[i].discharge);
            }
            if (!step.sample) (t + dt).seed(time_bar);
            tape.reverse();
            time_bar = t.grad();
            accumulate(work,g);
        }
    }
    inject(c,c.initial,g,0,stage,discharge);
    return g;
}
} // namespace venant
