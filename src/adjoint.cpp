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
    std::vector<StorageCell<T>> scells;
    std::vector<StorageLink<T>> slinks;
    std::vector<T> s_start, s_mid, s_finish, s_q0, s_q1, river_storage_lat;

    explicit StepWork(const Trajectory& trace)
        : c(trace.input), second(trace.scheme == Scheme::second_order), cells(c.cells.size()),
          start(cells.size()), stage(cells.size()), finish(cells.size()), carry(cells.size()),
          recon(cells.size()), primitives(second ? cells.size() : 0), faces(cells.size()),
          ports(c.ports.size()), bounds(c.boundaries.size()), structs(c.structures.size()),
          samples(c.boundary_samples.size()), sources(c.sources.size()),
          cell_sections(c.cell_sections.size()), lateral(cells.size()),
          scells(c.storage_cells.size()), slinks(c.storage_links.size()),
          s_start(scells.size()), s_mid(second ? scells.size() : 0), s_finish(scells.size()),
          s_q0(scells.size()), s_q1(second ? scells.size() : 0),
          river_storage_lat(scells.empty() ? 0 : cells.size()) {}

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
        for (std::size_t i = 0; i < scells.size(); ++i) {
            const auto& sc = c.storage_cells[i];
            scells[i] = {sc.first_sample, sc.sample_count, T(sc.initial_volume),
                         input<T>(sc.rainfall)};
        }
        for (std::size_t i = 0; i < slinks.size(); ++i) {
            const auto& sl = c.storage_links[i];
            slinks[i] = {sl.mode, sl.law, sl.source_idx, sl.target_idx, sl.src_deg, sl.tgt_deg,
                         input<T>(sl.crest), input<T>(sl.width), input<T>(sl.discharge_coeff),
                         T(sl.aux0), T(sl.aux1), T(sl.aux2), T(sl.aux3)};
        }
    }

    // The face and endpoint fluxes of state u at the given time.
    void fluxes(const std::vector<State<T>>& u, T time) {
        if (second) {
            for (std::size_t i = 0; i < u.size(); ++i) {
                primitives[i] = detail::water(cells[i], u[i], sec(i));
            }
            for (std::size_t i = 0; i < u.size(); ++i) {
                const auto [l,r] = c.links[i];
                // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot
                // of its port side.
                const Index far = reach_end(c.links[i]) ? far_cell(c.links[i], c.links[lone_neighbour(c.links[i])])
                                                        : port_bit;
                const bool has_far = !(far & port_bit);
                const auto a = l & port_bit ? (has_far ? far : i) : l, b = r & port_bit ? (has_far ? far : i) : r;
                recon[i] = reconstruct_water(cells[i], u[i], !(l & port_bit), cells[a], u[a],
                                             !(r & port_bit), cells[b], u[b],
                                             primitives[i], primitives[a], primitives[b], has_far, sec(i));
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
    }

    void advance_stage(T time, T dt, bool correct) {
        const auto& u = correct ? stage : start;
        fluxes(u, time);
        if (!sources.empty()) {
            std::fill(lateral.begin(), lateral.end(), T(0));
            for (auto source : sources)
                lateral[source.cell] += detail::lateral_discharge(source, time, samples.data());
        }
        const bool has_storage = !scells.empty();
        if (has_storage) {
            const auto& s_in = correct ? s_mid : s_start;
            auto& s_q = correct ? s_q1 : s_q0;
            std::fill(s_q.begin(), s_q.end(), T(0));
            for (const auto& sl : slinks) {
                if (sl.mode == storage_link_river) {
                    river_storage_lat[sl.source_idx] = T(0);
                }
            }
            const BoundarySample<double>* storage_samples_ptr =
                c.boundary_samples.empty() ? nullptr : c.boundary_samples.data();
            for (const auto& sl : slinks) {
                T za, surf_a, avail_a;
                if (sl.mode == storage_link_river) {
                    const auto& cell = cells[sl.source_idx];
                    const auto& st = u[sl.source_idx];
                    const auto s = sec(sl.source_idx);
                    const T h = depth(cell, st.area, s);
                    za = cell.bed + h;
                    surf_a = river_cell_surface_area(cell, h, s);
                    avail_a = st.area * cell.dx;
                } else {
                    const auto& sc_a = scells[sl.source_idx];
                    const T va = s_in[sl.source_idx];
                    const auto sha = storage_stage_and_area(
                        sc_a.first_sample, sc_a.sample_count, va, storage_samples_ptr);
                    za = sha.stage;
                    surf_a = sha.area;
                    avail_a = va;
                }
                const auto& sc_b = scells[sl.target_idx];
                const T vb = s_in[sl.target_idx];
                const auto shb = storage_stage_and_area(
                    sc_b.first_sample, sc_b.sample_count, vb, storage_samples_ptr);
                const T q = storage_link_discharge(
                    sl, za, surf_a, avail_a, shb.stage, shb.area, vb, time, dt);
                if (sl.mode == storage_link_river) {
                    river_storage_lat[sl.source_idx] -= q;
                } else {
                    s_q[sl.source_idx] -= q;
                }
                s_q[sl.target_idx] += q;
            }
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
            if (!sources.empty() || has_storage) {
                const T q_lat = (!sources.empty() && has_storage)
                    ? (lateral[i] + river_storage_lat[i])
                    : (!sources.empty() ? lateral[i] : river_storage_lat[i]);
                if (q_lat != T(0)) {
                    const auto lat = detail::resolve_lateral(cell, detail::water(cell, u[i], s).u,
                                                            detail::larger(T(0), a), q_lat, dt);
                    a = lat.clamped_to_dry ? T(0) : a + lat.delta_area;
                    dq += lat.delta_discharge;
                }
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
        if (has_storage) {
            for (std::size_t s = 0; s < scells.size(); ++s) {
                const T r = scells[s].rainfall;
                if (!second) {
                    s_finish[s] = detail::larger(T(0), s_start[s] + dt * (s_q0[s] + r));
                } else if (!correct) {
                    s_mid[s] = detail::larger(T(0), s_start[s] + dt * (s_q0[s] + r));
                } else {
                    s_finish[s] = detail::larger(
                        T(0), s_start[s] + T(0.5) * dt * (s_q0[s] + s_q1[s] + T(2) * r));
                }
            }
        }
    }
    void step(T t, T dt) {
        advance_stage(t,dt,false);
        if (second) advance_stage(t+dt,dt,true);
    }
    // Seed one sample's gauge discharge cotangents on the face mass fluxes the gauges read, which
    // fluxes() last computed from the sampled state.
    void seed_gauges(const double* discharge, std::size_t frame) const {
        const auto count = c.gauges.size();
        for (std::size_t k = 0; k < count; ++k) {
            const double bar = discharge[frame * count + k];
            if (bar == 0.) continue;
            const auto i = c.gauges[k];
            const auto [l, r] = c.links[i];
            const T left = l & port_bit ? ports[l & ~port_bit].mass : faces[l].mass;
            const T right = r & port_bit ? ports[r & ~port_bit].mass : faces[i].mass;
            const double position = c.gauge_positions[k];
            left.seed((1 - position) * bar);
            right.seed(position * bar);
        }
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

// Gauge stage cotangents of one sample. Discharge cotangents enter through the face fluxes.
void inject(const Case& c, const std::vector<State<double>>& u, Adjoint& g, std::size_t frame,
            const double* stage) {
    if (!stage) return;
    for (std::size_t k = 0; k < c.gauges.size(); ++k) {
        const auto i = c.gauges[k];
        const auto j = frame * c.gauges.size() + k;
        if (stage[j] == 0.) continue;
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

void inject_storage(const Case& c, const std::vector<double>& s_vol, Adjoint& g,
                    std::size_t sample, const double* storage_stage,
                    const double* storage_volume) {
    const std::size_t s_count = c.storage_cells.size();
    if (s_count == 0 || (!storage_stage && !storage_volume)) return;
    const BoundarySample<double>* samples_ptr =
        c.boundary_samples.empty() ? nullptr : c.boundary_samples.data();
    for (std::size_t s = 0; s < s_count; ++s) {
        const std::size_t idx = sample * s_count + s;
        const double vs = storage_volume ? storage_volume[idx] : 0.0;
        const double zs = storage_stage ? storage_stage[idx] : 0.0;
        if (vs == 0.0 && zs == 0.0) continue;
        double dv = vs;
        if (zs != 0.0) {
            const auto& sc = c.storage_cells[s];
            const auto sh = storage_stage_and_area(
                sc.first_sample, sc.sample_count, s_vol[s], samples_ptr);
            if (sh.area > 0.0) {
                dv += zs / sh.area;
            }
        }
        g.storage_initial[s] += dv;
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
    for (std::size_t s = 0; s < work.scells.size(); ++s) {
        g.storage_initial[s] = work.s_start[s].grad();
        g.storage_rainfall[s] += work.scells[s].rainfall.grad();
    }
    for (std::size_t l = 0; l < work.slinks.size(); ++l) {
        g.storage_links[l].crest += work.slinks[l].crest.grad();
        g.storage_links[l].width += work.slinks[l].width.grad();
        g.storage_links[l].discharge_coeff += work.slinks[l].discharge_coeff.grad();
    }
}
} // namespace

Adjoint pullback(const Trajectory& trace, const double* stage, const double* discharge,
                 const double* area_end, const double* discharge_end,
                 const double* storage_stage, const double* storage_volume) {
    const auto& c = trace.input;
    const auto n = c.cells.size();
    const auto s_count = c.storage_cells.size();
    Adjoint g;
    g.cells.resize(n);
    g.initial.resize(n);
    g.boundaries.resize(c.boundaries.size());
    g.samples.resize(c.boundary_samples.size());
    g.bases.resize(c.sources.size());
    g.scales.resize(c.sources.size());
    g.structures.resize(c.structures.size());
    g.cell_sections.assign(c.cell_sections.size(), {});
    g.storage_initial.assign(s_count, 0.0);
    g.storage_rainfall.assign(s_count, 0.0);
    g.storage_links.assign(c.storage_links.size(), {});
    for (std::size_t i = 0; i < n; ++i)
        g.initial[i] = {area_end ? area_end[i] : 0., discharge_end ? discharge_end[i] : 0.};

    std::vector<double> init_s_vol(s_count);
    for (std::size_t s = 0; s < s_count; ++s) {
        init_s_vol[s] = c.storage_cells[s].initial_volume;
    }

    if (trace.backend != Trajectory::Backend::cpu) {
        if (trace.backend == Trajectory::Backend::metal) {
#if VENANT_HAS_METAL
            reverse_metal(trace, g, stage, discharge, storage_stage, storage_volume);
#else
            throw std::runtime_error("Metal adjoint backend is unavailable in this build");
#endif
        } else {
#if VENANT_HAS_CUDA
            reverse_cuda(trace, g, stage, discharge, storage_stage, storage_volume);
#else
            throw std::runtime_error("CUDA adjoint backend is unavailable in this build");
#endif
        }
        inject(c, c.initial, g, 0, stage);
        inject_storage(c, init_s_vol, g, 0, storage_stage, storage_volume);
        return g;
    }
    if (s_count > 0 && trace.storage_checkpoints.size() != trace.checkpoints.size()) {
        throw std::runtime_error("trajectory is missing storage cell checkpoints");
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
    std::vector<std::vector<double>> storage_window(s_count ? Trajectory::window + 1 : 0);
    double time_bar = 0.;
    const auto frames = sample_times(opts).size();
    for (auto block = trace.checkpoints.size(); block-- > 0;) {
        const auto start = block * Trajectory::window;
        const auto length = std::min<std::size_t>(Trajectory::window, trace.steps.size() - start);
        window[0] = trace.checkpoints[block];
        if (s_count > 0) storage_window[0] = trace.storage_checkpoints[block];
        for (std::size_t k = 0; k < length; ++k) {
            const auto& step = trace.steps[start+k];
            replay.start = window[k];
            if (s_count > 0) replay.s_start = storage_window[k];
            replay.step(step.time,step.dt);
            window[k+1] = replay.finish;
            if (s_count > 0) storage_window[k+1] = replay.s_finish;
        }
        if (discharge && block + 1 == trace.checkpoints.size()) {
            // No step follows the last sample: pull its discharge back through the fluxes of the
            // final state, into the final-state cotangent and the parameters.
            tape.nodes.clear();
            tape.push({});
            work.parameters();
            const auto& u = window[length];
            for (std::size_t i = 0; i < n; ++i) {
                work.start[i] = {Var::input(u[i].area), Var::input(u[i].discharge)};
            }
            for (std::size_t s = 0; s < s_count; ++s) work.s_start[s] = Var(storage_window[length][s]);
            work.fluxes(work.start, Var(sample_times(opts).back()));
            work.seed_gauges(discharge, frames - 1);
            tape.reverse();
            const auto end_state = g.initial;
            const auto end_storage = g.storage_initial;
            accumulate(work, g);
            for (std::size_t i = 0; i < n; ++i) {
                g.initial[i].area += end_state[i].area;
                g.initial[i].discharge += end_state[i].discharge;
            }
            g.storage_initial = end_storage;
        }
        for (auto k = length; k-- > 0;) {
            const auto& step = trace.steps[start+k];
            if (step.sample) {
                inject(c,window[k+1],g,step.sample,stage);
                if (s_count > 0) {
                    inject_storage(c,storage_window[k+1],g,step.sample,storage_stage,storage_volume);
                }
            }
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
            for (std::size_t s = 0; s < s_count; ++s) {
                work.s_start[s] = Var::input(storage_window[k][s]);
            }
            const Var t = Var::input(step.time);
            Var dt(step.dt);
            if (step.sample) dt = ad::op(step.dt,t,-1);
            else if (fastest > 0 && step.dt < opts.max_step)
                dt = Var(cfl) / cfl_rate(work.cells[index], work.start[index], work.sec(index));
            work.advance_stage(t,dt,false);
            // A step that starts at a sample computes that sample's gauge fluxes first.
            const auto index_in_run = start + k;
            if (discharge && (index_in_run == 0 || trace.steps[index_in_run-1].sample)) {
                work.seed_gauges(discharge, index_in_run == 0 ? 0 : trace.steps[index_in_run-1].sample);
            }
            if (work.second) work.advance_stage(t+dt,dt,true);
            for (std::size_t i = 0; i < n; ++i) {
                work.finish[i].area.seed(g.initial[i].area);
                work.finish[i].discharge.seed(g.initial[i].discharge);
            }
            for (std::size_t s = 0; s < s_count; ++s) {
                work.s_finish[s].seed(g.storage_initial[s]);
            }
            if (!step.sample) (t + dt).seed(time_bar);
            tape.reverse();
            time_bar = t.grad();
            accumulate(work,g);
        }
    }
    inject(c,c.initial,g,0,stage);
    inject_storage(c,init_s_vol,g,0,storage_stage,storage_volume);
    return g;
}
} // namespace venant
