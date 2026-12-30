#pragma once

#include "venant/muscl.hpp"

#ifdef __METAL_VERSION__
#define VA_GLOBAL device
#define VA_LOCAL threadgroup
#define VA_THREAD thread
#define VA_DEVICE
#define VA_INLINE inline
#define VA_SYNC threadgroup_barrier(metal::mem_flags::mem_threadgroup)
#elif defined(__CUDACC__)
#define VA_GLOBAL
#define VA_LOCAL
#define VA_THREAD
#define VA_DEVICE __device__
#define VA_INLINE __forceinline__
#define VA_SYNC __syncthreads()
#else
#define VA_GLOBAL
#define VA_THREAD
#define VA_INLINE inline
#endif

namespace venant { namespace reverse {

using tangent::Dual;
enum : Index {
    none = 0xffffffffu,
    end_junction = 0xfffffffeu,
    end_structure = 0xfffffffdu,
    group = 128
};

// seed: the sample whose gauge discharge cotangents enter this step's first-stage faces, which
// are the fluxes of the state at that sample, or none.
struct Launch {
    Index n, count, obs_count, step, slot, phase, second, compensated,
          section_table_count, struct_count, rtc_count,
          storage_count, storage_link_count, seed;
};

struct End {
    Port port;
    Index ids[3];
    Index kind, force;
};

template<class T> struct Load { T value, slope, bar; };
// One gauge cell's cotangents at a sample: its stage, and the discharge cotangents its gauges put
// on its left and right face mass fluxes.
template<class T> struct Observation { T stage, left, right; };
template<class T> struct Tick { T time, dt; Index sample, adaptive; };
template<class T> struct Change { T mass, momentum, lateral; };
template<class T> struct Frame {
    State<T> u, mid;
    T error;
    Change<T> change[2];
    CellReconstruction<T> faces[2];
};
template<class T> struct Node {
    Cell<T> cell;
    CellSection<T> section;
    Links links;
    Index source, gauge;
    // area, discharge, bed, width, side slope, Manning n, bench, storage slope
    T bar[8];
    T sec_bar[3];
    T mid[2], direct[2], flux[2], dt;
    T storage_lat[2], lat_bar[2];
    T face[2][8];
};
template<class T> struct Event {
    Index begin, end, load_begin, load_end;
    T cfl, time_bar, storage_dt, storage_time;
};
template<class T> struct StorageNode {
    Index first_sample, sample_count, event_id, pad;
    T rainfall, bar, mid, q_bar, next_bar, rain_bar;
};
template<class T> struct StorageFrame {
    T v, mid, q_net[2];
};
template<class T> struct StorageLinkNode {
    Index mode, law, source_idx, target_idx, src_deg, tgt_deg, event_id, pad;
    T crest, width, discharge_coeff, aux0, aux1, aux2, aux3;
    T bar[3];
};
template<class T> struct StorageObs {
    T stage_bar, vol_bar;
};
template<class T> struct StructNode {
    Index kind, flags, group_count, sensor_cell;
    Index first_sample, sample_count, rtc_first_sample, rtc_sample_count;
    Index force_slot, rtc_slot, curve_slot, pad;
    T crest, width, discharge_coeff, base;
    T aux0, aux1, aux2, aux3, aux4;
    T bar[4];
    T sensor_bar;
};
template<class T> struct Peak { T rate, time, dt; Index id; };

template<class T> struct Grid {
    Launch p;
    VA_GLOBAL Node<T>* nodes;
    VA_GLOBAL Frame<T>* frames;
    VA_GLOBAL const End* ends;
    VA_GLOBAL Load<T>* loads;
    VA_GLOBAL const Tick<T>* ticks;
    VA_GLOBAL const Observation<T>* obs;
    VA_GLOBAL Event<T>* clock;
    VA_GLOBAL const BoundarySample<T>* rating_samples;
    VA_GLOBAL StructNode<T>* structs;
    VA_GLOBAL const SectionTableHeader<T>* section_tables;
    VA_GLOBAL const SectionBin<T>* section_bins;
    VA_GLOBAL StorageNode<T>* snodes;
    VA_GLOBAL StorageFrame<T>* sframes;
    VA_GLOBAL StorageLinkNode<T>* slinks;
    VA_GLOBAL const StorageObs<T>* sobs;

    VENANT_HD VA_GLOBAL Frame<T>& frame(Index i) const { return frames[p.slot*p.n+i]; }
    VENANT_HD VA_GLOBAL StorageFrame<T>& sframe(Index s) const { return sframes[p.slot*p.storage_count+s]; }
    VENANT_HD T storage_vol(Index s) const { return p.phase ? sframe(s).mid : sframe(s).v; }
    VENANT_HD VA_GLOBAL Load<T>& load(Index id, Index phase) const {
        return loads[(2*p.step+phase)*p.count+id];
    }
    VENANT_HD State<T> state(Index i) const { return p.phase ? frame(i).mid : frame(i).u; }
    VENANT_HD ReconstructedFace<T> face(Index i, Index side) const {
        return side ? frame(i).faces[p.phase].right : frame(i).faces[p.phase].left;
    }
    VENANT_HD Section<T> section(Index i) const {
        if (!p.section_table_count) return inactive_section<T>();
        return make_section<T>(section_tables, section_bins, p.section_table_count, nodes[i].section);
    }
};

#if defined(__METAL_VERSION__) || defined(__CUDACC__)
template<class T> VA_DEVICE inline Cell<Dual<T>> active_cell(Cell<T> c, Index k) {
    return {{c.bed,T(k==2)},{c.width,T(k==3)},{c.side_slope,T(k==4)},c.dx,
            {c.manning,T(k==5)},c.cfl_dx,{c.storage_depth,T(k==6)},{c.storage_slope,T(k==7)}};
}

template<class T> VA_DEVICE inline Section<Dual<T>> active_section(const VA_THREAD Grid<T>& w, Index i, Index sec_k) {
    if (!w.p.section_table_count) return inactive_section<Dual<T>>();
    const auto cs = w.nodes[i].section;
    if (cs.table_id == invalid_section || cs.table_id >= w.p.section_table_count) {
        return inactive_section<Dual<T>>();
    }
    const auto hdr = w.section_tables[cs.table_id];
    if (hdr.bin_count < 2) return inactive_section<Dual<T>>();
    return {cs.table_id, hdr.bin_count, hdr.dh, hdr.inv_dh,
            Dual<T>(cs.n_left, T(sec_k == 0)),
            Dual<T>(cs.n_main, T(sec_k == 1)),
            Dual<T>(cs.n_right, T(sec_k == 2)),
            w.section_bins + hdr.bin_offset};
}

template<class T> VA_DEVICE inline State<Dual<T>> active_state(State<T> s, Index k) {
    return {{s.area,T(k==0)},{s.discharge,T(k==1)}};
}

template<class T> VA_DEVICE inline ReconstructedFace<Dual<T>> active_face(ReconstructedFace<T> f, Index k) {
    return {{f.bed,T(k==0)}, {f.width,T(k==1)}, {f.side_slope,T(k==2)}, {f.depth,T(k==3)},
            {f.velocity,T(k==4)}, {f.pressure_correction,T(k==5)},
            {f.storage_depth,T(k==6)}, {f.storage_slope,T(k==7)}};
}

template<class T, class Sec = NoSection, class SecL = NoSection, class SecR = NoSection>
VA_DEVICE inline CellReconstruction<T> reconstruct(
        bool second, Cell<T> c, State<T> u, bool hl, Cell<T> l, State<T> ul, bool hr, Cell<T> r, State<T> ur,
        bool hf, Sec sec = NoSection{}, SecL sec_l = NoSection{}, SecR sec_r = NoSection{}) {
    if (second) return reconstruct_cell(c,u,hl,l,ul,hr,r,ur,hf,sec,sec_l,sec_r);
    const auto w = detail::water(c,u,sec);
    const ReconstructedFace<T> f{c.bed,c.width,c.side_slope,w.h,w.u,T(0),c.storage_depth,c.storage_slope};
    return {f,f};
}

// The far cell of a reach-end cell j (see far_cell in muscl.hpp), or port_bit when it has none, a
// value no cell index can equal (on a ring of two cells the cell two along from j is j itself).
template<class T> VA_DEVICE inline Index far_of(const VA_THREAD Grid<T>& w, Index j) {
    const auto links = w.nodes[j].links;
    if (!reach_end(links)) return port_bit;
    const Index far = far_cell(links, w.nodes[lone_neighbour(links)].links);
    return far & port_bit ? port_bit : far;
}

template<class T> VA_DEVICE VA_INLINE void prepare(const VA_THREAD Grid<T>& w, Index i) {
    if (i >= w.p.n) return;
    const auto links = w.nodes[i].links;
    // A reach-end cell's far cell, if any, goes in the slot of its port side.
    const Index far = far_of(w, i);
    const bool hf = !(far & port_bit);
    const Index f = hf ? far : i;
    const bool hl = !(links.left & port_bit), hr = !(links.right & port_bit);
    const Index l = hl ? links.left : f;
    const Index r = hr ? links.right : f;
    w.frame(i).faces[w.p.phase] = reconstruct(w.p.second,w.nodes[i].cell,w.state(i),
        hl,w.nodes[l].cell,w.state(l),hr,w.nodes[r].cell,w.state(r),hf,
        w.section(i), w.section(l), w.section(r));
}

template<class T, class Sec = NoSection> VA_DEVICE inline PortFlux<T> boundary(
        ReconstructedFace<T> f, End e, T value, T manning, Sec sec = NoSection{}) {
    const Boundary<T> b{0,e.kind,value,T(0),T(0),T(0),0,0};
    auto flux = boundary_flux<T>(face_geometry(f,manning),face_state(f,sec),e.port,b,T(0),nullptr,sec);
    flux.momentum += f.pressure_correction;
    return flux;
}

template<class T, class SamplePtr, class Sec = NoSection> VA_DEVICE inline PortFlux<T> rating_boundary_eval(
        ReconstructedFace<T> f, End e, Index first, Index count, SamplePtr samples, Sec sec = NoSection{}) {
    const auto cell = face_geometry(f);
    const auto st = face_state(f, sec);
    const auto w = detail::water(cell, st, sec);
    const T sign = detail::outward_sign<T>(e.port);
    const T k = detail::impedance(cell, st, w, sign, sec);
    const bool wet = w.h > detail::dry_depth<T>();
    PortFlux<T> flux;
    if (k == T(0) && wet && sign * w.u > T(0)) {
        const T beta = detail::section_beta(cell, w.h, sec);
        flux = {st.discharge, beta * st.discharge * w.u};
    } else {
        flux = detail::rating_boundary_flux(cell, st, w, sign, k, first, count, samples, sec);
    }
    flux.momentum += f.pressure_correction;
    return flux;
}

template<class T> VA_DEVICE inline T sensor_stage(const VA_THREAD Grid<T>& w, Index sc) {
    if (sc == invalid_section) return T(0);
    const auto c = w.nodes[sc].cell;
    const auto st = w.state(sc);
    return c.bed + depth(c, st.area, w.section(sc));
}

template<class T> VA_DEVICE inline T struct_control_val(const VA_THREAD Grid<T>& w, StructNode<T> st) {
    if (st.kind == weir_structure) return T(0);
    if (st.kind == culvert_structure || st.kind == bridge_structure) return st.base;
    if (st.sensor_cell != invalid_section && st.rtc_sample_count >= 2) {
        const T zs = sensor_stage(w, st.sensor_cell);
        return detail::eval_piecewise_clamped(zs, st.rtc_first_sample, st.rtc_sample_count, w.rating_samples);
    }
    if (st.force_slot != none) {
        return w.load(st.force_slot, w.p.phase).value;
    }
    return T(0);
}

template<class V, class T, class SecA = NoSection, class SecB = NoSection>
VA_DEVICE inline StructureFlux<V> structure_group_eval(
        const VA_THREAD Grid<T>& w, ReconstructedFace<V> a, Port pa, ReconstructedFace<V> b, Port pb,
        Index leader, SecA sec_a = NoSection{}, SecB sec_b = NoSection{}) {
    const auto ca = face_geometry(a);
    const auto cb = face_geometry(b);
    const auto sta = face_state(a, sec_a);
    const auto stb = face_state(b, sec_b);
    const auto wa = detail::water(ca, sta, sec_a);
    const auto wb = detail::water(cb, stb, sec_b);
    const V za = ca.bed + wa.h;
    const V zb = cb.bed + wb.h;
    const Index gcount = w.structs[leader].group_count > 0 ? w.structs[leader].group_count : 1;
    V q_total = V(0);
    for (Index g = 0; g < gcount; ++g) {
        const auto st = w.structs[leader + g];
        const V ctrl = V(struct_control_val(w, st));
        q_total += detail::structure_raw_discharge(
            st.kind, st.flags,
            V(st.crest), V(st.width), V(st.discharge_coeff), ctrl,
            V(st.aux0), V(st.aux1), V(st.aux2), V(st.aux3), V(st.aux4),
            za, zb, st.first_sample, st.sample_count, w.rating_samples);
    }
    auto flux = detail::structure_flux_from_q(ca, sta, pa, wa, cb, stb, pb, wb, q_total, sec_a, sec_b);
    flux.first.momentum += a.pressure_correction;
    flux.second.momentum += b.pressure_correction;
    return flux;
}

template<class T> VA_DEVICE inline PortFlux<T> junction_part(JunctionFlux<T> f, Index k) {
    return k == 0 ? f.first : (k == 1 ? f.second : f.third);
}

template<class T, class SecA = NoSection, class SecB = NoSection, class SecC = NoSection>
VA_DEVICE inline JunctionFlux<T> junction(
        ReconstructedFace<T> a, Port pa, ReconstructedFace<T> b, Port pb, ReconstructedFace<T> c, Port pc,
        SecA sec_a = NoSection{}, SecB sec_b = NoSection{}, SecC sec_c = NoSection{}) {
    auto flux = junction_flux(face_geometry(a),face_state(a,sec_a),pa,
                              face_geometry(b),face_state(b,sec_b),pb,
                              face_geometry(c),face_state(c,sec_c),pc,
                              sec_a,sec_b,sec_c);
    flux.first.momentum += a.pressure_correction;
    flux.second.momentum += b.pressure_correction;
    flux.third.momentum += c.pressure_correction;
    return flux;
}

template<class T> VA_DEVICE inline PortFlux<T> value(const VA_THREAD Grid<T>& w, Index i, Index side, Index other) {
    const auto f = w.face(i,side);
    const auto sec_i = w.section(i);
    if (!(other & port_bit)) {
        const auto g = w.face(other,!side);
        const auto sec_o = w.section(other);
        const auto flux = side ? muscl_flux(f,g,sec_i,sec_o) : muscl_flux(g,f,sec_o,sec_i);
        return {flux.mass, side ? flux.left_momentum : flux.right_momentum};
    }
    const auto id = other & ~port_bit;
    const auto e = w.ends[id];
    if (e.kind == rating_boundary) {
        return rating_boundary_eval(f, e, e.ids[0], e.ids[1], w.rating_samples, sec_i);
    }
    if (e.kind < end_structure) {
        return boundary(f, e, w.load(e.force, w.p.phase).value, w.nodes[i].cell.manning, sec_i);
    }
    if (e.kind == end_structure) {
        const auto a = w.ends[e.ids[0]].port, b = w.ends[e.ids[1]].port;
        const auto sf = structure_group_eval<T>(
            w, w.face(a.cell, a.end), a, w.face(b.cell, b.end), b,
            e.ids[2], w.section(a.cell), w.section(b.cell));
        return e.ids[0] == id ? sf.first : sf.second;
    }
    const auto a = w.ends[e.ids[0]].port, b = w.ends[e.ids[1]].port, c = w.ends[e.ids[2]].port;
    const auto j = junction(w.face(a.cell,a.end),a,w.face(b.cell,b.end),b,w.face(c.cell,c.end),c,
                            w.section(a.cell),w.section(b.cell),w.section(c.cell));
    return junction_part(j,e.ids[0]==id ? 0 : (e.ids[1]==id ? 1 : 2));
}

template<class T> struct Update { State<T> u; T err; };

template<class T, class Sec = NoSection> VA_DEVICE inline Update<T> local_update(Cell<T> c, State<T> u, T err,
        Change<T> r, Change<T> s, T dt, bool second, bool predictor, bool compensated, bool has_source,
        Sec sec = NoSection{}) {
    const T ratio = dt/c.dx;
    const T d1 = ratio*r.mass;
    const T start = detail::larger(T(0),u.area-err);
    const auto lat = detail::resolve_lateral(c, detail::water(c,u,sec).u,
                                             detail::larger(T(0),start+d1),r.lateral,dt);
    const T da = lat.clamped_to_dry ? -start : d1 + lat.delta_area;
    const T dq = ratio*r.momentum + lat.delta_discharge;
    if (!second) {
        T a = u.area;
        T next_err = err;
        if (lat.clamped_to_dry) {
            a = T(0);
            next_err = T(0);
        } else if (compensated) {
            const T y1 = d1 - next_err;
            const T t1 = a + y1;
            next_err = (t1 - a) - y1;
            a = t1;
            if (has_source) {
                const T y2 = lat.delta_area - next_err;
                const T t2 = a + y2;
                next_err = (t2 - a) - y2;
                a = t2;
            }
        } else {
            a = u.area + da;
            next_err = T(0);
        }
        T q = u.discharge + dq;
        if (a <= area(c,detail::dry_depth<T>(),sec)) q = T(0);
        else if (detail::has_friction(c,sec) && q != T(0)) q = detail::manning_discharge(c,q,depth(c,a,sec),dt,sec);
        return {{a,q},next_err};
    }
    const T a = lat.clamped_to_dry ? T(0) : u.area + (da-err);
    const auto carry = imex_stage1(c,u,a,dq,dt,sec);
    const State<T> mid{a,carry.q1};
    if (predictor) return {mid,T(0)};
    const T d2 = ratio*s.mass;
    const auto lat2 = detail::resolve_lateral(c,detail::water(c,mid,sec).u,
                                              detail::larger(T(0),a+d2),s.lateral,dt);
    const T da2 = lat2.clamped_to_dry ? -a : d2+lat2.delta_area;
    const T dq2 = ratio*s.momentum+lat2.delta_discharge;
    const T ea = lat2.clamped_to_dry ? T(0) : a+da2;
    const T y = T(0.5)*(da+da2)-err;
    const T a2 = compensated ? u.area+y : T(0.5)*(u.area+ea);
    return {imex_stage2<false>(c,u,carry.q_part,carry.theta,a2,ea,dq2,dt,sec).state,
            compensated ? (a2-u.area)-y : T(0)};
}

template<class T> VA_DEVICE VA_INLINE void evolve(const VA_THREAD Grid<T>& w, Index i) {
    if (i >= w.p.n) return;
    const auto link = w.nodes[i].links;
    const auto l = value(w,i,0,link.left), r = value(w,i,1,link.right);
    const auto source = w.nodes[i].source;
    const T q_src = source != none ? w.load(source,w.p.phase).value : T(0);
    const T q_st = w.p.storage_count ? w.nodes[i].storage_lat[w.p.phase] : T(0);
    VA_GLOBAL auto& f = w.frame(i);
    f.change[w.p.phase] = Change<T>{l.mass-r.mass,l.momentum-r.momentum,q_src + q_st};
    const bool predict = w.p.second && !w.p.phase;
    const auto out = local_update(w.nodes[i].cell,f.u,f.error,f.change[0],
                                  w.p.phase ? Change<T>(f.change[1]) : Change<T>{},w.ticks[w.p.step].dt,
                                  w.p.second,predict,w.p.compensated,source != none || w.p.storage_count > 0,w.section(i));
    if (predict) f.mid = out.u;
    else {
        w.frame(i+w.p.n).u = out.u;
        w.frame(i+w.p.n).error = out.err;
    }
}

template<class T> VA_DEVICE VA_INLINE void storage_forward(const VA_THREAD Grid<T>& w, Index gid) {
    if (gid != 0 || !w.p.storage_count) return;
    const Index S = w.p.storage_count;
    const Index L = w.p.storage_link_count;
    const Index ph = w.p.phase;
    const T dt = w.ticks[w.p.step].dt;
    const T t = w.ticks[w.p.step].time + T(ph) * dt;
    for (Index s = 0; s < S; ++s) w.sframe(s).q_net[ph] = T(0);
    for (Index l = 0; l < L; ++l) {
        const auto sl = w.slinks[l];
        if (sl.mode == storage_link_river) w.nodes[sl.source_idx].storage_lat[ph] = T(0);
    }
    for (Index l = 0; l < L; ++l) {
        const auto sl = w.slinks[l];
        T za, surf_a, avail_a;
        if (sl.mode == storage_link_river) {
            const auto c = w.nodes[sl.source_idx].cell;
            const auto st = w.state(sl.source_idx);
            const auto sec = w.section(sl.source_idx);
            const T h = depth(c, st.area, sec);
            za = c.bed + h;
            surf_a = river_cell_surface_area(c, h, sec);
            avail_a = st.area * c.dx;
        } else {
            const auto sn_a = w.snodes[sl.source_idx];
            const T va = w.storage_vol(sl.source_idx);
            const auto sha = storage_stage_and_area(sn_a.first_sample, sn_a.sample_count, va, w.rating_samples);
            za = sha.stage;
            surf_a = sha.area;
            avail_a = va;
        }
        const auto sn_b = w.snodes[sl.target_idx];
        const T vb = w.storage_vol(sl.target_idx);
        const auto shb = storage_stage_and_area(sn_b.first_sample, sn_b.sample_count, vb, w.rating_samples);
        const StorageLink<T> link_val{sl.mode, sl.law, sl.source_idx, sl.target_idx, sl.src_deg, sl.tgt_deg,
                                      sl.crest, sl.width, sl.discharge_coeff, sl.aux0, sl.aux1, sl.aux2, sl.aux3};
        const T q = storage_link_discharge(link_val, za, surf_a, avail_a, shb.stage, shb.area, vb, t, dt);
        if (sl.mode == storage_link_river) w.nodes[sl.source_idx].storage_lat[ph] -= q;
        else w.sframe(sl.source_idx).q_net[ph] -= q;
        w.sframe(sl.target_idx).q_net[ph] += q;
    }
    for (Index s = 0; s < S; ++s) {
        const T v0 = w.sframe(s).v;
        const T q0 = w.sframe(s).q_net[0];
        const T r = w.snodes[s].rainfall;
        if (!w.p.second) {
            w.sframe(s + S).v = detail::larger(T(0), v0 + dt * (q0 + r));
        } else if (!ph) {
            w.sframe(s).mid = detail::larger(T(0), v0 + dt * (q0 + r));
        } else {
            const T q1 = w.sframe(s).q_net[1];
            w.sframe(s + S).v = detail::larger(T(0), v0 + T(0.5) * dt * (q0 + q1 + T(2) * r));
        }
    }
}

// One lane per scalar, no atomic scatter. The correction pass needs the
// flux cotangent before the predictor can absorb the intermediate adjoint.
template<class T> VA_DEVICE VA_INLINE void transpose_update(const VA_THREAD Grid<T>& w, Index gid) {
    // Keep each SIMD group on the same partial so inactive derivatives
    // can exit together, including unused source terms and bed elevation.
    const Index k = gid/w.p.n + (w.p.phase ? 11 : 0), i = gid%w.p.n;
    const Index max_k = w.p.section_table_count ? 18 : 15;
    if (k >= max_k || k == 2 ||
        (w.p.phase ? (k < 11 || k > 13) : (k == 11 || k == 12 || k == 13))) return;
    VA_GLOBAL auto& node = w.nodes[i];
    if ((k == 10 || k == 13) && node.source == none && !w.p.storage_count) return;
    if (k >= 15 && node.section.table_id == invalid_section) return;
    VA_GLOBAL const auto& f = w.frame(i);
    const auto x = active_state(f.u,k);
    const auto c = active_cell(node.cell,k);
    const auto sec = active_section(w, i, k >= 15 ? (k - 15) : none);
    const auto d = f.change[0];
    const auto e = w.p.second ? Change<T>(f.change[1]) : Change<T>{};
    const Change<Dual<T>> a{{d.mass,T(k==8)}, {d.momentum,T(k==9)}, {d.lateral,T(k==10)}};
    const Change<Dual<T>> b{{e.mass,T(k==11)}, {e.momentum,T(k==12)}, {e.lateral,T(k==13)}};
    const Dual<T> dt{w.ticks[w.p.step].dt,T(k==14)};
    const Dual<T> err{f.error};
    const bool has_source = node.source != none || w.p.storage_count > 0;
    const auto y = local_update(c,x,err,a,b,dt,w.p.second,false,w.p.compensated,has_source,sec).u;
    T bar = node.bar[0]*y.area.d + node.bar[1]*y.discharge.d;
    if (w.p.phase) {
        if (k < 13) node.flux[k-11] = bar;
        else {
            if (node.source != none) w.load(node.source, 1).bar = bar;
            if (w.p.storage_count) node.lat_bar[1] = bar;
        }
        return;
    }
    if (w.p.second) {
        const auto mid = local_update(c,x,err,a,b,dt,true,true,w.p.compensated,has_source,sec).u;
        bar += node.mid[0]*mid.area.d + node.mid[1]*mid.discharge.d;
    }
    if (k < 2) node.direct[k] = bar;
    else if (k < 8) node.bar[k] += bar;
    else if (k < 10) node.flux[k-8] = bar;
    else if (k == 14) node.dt = bar;
    else if (k >= 15) node.sec_bar[k - 15] += bar;
    else if (k == 10) {
        if (node.source != none) w.load(node.source, 0).bar = bar;
        if (w.p.storage_count) node.lat_bar[0] = bar;
    }
}

// The discharge cotangent the seeded sample's gauges put on face `side` of cell i (0 left, 1 right).
template<class T> VA_DEVICE inline T face_seed(const VA_THREAD Grid<T>& w, Index i, Index side) {
    if (w.p.phase || w.p.seed == none) return T(0);
    const Index g = w.nodes[i].gauge;
    if (g == none) return T(0);
    const auto o = w.obs[w.p.seed*w.p.obs_count+g];
    return side ? o.right : o.left;
}

// The cotangent of an interior face's mass flux, between cells l and r.
template<class T> VA_DEVICE inline T face_mass_bar(const VA_THREAD Grid<T>& w, Index l, Index r) {
    return w.nodes[r].flux[0]-w.nodes[l].flux[0]+face_seed(w,l,1)+face_seed(w,r,0);
}

// A port's mass flux runs along the reach at either end, so a gauge reads it without a sign.
template<class T> VA_DEVICE inline T port_dot(const VA_THREAD Grid<T>& w, Port p, PortFlux<Dual<T>> f) {
    VA_GLOBAL const auto& n = w.nodes[p.cell];
    return (p.end ? T(-1) : T(1))*(n.flux[0]*f.mass.d+n.flux[1]*f.momentum.d) + face_seed(w,p.cell,p.end)*f.mass.d;
}

template<class T> VA_DEVICE inline T face_section_bar(const VA_THREAD Grid<T>& w, Index i, Index side, Index sec_k) {
    VA_GLOBAL const auto& n = w.nodes[i];
    const auto f = active_face(w.face(i, side), none);
    const auto sec_i = active_section(w, i, sec_k);
    const auto other = side ? n.links.right : n.links.left;
    if (!(other & port_bit)) {
        const auto g = active_face(w.face(other, !side), none);
        const auto sec_o = active_section(w, other, none);
        const auto flux = side ? muscl_flux(f, g, sec_i, sec_o) : muscl_flux(g, f, sec_o, sec_i);
        const auto l = side ? i : other;
        const auto r = side ? other : i;
        return face_mass_bar(w, l, r) * flux.mass.d +
               w.nodes[r].flux[1] * flux.right_momentum.d - w.nodes[l].flux[1] * flux.left_momentum.d;
    }
    const Index id = other & ~port_bit;
    const auto e = w.ends[id];
    if (e.kind == rating_boundary) {
        return port_dot(w, e.port, rating_boundary_eval(f, e, e.ids[0], e.ids[1], w.rating_samples, sec_i));
    }
    if (e.kind < end_structure) {
        const Dual<T> val(w.load(e.force, w.p.phase).value);
        return port_dot(w, e.port, boundary(f, e, val, Dual<T>(n.cell.manning), sec_i));
    }
    if (e.kind == end_structure) {
        const auto pa = w.ends[e.ids[0]].port, pb = w.ends[e.ids[1]].port;
        const auto sf = structure_group_eval<Dual<T>>(
            w, active_face(w.face(pa.cell, pa.end), none), pa,
            active_face(w.face(pb.cell, pb.end), none), pb,
            e.ids[2],
            active_section(w, pa.cell, e.ids[0] == id ? sec_k : none),
            active_section(w, pb.cell, e.ids[1] == id ? sec_k : none));
        return port_dot(w, pa, sf.first) + port_dot(w, pb, sf.second);
    }
    const auto a = w.ends[e.ids[0]].port, b = w.ends[e.ids[1]].port, c = w.ends[e.ids[2]].port;
    const auto j = junction(active_face(w.face(a.cell, a.end), none), a,
                            active_face(w.face(b.cell, b.end), none), b,
                            active_face(w.face(c.cell, c.end), none), c,
                            active_section(w, a.cell, e.ids[0] == id ? sec_k : none),
                            active_section(w, b.cell, e.ids[1] == id ? sec_k : none),
                            active_section(w, c.cell, e.ids[2] == id ? sec_k : none));
    return port_dot(w, a, j.first) + port_dot(w, b, j.second) + port_dot(w, c, j.third);
}

template<class T> VA_DEVICE VA_INLINE void transpose_faces(const VA_THREAD Grid<T>& w, Index gid) {
    const Index i = gid%w.p.n, field = gid/w.p.n;
    if (field >= 16) return;
    const Index side = field/8, k = field%8;
    VA_GLOBAL auto& n = w.nodes[i];
    if (k == 5) {
        n.face[side][k] = side ? -n.flux[1] : n.flux[1];
        return;
    }
    const auto f = active_face(w.face(i,side),k);
    const auto sec_i = active_section(w, i, none);
    const auto other = side ? n.links.right : n.links.left;
    T bar = 0;
    if (!(other & port_bit)) {
        const auto g = active_face(w.face(other,!side),none);
        const auto sec_o = active_section(w, other, none);
        const auto flux = side ? muscl_flux(f,g,sec_i,sec_o) : muscl_flux(g,f,sec_o,sec_i);
        const auto l = side ? i : other;
        const auto r = side ? other : i;
        bar = face_mass_bar(w,l,r)*flux.mass.d +
              w.nodes[r].flux[1]*flux.right_momentum.d - w.nodes[l].flux[1]*flux.left_momentum.d;
    } else {
        const Index id = other & ~port_bit;
        const auto e = w.ends[id];
        if (e.kind == rating_boundary) {
            bar = port_dot(w, e.port, rating_boundary_eval(f, e, e.ids[0], e.ids[1], w.rating_samples, sec_i));
            if (k == 0) {
                const auto pf = w.face(i, side);
                const auto psec = w.section(i);
                const auto pcell = face_geometry(pf);
                const auto pst = face_state(pf, psec);
                const auto pw = detail::water(pcell, pst, psec);
                const T psign = detail::outward_sign<T>(e.port);
                const T pk = detail::impedance(pcell, pst, pw, psign, psec);
                const bool pwet = pw.h > detail::dry_depth<T>();
                Index seg_lo = e.ids[0];
                Index seg_hi = e.ids[0];
                T bar_lo = T(0);
                T bar_hi = T(0);
                if (!(pk == T(0) && pwet && psign * pw.u > T(0))) {
                    const auto ev = detail::eval_rating_curve(
                        pcell, pst, pw, psign, pk, e.ids[0], e.ids[1], w.rating_samples);
                    seg_lo = ev.lo;
                    seg_hi = ev.hi;
                    const auto af = active_face(pf, none);
                    const auto s_lo = w.rating_samples[seg_lo];
                    if (seg_lo == seg_hi) {
                        const T z_next = s_lo.time + detail::larger(T(1), detail::fabs(s_lo.time));
                        BoundarySample<Dual<T>> local[2] = {
                            {Dual<T>(s_lo.time), Dual<T>(s_lo.value, T(1))},
                            {Dual<T>(z_next), Dual<T>(s_lo.value, T(0))}
                        };
                        bar_lo = port_dot(w, e.port, rating_boundary_eval(af, e, 0, 2, local, sec_i));
                    } else {
                        const auto s_hi = w.rating_samples[seg_hi];
                        BoundarySample<Dual<T>> local0[2] = {
                            {Dual<T>(s_lo.time), Dual<T>(s_lo.value, T(1))},
                            {Dual<T>(s_hi.time), Dual<T>(s_hi.value, T(0))}
                        };
                        BoundarySample<Dual<T>> local1[2] = {
                            {Dual<T>(s_lo.time), Dual<T>(s_lo.value, T(0))},
                            {Dual<T>(s_hi.time), Dual<T>(s_hi.value, T(1))}
                        };
                        bar_lo = port_dot(w, e.port, rating_boundary_eval(af, e, 0, 2, local0, sec_i));
                        bar_hi = port_dot(w, e.port, rating_boundary_eval(af, e, 0, 2, local1, sec_i));
                    }
                }
                VA_GLOBAL auto& l0 = w.load(e.force, w.p.phase);
                VA_GLOBAL auto& l1 = w.load(e.force + 1, w.p.phase);
                l0.value = T(seg_lo - e.ids[0]);
                l0.slope = T(0);
                l0.bar = bar_lo;
                l1.value = T(seg_hi - e.ids[0]);
                l1.slope = T(0);
                l1.bar = bar_hi;
            }
        } else if (e.kind < end_structure) {
            VA_GLOBAL auto& src = w.load(e.force, w.p.phase);
            const Dual<T> manning(n.cell.manning);
            bar = port_dot(w, e.port, boundary(f, e, Dual<T>(src.value), manning, sec_i));
            if (k == 0) {
                src.bar = port_dot(w, e.port,
                    boundary(active_face(w.face(i, side), none), e, Dual<T>(src.value, T(1)), manning, sec_i));
            }
        } else if (e.kind == end_structure) {
            const auto pa = w.ends[e.ids[0]].port, pb = w.ends[e.ids[1]].port;
            const Index leader = e.ids[2];
            const auto sec_a = active_section(w, pa.cell, none);
            const auto sec_b = active_section(w, pb.cell, none);
            const auto sf = structure_group_eval<Dual<T>>(
                w, active_face(w.face(pa.cell, pa.end), e.ids[0] == id ? k : none), pa,
                active_face(w.face(pb.cell, pb.end), e.ids[1] == id ? k : none), pb,
                leader, sec_a, sec_b);
            bar = port_dot(w, pa, sf.first) + port_dot(w, pb, sf.second);
            if (e.ids[0] == id && k < 5) {
                const auto fa_p = w.face(pa.cell, pa.end);
                const auto fb_p = w.face(pb.cell, pb.end);
                const auto sa_p = w.section(pa.cell);
                const auto sb_p = w.section(pb.cell);
                const auto ca_p = face_geometry(fa_p);
                const auto cb_p = face_geometry(fb_p);
                const auto wa_p = detail::water(ca_p, face_state(fa_p, sa_p), sa_p);
                const auto wb_p = detail::water(cb_p, face_state(fb_p, sb_p), sb_p);
                const T za = ca_p.bed + wa_p.h;
                const T zb = cb_p.bed + wb_p.h;
                const Index gcount = w.structs[leader].group_count > 0 ? w.structs[leader].group_count : 1;
                T q_total = T(0);
                for (Index g = 0; g < gcount; ++g) {
                    const auto st = w.structs[leader + g];
                    const T ctrl = struct_control_val(w, st);
                    q_total += detail::structure_raw_discharge(
                        st.kind, st.flags, st.crest, st.width, st.discharge_coeff, ctrl,
                        st.aux0, st.aux1, st.aux2, st.aux3, st.aux4,
                        za, zb, st.first_sample, st.sample_count, w.rating_samples);
                }
                const auto fa_d = active_face(fa_p, none);
                const auto fb_d = active_face(fb_p, none);
                const auto ca_d = face_geometry(fa_d);
                const auto cb_d = face_geometry(fb_d);
                const auto sta_d = face_state(fa_d, sec_a);
                const auto stb_d = face_state(fb_d, sec_b);
                const auto wa_d = detail::water(ca_d, sta_d, sec_a);
                const auto wb_d = detail::water(cb_d, stb_d, sec_b);
                const auto sf_q = detail::structure_flux_from_q(
                    ca_d, sta_d, pa, wa_d, cb_d, stb_d, pb, wb_d, Dual<T>(q_total, T(1)), sec_a, sec_b);
                const T lam_q = port_dot(w, pa, sf_q.first) + port_dot(w, pb, sf_q.second);
                for (Index g = 0; g < gcount; ++g) {
                    VA_GLOBAL auto& st = w.structs[leader + g];
                    const T ctrl = struct_control_val(w, st);
                    if (k < 4) {
                        const Dual<T> dq = detail::structure_raw_discharge(
                            st.kind, st.flags,
                            Dual<T>(st.crest, T(k == 0)),
                            Dual<T>(st.width, T(k == 1)),
                            Dual<T>(st.discharge_coeff, T(k == 2)),
                            Dual<T>(ctrl, T(k == 3)),
                            Dual<T>(st.aux0), Dual<T>(st.aux1), Dual<T>(st.aux2),
                            Dual<T>(st.aux3), Dual<T>(st.aux4),
                            Dual<T>(za), Dual<T>(zb), st.first_sample, st.sample_count, w.rating_samples);
                        const T pbar = lam_q * dq.d;
                        if (k < 3) {
                            st.bar[k] += pbar;
                        } else if (st.kind == culvert_structure || st.kind == bridge_structure) {
                            st.bar[3] += pbar;
                            st.sensor_bar = T(0);
                        } else if (st.force_slot != none) {
                            w.load(st.force_slot, w.p.phase).bar = pbar;
                            st.sensor_bar = T(0);
                        } else if (st.rtc_slot != none && st.sensor_cell != invalid_section && st.rtc_sample_count >= 2) {
                            const T zs = sensor_stage(w, st.sensor_cell);
                            const auto ev = detail::eval_piecewise_clamped_info(
                                zs, st.rtc_first_sample, st.rtc_sample_count, w.rating_samples);
                            st.sensor_bar = pbar * ev.slope;
                            VA_GLOBAL auto& l0 = w.load(st.rtc_slot, w.p.phase);
                            VA_GLOBAL auto& l1 = w.load(st.rtc_slot + 1, w.p.phase);
                            l0.value = T(ev.lo - st.rtc_first_sample);
                            l0.slope = T(0);
                            l0.bar = (ev.lo == ev.hi) ? pbar : ((T(1) - ev.frac) * pbar);
                            l1.value = T(ev.hi - st.rtc_first_sample);
                            l1.slope = T(0);
                            l1.bar = (ev.lo == ev.hi) ? T(0) : (ev.frac * pbar);
                        } else {
                            st.sensor_bar = T(0);
                        }
                    } else if (st.kind == pump_structure && st.curve_slot != none && st.sample_count >= 2) {
                        const T h_sub = za - st.crest;
                        const T speed = detail::larger(T(0), ctrl);
                        const T lift_head = zb - za;
                        const auto ev = detail::eval_piecewise_clamped_info(
                            lift_head, st.first_sample, st.sample_count, w.rating_samples);
                        T d_qcurve = T(0);
                        if (h_sub > detail::dry_depth<T>() && speed > T(0) && ev.value > T(0)) {
                            const T shutoff = detail::larger(T(1e-3), st.aux0);
                            const T intake = detail::smoothstep01(h_sub / shutoff);
                            d_qcurve = lam_q * speed * st.discharge_coeff * intake;
                        }
                        VA_GLOBAL auto& l0 = w.load(st.curve_slot, w.p.phase);
                        VA_GLOBAL auto& l1 = w.load(st.curve_slot + 1, w.p.phase);
                        l0.value = T(ev.lo - st.first_sample);
                        l0.slope = T(0);
                        l0.bar = (ev.lo == ev.hi) ? d_qcurve : ((T(1) - ev.frac) * d_qcurve);
                        l1.value = T(ev.hi - st.first_sample);
                        l1.slope = T(0);
                        l1.bar = (ev.lo == ev.hi) ? T(0) : (ev.frac * d_qcurve);
                    }
                }
            }
        } else {
            const auto a = w.ends[e.ids[0]].port, b = w.ends[e.ids[1]].port, c = w.ends[e.ids[2]].port;
            const auto j = junction(active_face(w.face(a.cell,a.end),e.ids[0]==id ? k : none),a,
                                    active_face(w.face(b.cell,b.end),e.ids[1]==id ? k : none),b,
                                    active_face(w.face(c.cell,c.end),e.ids[2]==id ? k : none),c,
                                    active_section(w, a.cell, none),
                                    active_section(w, b.cell, none),
                                    active_section(w, c.cell, none));
            bar = port_dot(w,a,j.first) + port_dot(w,b,j.second) + port_dot(w,c,j.third);
        }
    }
    n.face[side][k] = bar;
}

template<class T> VA_DEVICE inline T dot_face(VA_GLOBAL const T* b, ReconstructedFace<Dual<T>> f) {
    return b[0]*f.bed.d + b[1]*f.width.d + b[2]*f.side_slope.d + b[3]*f.depth.d +
           b[4]*f.velocity.d + b[5]*f.pressure_correction.d + b[6]*f.storage_depth.d + b[7]*f.storage_slope.d;
}

template<class T> VA_DEVICE inline T from_stencil(const VA_THREAD Grid<T>& w, Index i, Index j, Index k) {
    VA_GLOBAL const auto& n = w.nodes[j];
    const auto far = far_of(w, j);
    const bool hf = !(far & port_bit);
    const auto f = hf ? far : j;
    const bool hl = !(n.links.left & port_bit), hr = !(n.links.right & port_bit);
    const auto l = hl ? n.links.left : f;
    const auto r = hr ? n.links.right : f;
    const auto v = reconstruct(w.p.second,active_cell(n.cell,j==i?k:none),active_state(w.state(j),j==i?k:none),
                  hl,active_cell(w.nodes[l].cell,l==i?k:none),active_state(w.state(l),l==i?k:none),
                  hr,active_cell(w.nodes[r].cell,r==i?k:none),active_state(w.state(r),r==i?k:none),hf,
                  active_section(w, j, none), active_section(w, l, none), active_section(w, r, none));
    return dot_face(n.face[0],v.left)+dot_face(n.face[1],v.right);
}

template<class T> VA_DEVICE VA_INLINE void transpose_reconstruction(const VA_THREAD Grid<T>& w, Index gid) {
    const Index i = gid%w.p.n, k = gid/w.p.n;
    const Index max_k = w.p.section_table_count ? 11 : 8;
    if (k >= max_k) return;
    VA_GLOBAL auto& n = w.nodes[i];
    if (k >= 8) {
        if (n.section.table_id == invalid_section) return;
        const Index sec_k = k - 8;
        n.sec_bar[sec_k] += face_section_bar(w, i, 0, sec_k) + face_section_bar(w, i, 1, sec_k);
        return;
    }
    if (k == 5) {
        if (n.section.table_id != invalid_section) return;
        T bar = T(0);
        for (Index side = 0; side < 2; ++side) {
            const Index other = side ? n.links.right : n.links.left;
            if (!(other & port_bit)) continue;
            const auto e = w.ends[other & ~port_bit];
            if (e.kind == normal_boundary) {
                const auto f = active_face(w.face(i, side), none);
                const Dual<T> slope(w.load(e.force, w.p.phase).value);
                const Dual<T> manning(n.cell.manning, T(1));
                bar += port_dot(w, e.port, boundary(f, e, slope, manning, active_section(w, i, none)));
            }
        }
        n.bar[5] += bar;
        return;
    }
    // Below the storage bench (or storage_depth when storage_slope == 0), only the
    // explicit face geometry depends on the storage parameters. Right-hand d_storage_slope
    // at storage_slope == 0 stays active above the bench to match depth() and inject().
    if (n.section.table_id == invalid_section &&
        ((k == 6 && n.cell.storage_slope == T(0)) ||
         (k >= 6 && w.state(i).area <= conveyance_area(n.cell, n.cell.storage_depth)))) {
        n.bar[k] += n.face[0][k] + n.face[1][k];
        return;
    }
    T bar = from_stencil(w,i,i,k);
    if (w.p.second) {
        const auto l = n.links.left,r = n.links.right;
        if (!(l & port_bit)) bar += from_stencil(w,i,l,k);
        if (!(r & port_bit) && r != l) bar += from_stencil(w,i,r,k);
        // A reach-end cell two cells away takes its slopes from the cell between, whose far
        // side is this cell.
        if (!(l & port_bit)) {
            const Index j = w.nodes[l].links.left;
            if (!(j & port_bit) && far_of(w, j) == i) bar += from_stencil(w,i,j,k);
        }
        if (!(r & port_bit)) {
            const Index j = w.nodes[r].links.right;
            if (!(j & port_bit) && far_of(w, j) == i) bar += from_stencil(w,i,j,k);
        }
    }
    if (k >= 2) n.bar[k] += bar;
    else if (w.p.phase) n.mid[k] = bar;
    else n.bar[k] = n.direct[k]+bar;
}

template<class T> VA_DEVICE VA_INLINE void apply_rtc_sensors(const VA_THREAD Grid<T>& w, Index gid) {
    if (gid != 0) return;
    for (Index sid = 0; sid < w.p.struct_count; ++sid) {
        const auto st = w.structs[sid];
        if (st.sensor_cell == invalid_section || st.sensor_bar == T(0)) continue;
        const Index sc = st.sensor_cell;
        const T sb = st.sensor_bar;
        VA_GLOBAL auto& n = w.nodes[sc];
        const auto c = n.cell;
        const auto sec = w.section(sc);
        const T h = depth(c, w.state(sc).area, sec);
        if (sec.active()) {
            const T b = detail::table_top_width(sec, h);
            const T da = b > T(0) ? sb / b : T(0);
            if (w.p.phase) n.mid[0] += da;
            else n.bar[0] += da;
            n.bar[2] += sb;
        } else {
            const T over = detail::larger(T(0), h - c.storage_depth);
            const T da = sb / (c.width + T(2) * (c.side_slope * h + c.storage_slope * over));
            if (w.p.phase) n.mid[0] += da;
            else n.bar[0] += da;
            n.bar[2] += sb;
            n.bar[3] -= h * da;
            n.bar[4] -= h * h * da;
            n.bar[6] += T(2) * c.storage_slope * over * da;
            n.bar[7] -= over * over * da;
        }
    }
}

template<class T> VA_DEVICE VA_INLINE void inject_storage(const VA_THREAD Grid<T>& w, Index gid) {
    if (gid != 0 || !w.p.storage_count) return;
    const Index S = w.p.storage_count;
    const Index sample = w.ticks[w.p.step].sample;
    for (Index s = 0; s < S; ++s) {
        const auto ob = w.sobs[sample * S + s];
        if (ob.stage_bar == T(0) && ob.vol_bar == T(0)) continue;
        VA_GLOBAL auto& sn = w.snodes[s];
        const T v_end = w.sframe(s + S).v;
        const auto sh = storage_stage_and_area(sn.first_sample, sn.sample_count, v_end, w.rating_samples);
        sn.bar += ob.vol_bar + (sh.area > T(0) ? ob.stage_bar / sh.area : T(0));
    }
}

template<class T> VA_DEVICE VA_INLINE void transpose_storage(const VA_THREAD Grid<T>& w, Index gid) {
    if (gid != 0 || !w.p.storage_count) return;
    const Index S = w.p.storage_count;
    const Index L = w.p.storage_link_count;
    const Index ph = w.p.phase;
    const T dt = w.ticks[w.p.step].dt;
    const T t = w.ticks[w.p.step].time + T(ph) * dt;

    for (Index s = 0; s < S; ++s) {
        VA_GLOBAL auto& sn = w.snodes[s];
        const T v0 = w.sframe(s).v;
        const T q0 = w.sframe(s).q_net[0];
        const T r = sn.rainfall;
        if (ph == 1) {
            const T q1 = w.sframe(s).q_net[1];
            const T v1_raw = v0 + T(0.5) * dt * (q0 + q1 + T(2) * r);
            const T on1 = v1_raw > T(0) ? T(1) : T(0);
            sn.q_bar = on1 * T(0.5) * dt * sn.bar;
            w.clock[sn.event_id].storage_dt += on1 * T(0.5) * (q0 + q1 + T(2) * r) * sn.bar;
            sn.rain_bar += on1 * dt * sn.bar;
            sn.mid = T(0);
        } else if (!w.p.second) {
            const T v1_raw = v0 + dt * (q0 + r);
            const T on1 = v1_raw > T(0) ? T(1) : T(0);
            sn.q_bar = on1 * dt * sn.bar;
            w.clock[sn.event_id].storage_dt += on1 * (q0 + r) * sn.bar;
            sn.rain_bar += on1 * dt * sn.bar;
            sn.next_bar = on1 * sn.bar;
        } else {
            const T q1 = w.sframe(s).q_net[1];
            const T vmid_raw = v0 + dt * (q0 + r);
            const T v1_raw = v0 + T(0.5) * dt * (q0 + q1 + T(2) * r);
            const T on_mid = vmid_raw > T(0) ? T(1) : T(0);
            const T on1 = v1_raw > T(0) ? T(1) : T(0);
            sn.q_bar = on_mid * dt * sn.mid + on1 * T(0.5) * dt * sn.bar;
            w.clock[sn.event_id].storage_dt += on_mid * (q0 + r) * sn.mid;
            sn.rain_bar += on_mid * dt * sn.mid;
            sn.next_bar = on_mid * sn.mid + on1 * sn.bar;
        }
    }

    for (Index l = 0; l < L; ++l) {
        VA_GLOBAL auto& sl = w.slinks[l];
        const T lam_q = w.snodes[sl.target_idx].q_bar -
            (sl.mode == storage_link_river ? w.nodes[sl.source_idx].lat_bar[ph] : w.snodes[sl.source_idx].q_bar);
        if (lam_q == T(0)) continue;

        const auto sn_b = w.snodes[sl.target_idx];
        const T vb = w.storage_vol(sl.target_idx);
        const auto shb_p = storage_stage_and_area(sn_b.first_sample, sn_b.sample_count, vb, w.rating_samples);

        T za_p, surfa_p, availa_p;
        if (sl.mode == storage_link_river) {
            const auto c = w.nodes[sl.source_idx].cell;
            const auto st = w.state(sl.source_idx);
            const auto sec = w.section(sl.source_idx);
            const T h = depth(c, st.area, sec);
            za_p = c.bed + h;
            surfa_p = river_cell_surface_area(c, h, sec);
            availa_p = st.area * c.dx;
        } else {
            const auto sn_a = w.snodes[sl.source_idx];
            const T va = w.storage_vol(sl.source_idx);
            const auto sha_p = storage_stage_and_area(sn_a.first_sample, sn_a.sample_count, va, w.rating_samples);
            za_p = sha_p.stage;
            surfa_p = sha_p.area;
            availa_p = va;
        }

        const StorageLink<Dual<T>> lk_const{
            sl.mode, sl.law, sl.source_idx, sl.target_idx, sl.src_deg, sl.tgt_deg,
            Dual<T>(sl.crest), Dual<T>(sl.width), Dual<T>(sl.discharge_coeff),
            Dual<T>(sl.aux0), Dual<T>(sl.aux1), Dual<T>(sl.aux2), Dual<T>(sl.aux3)};

        // Parameter partials: crest (0), width (1), discharge_coeff (2), time (3), dt (4)
        for (Index k = 0; k < 5; ++k) {
            const StorageLink<Dual<T>> lk{
                sl.mode, sl.law, sl.source_idx, sl.target_idx, sl.src_deg, sl.tgt_deg,
                Dual<T>(sl.crest, T(k == 0)), Dual<T>(sl.width, T(k == 1)), Dual<T>(sl.discharge_coeff, T(k == 2)),
                Dual<T>(sl.aux0), Dual<T>(sl.aux1), Dual<T>(sl.aux2), Dual<T>(sl.aux3)};
            const Dual<T> dq = storage_link_discharge(
                lk, Dual<T>(za_p), Dual<T>(surfa_p), Dual<T>(availa_p),
                Dual<T>(shb_p.stage), Dual<T>(shb_p.area), Dual<T>(vb),
                Dual<T>(t, T(k == 3)), Dual<T>(dt, T(k == 4)));
            if (k < 3) sl.bar[k] += lam_q * dq.d;
            else if (k == 3) {
                w.clock[sl.event_id].storage_time += lam_q * dq.d;
                if (ph == 1) w.clock[sl.event_id].storage_dt += lam_q * dq.d;
            } else {
                w.clock[sl.event_id].storage_dt += lam_q * dq.d;
            }
        }

        // Target basin volume partial
        {
            const auto shb_d = storage_stage_and_area(
                sn_b.first_sample, sn_b.sample_count, Dual<T>(vb, T(1)), w.rating_samples);
            const Dual<T> dq = storage_link_discharge(
                lk_const, Dual<T>(za_p), Dual<T>(surfa_p), Dual<T>(availa_p),
                shb_d.stage, shb_d.area, Dual<T>(vb, T(1)), Dual<T>(t), Dual<T>(dt));
            if (ph) w.snodes[sl.target_idx].mid += lam_q * dq.d;
            else w.snodes[sl.target_idx].next_bar += lam_q * dq.d;
        }

        // Source partial (basin volume or 1D river cell area & geometry)
        if (sl.mode == storage_link_basin) {
            const auto sn_a = w.snodes[sl.source_idx];
            const T va = w.storage_vol(sl.source_idx);
            const auto sha_d = storage_stage_and_area(
                sn_a.first_sample, sn_a.sample_count, Dual<T>(va, T(1)), w.rating_samples);
            const Dual<T> dq = storage_link_discharge(
                lk_const, sha_d.stage, sha_d.area, Dual<T>(va, T(1)),
                Dual<T>(shb_p.stage), Dual<T>(shb_p.area), Dual<T>(vb), Dual<T>(t), Dual<T>(dt));
            if (ph) w.snodes[sl.source_idx].mid += lam_q * dq.d;
            else w.snodes[sl.source_idx].next_bar += lam_q * dq.d;
        } else {
            VA_GLOBAL auto& n = w.nodes[sl.source_idx];
            const auto st_p = w.state(sl.source_idx);
            const auto sec_d = active_section(w, sl.source_idx, none);
            const Index ks[6] = {0, 2, 3, 4, 6, 7};
            for (Index idx = 0; idx < 6; ++idx) {
                const Index k = ks[idx];
                const auto c_d = active_cell(n.cell, k);
                const auto st_d = active_state(st_p, k);
                const Dual<T> h_d = depth(c_d, st_d.area, sec_d);
                const Dual<T> za_d = c_d.bed + h_d;
                const Dual<T> surfa_d = river_cell_surface_area(c_d, h_d, sec_d);
                const Dual<T> availa_d = st_d.area * c_d.dx;
                const Dual<T> dq = storage_link_discharge(
                    lk_const, za_d, surfa_d, availa_d,
                    Dual<T>(shb_p.stage), Dual<T>(shb_p.area), Dual<T>(vb), Dual<T>(t), Dual<T>(dt));
                const T g = lam_q * dq.d;
                if (k == 0) {
                    if (ph) n.mid[0] += g;
                    else n.bar[0] += g;
                } else {
                    n.bar[k] += g;
                }
            }
        }
    }

    if (ph == 0) {
        for (Index s = 0; s < S; ++s) w.snodes[s].bar = w.snodes[s].next_bar;
    }
}

// Gauge stage cotangents at the sample the step ends at. Discharge enters through face_seed.
template<class T> VA_DEVICE VA_INLINE void inject(const VA_THREAD Grid<T>& w, Index i) {
    if (i >= w.p.n) return;
    VA_GLOBAL auto& n = w.nodes[i];
    if (n.gauge == none) return;
    const T stage = w.obs[w.ticks[w.p.step].sample*w.p.obs_count+n.gauge].stage;
    const auto c = n.cell;
    const auto sec = w.section(i);
    const T h = depth(c,w.frame(i+w.p.n).u.area,sec);
    if (sec.active()) {
        const T b = detail::table_top_width(sec, h);
        const T da = b > T(0) ? stage / b : T(0);
        n.bar[0] += da;
        n.bar[2] += stage;
        return;
    }
    const T over = detail::larger(T(0),h-c.storage_depth);
    const T da = stage/(c.width+2*(c.side_slope*h+c.storage_slope*over));
    n.bar[0] += da;
    n.bar[2] += stage;
    n.bar[3] -= h*da;
    n.bar[4] -= h*h*da;
    n.bar[6] += 2*c.storage_slope*over*da;
    n.bar[7] -= over*over*da;
}

template<class T> VA_DEVICE VA_INLINE void transpose_time(const VA_THREAD Grid<T>& w, Index lane, VA_LOCAL Peak<T>* partials) {
    VA_GLOBAL auto& event = w.clock[lane/group];
    lane %= group;
    Peak<T> a{T(0),T(0),T(0),event.begin};
    if (lane == 0) {
        a.dt += event.storage_dt;
        a.time += event.storage_time;
        event.storage_dt = T(0);
        event.storage_time = T(0);
    }
    const auto step = w.ticks[w.p.step];
    for (Index i=event.begin+lane; i<event.end; i+=group) {
        const auto rate = cfl_rate(w.nodes[i].cell,w.frame(i).u,w.section(i));
        if (rate > a.rate) { a.rate=rate; a.id=i; }
        a.dt += w.nodes[i].dt;
    }
    for (Index i=event.load_begin+lane; i<event.load_end; i+=group) {
        const auto src = w.load(i,0);
        a.time += src.bar*src.slope;
        if (w.p.second) {
            const auto src2 = w.load(i,1);
            a.time += src2.bar*src2.slope;
            a.dt += src2.bar*src2.slope;
        }
    }
    partials[lane] = a;
    VA_SYNC;
    for (Index stride=group/2; stride>0; stride>>=1) {
        if (lane < stride) {
            const auto b = partials[lane+stride];
            if (b.rate > a.rate || (b.rate == a.rate && b.id < a.id)) { a.rate=b.rate; a.id=b.id; }
            a.time += b.time;
            a.dt += b.dt;
            partials[lane] = a;
        }
        VA_SYNC;
    }
    const auto sum = partials[0];
    const T future = event.time_bar;
    VA_SYNC;
    if (lane == 0) event.time_bar = sum.time + (step.sample ? -sum.dt : future);
    // A time step imposed by another event is fixed for this partial.
    // A tied CFL constraint retains the local derivative on each event.
    if (step.adaptive && sum.rate > T(0) && step.dt*sum.rate >= event.cfl) {
        if (lane < 8) {
            VA_GLOBAL auto& n = w.nodes[sum.id];
            const auto rate = cfl_rate(active_cell(n.cell,lane),active_state(w.frame(sum.id).u,lane),
                                       active_section(w, sum.id, none));
            n.bar[lane] -= (sum.dt + future)*step.dt*rate.d/sum.rate;
        } else if (lane < 11 && w.p.section_table_count) {
            VA_GLOBAL auto& n = w.nodes[sum.id];
            if (n.section.table_id != invalid_section) {
                const Index sec_k = lane - 8;
                const auto rate = cfl_rate(active_cell(n.cell,none),active_state(w.frame(sum.id).u,none),
                                           active_section(w, sum.id, sec_k));
                n.sec_bar[sec_k] -= (sum.dt + future)*step.dt*rate.d/sum.rate;
            }
        }
    }
}
#endif
}} // namespace venant::reverse
