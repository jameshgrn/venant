#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cmath>
#include <limits>
#endif

#include "venant/types.hpp"
#include "venant/tangent.hpp"

namespace venant {

namespace detail {
using tangent::sqrt;
using tangent::fabs;
using tangent::Dual;

#if defined(__METAL_VERSION__)
using metal::fabs;
using metal::sqrt;
#elif defined(__CUDA_ARCH__)
using ::fabs;
using ::sqrt;
#else
using std::fabs;
using std::sqrt;
#endif

template<class T> VENANT_HD inline T smaller(T a, T b) { return a < b ? a : b; }
template<class T> VENANT_HD inline T larger(T a, T b) { return a > b ? a : b; }
template<class T> VENANT_HD inline bool isfinite_val(T value) {
#if defined(__METAL_VERSION__)
    return metal::isfinite(value);
#elif defined(__CUDA_ARCH__)
    return ::isfinite(value);
#else
    return std::isfinite(value);
#endif
}
template<class T> VENANT_HD inline T gravity() { return T(9.80665); }
template<class T> VENANT_HD inline T dry_depth() { return T(1e-5); }

template<class T> VENANT_HD inline T positive_cbrt(T value) {
#if defined(__METAL_VERSION__)
    return metal::powr(value, T(1) / T(3));
#elif defined(__CUDA_ARCH__)
    return ::cbrt(value);
#else
    return std::cbrt(value);
#endif
}

template<class T> struct AdTraits {
    using scalar = T;
    enum { active = 0 };
    VENANT_HD static inline T value(T x) { return x; }
    VENANT_HD static inline T implicit_root(T z, T, T) { return z; }
};
template<class T> struct AdTraits<Dual<T>> {
    using scalar = T;
    enum { active = 1 };
    VENANT_HD static inline T value(Dual<T> x) { return x.v; }
    VENANT_HD static inline Dual<T> implicit_root(T z, Dual<T> res, T dz) {
        return {z, dz != T(0) ? -res.d / dz : T(0)};
    }
};

template<class T> VENANT_HD inline bool isfinite_val(Dual<T> a) { return isfinite_val(a.v); }
template<class T> VENANT_HD inline Dual<T> positive_cbrt(Dual<T> a) {
    const T r = positive_cbrt(a.v);
    return {r, r > 0 ? a.d/(3*r*r) : T(0)};
}
template<class T> VENANT_HD inline Dual<T> smaller(Dual<T> a, Dual<T> b) {
    const auto x = a.v < b.v ? a : b;
    const T tol = sizeof(T) == 4 ? T(5e-7) : T(1e-13);
    const T scale = larger(fabs(a.v), fabs(b.v));
    return fabs(a.v-b.v) <= tol * scale ? Dual<T>(x.v,(a.d+b.d)*T(0.5)) : x;
}
template<class T> VENANT_HD inline Dual<T> larger(Dual<T> a, Dual<T> b) {
    const auto x = a.v > b.v ? a : b;
    const T tol = sizeof(T) == 4 ? T(5e-7) : T(1e-13);
    const T scale = larger(fabs(a.v), fabs(b.v));
    return fabs(a.v-b.v) <= tol * scale ? Dual<T>(x.v,(a.d+b.d)*T(0.5)) : x;
}

} // namespace detail
} // namespace venant

#include "venant/section_table.hpp"

namespace venant {
namespace detail {

template<class T> VENANT_HD inline T pressure(T width, T side_slope, T h) {
    // Hydrostatic pressure integral per unit density.
    return gravity<T>() * h * h * (T(0.5) * width + (side_slope * h) / T(3));
}

template<class T>
VENANT_HD inline T wave_speed(T a_conv, T width, T side_slope, T storage_depth, T storage_slope, T h, T u) {
    const T b_conv = width + T(2) * side_slope * h;
    const T b_dead = T(2) * storage_slope * larger(T(0), h - storage_depth);
    return sqrt((gravity<T>() * a_conv + u * u * b_dead) / (b_conv + b_dead));
}

template<class T> struct Water {
    T h;
    T u;
};

} // namespace detail

template<class T, class Sec = NoSection> VENANT_HD inline T conveyance_area(Cell<T> cell, T h, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) return detail::table_area(sec, h);
    return h * (cell.width + cell.side_slope * h);
}

template<class T, class Sec = NoSection> VENANT_HD inline T area(Cell<T> cell, T h, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) return detail::table_area(sec, h);
    const T over = detail::larger(T(0), h - cell.storage_depth);
    return conveyance_area(cell, h) + cell.storage_slope * over * over;
}

template<class T, class Sec = NoSection> VENANT_HD inline T depth(Cell<T> cell, T a, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) return detail::table_depth(sec, a);
    if (cell.storage_slope > T(0)) {
        const T a_thresh = conveyance_area(cell, cell.storage_depth);
        if (a > a_thresh) {
            const T da = a - a_thresh;
            const T b_thresh = cell.width + T(2) * cell.side_slope * cell.storage_depth;
            const T z_total = cell.side_slope + cell.storage_slope;
            return cell.storage_depth +
                   T(2) * da / (b_thresh + detail::sqrt(b_thresh * b_thresh + T(4) * z_total * da));
        }
    }
    // Rationalized positive root of m*h^2 + b*h - A = 0, also valid for m=0.
    const T h_base = T(2) * a / (cell.width + detail::sqrt(cell.width * cell.width +
                                                            T(4) * cell.side_slope * a));
    if (detail::AdTraits<T>::active != 0) {
        // Keep exact primal arithmetic identical to scalar forward when storage_slope == 0,
        // while supplying the exact right-hand partial dh/d(storage_slope)|_{0+} above the bench.
        const T over = h_base - cell.storage_depth;
        if (over > T(0)) {
            const T b = cell.width + T(2) * cell.side_slope * h_base;
            return h_base - (over * over / b) * cell.storage_slope;
        }
    }
    return h_base;
}

namespace detail {

template<class T, class Sec = NoSection> VENANT_HD inline bool has_friction(Cell<T> cell, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) return !table_is_inviscid(sec);
    return cell.manning != T(0);
}

template<class T, class Sec = NoSection> VENANT_HD inline T section_top_width(Cell<T> cell, T h, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) return table_top_width(sec, h);
    const T b_conv = cell.width + T(2) * cell.side_slope * h;
    const T b_dead = T(2) * cell.storage_slope * larger(T(0), h - cell.storage_depth);
    return b_conv + b_dead;
}

template<class T, class Sec = NoSection> VENANT_HD inline T section_beta(Cell<T>, T h, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) return table_hydraulics(sec, h).beta;
    return T(1);
}

template<class T, class Sec = NoSection>
VENANT_HD inline T section_delta_pressure(Cell<T> cell, T h1, T h2, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) return gravity<T>() * table_delta_i1_over_g(sec, h1, h2);
    return gravity<T>() * (h2 - h1) *
        (T(0.5) * cell.width * (h2 + h1) + (cell.side_slope / T(3)) * (h2 * h2 + h2 * h1 + h1 * h1));
}

template<class T, class Sec = NoSection>
VENANT_HD inline T critical_capacity(Cell<T> cell, T h, Sec sec = NoSection{}) {
    if (!(h > dry_depth<T>())) return T(0);
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, h);
        const T denom = p.beta * p.top_width;
        return denom > T(0) ? p.area * sqrt(gravity<T>() * p.area / denom) : T(0);
    }
    return conveyance_area(cell, h) * sqrt(gravity<T>() * h);
}

template<class T, class Sec = NoSection> VENANT_HD inline Water<T> water(Cell<T> cell, T h, State<T> state, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) {
        const T a = table_area(sec, h);
        return {h, (h > dry_depth<T>() && a > T(0)) ? state.discharge / a : T(0)};
    }
    return {h, h > dry_depth<T>() ? state.discharge / conveyance_area(cell, h) : T(0)};
}

template<class T, class Sec = NoSection> VENANT_HD inline Water<T> water(Cell<T> cell, State<T> state, Sec sec = NoSection{}) {
    return water(cell, depth(cell, state.area, sec), state, sec);
}

template<class T, class Sec = NoSection> VENANT_HD inline T rate_speed(Cell<T> cell, Water<T> w, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) {
        if (!(w.h > dry_depth<T>())) return T(0);
        const auto p = table_hydraulics(sec, w.h);
        return p.beta * fabs(w.u) + table_wave_speed(p.area, p.top_width, p.beta, w.u);
    }
    const T absu = fabs(w.u);
    const T c_bound = sqrt(gravity<T>() * w.h);
    return absu + (cell.storage_slope > T(0) ? larger(c_bound, absu) : c_bound);
}

template<class T, class Sec = NoSection> VENANT_HD inline T rate(Cell<T> cell, Water<T> w, Sec sec = NoSection{}) {
    // The face is no deeper than either reconstructed cell. max(sqrt(g*h), |u|)
    // bounds the compound-section wave speed for both subcritical and supercritical flow.
    return rate_speed(cell, w, sec) / cell.cfl_dx;
}

template<class T> VENANT_HD inline T smoothstep01(T t) {
    const T u = smaller(T(1), larger(T(0), t));
    return u * u * (T(3) - T(2) * u);
}

template<class T>
VENANT_HD inline InterfaceFlux<T> hll_interface_flux(
        T width, T side_slope, T storage_depth, T storage_slope,
        T hl, T ul, bool wet_l, T hr, T ur, bool wet_r) {
    if (!wet_l && !wet_r) {
        return {T(0), T(0), T(0)};
    }
    const T a_conv_l = hl * (width + side_slope * hl);
    const T a_conv_r = hr * (width + side_slope * hr);
    const T hl_over = larger(T(0), hl - storage_depth);
    const T hr_over = larger(T(0), hr - storage_depth);
    const T al = a_conv_l + storage_slope * hl_over * hl_over;
    const T ar = a_conv_r + storage_slope * hr_over * hr_over;
    const T u_l = wet_l ? ul : T(0);
    const T u_r = wet_r ? ur : T(0);
    const T ql = u_l * a_conv_l;
    const T qr = u_r * a_conv_r;
    const T cl = wet_l ? wave_speed(a_conv_l, width, side_slope, storage_depth, storage_slope, hl, u_l) : T(0);
    const T cr = wet_r ? wave_speed(a_conv_r, width, side_slope, storage_depth, storage_slope, hr, u_r) : T(0);

    const T a_minus = (wet_l && wet_r) ? smaller(u_l - cl, u_r - cr) : (wet_l ? u_l - cl : u_r - cr);
    const T a_plus  = (wet_l && wet_r) ? larger(u_l + cl, u_r + cr)  : (wet_l ? u_l + cl : u_r + cr);
    const T sl = smaller(T(0), a_minus);
    const T sr = larger(T(0), a_plus);
    const T span = sr - sl;
    if (!(span > T(0))) {
        return {T(0), T(0), T(0)};
    }
    const T inv_span = T(1) / span;
    const T sl_sr = sl * sr;
    const T mass = (sr * ql - sl * qr + sl_sr * (ar - al)) * inv_span;
    const T advection = (sr * ql * u_l - sl * qr * u_r + sl_sr * (qr - ql)) * inv_span;
    // Factored hydrostatic pressure difference on the shared interface section avoids
    // FP32 subtraction cancellation across gentle slopes while vanishing identically at rest:
    const T dp = gravity<T>() * (hr - hl) *
        (T(0.5) * width * (hr + hl) + (side_slope / T(3)) * (hr * hr + hr * hl + hl * hl));
    // Subtract each side's hydrostatic pressure in factored form so lake-at-rest cancels to exact zero:
    // F_Q^HLL - P_L = advection - (sl / (sr - sl)) * (P_R - P_L)
    // F_Q^HLL - P_R = advection - (sr / (sr - sl)) * (P_R - P_L)
    return {mass, advection - (sl * inv_span) * dp, advection - (sr * inv_span) * dp};
}

template<class T> struct HllSide {
    T a;
    T b;
    T beta;
};

template<class T, class Sec>
VENANT_HD inline HllSide<T> eval_side_for_hll(Cell<T> cell, Sec sec, T h) {
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, h);
        return {p.area, p.top_width, p.beta};
    }
    const T a_conv = h * (cell.width + cell.side_slope * h);
    const T over = larger(T(0), h - cell.storage_depth);
    const T a_tot = a_conv + cell.storage_slope * over * over;
    const T b_conv = cell.width + T(2) * cell.side_slope * h;
    const T b_dead = T(2) * cell.storage_slope * over;
    return {a_tot, b_conv + b_dead, a_conv > T(0) ? a_tot / a_conv : T(1)};
}

template<class T, class SecL, class SecR>
VENANT_HD inline InterfaceFlux<T> table_hll_interface_flux(
        Cell<T> left, SecL sec_l, Cell<T> right, SecR sec_r,
        T hl, T ul, bool wet_l, T hr, T ur, bool wet_r) {
    if (!wet_l && !wet_r) {
        return {T(0), T(0), T(0)};
    }
    T al = T(0), bl = T(0), beta_l = T(1);
    T ar = T(0), br = T(0), beta_r = T(1);
    const bool same_geom = same_section_table(sec_l, sec_r);
    if (wet_l) {
        if (same_geom) {
            const auto s1 = eval_side_for_hll(left, sec_l, hl);
            const auto s2 = eval_side_for_hll(right, sec_r, hl);
            al = s1.a;
            bl = s1.b;
            beta_l = T(0.5) * (s1.beta + s2.beta);
        } else {
            const auto s1 = eval_side_for_hll(left, sec_l, hl);
            const auto s2 = eval_side_for_hll(right, sec_r, hl);
            al = T(0.5) * (s1.a + s2.a);
            bl = T(0.5) * (s1.b + s2.b);
            beta_l = T(0.5) * (s1.beta + s2.beta);
        }
    }
    if (wet_r) {
        if (same_geom) {
            const auto s1 = eval_side_for_hll(right, sec_r, hr);
            const auto s2 = eval_side_for_hll(left, sec_l, hr);
            ar = s1.a;
            br = s1.b;
            beta_r = T(0.5) * (s1.beta + s2.beta);
        } else {
            const auto s1 = eval_side_for_hll(left, sec_l, hr);
            const auto s2 = eval_side_for_hll(right, sec_r, hr);
            ar = T(0.5) * (s1.a + s2.a);
            br = T(0.5) * (s1.b + s2.b);
            beta_r = T(0.5) * (s1.beta + s2.beta);
        }
    }
    const T u_l = wet_l ? ul : T(0);
    const T u_r = wet_r ? ur : T(0);
    const T ql = u_l * al;
    const T qr = u_r * ar;
    const T vl = beta_l * u_l;
    const T vr = beta_r * u_r;
    const T cl = wet_l ? table_wave_speed(al, bl, beta_l, u_l) : T(0);
    const T cr = wet_r ? table_wave_speed(ar, br, beta_r, u_r) : T(0);

    const T a_minus = (wet_l && wet_r) ? smaller(vl - cl, vr - cr) : (wet_l ? vl - cl : vr - cr);
    const T a_plus  = (wet_l && wet_r) ? larger(vl + cl, vr + cr)  : (wet_l ? vl + cl : vr + cr);
    const T sl = smaller(T(0), a_minus);
    const T sr = larger(T(0), a_plus);
    const T span = sr - sl;
    if (!(span > T(0))) {
        return {T(0), T(0), T(0)};
    }
    const T inv_span = T(1) / span;
    const T sl_sr = sl * sr;
    const T mass = (sr * ql - sl * qr + sl_sr * (ar - al)) * inv_span;
    const T advection = (sr * (beta_l * ql * u_l) - sl * (beta_r * qr * u_r) + sl_sr * (qr - ql)) * inv_span;
    const T dp = same_geom
        ? section_delta_pressure(left, hl, hr, sec_l)
        : T(0.5) * (section_delta_pressure(left, hl, hr, sec_l) +
                    section_delta_pressure(right, hl, hr, sec_r));
    return {mass, advection - (sl * inv_span) * dp, advection - (sr * inv_span) * dp};
}

template<class T, class SecL = NoSection, class SecR = NoSection>
VENANT_HD inline InterfaceFlux<T> reconstructed_flux(Cell<T> left, Water<T> wl,
                                                    Cell<T> right, Water<T> wr,
                                                    SecL sec_l = NoSection{},
                                                    SecR sec_r = NoSection{}) {
    const T bed_step = right.bed - left.bed;
    if ((SecL::can_be_tabulated || SecR::can_be_tabulated) && (sec_l.active() || sec_r.active())) {
        T sub_w = T(0);
        InterfaceFlux<T> sub_flux{T(0), T(0), T(0)};
        const T h_scale = larger(fabs(bed_step), T(10) * dry_depth<T>());
        const T h_min = smaller(wl.h, wr.h);
        if (h_min > h_scale) {
            const auto sl_p = eval_side_for_hll(left, sec_l, wl.h);
            const auto sr_p = eval_side_for_hll(right, sec_r, wr.h);
            const T al = sl_p.a, bl = sl_p.b, beta_l = sl_p.beta;
            const T ar = sr_p.a, br = sr_p.b, beta_r = sr_p.beta;
            const T cl = table_wave_speed(al, bl, beta_l, wl.u);
            const T cr = table_wave_speed(ar, br, beta_r, wr.u);
            const T vl = beta_l * wl.u;
            const T vr = beta_r * wr.u;
            const T cl2 = cl * cl;
            const T cr2 = cr * cr;
            const T f2 = larger(cl2 > T(0) ? (vl * vl) / cl2 : T(1),
                                cr2 > T(0) ? (vr * vr) / cr2 : T(1));
            if (f2 < T(0.90)) {
                const T wh = smoothstep01((h_min / h_scale - T(1)) * T(4));
                const T wf = smoothstep01((T(0.90) - f2) / T(0.09));
                sub_w = wh * wf;
                if (sub_w > T(0)) {
                    const bool same_table = same_section_table(sec_l, sec_r);
                    T wg = T(1);
                    if (same_table) {
                        const T db = bed_step / h_min;
                        const T dbeta = beta_r - beta_l;
                        wg = smoothstep01((db * db + dbeta * dbeta) * T(1e6));
                    }
                    InterfaceFlux<T> bern_flux{T(0), T(0), T(0)};
                    if (wg > T(0)) {
                        // Two-state face, as in the prismatic branch below, with the
                        // momentum-corrected speeds beta*u -/+ c.
                        const T ql = wl.u * al;
                        const T qr = wr.u * ar;
                        const T dh = bed_step + (wr.h - wl.h) +
                                     T(0.5) * (beta_r * wr.u * wr.u - beta_l * wl.u * wl.u) / gravity<T>();
                        const T yl = gravity<T>() * al / cl;
                        const T yr = gravity<T>() * ar / cr;
                        const T q_star = ql - yl * (yr * dh - (qr - ql)) / (yl + yr);
                        bern_flux = {q_star, beta_l * ql * wl.u + (vl - cl) * (q_star - ql),
                                     beta_r * qr * wr.u - (vr + cr) * (qr - q_star)};
                    }
                    if (wg >= T(1)) {
                        sub_flux = bern_flux;
                    } else {
                        const auto smooth_hll = table_hll_interface_flux(
                            left, sec_l, right, sec_r,
                            wl.h - T(0.5) * bed_step, wl.u, true,
                            wr.h + T(0.5) * bed_step, wr.u, true);
                        if (wg > T(0)) {
                            const T hw = T(1) - wg;
                            sub_flux = {wg * bern_flux.mass + hw * smooth_hll.mass,
                                        wg * bern_flux.left_momentum + hw * smooth_hll.left_momentum,
                                        wg * bern_flux.right_momentum + hw * smooth_hll.right_momentum};
                        } else {
                            sub_flux = smooth_hll;
                        }
                    }
                    if (sub_w >= T(1)) return sub_flux;
                }
            }
        }
        const T hl = larger(T(0), wl.h - larger(T(0), bed_step));
        const T hr = larger(T(0), wr.h - larger(T(0), -bed_step));
        const auto hll_flux = table_hll_interface_flux(
            left, sec_l, right, sec_r,
            hl, wl.u, hl > dry_depth<T>(), hr, wr.u, hr > dry_depth<T>());
        if (sub_w > T(0)) {
            const T hll_w = T(1) - sub_w;
            return {sub_w * sub_flux.mass + hll_w * hll_flux.mass,
                    sub_w * sub_flux.left_momentum + hll_w * hll_flux.left_momentum,
                    sub_w * sub_flux.right_momentum + hll_w * hll_flux.right_momentum};
        }
        return hll_flux;
    }
    // Wet subcritical faces blend smoothly via polynomial geom_jump2 between
    // midpoint conservative HLL (wg = 0 on flat prismatic faces: exact shock
    // speeds on moving bores and C^1-smooth bed/section derivatives at zero jump)
    // and path-conservative Bernoulli splitting (wg = 1 on non-prismatic
    // transitions: exact subcritical Bernoulli head conservation). Shallow or
    // transcritical faces blend via Lipschitz-continuous smoothstep ramps across
    // h_min/h_scale in [1, 1.25] and Fr_eff^2 in [0.81, 0.90] to Audusse HLL.
    T sub_w = T(0);
    InterfaceFlux<T> sub_flux{T(0), T(0), T(0)};
    const T h_scale = larger(fabs(bed_step), T(10) * dry_depth<T>());
    const T h_min = smaller(wl.h, wr.h);
    if (h_min > h_scale) {
        const T al = conveyance_area(left, wl.h);
        const T ar = conveyance_area(right, wr.h);
        const T cl = wave_speed(al, left.width, left.side_slope,
                                left.storage_depth, left.storage_slope, wl.h, wl.u);
        const T cr = wave_speed(ar, right.width, right.side_slope,
                                right.storage_depth, right.storage_slope, wr.h, wr.u);
        const T cl2 = cl * cl;
        const T cr2 = cr * cr;
        const T f2 = larger(wl.u * wl.u / cl2, wr.u * wr.u / cr2);
        if (f2 < T(0.90)) {
            const T wh = smoothstep01((h_min / h_scale - T(1)) * T(4));
            const T wf = smoothstep01((T(0.90) - f2) / T(0.09));
            sub_w = wh * wf;
            if (sub_w > T(0)) {
                const T w_avg = T(0.5) * (left.width + right.width);
                const T db = bed_step / h_min;
                const T dw = (right.width - left.width) / w_avg;
                const T dm = (right.side_slope - left.side_slope) * (h_min / w_avg);
                const T dms = (right.storage_slope - left.storage_slope) * (h_min / w_avg);
                const T geom_jump2 = db * db + dw * dw + dm * dm + dms * dms;
                const T wg = smoothstep01(geom_jump2 * T(1e6));
                InterfaceFlux<T> bern_flux{T(0), T(0), T(0)};
                if (wg > T(0)) {
                    // Two-state face: discharge and head are continuous across the change of
                    // section, and each side's outgoing characteristic carries
                    // dQ = -/+ (g A / c) dH with its own impedance, as in a two-branch junction.
                    // This solves the linearized problem exactly for any pair of sections, so a
                    // narrow, leveed or storage cell exchanges water at its own rate.
                    const T ql = wl.u * al;
                    const T qr = wr.u * ar;
                    const T u = T(0.5) * (wl.u + wr.u);
                    const T dh = bed_step + (wr.h - wl.h) + u * (wr.u - wl.u) / gravity<T>();
                    const T yl = gravity<T>() * al / cl;
                    const T yr = gravity<T>() * ar / cr;
                    const T q_star = ql - yl * (yr * dh - (qr - ql)) / (yl + yr);
                    bern_flux = {q_star, ql * wl.u + (wl.u - cl) * (q_star - ql),
                                 qr * wr.u - (wr.u + cr) * (qr - q_star)};
                }
                if (wg >= T(1)) {
                    sub_flux = bern_flux;
                } else {
                    const auto smooth_hll = hll_interface_flux(
                        w_avg, T(0.5) * (left.side_slope + right.side_slope),
                        T(0.5) * (left.storage_depth + right.storage_depth),
                        T(0.5) * (left.storage_slope + right.storage_slope),
                        wl.h - T(0.5) * bed_step, wl.u, true,
                        wr.h + T(0.5) * bed_step, wr.u, true);
                    if (wg > T(0)) {
                        const T hw = T(1) - wg;
                        sub_flux = {wg * bern_flux.mass + hw * smooth_hll.mass,
                                    wg * bern_flux.left_momentum + hw * smooth_hll.left_momentum,
                                    wg * bern_flux.right_momentum + hw * smooth_hll.right_momentum};
                    } else {
                        sub_flux = smooth_hll;
                    }
                }
                if (sub_w >= T(1)) return sub_flux;
            }
        }
    }
    const T hl = larger(T(0), wl.h - larger(T(0), bed_step));
    const T hr = larger(T(0), wr.h - larger(T(0), -bed_step));
    const auto hll_flux = hll_interface_flux(
        smaller(left.width, right.width), smaller(left.side_slope, right.side_slope),
        larger(left.storage_depth, right.storage_depth), smaller(left.storage_slope, right.storage_slope),
        hl, wl.u, hl > dry_depth<T>(), hr, wr.u, hr > dry_depth<T>());
    if (sub_w > T(0)) {
        const T hll_w = T(1) - sub_w;
        return {sub_w * sub_flux.mass + hll_w * hll_flux.mass,
                sub_w * sub_flux.left_momentum + hll_w * hll_flux.left_momentum,
                sub_w * sub_flux.right_momentum + hll_w * hll_flux.right_momentum};
    }
    return hll_flux;
}

template<class T> VENANT_HD inline T outward_sign(Port port) {
    return port.end == right_end ? T(1) : T(-1);
}

template<class T, class Sec = NoSection> VENANT_HD inline T impedance(Cell<T> cell, State<T>, Water<T> w, T sign, Sec sec = NoSection{}) {
    if (!(w.h > dry_depth<T>())) {
        return T(0);
    }
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, w.h);
        const T c_eff = table_wave_speed(p.area, p.top_width, p.beta, w.u);
        const T v = p.beta * w.u;
        return fabs(v) < c_eff ? p.top_width * (c_eff - sign * v) : T(0);
    }
    const T a_conv = conveyance_area(cell, w.h);
    const T b_conv = cell.width + T(2) * cell.side_slope * w.h;
    const T b_dead = T(2) * cell.storage_slope * larger(T(0), w.h - cell.storage_depth);
    const T b_total = b_conv + b_dead;
    const T c_eff = sqrt((gravity<T>() * a_conv + w.u * w.u * b_dead) / b_total);
    // One incoming and one outgoing characteristic are required at open ports.
    return fabs(w.u) < c_eff ? b_total * (c_eff - sign * w.u) : T(0);
}

template<class T, class Sec = NoSection> VENANT_HD inline PortFlux<T> open_port(Cell<T> cell, Water<T> w, T h, T q, Sec sec = NoSection{}) {
    if (!(h > dry_depth<T>())) {
        return {T(0), T(0)};
    }
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, h);
        const T adv = p.area > T(0) ? p.beta * q * (q / p.area) : T(0);
        return {q, adv + gravity<T>() * table_delta_i1_over_g(sec, w.h, h)};
    }
    return {q, q * (q / conveyance_area(cell, h)) + pressure(cell.width, cell.side_slope, h) -
                                                    pressure(cell.width, cell.side_slope, w.h)};
}

template<class T>
VENANT_HD inline T eval_hydrograph(T base, T amplitude, T start, T duration,
                         Index first_sample, Index sample_count, T time,
#ifdef __METAL_VERSION__
                         device
#endif
                         const BoundarySample<T>* samples) {
    if (sample_count != 0) {
        Index lo = first_sample;
        Index hi = lo + sample_count - 1;
        if (time <= samples[lo].time) return samples[lo].value;
        if (time >= samples[hi].time) return samples[hi].value;
        while (hi - lo > 1) {
            const Index mid = lo + (hi - lo) / 2;
            if (time < samples[mid].time) hi = mid;
            else lo = mid;
        }
        const auto left = samples[lo];
        const auto right = samples[hi];
        const T fraction = (time - left.time) / (right.time - left.time);
        return left.value + fraction * (right.value - left.value);
    }
    if (amplitude == T(0) || time <= start || duration <= T(0)) {
        return base;
    }
    const T x = (time - start) / duration;
    if (x >= T(1)) {
        return base;
    }
    const T shape = T(4) * x * (T(1) - x);
    return base + amplitude * shape * shape;
}

template<class T> VENANT_HD inline T forcing(Boundary<T> boundary, T time,
#ifdef __METAL_VERSION__
                                   device
#endif
                                   const BoundarySample<T>* samples) {
    return eval_hydrograph(boundary.base, boundary.amplitude, boundary.start, boundary.duration,
                           boundary.first_sample, boundary.sample_count, time, samples);
}

template<class T> VENANT_HD inline T lateral_discharge(LateralSource<T> source, T time,
#ifdef __METAL_VERSION__
                                             device
#endif
                                             const BoundarySample<T>* samples) {
    return source.scale * eval_hydrograph(source.base, source.amplitude, source.start,
                                          source.duration, source.first_sample,
                                          source.sample_count, time, samples);
}

template<class T>
struct LateralIncrement {
    T delta_area;      // Realized lateral area change (m^2)
    T delta_discharge; // Realized lateral momentum/discharge change (m^3/s)
    T volume;          // Realized lateral volume entering domain (m^3)
    bool clamped_to_dry;
};

template<class T>
VENANT_HD inline LateralIncrement<T> resolve_lateral(Cell<T> cell, T u_streamwise,
                                                    T a_available, T q_lat, T dt) {
    if (q_lat == T(0)) {
        return {T(0), T(0), T(0), false};
    }
    const T raw_da = (dt / cell.dx) * q_lat;
    if (raw_da >= T(0)) {
        // Lateral inflow enters normal to bank with zero streamwise momentum.
        return {raw_da, T(0), dt * q_lat, false};
    }
    if (-raw_da < a_available) {
        // Lateral outflow leaves carrying the cell's streamwise velocity u.
        return {raw_da, u_streamwise * raw_da, dt * q_lat, false};
    }
    // Sink exceeds remaining water in cell: clamp area to 0 and record exact realized volume.
    const T da = -a_available;
    return {da, u_streamwise * da, -a_available * cell.dx, true};
}

template<class T> VENANT_HD inline Cell<typename AdTraits<T>::scalar> primal_cell(Cell<T> c) {
    return {AdTraits<T>::value(c.bed), AdTraits<T>::value(c.width), AdTraits<T>::value(c.side_slope),
            AdTraits<T>::value(c.dx), AdTraits<T>::value(c.manning), AdTraits<T>::value(c.cfl_dx),
            AdTraits<T>::value(c.storage_depth), AdTraits<T>::value(c.storage_slope)};
}
template<class T> VENANT_HD inline Water<typename AdTraits<T>::scalar> primal_water(Water<T> w) {
    return {AdTraits<T>::value(w.h), AdTraits<T>::value(w.u)};
}
template<class S> VENANT_HD inline Cell<Dual<S>> const_dual_cell(Cell<S> c) {
    return {{c.bed}, {c.width}, {c.side_slope}, {c.dx}, {c.manning}, {c.cfl_dx},
            {c.storage_depth}, {c.storage_slope}};
}
template<class S> VENANT_HD inline Water<Dual<S>> const_dual_water(Water<S> w) {
    return {{w.h}, {w.u}};
}

template<class T, class Sec = NoSection> VENANT_HD inline PortFlux<T> wall_port_flux(Cell<T> cell, Water<T> w, T sign, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, w.h);
        const T q = w.u * p.area;
        const T c = w.h > dry_depth<T>() ? table_wave_speed(p.area, p.top_width, p.beta, w.u) : T(0);
        const T speed = p.beta * fabs(w.u) + c;
        return {T(0), q * (p.beta * w.u + sign * speed)};
    }
    // The homogeneous flux with a mirror state gives zero mass flow.
    const T a_conv = conveyance_area(cell, w.h);
    const T q = w.u * a_conv;
    const T speed = fabs(w.u) +
                    (w.h > dry_depth<T>()
                         ? wave_speed(a_conv, cell.width, cell.side_slope,
                                      cell.storage_depth, cell.storage_slope, w.h, w.u)
                         : T(0));
    return {T(0), q * (w.u + sign * speed)};
}

template<class T, class Sec = NoSection>
VENANT_HD inline PortFlux<T> discharge_port_flux(Cell<T> cell, State<T> state, Water<T> w,
                                                 T sign, T k, T prescribed, Sec sec = NoSection{}) {
    const bool wet = w.h > dry_depth<T>();
    if (k > T(0)) {
        const T h = w.h + sign * (state.discharge - prescribed) / k;
        if (h > dry_depth<T>() && h < T(2) * w.h &&
            fabs(prescribed) <= critical_capacity(cell, h, sec)) {
            return open_port(cell, w, h, prescribed, sec);
        }
    }
    if (prescribed == T(0)) {
        return wall_port_flux(cell, w, sign, sec);
    }
    if (sign * prescribed > T(0)) {
        if (!wet) return {T(0), T(0)};
        const T capacity = critical_capacity(cell, w.h, sec);
        const T q = sign * smaller(sign * prescribed, capacity);
        const T beta = section_beta(cell, w.h, sec);
        return {q, beta * q * w.u};
    }
    const T hc = (Sec::can_be_tabulated && sec.active())
        ? table_critical_depth(sec, fabs(prescribed))
        : positive_cbrt(prescribed * prescribed / (gravity<T>() * cell.width * cell.width));
    const T h = larger(w.h, larger(hc, T(10) * dry_depth<T>()));
    return open_port(cell, w, h, prescribed, sec);
}

template<class T, class Sec = NoSection> VENANT_HD inline T normal_outflow(Cell<T> cell, T h, T slope, Sec sec = NoSection{}) {
    if (!(h > dry_depth<T>()) || !(slope > T(0))) {
        return T(0);
    }
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, h);
        return (!p.inviscid && p.conveyance > T(0)) ? p.conveyance * sqrt(slope) : T(0);
    }
    if (!(cell.manning > T(0))) {
        return T(0);
    }
    const T a = conveyance_area(cell, h);
    const T p = cell.width + T(2) * h * sqrt(T(1) + cell.side_slope * cell.side_slope);
    const T r = a / p;
    return (a * positive_cbrt(r * r) * sqrt(slope)) / cell.manning;
}

template<class S, class Sec = NoSection> VENANT_HD inline S normal_outflow_dh(Cell<S> cell, S h, S slope, Sec sec = NoSection{}) {
    if (!(h > dry_depth<S>()) || !(slope > S(0))) {
        return S(0);
    }
    if (Sec::can_be_tabulated && sec.active()) {
        return table_normal_outflow_dh(sec, h, slope);
    }
    if (!(cell.manning > S(0))) {
        return S(0);
    }
    const S q = normal_outflow(cell, h, slope);
    const S a = conveyance_area(cell, h);
    const S b = cell.width + S(2) * cell.side_slope * h;
    const S dp = S(2) * sqrt(S(1) + cell.side_slope * cell.side_slope);
    const S p = cell.width + dp * h;
    return q * ((S(5) / S(3)) * (b / a) - (S(2) / S(3)) * (dp / p));
}

template<class S, class Sec = NoSection> VENANT_HD inline S solve_normal_root(Cell<S> cell, S h0, S k, S q_out, S slope, Sec sec = NoSection{}) {
    const S h_dry = dry_depth<S>();
    const S f_dry = normal_outflow(cell, h_dry, slope, sec) + k * (h_dry - h0) - q_out;
    if (f_dry >= S(0)) {
        return S(0);
    }
    S lo = h_dry;
    S hi = larger(h0, S(10) * h_dry) + S(1);
    for (int it = 0; it < 32; ++it) {
        if (normal_outflow(cell, hi, slope, sec) + k * (hi - h0) - q_out >= S(0)) break;
        hi += hi - lo;
    }
    S h = smaller(larger(h0, lo), hi);
    const S tol = (sizeof(S) == 4 ? S(1e-6) : S(1e-13)) * (fabs(q_out) + k * h0 + S(1));
    for (int it = 0; it < 16; ++it) {
        const S val = normal_outflow(cell, h, slope, sec) + k * (h - h0) - q_out;
        if (fabs(val) <= tol) break;
        if (val < S(0)) lo = h;
        else hi = h;
        const S df = normal_outflow_dh(cell, h, slope, sec) + k;
        const S trial = df > S(0) ? h - val / df : S(0.5) * (lo + hi);
        h = (trial > lo && trial < hi) ? trial : S(0.5) * (lo + hi);
    }
    return h;
}

template<class T, bool Active, class Sec = NoSection> struct NormalRootImpl {
    VENANT_HD static inline T run(Cell<T> cell, T h0, T k, T q_out, T slope, Sec sec = NoSection{}) {
        return solve_normal_root(cell, h0, k, q_out, slope, sec);
    }
};

template<class T, class Sec> struct NormalRootImpl<T, true, Sec> {
    VENANT_HD static inline T run(Cell<T> cell, T h0, T k, T q_out, T slope, Sec sec = NoSection{}) {
        using S = typename AdTraits<T>::scalar;
        const auto pc = primal_cell(cell);
        const auto psec = primal_section(sec);
        const S ph0 = AdTraits<T>::value(h0);
        const S pk = AdTraits<T>::value(k);
        const S pq = AdTraits<T>::value(q_out);
        const S ps = AdTraits<T>::value(slope);
        const S h_star = solve_normal_root(pc, ph0, pk, pq, ps, psec);
        if (!(h_star > dry_depth<S>())) {
            return T(0);
        }
        const T res = normal_outflow(cell, T(h_star), slope, sec) + k * (T(h_star) - h0) - q_out;
        const S df = normal_outflow_dh(pc, h_star, ps, psec) + pk;
        return AdTraits<T>::implicit_root(h_star, res, df);
    }
};

template<class T, class Sec = NoSection>
VENANT_HD inline PortFlux<T> normal_boundary_flux(Cell<T> cell, State<T> state, Water<T> w,
                                                  T sign, T k, T slope, Sec sec = NoSection{}) {
    if (!(slope > T(0)) || !has_friction(cell, sec)) {
        return wall_port_flux(cell, w, sign, sec);
    }
    if (k > T(0)) {
        const T q_out_i = sign * state.discharge;
        const T h_star = NormalRootImpl<T, AdTraits<T>::active != 0, Sec>::run(cell, w.h, k, q_out_i, slope, sec);
        if (!(h_star > dry_depth<T>())) {
            return {T(0), T(0)};
        }
        const T q_out = normal_outflow(cell, h_star, slope, sec);
        return discharge_port_flux(cell, state, w, sign, k, sign * q_out, sec);
    }
    if (!(w.h > dry_depth<T>())) {
        return {T(0), T(0)};
    }
    return discharge_port_flux(cell, state, w, sign, k, sign * normal_outflow(cell, w.h, slope, sec), sec);
}

template<class T>
struct RatingEval {
    T q_out;
    Index lo;
    Index hi;
};

template<class T, class SamplePtr>
VENANT_HD inline RatingEval<T> eval_rating_curve(Cell<T> cell, State<T> state, Water<T> w,
                                                 T sign, T k, Index first_sample, Index sample_count,
                                                 SamplePtr samples) {
    const Index lo0 = first_sample;
    const Index hi0 = first_sample + sample_count - 1;
    const T zi = cell.bed + w.h;
    const T q_out_i = sign * state.discharge;
    const T z_lo0 = T(samples[lo0].time);
    const T q_lo0 = T(samples[lo0].value);
    const T z_hi0 = T(samples[hi0].time);
    const T q_hi0 = T(samples[hi0].value);
    if (!(k > T(0))) {
        if (!(w.h > dry_depth<T>())) {
            return {T(0), lo0, lo0};
        }
        if (zi <= z_lo0) {
            return {q_lo0, lo0, lo0};
        }
        if (zi >= z_hi0) {
            const T za = T(samples[hi0 - 1].time);
            const T qa = T(samples[hi0 - 1].value);
            const T s = (q_hi0 - qa) / (z_hi0 - za);
            return {q_hi0 + s * (zi - z_hi0), hi0 - 1, hi0};
        }
        Index lo = lo0;
        Index hi = hi0;
        while (hi - lo > 1) {
            const Index mid = lo + (hi - lo) / 2;
            if (zi < T(samples[mid].time)) hi = mid;
            else lo = mid;
        }
        const T za = T(samples[lo].time);
        const T qa = T(samples[lo].value);
        const T zb = T(samples[hi].time);
        const T qb = T(samples[hi].value);
        const T frac = (zi - za) / (zb - za);
        return {qa + frac * (qb - qa), lo, hi};
    }

    const T g_lo = q_lo0 + k * (z_lo0 - zi) - q_out_i;
    if (g_lo >= T(0)) {
        return {q_lo0, lo0, lo0};
    }
    const T g_hi = q_hi0 + k * (z_hi0 - zi) - q_out_i;
    if (g_hi <= T(0)) {
        const T za = T(samples[hi0 - 1].time);
        const T qa = T(samples[hi0 - 1].value);
        const T s = (q_hi0 - qa) / (z_hi0 - za);
        const T z_star = (q_out_i + k * zi - q_hi0 + s * z_hi0) / (k + s);
        const T q_star = q_hi0 + s * (z_star - z_hi0);
        return {larger(T(0), q_star), hi0 - 1, hi0};
    }
    Index lo = lo0;
    Index hi = hi0;
    while (hi - lo > 1) {
        const Index mid = lo + (hi - lo) / 2;
        const T g_mid = T(samples[mid].value) + k * (T(samples[mid].time) - zi) - q_out_i;
        if (g_mid >= T(0)) hi = mid;
        else lo = mid;
    }
    const T za = T(samples[lo].time);
    const T qa = T(samples[lo].value);
    const T zb = T(samples[hi].time);
    const T qb = T(samples[hi].value);
    const T s = (qb - qa) / (zb - za);
    const T z_star = (q_out_i + k * zi - qa + s * za) / (k + s);
    const T q_star = qa + s * (z_star - za);
    return {larger(T(0), q_star), lo, hi};
}

template<class T, class SamplePtr, class Sec = NoSection>
VENANT_HD inline PortFlux<T> rating_boundary_flux(Cell<T> cell, State<T> state, Water<T> w,
                                                  T sign, T k, Index first_sample, Index sample_count,
                                                  SamplePtr samples, Sec sec = NoSection{}) {
    const auto eval = eval_rating_curve(cell, state, w, sign, k, first_sample, sample_count, samples);
    return discharge_port_flux(cell, state, w, sign, k, sign * eval.q_out, sec);
}

template<class T>
struct PiecewiseEval {
    T value;
    T slope;
    T frac;
    Index lo;
    Index hi;
};

template<class T, class SamplePtr>
VENANT_HD inline PiecewiseEval<T> eval_piecewise_clamped_info(
        T x, Index first_sample, Index sample_count, SamplePtr samples) {
    if (sample_count == 0) return {T(0), T(0), T(0), first_sample, first_sample};
    Index lo = first_sample;
    Index hi = lo + sample_count - 1;
    if (x <= T(samples[lo].time)) return {T(samples[lo].value), T(0), T(0), lo, lo};
    if (x >= T(samples[hi].time)) return {T(samples[hi].value), T(0), T(0), hi, hi};
    while (hi - lo > 1) {
        const Index mid = lo + (hi - lo) / 2;
        if (x < T(samples[mid].time)) hi = mid;
        else lo = mid;
    }
    const T xa = T(samples[lo].time);
    const T ya = T(samples[lo].value);
    const T xb = T(samples[hi].time);
    const T yb = T(samples[hi].value);
    const T dx = xb - xa;
    const T f = (x - xa) / dx;
    const T s = (yb - ya) / dx;
    return {ya + f * (yb - ya), s, f, lo, hi};
}

template<class T, class SamplePtr>
VENANT_HD inline T eval_piecewise_clamped(T x, Index first_sample, Index sample_count, SamplePtr samples) {
    return eval_piecewise_clamped_info(x, first_sample, sample_count, samples).value;
}

template<class T>
VENANT_HD inline T ssqrt_reg(T dx, T eps) {
    return dx / sqrt(sqrt(dx * dx + eps * eps));
}

template<class T>
VENANT_HD inline T soft_min_pos(T a, T b) {
    const T eps = T(0.02) * larger(larger(a, b), T(1e-4));
    const T d = a - b;
    return larger(T(0), T(0.5) * (a + b - sqrt(d * d + eps * eps)));
}

template<class T>
VENANT_HD inline T villemonte_weir(T h1, T h2, T width, T cd) {
    const T hu = larger(h1, h2);
    if (!(hu > dry_depth<T>())) return T(0);
    const T sqrt2g = sqrt(T(2) * gravity<T>());
    // Regularized Villemonte-3/8 bidirectional weir: exact free overflow and
    // smooth finite slope across lake-at-rest (h1 == h2) using only sqrt.
    const T h1_32 = h1 * sqrt(h1);
    const T h2_32 = h2 * sqrt(h2);
    const T hu_32 = hu * sqrt(hu);
    const T u_s = (h1_32 - h2_32) / hu_32;
    const T eps = T(1e-2);
    const T r4 = sqrt(u_s * u_s + eps * eps);
    const T r8 = sqrt(r4);
    const T r16 = sqrt(r8);
    const T r32 = sqrt(r16);
    const T sub_factor = T(1.00003125) * u_s / (r8 * r32);
    return (T(2) / T(3)) * cd * sqrt2g * width * hu_32 * sub_factor;
}

template<class T>
struct BarrelSection {
    T area;
    T perim;
};

template<class T>
VENANT_HD inline BarrelSection<T> circular_barrel_section(T diam, T depth) {
    const T pi = T(3.14159265358979323846);
    const T u = smaller(T(1), larger(T(0), depth / diam));
    const T x = T(2) * u - T(1);
    const T ax = fabs(x);
    const T one_m_ax = larger(T(1e-12), T(1) - ax);
    const T s_quad = sqrt(larger(T(1e-12), T(1) - x * x));
    // Sqrt-only Abramowitz-Stegun arcsin approximation (~2e-5 max error, exact at u=0.5).
    const T as_approx = T(1.5707963267948966) -
        sqrt(one_m_ax) * (T(1.5707963267948966) - T(0.2121144) * ax +
                          T(0.0742610) * ax * ax - T(0.0187293) * ax * ax * ax);
    const T sign_x = x >= T(0) ? T(1) : T(-1);
    const T theta = smaller(T(2) * pi, larger(T(0), pi + T(2) * sign_x * as_approx));
    const T a_frac = smaller(T(1), larger(T(0), (theta + T(2) * x * s_quad) / (T(2) * pi)));
    const T p_frac = theta / (T(2) * pi);
    const T a_full = T(0.25) * pi * diam * diam;
    const T p_full = pi * diam;
    return {a_full * a_frac, p_full * p_frac};
}

template<class T, class SamplePtr>
VENANT_HD inline T structure_raw_discharge(
        Index kind, Index flags,
        T crest, T width, T discharge_coeff, T control_val,
        T aux0, T aux1, T aux2, T aux3, T aux4,
        T za, T zb,
        Index first_sample, Index sample_count, SamplePtr samples) {
    const T h_dry = dry_depth<T>();
    const T sqrt2g = sqrt(T(2) * gravity<T>());

    if (kind == weir_structure || kind == gate_structure || kind == tide_gate_structure) {
        const T opening = larger(T(0), control_val);
        const T h1 = larger(T(0), za - crest);
        const T h2 = larger(T(0), zb - crest);
        const T hu = larger(h1, h2);
        const bool gate_closed = (kind == gate_structure) && !(opening > h_dry);
        const bool flap_closed = (kind == tide_gate_structure) && !(za > zb);
        if (!(hu > h_dry) || gate_closed || flap_closed) {
            return T(0);
        }
        const T q_weir = villemonte_weir(h1, h2, width, discharge_coeff);
        T q_ab = q_weir;
        const bool use_orifice = (kind == gate_structure) ||
                                 (kind == tide_gate_structure && opening > h_dry);
        if (use_orifice && hu > opening) {
            const T w_orif = smoothstep01((hu / opening - T(1)) * T(4));
            const T dh_signed = (h1 >= h2)
                ? (h1 - h2 * smoothstep01(h2 / opening))
                : -(h2 - h1 * smoothstep01(h1 / opening));
            const T eps_h = T(0.01) * larger(hu, T(0.05));
            const T q_orif = discharge_coeff * width * opening * sqrt2g * ssqrt_reg(dh_signed, eps_h);
            q_ab = (T(1) - w_orif) * q_weir + w_orif * q_orif;
        }
        return q_ab;
    }

    if (kind == culvert_structure) {
        const T inv_a = crest;
        const T inv_b = aux4;
        const T span = width;
        const T height = larger(h_dry, control_val);
        const T length = aux0;
        const T manning = aux1;
        const T barrels = aux2;
        const T k_loss = aux3;
        const bool circular = (flags & structure_flag_circular) != 0;
        const T z_sill = larger(inv_a, inv_b);
        const T h1 = larger(T(0), za - z_sill);
        const T h2 = larger(T(0), zb - z_sill);
        const T hu = larger(h1, h2);
        if (!(hu > h_dry) || !(barrels > T(0)) || !(span > T(0))) {
            return T(0);
        }
        const T pi = T(3.14159265358979323846);
        const T a_full = circular ? T(0.25) * pi * span * span : span * height;
        const T p_full = circular ? pi * span : T(2) * (span + height);
        const T w_eff = a_full / height;
        const T eps_h = T(0.01) * larger(hu, T(0.05));

        // Inlet control: smooth weir-to-orifice transition over barrel opening.
        const T q_weir = villemonte_weir(h1, h2, w_eff, discharge_coeff);
        T q_in = q_weir;
        if (hu > height) {
            const T w_orif = smoothstep01((hu / height - T(1)) * T(4));
            const T dh_in = (h1 >= h2)
                ? (h1 - h2 * smoothstep01(h2 / height))
                : -(h2 - h1 * smoothstep01(h1 / height));
            const T q_orif = discharge_coeff * a_full * sqrt2g * ssqrt_reg(dh_in, eps_h);
            q_in = (T(1) - w_orif) * q_weir + w_orif * q_orif;
        }

        // Outlet control: entrance/exit + Manning barrel friction loss.
        const T hb1 = smaller(larger(T(0), za - inv_a), height);
        const T hb2 = smaller(larger(T(0), zb - inv_b), height);
        const T y_u = smaller(hu, height);
        const T y_avg = larger(T(0.5) * y_u, T(0.5) * (hb1 + hb2));
        const T y_b = smaller(height, larger(T(1e-3) * height, y_avg));
        T a_b, p_b;
        if (circular) {
            const auto bs = circular_barrel_section(span, y_b);
            a_b = larger(T(1e-6) * a_full, bs.area);
            p_b = larger(T(1e-4) * p_full, bs.perim);
        } else {
            a_b = span * y_b;
            const T w_full = smoothstep01((hu / height - T(0.85)) * T(6.6666667));
            p_b = (span + T(2) * y_b) * (T(1) - w_full) + p_full * w_full;
        }
        const T rh = a_b / p_b;
        const T r_loss = k_loss / (T(2) * gravity<T>() * a_b * a_b);
        const T r_fric = (manning > T(0) && length > T(0))
            ? (manning * manning * length) / (a_b * a_b * rh * positive_cbrt(rh))
            : T(0);
        const T r_tot = larger(T(1e-12), r_loss + r_fric);
        const T dz = (za >= zb) ? (za - larger(zb, inv_b)) : -(zb - larger(za, inv_a));
        const T q_out = ssqrt_reg(dz, eps_h) / sqrt(r_tot);

        T q_one = q_out;
        if (q_in * q_out > T(0)) {
            const T sgn = q_out >= T(0) ? T(1) : T(-1);
            q_one = sgn * soft_min_pos(fabs(q_in), fabs(q_out));
        }
        return barrels * q_one;
    }

    if (kind == bridge_structure) {
        const T z_bed = crest;
        const T b_open = width;
        const T cd_open = discharge_coeff;
        const T z_low = control_val;
        const T z_deck = aux0;
        const T b_deck = aux1;
        const T cd_deck = aux2;
        const T k_pier = aux3;
        const T h_open = z_low - z_bed;
        const T h1 = larger(T(0), za - z_bed);
        const T h2 = larger(T(0), zb - z_bed);
        const T hu = larger(h1, h2);
        T q_under = T(0);
        if (hu > h_dry && h_open > h_dry) {
            const T eps_h = T(0.01) * larger(hu, T(0.05));
            const T h_avg = smaller(T(0.5) * (h1 + h2), h_open);
            const T dz = za - zb;
            const T q_free = (cd_open / sqrt(T(1) + k_pier)) * b_open * h_avg * sqrt2g * ssqrt_reg(dz, eps_h);
            q_under = q_free;
            if (hu > h_open) {
                const T w_p = smoothstep01((hu / h_open - T(1)) * T(4));
                const T dh_p = (h1 >= h2)
                    ? (h1 - h2 * smoothstep01(h2 / h_open))
                    : -(h2 - h1 * smoothstep01(h1 / h_open));
                const T q_press = cd_open * b_open * h_open * sqrt2g * ssqrt_reg(dh_p, eps_h);
                q_under = (T(1) - w_p) * q_free + w_p * q_press;
            }
        }
        T q_over = T(0);
        if (b_deck > T(0)) {
            q_over = villemonte_weir(larger(T(0), za - z_deck), larger(T(0), zb - z_deck), b_deck, cd_deck);
        }
        return q_under + q_over;
    }

    if (kind == pump_structure) {
        const T z_intake = crest;
        const T q_nom = width;
        const T eff = discharge_coeff;
        const T speed = larger(T(0), control_val);
        const T shutoff_depth = larger(T(1e-3), aux0);
        const T max_head = aux1;
        const T h_sub = za - z_intake;
        if (!(h_sub > h_dry) || !(speed > T(0))) {
            return T(0);
        }
        const T intake_factor = smoothstep01(h_sub / shutoff_depth);
        const T lift_head = zb - za;
        T q_curve = q_nom;
        if (sample_count >= 2) {
            q_curve = larger(T(0), eval_piecewise_clamped(lift_head, first_sample, sample_count, samples));
        } else if (max_head > T(0)) {
            const T ramp = larger(T(0.05) * max_head, T(0.05));
            q_curve = q_nom * smoothstep01((max_head - lift_head) / ramp);
        }
        return speed * eff * intake_factor * q_curve;
    }

    return T(0);
}

template<class T, class SecA = NoSection, class SecB = NoSection>
VENANT_HD inline StructureFlux<T> structure_flux_from_q(
        Cell<T> a, State<T> a_state, Port a_port, Water<T> wa,
        Cell<T> b, State<T> b_state, Port b_port, Water<T> wb,
        T q_ab, SecA sec_a = NoSection{}, SecB sec_b = NoSection{}) {
    const T sa = outward_sign<T>(a_port);
    const T sb = outward_sign<T>(b_port);
    const T ka = impedance(a, a_state, wa, sa, sec_a);
    const T kb = impedance(b, b_state, wb, sb, sec_b);
    const T h_dry = dry_depth<T>();

    // Cap structure discharge by donor critical capacity so mass conservation holds identically.
    if (q_ab > T(0)) {
        if (!(wa.h > h_dry)) {
            q_ab = T(0);
        } else {
            const T cap_a = critical_capacity(a, wa.h, sec_a);
            q_ab = smaller(q_ab, cap_a);
        }
    } else if (q_ab < T(0)) {
        if (!(wb.h > h_dry)) {
            q_ab = T(0);
        } else {
            const T cap_b = critical_capacity(b, wb.h, sec_b);
            q_ab = larger(q_ab, -cap_b);
        }
    }

    const auto fa = discharge_port_flux(a, a_state, wa, sa, ka, sa * q_ab, sec_a);
    const auto fb = discharge_port_flux(b, b_state, wb, sb, kb, -sb * q_ab, sec_b);
    return {fa, fb};
}

template<class T, class SamplePtr>
VENANT_HD inline T structure_control_value(Structure<T> s, T time, T sensor_stage, SamplePtr samples) {
    if (s.kind == weir_structure) return T(0);
    if (s.kind == culvert_structure || s.kind == bridge_structure) return s.base;
    if (s.sensor_cell != invalid_section && s.rtc_sample_count >= 2) {
        return eval_piecewise_clamped(sensor_stage, s.rtc_first_sample, s.rtc_sample_count, samples);
    }
    if (s.kind == pump_structure) {
        // For pump_structure, first_sample/sample_count holds the Q(dH) head curve, not a time series.
        return eval_hydrograph(s.base, s.amplitude, s.start, s.duration, 0, 0, time, samples);
    }
    return eval_hydrograph(s.base, s.amplitude, s.start, s.duration, s.first_sample, s.sample_count, time, samples);
}

template<class T, class SecA = NoSection, class SecB = NoSection>
VENANT_HD inline StructureFlux<T> structure_flux_with_opening(
        Cell<T> a, State<T> a_state, Port a_port,
        Cell<T> b, State<T> b_state, Port b_port,
        Index kind, T crest, T width, T discharge_coeff, T opening,
        SecA sec_a = NoSection{}, SecB sec_b = NoSection{}) {
    const auto wa = water(a, a_state, sec_a);
    const auto wb = water(b, b_state, sec_b);
    const T za = a.bed + wa.h;
    const T zb = b.bed + wb.h;
#ifdef __METAL_VERSION__
    device
#endif
    const BoundarySample<T>* no_samples = nullptr;
    const T q_ab = structure_raw_discharge(
        kind, 0, crest, width, discharge_coeff, opening,
        T(0), T(0), T(0), T(0), T(0), za, zb, 0, 0, no_samples);
    return structure_flux_from_q(a, a_state, a_port, wa, b, b_state, b_port, wb, q_ab, sec_a, sec_b);
}

template<class T, class CellPtr, class StatePtr, class CellSecPtr, class SecTablePtr, class SecBinPtr>
VENANT_HD inline T resolve_sensor_stage(Index sc, CellPtr cells, StatePtr states,
                                        CellSecPtr cell_sections, SecTablePtr section_tables,
                                        SecBinPtr section_bins, Index section_table_count) {
    if (sc == invalid_section) return T(0);
    const auto c = cells[sc];
    const auto st = states[sc];
    if (section_table_count > 0) {
        const auto sec = make_section<T>(section_tables, section_bins, section_table_count, cell_sections[sc]);
        return c.bed + depth(c, st.area, sec);
    }
    return c.bed + depth(c, st.area);
}

} // namespace detail

template<class T, class Sec = NoSection> VENANT_HD inline T cfl_rate(Cell<T> cell, State<T> state, Sec sec = NoSection{}) {
    return detail::rate(cell, detail::water(cell, state, sec), sec);
}

template<class T, class SecL = NoSection, class SecR = NoSection>
VENANT_HD inline InterfaceFlux<T> interior_flux(Cell<T> left, State<T> left_state,
                                               Cell<T> right, State<T> right_state,
                                               SecL sec_l = NoSection{}, SecR sec_r = NoSection{}) {
    return detail::reconstructed_flux(left, detail::water(left, left_state, sec_l),
                                      right, detail::water(right, right_state, sec_r),
                                      sec_l, sec_r);
}

template<class T, class Sec = NoSection>
VENANT_HD inline PortFlux<T> boundary_flux(Cell<T> cell, State<T> state, Port port,
                                 Boundary<T> boundary, T time,
#ifdef __METAL_VERSION__
                                 device
#endif
                                 const BoundarySample<T>* samples,
                                 Sec sec = NoSection{}) {
    const auto w = detail::water(cell, state, sec);
    const T sign = detail::outward_sign<T>(port);
    if (boundary.kind == wall_boundary) {
        return detail::wall_port_flux(cell, w, sign, sec);
    }

    const T k = detail::impedance(cell, state, w, sign, sec);
    const bool wet = w.h > detail::dry_depth<T>();
    if (k == T(0) && wet && sign * w.u > T(0)) {
        // Both characteristics leave the domain.
        const T beta = detail::section_beta(cell, w.h, sec);
        return {state.discharge, beta * state.discharge * w.u};
    }
    if (boundary.kind == rating_boundary) {
        return detail::rating_boundary_flux(cell, state, w, sign, k,
                                            boundary.first_sample, boundary.sample_count, samples, sec);
    }
    const T prescribed = detail::forcing(boundary, time, samples);
    if (boundary.kind == normal_boundary) {
        return detail::normal_boundary_flux(cell, state, w, sign, k, prescribed, sec);
    }
    if (boundary.kind == stage_boundary) {
        const T h = detail::larger(T(0), prescribed - cell.bed);
        if (k > T(0) && h > detail::dry_depth<T>()) {
            const T q = state.discharge - sign * k * (h - w.h);
            if (detail::fabs(q) <= detail::critical_capacity(cell, h, sec))
                return detail::open_port(cell, w, h, q, sec);
        }
        // Orient the Riemann problem outwards. A dry sill allows free
        // drainage and a rising exterior pool can wet an empty reach.
        const auto f = detail::reconstructed_flux(cell, detail::Water<T>{w.h, sign * w.u},
                                                  cell, detail::Water<T>{h, T(0)}, sec, sec);
        return {sign * f.mass, f.left_momentum};
    }
    return detail::discharge_port_flux(cell, state, w, sign, k, prescribed, sec);
}

template<class T, class StructPtr, class CellPtr, class StatePtr, class SamplePtr,
         class CellSecPtr, class SecTablePtr, class SecBinPtr,
         class SecA = NoSection, class SecB = NoSection>
VENANT_HD inline StructureFlux<T> structure_group_flux(
        Cell<T> a, State<T> a_state, Port a_port,
        Cell<T> b, State<T> b_state, Port b_port,
        StructPtr structures, Index leader_idx, T time,
        CellPtr cells, StatePtr states, SamplePtr samples,
        CellSecPtr cell_sections, SecTablePtr section_tables,
        SecBinPtr section_bins, Index section_table_count,
        SecA sec_a = NoSection{}, SecB sec_b = NoSection{}) {
    const auto wa = detail::water(a, a_state, sec_a);
    const auto wb = detail::water(b, b_state, sec_b);
    const T za = a.bed + wa.h;
    const T zb = b.bed + wb.h;
    const Index gcount = structures[leader_idx].group_count > 0 ? structures[leader_idx].group_count : 1;
    T q_total = T(0);
    for (Index g = 0; g < gcount; ++g) {
        const auto s = structures[leader_idx + g];
        const T z_sensor = s.sensor_cell != invalid_section
            ? detail::resolve_sensor_stage<T>(s.sensor_cell, cells, states, cell_sections,
                                              section_tables, section_bins, section_table_count)
            : T(0);
        const T ctrl = detail::structure_control_value(s, time, z_sensor, samples);
        q_total += detail::structure_raw_discharge(
            s.kind, s.flags, s.crest, s.width, s.discharge_coeff, ctrl,
            s.aux0, s.aux1, s.aux2, s.aux3, s.aux4,
            za, zb, s.first_sample, s.sample_count, samples);
    }
    return detail::structure_flux_from_q(a, a_state, a_port, wa, b, b_state, b_port, wb, q_total, sec_a, sec_b);
}

template<class T, class SecA = NoSection, class SecB = NoSection>
VENANT_HD inline StructureFlux<T> structure_flux(
        Cell<T> a, State<T> a_state, Port a_port,
        Cell<T> b, State<T> b_state, Port b_port,
        Structure<T> s, T time,
#ifdef __METAL_VERSION__
        device
#endif
        const BoundarySample<T>* samples,
        SecA sec_a = NoSection{}, SecB sec_b = NoSection{},
        T sensor_stage = T(0)) {
    const auto wa = detail::water(a, a_state, sec_a);
    const auto wb = detail::water(b, b_state, sec_b);
    const T ctrl = detail::structure_control_value(s, time, sensor_stage, samples);
    const T q_ab = detail::structure_raw_discharge(
        s.kind, s.flags, s.crest, s.width, s.discharge_coeff, ctrl,
        s.aux0, s.aux1, s.aux2, s.aux3, s.aux4,
        a.bed + wa.h, b.bed + wb.h, s.first_sample, s.sample_count, samples);
    return detail::structure_flux_from_q(a, a_state, a_port, wa, b, b_state, b_port, wb, q_ab, sec_a, sec_b);
}

namespace detail {

template<class T, class Sec = NoSection> VENANT_HD inline bool admissible(Cell<T> c, Water<T> w, T k, T shift, T out, Sec sec = NoSection{}) {
    const T h = w.h + shift;
    if (w.h <= dry_depth<T>()) return h <= dry_depth<T>();
    if (k <= T(0) || h <= dry_depth<T>()) return false;
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, h);
        const T denom = p.beta * p.top_width;
        return denom > T(0) && (out * out < gravity<T>() * p.area * p.area * p.area / denom);
    }
    const T a = conveyance_area(c, h);
    return out * out < gravity<T>() * a * a * a / (c.width + T(2) * c.side_slope * h);
}

// HLL flux in coordinates directed into a common pool. A
// supercritical donor is independent of downstream stage.
template<class T, class Sec = NoSection> VENANT_HD inline PortFlux<T> pool_flux(Cell<T> cell, Water<T> w,
                                                         T sign, T stage, bool lock, Sec sec = NoSection{}) {
    if (lock) {
        const T q = conveyance_area(cell, w.h, sec) * w.u;
        const T beta = section_beta(cell, w.h, sec);
        return {q, beta * q * w.u};
    }
    const T h = larger(T(0), stage - cell.bed);
    // Extrapolate the reach velocity to avoid adding
    // an artificial momentum sink when the surfaces already match.
    const auto f = reconstructed_flux(cell, Water<T>{w.h, sign * w.u}, cell, Water<T>{h, sign * w.u}, sec, sec);
    return {sign * f.mass, f.left_momentum};
}

template<class T> VENANT_HD inline JunctionFlux<T> finish_pool_junction(
        PortFlux<T> fa, T sa, bool la, PortFlux<T> fb, T sb, bool lb,
        PortFlux<T> fc, T sc, bool lc) {
    const T residual = sa * fa.mass + sb * fb.mass + sc * fc.mass;
    // Roundoff belongs on the strongest unlocked branch, never on a dry perch.
    const T qa = la ? T(-1) : fabs(fa.mass);
    const T qb = lb ? T(-1) : fabs(fb.mass);
    const T qc = lc ? T(-1) : fabs(fc.mass);
    if (qa >= qb && qa >= qc) fa.mass -= sa * residual;
    else if (qb >= qc) fb.mass -= sb * residual;
    else fc.mass -= sc * residual;
    return {fa, fb, fc};
}

template<class S> struct PoolRoot {
    S z;
    PortFlux<S> fa, fb, fc;
};

template<class S, class SecA = NoSection, class SecB = NoSection, class SecC = NoSection>
VENANT_HD inline PoolRoot<S> solve_pool_primal(
        Cell<S> a, Water<S> wa, S sa, bool la, Cell<S> b, Water<S> wb, S sb, bool lb,
        Cell<S> c, Water<S> wc, S sc, bool lc,
        SecA sec_a = NoSection{}, SecB sec_b = NoSection{}, SecC sec_c = NoSection{}) {
    S lo = smaller(a.bed, smaller(b.bed, c.bed));
    S hi = larger(a.bed + wa.h, larger(b.bed + wb.h, c.bed + wc.h)) + S(1);
    PortFlux<S> fa{}, fb{}, fc{};
    S z = hi;
    bool bracketed = false;
    for (int i = 0; i < 36; ++i) {
        z = bracketed ? (lo + hi) * S(0.5) : hi;
        fa = pool_flux(a, wa, sa, z, la, sec_a);
        fb = pool_flux(b, wb, sb, z, lb, sec_b);
        fc = pool_flux(c, wc, sc, z, lc, sec_c);
        const S residual = sa * fa.mass + sb * fb.mass + sc * fc.mass;
        if (residual == S(0) || z == lo || (bracketed && z == hi)) break;
        if (residual < S(0)) {
            hi = z;
            bracketed = true;
        } else if (bracketed) {
            lo = z;
        } else {
            hi += hi - lo;
        }
    }
    return {z, fa, fb, fc};
}

template<class T, bool Active, class SecA = NoSection, class SecB = NoSection, class SecC = NoSection>
struct PoolJunctionImpl {
    VENANT_HD static inline JunctionFlux<T> run(
            Cell<T> a, Water<T> wa, T sa, bool la, Cell<T> b, Water<T> wb, T sb, bool lb,
            Cell<T> c, Water<T> wc, T sc, bool lc,
            SecA sec_a = NoSection{}, SecB sec_b = NoSection{}, SecC sec_c = NoSection{}) {
        const auto root = solve_pool_primal(a, wa, sa, la, b, wb, sb, lb, c, wc, sc, lc, sec_a, sec_b, sec_c);
        return finish_pool_junction(root.fa, sa, la, root.fb, sb, lb, root.fc, sc, lc);
    }
};

template<class T, class SecA, class SecB, class SecC> struct PoolJunctionImpl<T, true, SecA, SecB, SecC> {
    VENANT_HD static inline JunctionFlux<T> run(
            Cell<T> a, Water<T> wa, T sa, bool la, Cell<T> b, Water<T> wb, T sb, bool lb,
            Cell<T> c, Water<T> wc, T sc, bool lc,
            SecA sec_a = NoSection{}, SecB sec_b = NoSection{}, SecC sec_c = NoSection{}) {
        using S = typename AdTraits<T>::scalar;
        const auto pa = primal_cell(a), pb = primal_cell(b), pc = primal_cell(c);
        const auto pwa = primal_water(wa), pwb = primal_water(wb), pwc = primal_water(wc);
        const auto psec_a = primal_section(sec_a), psec_b = primal_section(sec_b), psec_c = primal_section(sec_c);
        const S psa = AdTraits<T>::value(sa), psb = AdTraits<T>::value(sb), psc = AdTraits<T>::value(sc);
        const S z_star = solve_pool_primal(pa, pwa, psa, la, pb, pwb, psb, lb, pc, pwc, psc, lc,
                                           psec_a, psec_b, psec_c).z;
        // Differentiate the implicit stage z* with one IFT step rather than through bisection.
        const T res_p = sa * pool_flux(a, wa, sa, T(z_star), la, sec_a).mass +
                        sb * pool_flux(b, wb, sb, T(z_star), lb, sec_b).mass +
                        sc * pool_flux(c, wc, sc, T(z_star), lc, sec_c).mass;
        const Dual<S> z_dual{z_star, S(1)};
        const S da_dz =
            psa * pool_flux(const_dual_cell(pa), const_dual_water(pwa), Dual<S>(psa), z_dual, la,
                            const_dual_section(psec_a)).mass.d;
        const S db_dz =
            psb * pool_flux(const_dual_cell(pb), const_dual_water(pwb), Dual<S>(psb), z_dual, lb,
                            const_dual_section(psec_b)).mass.d;
        const S dc_dz =
            psc * pool_flux(const_dual_cell(pc), const_dual_water(pwc), Dual<S>(psc), z_dual, lc,
                            const_dual_section(psec_c)).mass.d;
        const S dR_dz = da_dz + db_dz + dc_dz;
        const S denom_scale = fabs(da_dz) + fabs(db_dz) + fabs(dc_dz);
        const S cond_tol = sizeof(S) == 4 ? S(1e-5) : S(1e-12);
        const S safe_dR_dz = fabs(dR_dz) > cond_tol * larger(S(1), denom_scale) ? dR_dz : S(0);
        const T z = AdTraits<T>::implicit_root(z_star, res_p, safe_dR_dz);
        const auto fa = pool_flux(a, wa, sa, z, la, sec_a);
        const auto fb = pool_flux(b, wb, sb, z, lb, sec_b);
        const auto fc = pool_flux(c, wc, sc, z, lc, sec_c);
        return finish_pool_junction(fa, sa, la, fb, sb, lb, fc, sc, lc);
    }
};

template<class T, class SecA = NoSection, class SecB = NoSection, class SecC = NoSection>
VENANT_HD inline JunctionFlux<T> pool_junction(
        Cell<T> a, Water<T> wa, T sa, bool la, Cell<T> b, Water<T> wb, T sb, bool lb,
        Cell<T> c, Water<T> wc, T sc, bool lc,
        SecA sec_a = NoSection{}, SecB sec_b = NoSection{}, SecC sec_c = NoSection{}) {
    // A fully incident junction must back up, so release the locks in this case.
    if (la && lb && lc) la = lb = lc = false;
    return PoolJunctionImpl<T, AdTraits<T>::active != 0, SecA, SecB, SecC>::run(
        a, wa, sa, la, b, wb, sb, lb, c, wc, sc, lc, sec_a, sec_b, sec_c);
}

} // namespace detail

template<class T, class Sec1 = NoSection, class Sec2 = NoSection, class Sec3 = NoSection>
VENANT_HD inline JunctionFlux<T> junction_flux(Cell<T> first, State<T> first_state, Port first_port,
                                     Cell<T> second, State<T> second_state, Port second_port,
                                     Cell<T> third, State<T> third_state, Port third_port,
                                     Sec1 sec1 = NoSection{}, Sec2 sec2 = NoSection{}, Sec3 sec3 = NoSection{}) {
    const auto w1 = detail::water(first, first_state, sec1);
    const auto w2 = detail::water(second, second_state, sec2);
    const auto w3 = detail::water(third, third_state, sec3);
    const T s1 = detail::outward_sign<T>(first_port);
    const T s2 = detail::outward_sign<T>(second_port);
    const T s3 = detail::outward_sign<T>(third_port);
    const T k1 = detail::impedance(first, first_state, w1, s1, sec1);
    const T k2 = detail::impedance(second, second_state, w2, s2, sec2);
    const T k3 = detail::impedance(third, third_state, w3, s3, sec3);
    const bool linear = k1 + k2 + k3 > T(0);

    // Solve the sum of outward discharges for a common junction stage. Work
    // relative to the first cell's surface to retain small differences in FP32.
    const T difference2 = (first.bed - second.bed) + (w1.h - w2.h);
    const T difference3 = (first.bed - third.bed) + (w1.h - w3.h);
    const T base1 = s1 * first_state.discharge;
    const T base2 = s2 * second_state.discharge;
    const T base3 = s3 * third_state.discharge;
    const T shift1 = (base1 + base2 + base3 - k2 * difference2 - k3 * difference3) /
                     (linear ? k1 + k2 + k3 : T(1));
    const T shift2 = shift1 + difference2;
    const T shift3 = shift1 + difference3;
    const T out1 = base1 - k1 * shift1;
    const T out2 = w3.h <= detail::dry_depth<T>() ? -out1 : base2 - k2 * shift2;
    const T out3 = -(out1 + out2);
    if (!linear || !detail::admissible(first, w1, k1, shift1, out1, sec1) ||
        !detail::admissible(second, w2, k2, shift2, out2, sec2) ||
        !detail::admissible(third, w3, k3, shift3, out3, sec3)) {
        return detail::pool_junction(first, w1, s1, k1 == T(0) && s1 * w1.u > T(0),
                                     second, w2, s2, k2 == T(0) && s2 * w2.u > T(0),
                                     third, w3, s3, k3 == T(0) && s3 * w3.u > T(0),
                                     sec1, sec2, sec3);
    }
    return {detail::open_port(first, w1, w1.h + shift1, s1 * out1, sec1),
            detail::open_port(second, w2, w2.h + shift2, s2 * out2, sec2),
            detail::open_port(third, w3, w3.h + shift3, s3 * out3, sec3)};
}

namespace detail {

template<class T> struct UpdatedCell {
    State<T> state;
    T h;
};

template<class T, class Sec = NoSection> VENANT_HD inline T manning_coeff(Cell<T> cell, T h, Sec sec = NoSection{}) {
    if (Sec::can_be_tabulated && sec.active()) {
        const auto p = table_hydraulics(sec, h);
        if (p.inviscid || !(p.area > T(0)) || !(p.conveyance > T(0))) {
            return T(0);
        }
        return (gravity<T>() * p.area) / (p.conveyance * p.conveyance);
    }
    const T a_conv = conveyance_area(cell, h);
    if (!(a_conv > T(0))) {
        return T(0);
    }
    const T perimeter = cell.width + T(2) * h * sqrt(T(1) + cell.side_slope * cell.side_slope);
    const T radius = a_conv / perimeter;
    return gravity<T>() * cell.manning * cell.manning / (a_conv * radius * positive_cbrt(radius));
}

// Exact sign-preserving root of Q + alpha * |Q| * Q = rhs for alpha >= 0.
template<class T> VENANT_HD inline T solve_quadratic_drag(T rhs, T alpha) {
    if (rhs == T(0) || alpha <= T(0)) {
        return rhs;
    }
    return (T(2) * rhs) / (T(1) + sqrt(T(1) + T(4) * alpha * fabs(rhs)));
}

template<class T> VENANT_HD inline Dual<T> solve_quadratic_drag(Dual<T> rhs, Dual<T> alpha) {
    if (rhs.v == T(0) || alpha.v <= T(0)) {
        return rhs;
    }
    const T q = solve_quadratic_drag(rhs.v,alpha.v);
    return {q,(rhs.d-alpha.d*fabs(q)*q)/(T(1)+T(2)*alpha.v*fabs(q))};
}

template<class T, class Sec = NoSection> VENANT_HD inline T manning_discharge(Cell<T> cell, T q, T h, T dt, Sec sec = NoSection{}) {
    return solve_quadratic_drag(q, dt * manning_coeff(cell, h, sec));
}

// The fused Metal update needs the new depth for both drag and the next CFL bound.
template<bool KeepDepth, class T, class Sec = NoSection>
VENANT_HD inline UpdatedCell<T> advance_cell(Cell<T> cell, State<T> state, PortFlux<T> left,
                                            PortFlux<T> right, T dt, Sec sec = NoSection{}) {
    const T ratio = dt / cell.dx;
    const T a = state.area + ratio * (left.mass - right.mass);
    T q = state.discharge + ratio * (left.momentum - right.momentum);
    if (a >= T(0) && a <= area(cell, dry_depth<T>(), sec)) {
        // Preserve all mass while removing numerically unsupported dry momentum.
        return {{a, T(0)}, KeepDepth ? depth(cell, a, sec) : T(0)};
    }
    const bool has_drag = has_friction(cell, sec) && q != T(0) && a > T(0);
    const T h = KeepDepth || has_drag ? depth(cell, a, sec) : T(0);
    if (has_drag) {
        q = manning_discharge(cell, q, h, dt, sec);
    }
    return {{a, q}, h};
}

} // namespace detail

template<class T, class Sec = NoSection>
VENANT_HD inline State<T> advance(Cell<T> cell, State<T> state, PortFlux<T> left,
                                 PortFlux<T> right, T dt, Sec sec = NoSection{}) {
    return detail::advance_cell<false>(cell, state, left, right, dt, sec).state;
}

template<class T>
struct StorageHydro {
    T stage;
    T area; // Surface area dV/dz > 0 (m^2).
};

template<class T, class SamplePtr>
VENANT_HD inline StorageHydro<T> storage_stage_and_area(
        Index first_sample, Index sample_count, T volume, SamplePtr samples) {
    const Index lo0 = first_sample;
    const Index hi0 = lo0 + sample_count - 1;
    const T v = detail::larger(T(0), volume);
    if (v <= T(0)) {
        const T dz = T(samples[lo0 + 1].time) - T(samples[lo0].time);
        const T dv = T(samples[lo0 + 1].value) - T(samples[lo0].value);
        return {T(samples[lo0].time), dv / dz};
    }
    if (v >= T(samples[hi0].value)) {
        const T dz = T(samples[hi0].time) - T(samples[hi0 - 1].time);
        const T dv = T(samples[hi0].value) - T(samples[hi0 - 1].value);
        const T surf = dv / dz;
        return {T(samples[hi0].time) + (v - T(samples[hi0].value)) / surf, surf};
    }
    Index lo = lo0;
    Index hi = hi0;
    while (hi - lo > 1) {
        const Index mid = lo + (hi - lo) / 2;
        if (v < T(samples[mid].value)) hi = mid;
        else lo = mid;
    }
    const T za = T(samples[lo].time);
    const T va = T(samples[lo].value);
    const T zb = T(samples[hi].time);
    const T vb = T(samples[hi].value);
    const T surf = (vb - va) / (zb - za);
    return {za + (v - va) / surf, surf};
}

template<class T, class Sec = NoSection>
VENANT_HD inline T river_cell_surface_area(Cell<T> cell, T h, Sec sec = NoSection{}) {
    T top_w;
    if (Sec::can_be_tabulated && sec.active()) {
        top_w = detail::table_top_width(sec, h);
    } else {
        const T over = detail::larger(T(0), h - cell.storage_depth);
        top_w = cell.width + T(2) * (cell.side_slope * h + cell.storage_slope * over);
    }
    return detail::larger(T(1e-6), top_w * cell.dx);
}

namespace detail {

template<class T>
VENANT_HD inline T storage_link_raw_discharge(
        Index law, T crest, T width, T discharge_coeff,
        T aux0, T aux1, T aux2, T aux3,
        T za, T zb, T time) {
    const T h_dry = dry_depth<T>();
    const T sqrt2g = sqrt(T(2) * gravity<T>());

    if (law == storage_law_weir) {
        return villemonte_weir(larger(T(0), za - crest), larger(T(0), zb - crest), width, discharge_coeff);
    }
    if (law == storage_law_breach) {
        const T z_final = aux0;
        const T w_final = aux1;
        const T t_start = aux2;
        const T t_dur = aux3;
        T frac = T(0);
        if (t_dur > T(0)) {
            frac = smoothstep01((time - t_start) / t_dur);
        } else if (time >= t_start) {
            frac = T(1);
        }
        const T z_eff = crest + frac * (z_final - crest);
        const T w_eff = larger(T(0), width + frac * (w_final - width));
        if (!(w_eff > T(0))) return T(0);
        return villemonte_weir(larger(T(0), za - z_eff), larger(T(0), zb - z_eff), w_eff, discharge_coeff);
    }
    if (law == storage_law_orifice) {
        const T opening = larger(T(0), aux0);
        const T h1 = larger(T(0), za - crest);
        const T h2 = larger(T(0), zb - crest);
        const T hu = larger(h1, h2);
        if (!(hu > h_dry) || !(opening > h_dry)) return T(0);
        const T q_weir = villemonte_weir(h1, h2, width, discharge_coeff);
        if (!(hu > opening)) return q_weir;
        const T w_orif = smoothstep01((hu / opening - T(1)) * T(4));
        const T dh_signed = (h1 >= h2)
            ? (h1 - h2 * smoothstep01(h2 / opening))
            : -(h2 - h1 * smoothstep01(h1 / opening));
        const T eps_h = T(0.01) * larger(hu, T(0.05));
        const T q_orif = discharge_coeff * width * opening * sqrt2g * ssqrt_reg(dh_signed, eps_h);
        return (T(1) - w_orif) * q_weir + w_orif * q_orif;
    }
    if (law == storage_law_culvert) {
#ifdef __METAL_VERSION__
        device
#endif
        const BoundarySample<T>* no_samples = nullptr;
        return structure_raw_discharge(
            culvert_structure, 0, crest, width, discharge_coeff, aux0,
            aux1, aux2, T(1), aux3, crest, za, zb, 0, 0, no_samples);
    }
    return T(0);
}

} // namespace detail

// The discharge a gauge reports: the mass flux linear between its cell's left and right faces,
// exact at either face (position 0 or 1).
template<class T>
VENANT_HD inline T gauge_discharge(T left, T right, T position) {
    return (T(1) - position) * left + position * right;
}

template<class T>
VENANT_HD inline T storage_link_discharge(
        StorageLink<T> link,
        T za, T surf_a, T avail_a,
        T zb, T surf_b, T avail_b,
        T time, T dt) {
    const T q_raw = detail::storage_link_raw_discharge(
        link.law, link.crest, link.width, link.discharge_coeff,
        link.aux0, link.aux1, link.aux2, link.aux3, za, zb, time);
    if (q_raw == T(0) || !(dt > T(0))) return T(0);
    const T inv_dt = T(1) / dt;
    const T denom_surf = surf_a + surf_b;
    const T q_eq = denom_surf > T(0)
        ? T(0.5) * inv_dt * (surf_a * surf_b / denom_surf) * detail::fabs(za - zb)
        : detail::fabs(q_raw);
    if (q_raw > T(0)) {
        const T deg_a = T(link.src_deg > 0 ? link.src_deg : 1);
        const T q_don = T(0.45) * detail::larger(T(0), avail_a) * inv_dt / deg_a;
        return detail::smaller(q_raw, detail::smaller(q_eq, q_don));
    }
    const T deg_b = T(link.tgt_deg > 0 ? link.tgt_deg : 1);
    const T q_don = T(0.45) * detail::larger(T(0), avail_b) * inv_dt / deg_b;
    return -detail::smaller(-q_raw, detail::smaller(q_eq, q_don));
}

} // namespace venant
