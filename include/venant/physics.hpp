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

template<class T> VENANT_HD inline T conveyance_area(Cell<T> cell, T h) {
    return h * (cell.width + cell.side_slope * h);
}

template<class T> VENANT_HD inline T area(Cell<T> cell, T h) {
    const T over = detail::larger(T(0), h - cell.storage_depth);
    return conveyance_area(cell, h) + cell.storage_slope * over * over;
}

template<class T> VENANT_HD inline T depth(Cell<T> cell, T a) {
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

template<class T> VENANT_HD inline Water<T> water(Cell<T> cell, T h, State<T> state) {
    return {h, h > dry_depth<T>() ? state.discharge / conveyance_area(cell, h) : T(0)};
}

template<class T> VENANT_HD inline Water<T> water(Cell<T> cell, State<T> state) {
    return water(cell, depth(cell, state.area), state);
}

template<class T> VENANT_HD inline T rate_speed(Cell<T> cell, Water<T> w) {
    const T absu = fabs(w.u);
    const T c_bound = sqrt(gravity<T>() * w.h);
    return absu + (cell.storage_slope > T(0) ? larger(c_bound, absu) : c_bound);
}

template<class T> VENANT_HD inline T rate(Cell<T> cell, Water<T> w) {
    // The face is no deeper than either reconstructed cell. max(sqrt(g*h), |u|)
    // bounds the compound-section wave speed for both subcritical and supercritical flow.
    return rate_speed(cell, w) / cell.cfl_dx;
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

template<class T>
VENANT_HD inline InterfaceFlux<T> reconstructed_flux(Cell<T> left, Water<T> wl,
                                                    Cell<T> right, Water<T> wr) {
    const T bed_step = right.bed - left.bed;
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
                    const T ql = wl.u * al;
                    const T qr = wr.u * ar;
                    const T u = T(0.5) * (wl.u + wr.u);
                    const T ga = T(0.5) * gravity<T>() * (al + ar);
                    const T dq = qr - ql;
                    const T dh = bed_step + (wr.h - wl.h) + u * (wr.u - wl.u) / gravity<T>();
                    const T df = u * dq + ga * dh;
                    const T da = (ga * dh - u * dq) / (T(0.5) * (cl2 + cr2) - u * u);
                    const T sl = smaller(wl.u - cl, wr.u - cr);
                    const T sr = larger(wl.u + cl, wr.u + cr);
                    const T inv = T(1) / (sr - sl);
                    const T mass = ql + sl * inv * (sr * da - dq);
                    bern_flux = {mass, ql * wl.u + sl * inv * (sr * dq - df),
                                 qr * wr.u - sr * inv * (df - sl * dq)};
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

template<class T> VENANT_HD inline T impedance(Cell<T> cell, State<T>, Water<T> w, T sign) {
    if (!(w.h > dry_depth<T>())) {
        return T(0);
    }
    const T a_conv = conveyance_area(cell, w.h);
    const T b_conv = cell.width + T(2) * cell.side_slope * w.h;
    const T b_dead = T(2) * cell.storage_slope * larger(T(0), w.h - cell.storage_depth);
    const T b_total = b_conv + b_dead;
    const T c_eff = sqrt((gravity<T>() * a_conv + w.u * w.u * b_dead) / b_total);
    // One incoming and one outgoing characteristic are required at open ports.
    return fabs(w.u) < c_eff ? b_total * (c_eff - sign * w.u) : T(0);
}

template<class T> VENANT_HD inline PortFlux<T> open_port(Cell<T> cell, Water<T> w, T h, T q) {
    if (!(h > dry_depth<T>())) {
        return {T(0), T(0)};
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

} // namespace detail

template<class T> VENANT_HD inline T cfl_rate(Cell<T> cell, State<T> state) {
    return detail::rate(cell, detail::water(cell, state));
}

template<class T>
VENANT_HD inline InterfaceFlux<T> interior_flux(Cell<T> left, State<T> left_state,
                                               Cell<T> right, State<T> right_state) {
    return detail::reconstructed_flux(left, detail::water(left, left_state),
                                      right, detail::water(right, right_state));
}

template<class T>
VENANT_HD inline PortFlux<T> boundary_flux(Cell<T> cell, State<T> state, Port port,
                                 Boundary<T> boundary, T time,
#ifdef __METAL_VERSION__
                                 device
#endif
                                 const BoundarySample<T>* samples) {
    const auto w = detail::water(cell, state);
    const T sign = detail::outward_sign<T>(port);
    if (boundary.kind == wall_boundary) {
        // The homogeneous flux with a mirror state gives zero mass flow.
        const T a_conv = conveyance_area(cell, w.h);
        const T q = w.u * a_conv;
        const T speed = detail::fabs(w.u) +
                        (w.h > detail::dry_depth<T>()
                             ? detail::wave_speed(a_conv, cell.width, cell.side_slope,
                                                  cell.storage_depth, cell.storage_slope, w.h, w.u)
                             : T(0));
        return {T(0), q * (w.u + sign * speed)};
    }

    const T k = detail::impedance(cell, state, w, sign);
    const T prescribed = detail::forcing(boundary, time, samples);
    const bool wet = w.h > detail::dry_depth<T>();
    if (k == T(0) && wet && sign * w.u > T(0)) {
        // Both characteristics leave the domain.
        return {state.discharge, state.discharge * w.u};
    }
    if (boundary.kind == stage_boundary) {
        const T h = detail::larger(T(0), prescribed - cell.bed);
        if (k > T(0) && h > detail::dry_depth<T>()) {
            const T q = state.discharge - sign * k * (h - w.h);
            if (detail::fabs(q) <= conveyance_area(cell, h) * detail::sqrt(detail::gravity<T>() * h))
                return detail::open_port(cell, w, h, q);
        }
        // Orient the Riemann problem outwards. A dry sill allows free
        // drainage and a rising exterior pool can wet an empty reach.
        const auto f = detail::reconstructed_flux(cell, detail::Water<T>{w.h, sign * w.u},
                                                  cell, detail::Water<T>{h, T(0)});
        return {sign * f.mass, f.left_momentum};
    }
    if (k > T(0)) {
        const T h = w.h + sign * (state.discharge - prescribed) / k;
        if (h > detail::dry_depth<T>() && h < T(2) * w.h &&
            detail::fabs(prescribed) <= conveyance_area(cell, h) * detail::sqrt(detail::gravity<T>() * h))
            return detail::open_port(cell, w, h, prescribed);
    }
    if (sign * prescribed >= T(0)) {
        if (!wet) return {T(0), T(0)};
        const T capacity = conveyance_area(cell, w.h) * detail::sqrt(detail::gravity<T>() * w.h);
        const T q = sign * detail::smaller(sign * prescribed, capacity);
        return {q, q * w.u};
    }
    const T hc = detail::positive_cbrt(prescribed * prescribed /
                                      (detail::gravity<T>() * cell.width * cell.width));
    const T h = detail::larger(w.h, detail::larger(hc, T(10) * detail::dry_depth<T>()));
    return detail::open_port(cell, w, h, prescribed);
}

namespace detail {

template<class T> VENANT_HD inline bool admissible(Cell<T> c, Water<T> w, T k, T shift, T out) {
    const T h = w.h + shift;
    if (w.h <= dry_depth<T>()) return h <= dry_depth<T>();
    if (k <= T(0) || h <= dry_depth<T>()) return false;
    const T a = conveyance_area(c, h);
    return out * out < gravity<T>() * a * a * a / (c.width + T(2) * c.side_slope * h);
}

// HLL flux in coordinates directed into a common pool. A
// supercritical donor is independent of downstream stage.
template<class T> VENANT_HD inline PortFlux<T> pool_flux(Cell<T> cell, Water<T> w,
                                                         T sign, T stage, bool lock) {
    if (lock) {
        const T q = conveyance_area(cell, w.h) * w.u;
        return {q, q * w.u};
    }
    const T h = larger(T(0), stage - cell.bed);
    // Extrapolate the reach velocity to avoid adding
    // an artificial momentum sink when the surfaces already match.
    const auto f = reconstructed_flux(cell, Water<T>{w.h, sign * w.u}, cell, Water<T>{h, sign * w.u});
    return {sign * f.mass, f.left_momentum};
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

template<class S> VENANT_HD inline PoolRoot<S> solve_pool_primal(
        Cell<S> a, Water<S> wa, S sa, bool la, Cell<S> b, Water<S> wb, S sb, bool lb,
        Cell<S> c, Water<S> wc, S sc, bool lc) {
    S lo = smaller(a.bed, smaller(b.bed, c.bed));
    S hi = larger(a.bed + wa.h, larger(b.bed + wb.h, c.bed + wc.h)) + S(1);
    PortFlux<S> fa{}, fb{}, fc{};
    S z = hi;
    bool bracketed = false;
    for (int i = 0; i < 36; ++i) {
        z = bracketed ? (lo + hi) * S(0.5) : hi;
        fa = pool_flux(a, wa, sa, z, la);
        fb = pool_flux(b, wb, sb, z, lb);
        fc = pool_flux(c, wc, sc, z, lc);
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

template<class T, bool Active> struct PoolJunctionImpl {
    VENANT_HD static inline JunctionFlux<T> run(
            Cell<T> a, Water<T> wa, T sa, bool la, Cell<T> b, Water<T> wb, T sb, bool lb,
            Cell<T> c, Water<T> wc, T sc, bool lc) {
        const auto root = solve_pool_primal(a, wa, sa, la, b, wb, sb, lb, c, wc, sc, lc);
        return finish_pool_junction(root.fa, sa, la, root.fb, sb, lb, root.fc, sc, lc);
    }
};

template<class T> struct PoolJunctionImpl<T, true> {
    VENANT_HD static inline JunctionFlux<T> run(
            Cell<T> a, Water<T> wa, T sa, bool la, Cell<T> b, Water<T> wb, T sb, bool lb,
            Cell<T> c, Water<T> wc, T sc, bool lc) {
        using S = typename AdTraits<T>::scalar;
        const auto pa = primal_cell(a), pb = primal_cell(b), pc = primal_cell(c);
        const auto pwa = primal_water(wa), pwb = primal_water(wb), pwc = primal_water(wc);
        const S psa = AdTraits<T>::value(sa), psb = AdTraits<T>::value(sb), psc = AdTraits<T>::value(sc);
        const S z_star = solve_pool_primal(pa, pwa, psa, la, pb, pwb, psb, lb, pc, pwc, psc, lc).z;
        // Differentiate the implicit stage z* with one IFT step rather than through bisection.
        const T res_p = sa * pool_flux(a, wa, sa, T(z_star), la).mass +
                        sb * pool_flux(b, wb, sb, T(z_star), lb).mass +
                        sc * pool_flux(c, wc, sc, T(z_star), lc).mass;
        const Dual<S> z_dual{z_star, S(1)};
        const S da_dz =
            psa * pool_flux(const_dual_cell(pa), const_dual_water(pwa), Dual<S>(psa), z_dual, la).mass.d;
        const S db_dz =
            psb * pool_flux(const_dual_cell(pb), const_dual_water(pwb), Dual<S>(psb), z_dual, lb).mass.d;
        const S dc_dz =
            psc * pool_flux(const_dual_cell(pc), const_dual_water(pwc), Dual<S>(psc), z_dual, lc).mass.d;
        const S dR_dz = da_dz + db_dz + dc_dz;
        const S denom_scale = fabs(da_dz) + fabs(db_dz) + fabs(dc_dz);
        const S cond_tol = sizeof(S) == 4 ? S(1e-5) : S(1e-12);
        const S safe_dR_dz = fabs(dR_dz) > cond_tol * larger(S(1), denom_scale) ? dR_dz : S(0);
        const T z = AdTraits<T>::implicit_root(z_star, res_p, safe_dR_dz);
        const auto fa = pool_flux(a, wa, sa, z, la);
        const auto fb = pool_flux(b, wb, sb, z, lb);
        const auto fc = pool_flux(c, wc, sc, z, lc);
        return finish_pool_junction(fa, sa, la, fb, sb, lb, fc, sc, lc);
    }
};

template<class T> VENANT_HD inline JunctionFlux<T> pool_junction(
        Cell<T> a, Water<T> wa, T sa, bool la, Cell<T> b, Water<T> wb, T sb, bool lb,
        Cell<T> c, Water<T> wc, T sc, bool lc) {
    // A fully incident junction must back up, so release the locks in this case.
    if (la && lb && lc) la = lb = lc = false;
    return PoolJunctionImpl<T, AdTraits<T>::active != 0>::run(a, wa, sa, la, b, wb, sb, lb, c, wc, sc, lc);
}

} // namespace detail

template<class T>
VENANT_HD inline JunctionFlux<T> junction_flux(Cell<T> first, State<T> first_state, Port first_port,
                                     Cell<T> second, State<T> second_state, Port second_port,
                                     Cell<T> third, State<T> third_state, Port third_port) {
    const auto w1 = detail::water(first, first_state);
    const auto w2 = detail::water(second, second_state);
    const auto w3 = detail::water(third, third_state);
    const T s1 = detail::outward_sign<T>(first_port);
    const T s2 = detail::outward_sign<T>(second_port);
    const T s3 = detail::outward_sign<T>(third_port);
    const T k1 = detail::impedance(first, first_state, w1, s1);
    const T k2 = detail::impedance(second, second_state, w2, s2);
    const T k3 = detail::impedance(third, third_state, w3, s3);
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
    if (!linear || !detail::admissible(first, w1, k1, shift1, out1) ||
        !detail::admissible(second, w2, k2, shift2, out2) ||
        !detail::admissible(third, w3, k3, shift3, out3)) {
        return detail::pool_junction(first, w1, s1, k1 == T(0) && s1 * w1.u > T(0),
                                     second, w2, s2, k2 == T(0) && s2 * w2.u > T(0),
                                     third, w3, s3, k3 == T(0) && s3 * w3.u > T(0));
    }
    return {detail::open_port(first, w1, w1.h + shift1, s1 * out1),
            detail::open_port(second, w2, w2.h + shift2, s2 * out2),
            detail::open_port(third, w3, w3.h + shift3, s3 * out3)};
}

namespace detail {

template<class T> struct UpdatedCell {
    State<T> state;
    T h;
};

template<class T> VENANT_HD inline T manning_coeff(Cell<T> cell, T h) {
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

template<class T> VENANT_HD inline T manning_discharge(Cell<T> cell, T q, T h, T dt) {
    return solve_quadratic_drag(q, dt * manning_coeff(cell, h));
}

// The fused Metal update needs the new depth for both drag and the next CFL bound.
template<bool KeepDepth, class T>
VENANT_HD inline UpdatedCell<T> advance_cell(Cell<T> cell, State<T> state, PortFlux<T> left,
                                            PortFlux<T> right, T dt) {
    const T ratio = dt / cell.dx;
    const T a = state.area + ratio * (left.mass - right.mass);
    T q = state.discharge + ratio * (left.momentum - right.momentum);
    if (a >= T(0) && a <= area(cell, dry_depth<T>())) {
        // Preserve all mass while removing numerically unsupported dry momentum.
        return {{a, T(0)}, KeepDepth ? depth(cell, a) : T(0)};
    }
    const bool has_drag = cell.manning != T(0) && q != T(0) && a > T(0);
    const T h = KeepDepth || has_drag ? depth(cell, a) : T(0);
    if (has_drag) {
        q = manning_discharge(cell, q, h, dt);
    }
    return {{a, q}, h};
}

} // namespace detail

template<class T>
VENANT_HD inline State<T> advance(Cell<T> cell, State<T> state, PortFlux<T> left,
                                 PortFlux<T> right, T dt) {
    return detail::advance_cell<false>(cell, state, left, right, dt).state;
}

} // namespace venant
