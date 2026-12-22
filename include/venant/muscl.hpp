#pragma once

#include "venant/physics.hpp"

namespace venant {

template<class T> VENANT_HD inline bool valid_state(State<T> state) {
    return state.area >= T(0) && detail::isfinite_val(state.area) &&
           detail::isfinite_val(state.discharge);
}

template<class T>
struct RKCarry {
    T delta_area;
    T q_part;
    T theta;
};

template<class T>
struct IMEXStage1 {
    T q1;
    T q_part;
    T theta;
};

template<class T, class Sec = NoSection>
VENANT_HD inline IMEXStage1<T> imex_stage1(Cell<T> cell, State<T> u0, T a1, T dq1, T dt, Sec sec = NoSection{}) {
    const T dry_a = area(cell, detail::dry_depth<T>(), sec);
    if (a1 <= dry_a) {
        return {T(0), T(0.5) * u0.discharge, T(0.5)};
    }
    const T q1_exp = u0.discharge + dq1;
    if (!detail::has_friction(cell, sec)) {
        return {q1_exp, u0.discharge + T(0.5) * dq1, T(0.5)};
    }
    T theta = T(1);
    T d0 = T(0);
    T c_stage1 = T(0);
    if (u0.area > dry_a) {
        theta = T(0.5);
        const T h0 = depth(cell, u0.area, sec);
        c_stage1 = detail::manning_coeff(cell, h0, sec);
        if (u0.discharge != T(0)) {
            const T abs_q0 = detail::fabs(u0.discharge);
            const T xi = dt * c_stage1 * abs_q0;
            theta = T(0.5) + T(0.5) * (xi * xi) / (T(1) + xi * xi);
            d0 = c_stage1 * abs_q0 * u0.discharge;
        }
    } else if (q1_exp != T(0)) {
        const T h1 = depth(cell, a1, sec);
        c_stage1 = detail::manning_coeff(cell, h1, sec);
    }
    const T q1 = q1_exp == T(0) ? T(0) : detail::solve_quadratic_drag(q1_exp, dt * c_stage1);
    const T q_part = u0.discharge + T(0.5) * dq1 - (T(1) - theta) * dt * d0;
    return {q1, q_part, theta};
}

template<bool KeepDepth, class T, class Sec = NoSection>
VENANT_HD inline detail::UpdatedCell<T> imex_stage2(Cell<T> cell, State<T> u0,
                                          T q_part, T theta,
                                          T a2, T euler_area, T dq2, T dt,
                                          Sec sec = NoSection{}) {
    const T dry_a = area(cell, detail::dry_depth<T>(), sec);
    if (a2 <= dry_a) {
        return {{a2, T(0)}, KeepDepth ? depth(cell, a2, sec) : T(0)};
    }
    const bool has_drag = detail::has_friction(cell, sec);
    const T h2 = (KeepDepth || has_drag) ? depth(cell, a2, sec) : T(0);
    if (!has_drag) {
        const T q2 = euler_area <= dry_a ? T(0.5) * u0.discharge : (q_part + T(0.5) * dq2);
        return {{a2, q2}, h2};
    }
    const T c2 = detail::manning_coeff(cell, h2, sec);
    if (euler_area <= dry_a) {
        const T q2 = detail::solve_quadratic_drag(T(0.5) * u0.discharge, T(0.5) * dt * c2);
        return {{a2, q2}, h2};
    }
    const T rhs = q_part + T(0.5) * dq2;
    const T q2 = detail::solve_quadratic_drag(rhs, theta * dt * c2);
    return {{a2, q2}, h2};
}

template<class T>
VENANT_HD inline T limited_slope(T from_left, T to_right, T left_dx, T right_dx) {
    if (left_dx == T(0)) {
        return right_dx == T(0) ? T(0) : to_right / right_dx;
    }
    if (right_dx == T(0)) {
        return from_left / left_dx;
    }
    const T left = from_left / left_dx;
    const T right = to_right / right_dx;
    const T centered = (from_left + to_right) / (left_dx + right_dx);
    if (left > T(0) && right > T(0)) {
        return detail::smaller(centered, T(2) * detail::smaller(left, right));
    }
    if (left < T(0) && right < T(0)) {
        return detail::larger(centered, T(2) * detail::larger(left, right));
    }
    return T(0);
}

// At a plateau-to-slope kink use the Clarke midpoint subgradient, matching CPU ad::Var.
template<class T>
VENANT_HD inline tangent::Dual<T> limited_slope(
        tangent::Dual<T> a, tangent::Dual<T> b, tangent::Dual<T> dxl, tangent::Dual<T> dxr) {
    using D = tangent::Dual<T>;
    if (dxl.v == T(0)) return dxr.v == T(0) ? D{} : b / dxr;
    if (dxr.v == T(0)) return a / dxl;
    const T tol = sizeof(T) == 4 ? T(5e-7) : T(1e-13);
    const T scale = detail::larger(detail::fabs(a.v), detail::fabs(b.v));
    const bool flat_l = detail::fabs(a.v) <= tol * scale;
    const bool flat_r = detail::fabs(b.v) <= tol * scale;
    if (flat_l != flat_r) {
        const T val = limited_slope(a.v, b.v, dxl.v, dxr.v);
        return flat_l ? D{val, a.d / dxl.v} : D{val, b.d / dxr.v};
    }
    if (flat_l || a.v * b.v <= T(0)) return D{limited_slope(a.v, b.v, dxl.v, dxr.v)};
    const D centered = (a + b) / (dxl + dxr);
    return a.v > T(0) ? detail::smaller(centered, D(T(2)) * detail::smaller(a / dxl, b / dxr))
                      : detail::larger(centered, D(T(2)) * detail::larger(a / dxl, b / dxr));
}

// Globally C1-smooth Sweby-TVD slope limiter: clips opposite-sign extrema to
// zero with quadratic tangency across l = 0 and r = 0 while preserving 2nd-order
// smooth accuracy. A precision-scaled floor suppresses roundoff-noise tangents
// on flat states, and rescaling by s avoids FP32 4th/5th-power underflow/overflow.
template<class T>
VENANT_HD inline T hydraulic_slope(T a, T b, T dl, T dr, T scale) {
    if (dl == T(0) || dr == T(0)) return limited_slope(a, b, dl, dr);
    const T l = a / dl, r = b / dr;
    if (l * r <= T(0)) return T(0);
    using S = typename detail::AdTraits<T>::scalar;
    const T floor_coeff = sizeof(S) == 4 ? T(1e-5) : T(1e-11);
    const T eps = floor_coeff * scale / (dl + dr);
    const S s = detail::larger(
        detail::larger(detail::fabs(detail::AdTraits<T>::value(l)),
                       detail::fabs(detail::AdTraits<T>::value(r))),
        detail::AdTraits<T>::value(eps));
    if (!(s > S(0))) return T(0);
    const T inv_s = T(1) / T(s);
    const T ln = l * inv_s, rn = r * inv_s, en = eps * inv_s;
    const T t = (ln * rn) / (ln * ln + rn * rn + en * en);
    return T(2) * (t * t) * (l + r);
}

template<class T> struct Slopes {
    T bed;
    T width;
    T side_slope;
    T stage;
    T velocity;
};

template<class T, class Sec = NoSection>
VENANT_HD inline ReconstructedFace<T> extrapolate(Cell<T> cell, detail::Water<T> water,
                                        Slopes<T> slopes, T offset, Sec sec = NoSection{}) {
    const T bed = cell.bed + slopes.bed * offset;
    const T equilibrium_depth = detail::larger(T(0), water.h - (bed - cell.bed));
    const T h = water.h - (bed - cell.bed) + slopes.stage * offset;
    if (Sec::can_be_tabulated && sec.active()) {
        const T delta_p = detail::gravity<T>() * detail::table_delta_i1_over_g(sec, equilibrium_depth, h);
        return {bed, cell.width, cell.side_slope, h, water.u + slopes.velocity * offset, delta_p,
                cell.storage_depth, cell.storage_slope};
    }
    const T width = cell.width + slopes.width * offset;
    const T side = cell.side_slope + slopes.side_slope * offset;
    // Factored difference of pressure integrals at the reconstructed stage and
    // at the center stage, evaluated with the same side geometry.
    const T delta_p = detail::gravity<T>() * (h - equilibrium_depth) *
        (T(0.5) * width * (h + equilibrium_depth) +
         (side / T(3)) * (h * h + h * equilibrium_depth + equilibrium_depth * equilibrium_depth));
    return {bed, width, side, h, water.u + slopes.velocity * offset, delta_p,
            cell.storage_depth, cell.storage_slope};
}

template<class T, class Sec = NoSection>
VENANT_HD inline bool safe_face(ReconstructedFace<T> face, detail::Water<T> center,
                               T max_velocity_change, Sec sec = NoSection{}) {
    const bool shape_ok = (Sec::can_be_tabulated && sec.active()) ||
        (face.width > T(0) && face.side_slope >= T(0) &&
         face.storage_depth >= T(0) && face.storage_slope >= T(0));
    return shape_ok &&
        face.depth > detail::dry_depth<T>() && face.depth <= T(2) * center.h &&
        detail::fabs(face.velocity - center.u) <= max_velocity_change &&
        detail::isfinite_val(face.pressure_correction);
}

template<class T> VENANT_HD inline Cell<T> face_geometry(ReconstructedFace<T> face, T manning = T(0)) {
    return {face.bed, face.width, face.side_slope, T(0), manning, T(0),
            face.storage_depth, face.storage_slope};
}

template<class T, class Sec = NoSection> VENANT_HD inline State<T> face_state(ReconstructedFace<T> face, Sec sec = NoSection{}) {
    const auto geom = face_geometry(face);
    const T a_total = area(geom, face.depth, sec);
    const T a_conv = conveyance_area(geom, face.depth, sec);
    return {a_total, a_conv * face.velocity};
}

// A reach-end cell has a port on one side and a cell on the other.
VENANT_HD inline bool reach_end(Links link) {
    return ((link.left & port_bit) == 0) != ((link.right & port_bit) == 0);
}

// The only neighbour of a reach-end cell.
VENANT_HD inline Index lone_neighbour(Links link) {
    return (link.left & port_bit) == 0 ? link.left : link.right;
}

// The cell beyond the only neighbour of a reach-end cell, given that neighbour's links; a port
// index (port_bit set) when the neighbour has a port on its far side (two cells between two ports).
VENANT_HD inline Index far_cell(Links link, Links neighbour) {
    return (link.left & port_bit) == 0 ? neighbour.left : neighbour.right;
}

// `has_left` and `has_right` say which sides of the cell are cells. A reach-end cell whose only
// neighbour has a cell beyond it (`has_far`) carries that far cell, and its water, in the slot of
// its port side; any other missing side holds the cell itself.
template<class T, class Sec = NoSection>
VENANT_HD inline CellReconstruction<T> reconstruct_water(Cell<T> cell, State<T> state,
                                              bool has_left, Cell<T> left, State<T>,
                                              bool has_right, Cell<T> right, State<T>,
                                              detail::Water<T> water, detail::Water<T> wl, detail::Water<T> wr,
                                              bool has_far, Sec sec = NoSection{}) {
    const ReconstructedFace<T> center{cell.bed, cell.width, cell.side_slope,
                                      water.h, water.u, T(0),
                                      cell.storage_depth, cell.storage_slope};
    const T wet_limit = T(10) * detail::dry_depth<T>();
    if (detail::smaller(water.h, detail::smaller(wl.h, wr.h)) <= wet_limit) {
        return {center, center};
    }
    const T dxl = has_left ? T(0.5) * (left.dx + cell.dx) : T(0);
    const T dxr = has_right ? T(0.5) * (right.dx + cell.dx) : T(0);
    const bool tab = Sec::can_be_tabulated && sec.active();
    Slopes<T> slopes;
    if (!has_far) {
        const T bed_left = cell.bed - left.bed;
        const T bed_right = right.bed - cell.bed;
        slopes = Slopes<T>{
            limited_slope(bed_left, bed_right, dxl, dxr),
            tab ? T(0) : limited_slope(cell.width - left.width, right.width - cell.width, dxl, dxr),
            tab ? T(0) : limited_slope(cell.side_slope - left.side_slope,
                                       right.side_slope - cell.side_slope, dxl, dxr),
            hydraulic_slope(bed_left + (water.h - wl.h), bed_right + (wr.h - water.h),
                            dxl, dxr, water.h),
            hydraulic_slope(water.u - wl.u, wr.u - water.u, dxl, dxr,
                            detail::sqrt(detail::gravity<T>() * water.h)),
        };
    } else if (has_left) {
        // A reach-end cell's own difference is one-sided, which no limiter can check: across a
        // change of section it would extrapolate area and velocity separately to the port face.
        // It takes the limited slopes of its only neighbour instead: the formulas above, centred
        // on that neighbour, with the far cell in the slot of the port side. Here the neighbour
        // is `left` and the far cell is in `right`. (Without a far cell, two cells between two
        // ports, it keeps the one-sided slopes above.) The formulas are written out for each
        // case so that interior cells run the code they ran before; a shared helper was not
        // inlined on the CPU and cost interior cells about 10% in instructions.
        const T dxf = T(0.5) * (right.dx + left.dx);
        const T bed_lo = left.bed - right.bed;
        const T bed_hi = cell.bed - left.bed;
        slopes = Slopes<T>{
            limited_slope(bed_lo, bed_hi, dxf, dxl),
            tab ? T(0) : limited_slope(left.width - right.width, cell.width - left.width, dxf, dxl),
            tab ? T(0) : limited_slope(left.side_slope - right.side_slope,
                                       cell.side_slope - left.side_slope, dxf, dxl),
            hydraulic_slope(bed_lo + (wl.h - wr.h), bed_hi + (water.h - wl.h), dxf, dxl, wl.h),
            hydraulic_slope(wl.u - wr.u, water.u - wl.u, dxf, dxl,
                            detail::sqrt(detail::gravity<T>() * wl.h)),
        };
    } else {
        // As above, with the neighbour in `right` and the far cell in `left`.
        const T dxf = T(0.5) * (left.dx + right.dx);
        const T bed_lo = right.bed - cell.bed;
        const T bed_hi = left.bed - right.bed;
        slopes = Slopes<T>{
            limited_slope(bed_lo, bed_hi, dxr, dxf),
            tab ? T(0) : limited_slope(right.width - cell.width, left.width - right.width, dxr, dxf),
            tab ? T(0) : limited_slope(right.side_slope - cell.side_slope,
                                       left.side_slope - right.side_slope, dxr, dxf),
            hydraulic_slope(bed_lo + (wr.h - water.h), bed_hi + (wl.h - wr.h), dxr, dxf, wr.h),
            hydraulic_slope(wr.u - water.u, wl.u - wr.u, dxr, dxf,
                            detail::sqrt(detail::gravity<T>() * wr.h)),
        };
    }
    const auto fl = extrapolate(cell, water, slopes, -T(0.5) * cell.dx, sec);
    const auto fr = extrapolate(cell, water, slopes, T(0.5) * cell.dx, sec);
    // Bound the area available for Rusanov transport and the reconstructed wave
    // speed relative to the cell-center CFL estimate. Use a robust low-order
    // state for abrupt sections, wetting fronts and under-resolved end slopes.
    const T g = detail::gravity<T>();
    const T max_du = T(0.5) * detail::sqrt(g * water.h);
    const T al = face_state(fl, sec).area;
    const T ar = face_state(fr, sec).area;
    const T center_speed = detail::rate_speed(cell, water, sec);
    const T left_speed = detail::rate_speed(face_geometry(fl), {fl.depth, fl.velocity}, sec);
    const T right_speed = detail::rate_speed(face_geometry(fr), {fr.depth, fr.velocity}, sec);
    const T face_speed = detail::larger(left_speed, right_speed);
    if (!safe_face(fl, water, max_du, sec) || !safe_face(fr, water, max_du, sec) ||
        (al + ar) * face_speed > T(2.15) * state.area * center_speed) {
        return {center, center};
    }
    return {fl, fr};
}

// As reconstruct_water; a reach-end cell's far cell, with its state and section, is in the slot
// of its port side.
template<class T, class Sec = NoSection, class SecL = NoSection, class SecR = NoSection>
VENANT_HD inline CellReconstruction<T> reconstruct_cell(Cell<T> cell, State<T> state,
                                              bool has_left, Cell<T> left, State<T> left_state,
                                              bool has_right, Cell<T> right, State<T> right_state,
                                              bool has_far,
                                              Sec sec = NoSection{}, SecL sec_l = NoSection{}, SecR sec_r = NoSection{}) {
    const auto water = detail::water(cell, state, sec);
    const auto wl = has_left || has_far ? detail::water(left, left_state, sec_l) : water;
    const auto wr = has_right || has_far ? detail::water(right, right_state, sec_r) : water;
    return reconstruct_water(cell, state, has_left, left, left_state, has_right, right, right_state,
                             water, wl, wr, has_far, sec);
}

template<class T, class SecL = NoSection, class SecR = NoSection>
VENANT_HD inline InterfaceFlux<T> muscl_flux(ReconstructedFace<T> left, ReconstructedFace<T> right,
                                             SecL sec_l = NoSection{}, SecR sec_r = NoSection{}) {
    auto flux = detail::reconstructed_flux(
        face_geometry(left), detail::Water<T>{left.depth, left.velocity},
        face_geometry(right), detail::Water<T>{right.depth, right.velocity},
        sec_l, sec_r);
    flux.left_momentum += left.pressure_correction;
    flux.right_momentum += right.pressure_correction;
    return flux;
}

template<class T>
VENANT_HD inline ReconstructedFace<T> endpoint_face(Port port, CellReconstruction<T> recon) {
    return port.end == left_end ? recon.left : recon.right;
}

} // namespace venant
