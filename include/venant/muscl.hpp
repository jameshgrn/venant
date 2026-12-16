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

template<class T>
VENANT_HD inline IMEXStage1<T> imex_stage1(Cell<T> cell, State<T> u0, T a1, T dq1, T dt) {
    const T dry_a = area(cell, detail::dry_depth<T>());
    if (a1 <= dry_a) {
        return {T(0), T(0.5) * u0.discharge, T(0.5)};
    }
    const T q1_exp = u0.discharge + dq1;
    if (cell.manning == T(0)) {
        return {q1_exp, u0.discharge + T(0.5) * dq1, T(0.5)};
    }
    T theta = T(1);
    T d0 = T(0);
    T c_stage1 = T(0);
    if (u0.area > dry_a) {
        const T h0 = depth(cell, u0.area);
        c_stage1 = detail::manning_coeff(cell, h0);
        if (u0.discharge != T(0)) {
            const T abs_q0 = detail::fabs(u0.discharge);
            const T xi = dt * c_stage1 * abs_q0;
            theta = T(0.5) + T(0.5) * (xi * xi) / (T(1) + xi * xi);
            d0 = c_stage1 * abs_q0 * u0.discharge;
        }
    } else if (q1_exp != T(0)) {
        const T h1 = depth(cell, a1);
        c_stage1 = detail::manning_coeff(cell, h1);
    }
    const T q1 = q1_exp == T(0) ? T(0) : detail::solve_quadratic_drag(q1_exp, dt * c_stage1);
    const T q_part = u0.discharge + T(0.5) * dq1 - (T(1) - theta) * dt * d0;
    return {q1, q_part, theta};
}

template<bool KeepDepth, class T>
VENANT_HD inline detail::UpdatedCell<T> imex_stage2(Cell<T> cell, State<T> u0,
                                          T q_part, T theta,
                                          T a2, T euler_area, T dq2, T dt) {
    const T dry_a = area(cell, detail::dry_depth<T>());
    if (a2 <= dry_a) {
        return {{a2, T(0)}, KeepDepth ? depth(cell, a2) : T(0)};
    }
    const T h2 = (KeepDepth || cell.manning != T(0)) ? depth(cell, a2) : T(0);
    if (cell.manning == T(0)) {
        const T q2 = euler_area <= dry_a ? T(0.5) * u0.discharge : (q_part + T(0.5) * dq2);
        return {{a2, q2}, h2};
    }
    const T c2 = detail::manning_coeff(cell, h2);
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

// Bias stationary-variable slopes toward the smaller adjacent change.
// Unlike the geometric limiter these slopes transport the departures
// from a constant total head and discharge through a throat.
template<class T>
VENANT_HD inline T equilibrium_slope(T a, T b, T dl, T dr) {
    if (dl == T(0) || dr == T(0)) return limited_slope(a,b,dl,dr);
    const T l = a / dl, r = b / dr;
    if (l * r <= T(0)) return T(0);
    return (l*r)*(l+r)/(l*l+r*r);
}

// A C1-smooth Sweby-TVD slope limiter for rough channels: clips opposite-sign
// extrema to zero (preventing bore/crest overshoots) with quadratic tangency
// across l = 0 and r = 0 while preserving 2nd-order smooth accuracy.
template<class T>
VENANT_HD inline T hydraulic_slope(T a, T b, T dl, T dr, T scale, T manning) {
    if (dl == T(0) || dr == T(0) || manning == T(0)) return limited_slope(a,b,dl,dr);
    const T l = a/dl, r = b/dr;
    const T lr = l * r;
    if (lr <= T(0)) return T(0);
    const T eps = T(1e-4)*scale/(dl+dr);
    const T denom = l*l + r*r + eps*eps;
    return (T(2) * (lr * lr) * (l + r)) / (denom * denom);
}

template<class T> struct Slopes {
    T bed;
    T width;
    T side_slope;
    T stage;
    T velocity;
};

template<class T>
VENANT_HD inline ReconstructedFace<T> extrapolate(Cell<T> cell, detail::Water<T> water,
                                        Slopes<T> slopes, T offset) {
    const T bed = cell.bed + slopes.bed * offset;
    const T width = cell.width + slopes.width * offset;
    const T side = cell.side_slope + slopes.side_slope * offset;
    const T equilibrium_depth = detail::larger(T(0), water.h - (bed - cell.bed));
    const T h = water.h - (bed - cell.bed) + slopes.stage * offset;
    // Factored difference of pressure integrals at the reconstructed stage and
    // at the center stage, evaluated with the same side geometry.
    const T delta_p = detail::gravity<T>() * (h - equilibrium_depth) *
        (T(0.5) * width * (h + equilibrium_depth) +
         (side / T(3)) * (h * h + h * equilibrium_depth + equilibrium_depth * equilibrium_depth));
    return {bed, width, side, h, water.u + slopes.velocity * offset, delta_p,
            cell.storage_depth, cell.storage_slope};
}

template<class T>
VENANT_HD inline bool safe_face(ReconstructedFace<T> face, detail::Water<T> center,
                               T max_velocity_change) {
    return face.width > T(0) && face.side_slope >= T(0) &&
        face.storage_depth >= T(0) && face.storage_slope >= T(0) &&
        face.depth > detail::dry_depth<T>() && face.depth <= T(2) * center.h &&
        detail::fabs(face.velocity - center.u) <= max_velocity_change &&
        detail::isfinite_val(face.pressure_correction);
}

template<class T> VENANT_HD inline Cell<T> face_geometry(ReconstructedFace<T> face) {
    return {face.bed, face.width, face.side_slope, T(0), T(0), T(0),
            face.storage_depth, face.storage_slope};
}

template<class T> VENANT_HD inline State<T> face_state(ReconstructedFace<T> face) {
    const auto geom = face_geometry(face);
    const T a_total = area(geom, face.depth);
    const T a_conv = conveyance_area(geom, face.depth);
    return {a_total, a_conv * face.velocity};
}

template<class T>
VENANT_HD inline CellReconstruction<T> reconstruct_water(Cell<T> cell, State<T> state,
                                              bool has_left, Cell<T> left, State<T> left_state,
                                              bool has_right, Cell<T> right, State<T> right_state,
                                              detail::Water<T> water, detail::Water<T> wl, detail::Water<T> wr) {
    const ReconstructedFace<T> center{cell.bed, cell.width, cell.side_slope,
                                      water.h, water.u, T(0),
                                      cell.storage_depth, cell.storage_slope};
    const T wet_limit = T(10) * detail::dry_depth<T>();
    if (detail::smaller(water.h, detail::smaller(wl.h, wr.h)) <= wet_limit) {
        return {center, center};
    }
    const T dxl = has_left ? T(0.5) * (left.dx + cell.dx) : T(0);
    const T dxr = has_right ? T(0.5) * (right.dx + cell.dx) : T(0);
    const T bed_left = cell.bed - left.bed;
    const T bed_right = right.bed - cell.bed;
    Slopes<T> slopes{
        limited_slope(bed_left, bed_right, dxl, dxr),
        limited_slope(cell.width - left.width, right.width - cell.width, dxl, dxr),
        limited_slope(cell.side_slope - left.side_slope,
                      right.side_slope - cell.side_slope, dxl, dxr),
        hydraulic_slope(bed_left + (water.h - wl.h), bed_right + (wr.h - water.h),
                        dxl, dxr, water.h, cell.manning),
        hydraulic_slope(water.u - wl.u, wr.u - water.u, dxl, dxr,
                        detail::sqrt(detail::gravity<T>()*water.h), cell.manning),
    };
    // In an inviscid channel the stationary variables are total head and
    // discharge. Limit their slopes, then use the local subcritical inverse
    // Jacobian to recover depth and velocity at fixed section geometry.
    const T a = conveyance_area(cell, water.h);
    const T b = cell.width + T(2) * cell.side_slope * water.h;
    const T ga = detail::gravity<T>() * a;
    Slopes<T> right_slopes;
    if (cell.manning == T(0) && cell.storage_slope == T(0) &&
        water.u * water.u * b < T(0.81) * ga &&
        (bed_left != T(0) || bed_right != T(0) || cell.width != left.width ||
         cell.width != right.width || cell.side_slope != left.side_slope || cell.side_slope != right.side_slope)) {
        const T dhl = bed_left + (water.h - wl.h) +
                      (water.u - wl.u) * (water.u + wl.u) / (T(2) * detail::gravity<T>());
        const T dhr = bed_right + (wr.h - water.h) +
                      (wr.u - water.u) * (wr.u + water.u) / (T(2) * detail::gravity<T>());
        const T dhead = equilibrium_slope(dhl, dhr, dxl, dxr);
        const T dq = equilibrium_slope(state.discharge - left_state.discharge,
                                   right_state.discharge - state.discharge, dxl, dxr);
        const T dh = (ga * dhead - water.u * dq) / (ga - water.u * water.u * b);
        slopes = {T(0), T(0), T(0), dh, (dq - water.u * b * dh) / a};
        right_slopes = slopes;
    } else if (dxl == cell.dx && dxr == cell.dx &&
               cell.side_slope == T(0) && cell.storage_slope == T(0) &&
               left.side_slope == T(0) && right.side_slope == T(0) &&
               left.storage_slope == T(0) && right.storage_slope == T(0) &&
               left.width == cell.width && right.width == cell.width) {
        // Only a rectangular prism has depth linear in area throughout
        // the stencil. A quadratic through its means gives kappa=1/3 MUSCL
        // faces, including at smooth extrema where minmod flattens a crest.
        // Fade back to the bounded slopes as the second difference grows
        // beyond two percent of the local depth or gravity wave speed.
        const T hl = bed_left + (water.h - wl.h);
        const T hr = bed_right + (wr.h - water.h);
        const T ul = water.u - wl.u;
        const T ur = wr.u - water.u;
        const T d2h = hr - hl;
        const T d2u = ur - ul;
        const T r = T(2500) * (d2h * d2h / water.h + d2u * d2u / detail::gravity<T>()) / water.h;
        const T weight = T(1) / (T(1) + r * r);
        const T factor = weight / (T(3) * cell.dx);
        slopes.stage = (T(1) - weight) * slopes.stage + factor * (T(2) * hl + hr);
        slopes.velocity = (T(1) - weight) * slopes.velocity + factor * (T(2) * ul + ur);
        right_slopes = slopes;
        right_slopes.stage += factor * d2h;
        right_slopes.velocity += factor * d2u;
    } else {
        right_slopes = slopes;
    }
    const auto fl = extrapolate(cell, water, slopes, -T(0.5) * cell.dx);
    const auto fr = extrapolate(cell, water, right_slopes, T(0.5) * cell.dx);
    // Bound the area available for Rusanov transport and the reconstructed wave
    // speed relative to the cell-center CFL estimate. Use a robust low-order
    // state for abrupt sections, wetting fronts and under-resolved end slopes.
    const T g = detail::gravity<T>();
    const T max_du = T(0.5) * detail::sqrt(g * water.h);
    const T al = face_state(fl).area;
    const T ar = face_state(fr).area;
    const T center_speed = detail::rate_speed(cell, water);
    const T left_speed = detail::rate_speed(face_geometry(fl), {fl.depth, fl.velocity});
    const T right_speed = detail::rate_speed(face_geometry(fr), {fr.depth, fr.velocity});
    const T face_speed = detail::larger(left_speed, right_speed);
    if (!safe_face(fl, water, max_du) || !safe_face(fr, water, max_du) ||
        (al + ar) * face_speed > T(2.15) * state.area * center_speed) {
        return {center, center};
    }
    return {fl, fr};
}

template<class T>
VENANT_HD inline CellReconstruction<T> reconstruct_cell(Cell<T> cell, State<T> state,
                                              bool has_left, Cell<T> left, State<T> left_state,
                                              bool has_right, Cell<T> right, State<T> right_state) {
    const auto water = detail::water(cell, state);
    const auto wl = has_left ? detail::water(left, left_state) : water;
    const auto wr = has_right ? detail::water(right, right_state) : water;
    return reconstruct_water(cell, state, has_left, left, left_state, has_right, right, right_state,
                             water, wl, wr);
}

template<class T>
VENANT_HD inline InterfaceFlux<T> muscl_flux(ReconstructedFace<T> left, ReconstructedFace<T> right) {
    auto flux = detail::reconstructed_flux(
        face_geometry(left), detail::Water<T>{left.depth, left.velocity},
        face_geometry(right), detail::Water<T>{right.depth, right.velocity});
    flux.left_momentum += left.pressure_correction;
    flux.right_momentum += right.pressure_correction;
    return flux;
}

template<class T>
VENANT_HD inline ReconstructedFace<T> endpoint_face(Port port, CellReconstruction<T> recon) {
    return port.end == left_end ? recon.left : recon.right;
}

} // namespace venant
