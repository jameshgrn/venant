#pragma once

#include "venant/types.hpp"
#include "venant/tangent.hpp"

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define VENANT_SEC_PTR const device
#else
#include <cmath>
#define VENANT_SEC_PTR const
#endif

namespace venant {

namespace detail {
template<class T> struct AdTraits;
template<class T> VENANT_HD inline T smaller(T a, T b);
template<class T> VENANT_HD inline T larger(T a, T b);
template<class T> VENANT_HD inline T gravity();
template<class T> VENANT_HD inline T dry_depth();
template<class T> VENANT_HD inline T positive_cbrt(T value);

template<class T> VENANT_HD inline T floor_scalar(T value) {
#if defined(__METAL_VERSION__)
    return metal::floor(value);
#elif defined(__CUDA_ARCH__)
    return ::floor(value);
#else
    return std::floor(value);
#endif
}
} // namespace detail

struct NoSection {
    enum { can_be_tabulated = 0 };
    VENANT_HD static constexpr bool active() { return false; }
};

template<class T>
struct SectionView {
    VENANT_SEC_PTR SectionTableHeader<T>* tables;
    VENANT_SEC_PTR SectionBin<T>* bins;
    Index table_count;
    Index bin_count;
};

template<class T>
struct Section {
    using Scalar = typename detail::AdTraits<T>::scalar;
    enum { can_be_tabulated = 1 };

    Index table_id;
    Index bin_count;
    Scalar dh;
    Scalar inv_dh;
    T n_left;
    T n_main;
    T n_right;
    VENANT_SEC_PTR SectionBin<Scalar>* bins;

    VENANT_HD inline bool active() const {
        return table_id != invalid_section && bins != nullptr && bin_count >= 2;
    }
};

template<class T>
VENANT_HD inline Section<T> inactive_section() {
    using S = typename detail::AdTraits<T>::scalar;
    return {invalid_section, 0, S(0), S(0), T(0), T(0), T(0), nullptr};
}

template<class T>
VENANT_HD inline Section<T> make_section(
        VENANT_SEC_PTR SectionTableHeader<typename detail::AdTraits<T>::scalar>* tables,
        VENANT_SEC_PTR SectionBin<typename detail::AdTraits<T>::scalar>* bins,
        Index table_count,
        CellSection<T> cs) {
    if (cs.table_id == invalid_section || cs.table_id >= table_count || tables == nullptr || bins == nullptr) {
        return inactive_section<T>();
    }
    const auto hdr = tables[cs.table_id];
    if (hdr.bin_count < 2) {
        return inactive_section<T>();
    }
    return {cs.table_id, hdr.bin_count, hdr.dh, hdr.inv_dh,
            cs.n_left, cs.n_main, cs.n_right, bins + hdr.bin_offset};
}

template<class T>
VENANT_HD inline Section<T> make_section(SectionView<typename detail::AdTraits<T>::scalar> view,
                                         CellSection<T> cs) {
    return make_section<T>(view.tables, view.bins, view.table_count, cs);
}

VENANT_HD inline NoSection primal_section(NoSection) { return {}; }
VENANT_HD inline NoSection const_dual_section(NoSection) { return {}; }

template<class T>
VENANT_HD inline Section<typename detail::AdTraits<T>::scalar> primal_section(Section<T> s) {
    return {s.table_id, s.bin_count, s.dh, s.inv_dh,
            detail::AdTraits<T>::value(s.n_left),
            detail::AdTraits<T>::value(s.n_main),
            detail::AdTraits<T>::value(s.n_right), s.bins};
}

template<class S>
VENANT_HD inline Section<tangent::Dual<S>> const_dual_section(Section<S> s) {
    return {s.table_id, s.bin_count, s.dh, s.inv_dh,
            tangent::Dual<S>(s.n_left), tangent::Dual<S>(s.n_main), tangent::Dual<S>(s.n_right), s.bins};
}

namespace detail {

template<class T>
struct TableHydraulics {
    T area;
    T top_width;
    T conveyance;
    T beta;
    bool inviscid;
};

template<class T>
VENANT_HD inline Index table_bin_index(Section<T> sec, T h) {
    using S = typename AdTraits<T>::scalar;
    const S hv = AdTraits<T>::value(h);
    if (!(hv > S(0))) return 0;
    const Index max_seg = sec.bin_count - 2;
    const S pos = hv * sec.inv_dh;
    if (!(pos < S(max_seg))) return max_seg;
    const Index idx = static_cast<Index>(floor_scalar(pos));
    return idx < max_seg ? idx : max_seg;
}

template<class T>
VENANT_HD inline T table_area(Section<T> sec, T h) {
    using S = typename AdTraits<T>::scalar;
    if (!(h > T(0))) return T(0);
    const Index last = sec.bin_count - 1;
    const S h_max = S(last) * sec.dh;
    if (AdTraits<T>::value(h) >= h_max) {
        const T s = h - T(h_max);
        return T(sec.bins[last].area) + T(sec.bins[last].top_width) * s;
    }
    const Index k = table_bin_index(sec, h);
    const T s = h - T(S(k) * sec.dh);
    const T b0 = T(sec.bins[k].top_width);
    const T b1 = T(sec.bins[k + 1].top_width);
    const T m = (b1 - b0) * T(sec.inv_dh);
    return T(sec.bins[k].area) + s * (b0 + T(0.5) * m * s);
}

template<class T>
VENANT_HD inline T table_top_width(Section<T> sec, T h) {
    using S = typename AdTraits<T>::scalar;
    if (!(h > T(0))) return T(sec.bins[0].top_width);
    const Index last = sec.bin_count - 1;
    const S h_max = S(last) * sec.dh;
    if (AdTraits<T>::value(h) >= h_max) {
        return T(sec.bins[last].top_width);
    }
    const Index k = table_bin_index(sec, h);
    const T s = h - T(S(k) * sec.dh);
    const T b0 = T(sec.bins[k].top_width);
    const T b1 = T(sec.bins[k + 1].top_width);
    const T m = (b1 - b0) * T(sec.inv_dh);
    return b0 + m * s;
}

template<class T>
VENANT_HD inline T table_depth(Section<T> sec, T a) {
    using S = typename AdTraits<T>::scalar;
    if (!(a > T(0))) return T(0);
    const Index last = sec.bin_count - 1;
    const S av = AdTraits<T>::value(a);
    const S a_max = sec.bins[last].area;
    if (av >= a_max) {
        const T b_max = T(sec.bins[last].top_width);
        return T(S(last) * sec.dh) + (b_max > T(0) ? (a - T(a_max)) / b_max : T(0));
    }
    Index lo = 0;
    Index hi = last;
    while (hi - lo > 1) {
        const Index mid = lo + (hi - lo) / 2;
        if (sec.bins[mid].area <= av) lo = mid;
        else hi = mid;
    }
    const T da = larger(T(0), a - T(sec.bins[lo].area));
    const T b0 = T(sec.bins[lo].top_width);
    const T b1 = T(sec.bins[lo + 1].top_width);
    const T m = (b1 - b0) * T(sec.inv_dh);
    const T disc = larger(T(0), b0 * b0 + T(2) * m * da);
    const T denom = b0 + sqrt(disc);
    const T s = denom > T(0) ? (T(2) * da) / denom : T(0);
    return T(S(lo) * sec.dh) + s;
}

template<class T>
VENANT_HD inline T table_i1_over_g(Section<T> sec, T h) {
    using S = typename AdTraits<T>::scalar;
    if (!(h > T(0))) return T(0);
    const Index last = sec.bin_count - 1;
    const S h_max = S(last) * sec.dh;
    if (AdTraits<T>::value(h) >= h_max) {
        const T s = h - T(h_max);
        return T(sec.bins[last].i1_over_g) +
               s * (T(sec.bins[last].area) + T(0.5) * T(sec.bins[last].top_width) * s);
    }
    const Index k = table_bin_index(sec, h);
    const T s = h - T(S(k) * sec.dh);
    const T b0 = T(sec.bins[k].top_width);
    const T b1 = T(sec.bins[k + 1].top_width);
    const T m = (b1 - b0) * T(sec.inv_dh);
    return T(sec.bins[k].i1_over_g) +
           s * (T(sec.bins[k].area) + s * (T(0.5) * b0 + (m / T(6)) * s));
}

template<class T>
VENANT_HD inline T table_delta_i1_over_g(Section<T> sec, T h1, T h2) {
    using S = typename AdTraits<T>::scalar;
    const S v1 = AdTraits<T>::value(h1);
    const S v2 = AdTraits<T>::value(h2);
    if (!(v1 > S(0)) && !(v2 > S(0))) return T(0);
    const T c1 = larger(T(0), h1);
    const T c2 = larger(T(0), h2);
    const Index last = sec.bin_count - 1;
    const S h_max = S(last) * sec.dh;
    const bool above1 = v1 >= h_max;
    const bool above2 = v2 >= h_max;
    if (above1 && above2) {
        const T s1 = c1 - T(h_max);
        const T s2 = c2 - T(h_max);
        return (c2 - c1) * (T(sec.bins[last].area) + T(0.5) * T(sec.bins[last].top_width) * (s1 + s2));
    }
    if (!above1 && !above2) {
        const Index k1 = table_bin_index(sec, c1);
        const Index k2 = table_bin_index(sec, c2);
        if (k1 == k2) {
            const T hk = T(S(k1) * sec.dh);
            const T s1 = c1 - hk;
            const T s2 = c2 - hk;
            const T b0 = T(sec.bins[k1].top_width);
            const T b1 = T(sec.bins[k1 + 1].top_width);
            const T m = (b1 - b0) * T(sec.inv_dh);
            return (c2 - c1) * (T(sec.bins[k1].area) +
                                T(0.5) * b0 * (s1 + s2) +
                                (m / T(6)) * (s1 * s1 + s1 * s2 + s2 * s2));
        }
    }
    return table_i1_over_g(sec, c2) - table_i1_over_g(sec, c1);
}

template<class T>
VENANT_HD inline bool table_is_inviscid(Section<T> sec) {
    return !(sec.n_main > T(0)) && !(sec.n_left > T(0)) && !(sec.n_right > T(0));
}

template<class T>
VENANT_HD inline TableHydraulics<T> table_hydraulics(Section<T> sec, T h) {
    using S = typename AdTraits<T>::scalar;
    const bool inviscid = table_is_inviscid(sec);
    if (!(h > T(0))) {
        return {T(0), T(sec.bins[0].top_width), T(0), T(1), inviscid};
    }
    const Index last = sec.bin_count - 1;
    const S h_max = S(last) * sec.dh;
    T a_tot, b_tot, a_l, a_r, k0_l, k0_m, k0_r;
    if (AdTraits<T>::value(h) >= h_max) {
        const T s = h - T(h_max);
        b_tot = T(sec.bins[last].top_width);
        const T a_max = T(sec.bins[last].area);
        a_tot = a_max + b_tot * s;
        const T scale = a_max > T(0) ? a_tot / a_max : T(1);
        const T k_scale = scale * positive_cbrt(scale * scale);
        a_l = T(sec.bins[last].a_left) * scale;
        a_r = T(sec.bins[last].a_right) * scale;
        k0_l = T(sec.bins[last].k0_left) * k_scale;
        k0_m = T(sec.bins[last].k0_main) * k_scale;
        k0_r = T(sec.bins[last].k0_right) * k_scale;
    } else {
        const Index k = table_bin_index(sec, h);
        const T s = h - T(S(k) * sec.dh);
        const T t = s * T(sec.inv_dh);
        const T omt = T(1) - t;
        const T b0 = T(sec.bins[k].top_width);
        const T b1 = T(sec.bins[k + 1].top_width);
        const T m = (b1 - b0) * T(sec.inv_dh);
        a_tot = T(sec.bins[k].area) + s * (b0 + T(0.5) * m * s);
        b_tot = b0 + m * s;
        a_l = omt * T(sec.bins[k].a_left) + t * T(sec.bins[k + 1].a_left);
        a_r = omt * T(sec.bins[k].a_right) + t * T(sec.bins[k + 1].a_right);
        k0_l = omt * T(sec.bins[k].k0_left) + t * T(sec.bins[k + 1].k0_left);
        k0_m = omt * T(sec.bins[k].k0_main) + t * T(sec.bins[k + 1].k0_main);
        k0_r = omt * T(sec.bins[k].k0_right) + t * T(sec.bins[k + 1].k0_right);
    }
    const T a_m = larger(T(0), a_tot - a_l - a_r);
    const T nl = inviscid ? T(1) : (sec.n_left > T(0) ? sec.n_left : sec.n_main);
    const T nm = inviscid ? T(1) : sec.n_main;
    const T nr = inviscid ? T(1) : (sec.n_right > T(0) ? sec.n_right : sec.n_main);
    const T kl = (k0_l > T(0) && nl > T(0)) ? k0_l / nl : T(0);
    const T km = (k0_m > T(0) && nm > T(0)) ? k0_m / nm : T(0);
    const T kr = (k0_r > T(0) && nr > T(0)) ? k0_r / nr : T(0);
    const T k_tot = kl + km + kr;
    T beta = T(1);
    const T a_eps = T(1e-12);
    if (k_tot > T(0) && a_tot > a_eps) {
        T sum_k2_a = T(0);
        if (a_l > a_eps && kl > T(0)) sum_k2_a = sum_k2_a + (kl * kl) / a_l;
        if (a_m > a_eps && km > T(0)) sum_k2_a = sum_k2_a + (km * km) / a_m;
        if (a_r > a_eps && kr > T(0)) sum_k2_a = sum_k2_a + (kr * kr) / a_r;
        beta = larger(T(1), (a_tot / (k_tot * k_tot)) * sum_k2_a);
    }
    return {a_tot, b_tot, inviscid ? T(0) : k_tot, beta, inviscid};
}

template<class T>
VENANT_HD inline T table_wave_speed(T a, T b, T beta, T u) {
    const T c2 = (b > T(0) ? gravity<T>() * a / b : T(0)) + beta * (beta - T(1)) * u * u;
    return sqrt(larger(T(0), c2));
}

template<class T>
VENANT_HD inline T table_crit_lhs(Section<T> sec, T h) {
    const auto p = table_hydraulics(sec, h);
    const T denom = p.beta * p.top_width;
    return denom > T(0) ? (p.area * p.area * p.area) / denom : T(0);
}

template<class T>
VENANT_HD inline T table_critical_depth_primal(Section<T> sec, T q_abs) {
    if (!(q_abs > T(0))) return dry_depth<T>();
    const T rhs = (q_abs * q_abs) / gravity<T>();
    const Index last = sec.bin_count - 1;
    T hi = T(last) * sec.dh;
    if (!(hi > T(0))) hi = T(1);
    while (table_crit_lhs(sec, hi) < rhs && hi < T(1e4)) {
        hi = hi * T(2);
    }
    // Scan from top downward so compound sections pick the uppermost critical depth.
    T lo = dry_depth<T>();
    for (int i = static_cast<int>(last) - 1; i >= 0; --i) {
        const T hk = T(i) * sec.dh;
        if (hk <= lo) break;
        if (table_crit_lhs(sec, hk) < rhs) {
            lo = hk;
            hi = T(i + 1) * sec.dh;
            break;
        }
    }
    for (int it = 0; it < 28; ++it) {
        const T mid = T(0.5) * (lo + hi);
        if (table_crit_lhs(sec, mid) < rhs) lo = mid;
        else hi = mid;
    }
    return T(0.5) * (lo + hi);
}

template<class T, bool Active> struct TableCritImpl {
    VENANT_HD static inline T solve(Section<T> sec, T q_abs) {
        return table_critical_depth_primal(sec, q_abs);
    }
};

template<class T> struct TableCritImpl<T, true> {
    VENANT_HD static inline T solve(Section<T> sec, T q_abs) {
        using S = typename AdTraits<T>::scalar;
        const auto psec = primal_section(sec);
        const S hs = table_critical_depth_primal(psec, AdTraits<T>::value(q_abs));
        const T h_const(hs);
        const auto p = table_hydraulics(sec, h_const);
        const T res = p.area * p.area * p.area - (q_abs * q_abs / gravity<T>()) * p.beta * p.top_width;
        const S eps = larger(S(1e-5) * hs, S(1e-6));
        const auto p_hi = table_hydraulics(psec, hs + eps);
        const auto p_lo = table_hydraulics(psec, larger(S(1e-6), hs - eps));
        const S qv = AdTraits<T>::value(q_abs);
        const S q2g = (qv * qv) / gravity<S>();
        const S f_hi = p_hi.area * p_hi.area * p_hi.area - q2g * p_hi.beta * p_hi.top_width;
        const S f_lo = p_lo.area * p_lo.area * p_lo.area - q2g * p_lo.beta * p_lo.top_width;
        const S df_dh = (f_hi - f_lo) / ((hs + eps) - larger(S(1e-6), hs - eps));
        return AdTraits<T>::implicit_root(hs, res, df_dh);
    }
};

template<class T>
VENANT_HD inline T table_critical_depth(Section<T> sec, T q_abs) {
    return TableCritImpl<T, AdTraits<T>::active != 0>::solve(sec, q_abs);
}

// Compile-time dead-code stubs for NoSection (C++14 Metal 3.1 compatibility without `if constexpr`).
template<class T> VENANT_HD inline T table_area(NoSection, T) { return T(0); }
template<class T> VENANT_HD inline T table_top_width(NoSection, T) { return T(0); }
template<class T> VENANT_HD inline T table_depth(NoSection, T) { return T(0); }
template<class T> VENANT_HD inline T table_delta_i1_over_g(NoSection, T, T) { return T(0); }
VENANT_HD inline bool table_is_inviscid(NoSection) { return true; }
template<class T> VENANT_HD inline TableHydraulics<T> table_hydraulics(NoSection, T) {
    return {T(0), T(0), T(0), T(1), true};
}
template<class T> VENANT_HD inline T table_critical_depth(NoSection, T) { return T(0); }
template<class S> VENANT_HD inline S table_normal_outflow_dh(Section<S> sec, S h, S slope) {
    if (table_is_inviscid(sec)) return S(0);
    const Index last = sec.bin_count - 1;
    const S h_max = S(last) * sec.dh;
    if (h >= h_max) {
        const auto p = table_hydraulics(sec, h);
        return p.area > S(0)
            ? (S(5) / S(3)) * p.conveyance * (p.top_width / p.area) * sqrt(slope)
            : S(0);
    }
    const Index k = table_bin_index(sec, h);
    const S nl = sec.n_left > S(0) ? sec.n_left : sec.n_main;
    const S nm = sec.n_main;
    const S nr = sec.n_right > S(0) ? sec.n_right : sec.n_main;
    S dk = S(0);
    if (nl > S(0)) dk += (sec.bins[k + 1].k0_left - sec.bins[k].k0_left) / nl;
    if (nm > S(0)) dk += (sec.bins[k + 1].k0_main - sec.bins[k].k0_main) / nm;
    if (nr > S(0)) dk += (sec.bins[k + 1].k0_right - sec.bins[k].k0_right) / nr;
    return larger(S(0), dk * sec.inv_dh * sqrt(slope));
}
template<class S> VENANT_HD inline S table_normal_outflow_dh(NoSection, S, S) { return S(0); }
template<class T> VENANT_HD inline bool same_section_table(Section<T> a, Section<T> b) {
    return a.active() && b.active() && a.table_id == b.table_id;
}
template<class A, class B> VENANT_HD inline bool same_section_table(A, B) { return false; }

} // namespace detail
} // namespace venant
