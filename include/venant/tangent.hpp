#pragma once

#include "venant/types.hpp"

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cmath>
#endif

namespace venant { namespace tangent {
// One directional lane. Adjacent GPU threads differentiate different
// coordinates of a local stencil, then gather the transposed contributions.
template<class T> struct Dual {
    T v, d;
    VENANT_HD Dual(T x = 0, T seed = 0) : v(x), d(seed) {}
    VENANT_HD bool operator==(Dual b) const { return v == b.v; }
    VENANT_HD bool operator!=(Dual b) const { return v != b.v; }
    VENANT_HD bool operator<(Dual b) const { return v < b.v; }
    VENANT_HD bool operator>(Dual b) const { return v > b.v; }
    VENANT_HD bool operator<=(Dual b) const { return v <= b.v; }
    VENANT_HD bool operator>=(Dual b) const { return v >= b.v; }
    VENANT_HD Dual operator+(Dual b) const { return {v+b.v, d+b.d}; }
    VENANT_HD Dual operator-(Dual b) const { return {v-b.v, d-b.d}; }
    VENANT_HD Dual operator-() const { return {-v,-d}; }
    VENANT_HD Dual operator*(Dual b) const { return {v*b.v, v*b.d + d*b.v}; }
    VENANT_HD Dual operator/(Dual b) const {
        const T q = v/b.v;
        return {q,(d-q*b.d)/b.v};
    }
    VENANT_HD void operator+=(Dual b) { v += b.v; d += b.d; }
    VENANT_HD void operator-=(Dual b) { v -= b.v; d -= b.d; }
};

template<class T> VENANT_HD inline Dual<T> sqrt(Dual<T> x) {
#ifdef __METAL_VERSION__
    const T r = metal::sqrt(x.v);
#elif defined(__CUDA_ARCH__)
    const T r = ::sqrt(x.v);
#else
    const T r = std::sqrt(x.v);
#endif
    return {r, r > 0 ? x.d/(2*r) : T(0)};
}
template<class T> VENANT_HD inline Dual<T> fabs(Dual<T> x) {
    return x.v > 0 ? x : (x.v < 0 ? -x : Dual<T>());
}
}} // namespace venant::tangent
