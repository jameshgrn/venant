#include "venant/adjoint.hpp"
#include "venant/muscl.hpp"
#include "venant/physics.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <future>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace venant {
namespace {

constexpr Index warp_width = 32;
constexpr Index block_width = 256;
constexpr unsigned int err_invalid_state = 1u;
constexpr unsigned int err_invalid_flux = 2u;
constexpr unsigned int err_invalid_step = 4u;
constexpr unsigned int err_invalid_rk_stage = 8u;
constexpr Index no_sample = 0xffffffffu;

#define VENANT_CUDA_CHECK(expr)                                                                     \
    do {                                                                                           \
        const cudaError_t status__ = (expr);                                                       \
        if (status__ != cudaSuccess) {                                                             \
            throw std::runtime_error(std::string("CUDA error in ") + #expr + ": " +                \
                                     cudaGetErrorString(status__));                                \
        }                                                                                          \
    } while (0)

template<class T>
struct DeviceOptions {
    T cfl;
    T max_step;
    Index cells;
    Index boundaries;
    Index junctions;
    Index gauges;
    Index intervals;
    Index partials;
    Index sources;
    Index structures;
    Index section_tables;
    Index storage_cells;
    Index storage_links;
};

// flux_sample: the sample whose gauge discharges this step's first fluxes provide, the step
// starting at it, or no_sample. The pass after the last step names the last sample with dt zero.
template<class T>
struct alignas(16) ControlBlock {
    std::uint64_t steps;
    T elapsed;
    T dt;
    T forcing_time;
    Index interval;
    Index write_sample;
    unsigned int errors;
    Index flux_sample;
};

// A raw gauge: its cell, and where it sits there from 0 at the left face to 1 at the right.
template<class T>
struct DeviceGauge {
    Index cell;
    T position;
};

template<class T>
struct FaceMasses {
    T left;
    T right;
};

template<class T>
struct Interval {
    T start;
    T duration;
};

template<class T>
struct Volume {
    T net;
    T net_error;
    T gross;
    T gross_error;
};

template<class T>
struct DeviceSample {
    T stage;
    T discharge;
};

template<class T>
struct DeviceStorageSample {
    T stage;
    T volume;
};

template<class T>
__device__ __forceinline__ bool finite_scalar(T v) {
    return ::isfinite(v);
}

template<class T>
__device__ __forceinline__ T abs_scalar(T v) {
    return ::fabs(v);
}

template<class T>
__device__ __forceinline__ T max_scalar(T a, T b) {
    return a > b ? a : b;
}

template<class T>
__device__ __forceinline__ T min_scalar(T a, T b) {
    return a < b ? a : b;
}

template<class T>
__device__ __forceinline__ bool finite_flux(PortFlux<T> flux) {
    return finite_scalar(flux.mass) && finite_scalar(flux.momentum);
}

template<class T, bool UseKahan>
__device__ __forceinline__ void accumulate_val(T value, T& total, T& error) {
    if constexpr (UseKahan) {
        const T adjusted = value - error;
        const T next = total + adjusted;
        error = (next - total) - adjusted;
        total = next;
    } else {
        total += value;
        (void)error;
    }
}

template<class T>
__device__ __forceinline__ T warp_max(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const T other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = max_scalar(val, other);
    }
    return val;
}

template<class T, Index BlockSize>
__device__ __forceinline__ T block_max(T val) {
    __shared__ T shared_warp[BlockSize / warp_width];
    const Index tid = threadIdx.x;
    const Index lane = tid & (warp_width - 1u);
    const Index warp = tid / warp_width;
    const T wmax = warp_max(val);
    if (lane == 0) {
        shared_warp[warp] = wmax;
    }
    __syncthreads();
    if (warp == 0) {
        const T bval = lane < (BlockSize / warp_width) ? shared_warp[lane] : T(0);
        return warp_max(bval);
    }
    return T(0);
}

template<class T>
__device__ __forceinline__ T checked_rate(State<T> state, T rate, unsigned int* errors) {
    if (!finite_scalar(rate) || !finite_scalar(state.area) || !finite_scalar(state.discharge) ||
        state.area < T(0) || rate < T(0)) {
        atomicOr(errors, err_invalid_state);
        return T(0);
    }
    return rate;
}

template<class T, bool HasTables>
__device__ __forceinline__ auto cell_section_dev(
    Index idx,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index table_count) {
    if constexpr (HasTables) {
        return make_section<T>(section_tables, section_bins, table_count, cell_sections[idx]);
    } else {
        (void)idx;
        (void)cell_sections;
        (void)section_tables;
        (void)section_bins;
        (void)table_count;
        return NoSection{};
    }
}

template<class T, bool HasTables>
__global__ void initial_cfl_kernel(const Cell<T>* __restrict__ cells,
                                   const State<T>* __restrict__ input,
                                   const DeviceOptions<T>* __restrict__ opts_ptr,
                                   T* __restrict__ partials,
                                   ControlBlock<T>* __restrict__ ctrl,
                                   const CellSection<T>* __restrict__ cell_sections,
                                   const SectionTableHeader<T>* __restrict__ section_tables,
                                   const SectionBin<T>* __restrict__ section_bins) {
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    T rate = T(0);
    if (gid < options.cells) {
        const State<T> state = input[gid];
        const auto sec = cell_section_dev<T, HasTables>(
            gid, cell_sections, section_tables, section_bins, options.section_tables);
        rate = checked_rate(state, cfl_rate(cells[gid], state, sec), &ctrl->errors);
    }
    const T maximum = block_max<T, block_width>(rate);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = maximum;
    }
}

template<class T>
__global__ void choose_step_kernel(const DeviceOptions<T>* __restrict__ opts_ptr,
                                   ControlBlock<T>* __restrict__ ctrl,
                                   const T* __restrict__ partials,
                                   const Interval<T>* __restrict__ intervals,
                                   ControlBlock<T>* __restrict__ record) {
    const DeviceOptions<T> options = *opts_ptr;
    if (ctrl->interval == options.intervals || ctrl->errors != 0u) {
        if (threadIdx.x == 0) {
            ctrl->dt = T(0);
            ctrl->write_sample = 0u;
            ctrl->flux_sample = no_sample;
        }
        return;
    }
    T rate = T(0);
    for (Index i = threadIdx.x; i < options.partials; i += blockDim.x) {
        rate = max_scalar(rate, partials[i]);
    }
    const T maximum = block_max<T, block_width>(rate);
    if (threadIdx.x == 0) {
        const Interval<T> interval = intervals[ctrl->interval];
        const T limit = maximum > T(0) ? min_scalar(options.max_step, options.cfl / maximum)
                                       : options.max_step;
        const T remaining = interval.duration - ctrl->elapsed;
        const T dt = min_scalar(remaining, limit);
        const T next = ctrl->elapsed + dt;
        if (!(dt > T(0)) || !(next > ctrl->elapsed) ||
            ctrl->steps == std::numeric_limits<std::uint64_t>::max()) {
            atomicOr(&ctrl->errors, err_invalid_step);
            ctrl->dt = T(0);
            ctrl->write_sample = 0u;
            ctrl->flux_sample = no_sample;
            return;
        }
        // The first step starts at sample 0, and a step after one that wrote a sample starts at it.
        ctrl->flux_sample = (ctrl->steps == 0u || ctrl->write_sample != 0u) ? ctrl->interval : no_sample;
        ctrl->dt = dt;
        ctrl->forcing_time = interval.start + ctrl->elapsed;
        const Index write_sample = (dt == remaining || next >= interval.duration) ? 1u : 0u;
        ctrl->write_sample = write_sample;
        ctrl->elapsed = write_sample ? T(0) : next;
        ctrl->interval += write_sample;
        ctrl->steps += 1u;
        if (record) *record = *ctrl;
    }
}

template<class T, class Sec = NoSection>
__device__ __forceinline__ T gauge_stage_dev(Cell<T> cell, State<T> state, Sec sec = NoSection{}) {
    return cell.bed + depth(cell, state.area, sec);
}

template<class T, bool HasTables>
__global__ void initial_samples_kernel(const Cell<T>* __restrict__ cells,
                                       const State<T>* __restrict__ input,
                                       const DeviceOptions<T>* __restrict__ opts_ptr,
                                       const DeviceGauge<T>* __restrict__ gauges,
                                       DeviceSample<T>* __restrict__ samples,
                                       const CellSection<T>* __restrict__ cell_sections,
                                       const SectionTableHeader<T>* __restrict__ section_tables,
                                       const SectionBin<T>* __restrict__ section_bins) {
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < options.gauges) {
        const Index cell = gauges[gid].cell;
        const auto sec = cell_section_dev<T, HasTables>(
            cell, cell_sections, section_tables, section_bins, options.section_tables);
        samples[gid].stage = gauge_stage_dev(cells[cell], input[cell], sec);
    }
}

template<class T, bool UseKahan, bool HasTables>
__global__ void endpoint_series_fluxes_kernel(const Cell<T>* __restrict__ cells,
                                              const Port* __restrict__ ports,
                                              const Boundary<T>* __restrict__ boundaries,
                                              const BoundarySample<T>* __restrict__ samples,
                                              const Junction* __restrict__ junctions,
                                              const Structure<T>* __restrict__ structures,
                                              const State<T>* __restrict__ input,
                                              PortFlux<T>* __restrict__ fluxes,
                                              const DeviceOptions<T>* __restrict__ opts_ptr,
                                              ControlBlock<T>* __restrict__ ctrl,
                                              Volume<T>* __restrict__ volumes,
                                              const CellSection<T>* __restrict__ cell_sections,
                                              const SectionTableHeader<T>* __restrict__ section_tables,
                                              const SectionBin<T>* __restrict__ section_bins) {
    const T dt = ctrl->dt;
    // A step with no time to advance does nothing, except the pass after the last step, which
    // needs the endpoint fluxes of the final state for its gauges.
    if (!(dt > T(0)) && ctrl->flux_sample == no_sample) {
        return;
    }
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < options.boundaries) {
        const Boundary<T> boundary = boundaries[gid];
        const Port port = ports[boundary.port];
        const auto sec = cell_section_dev<T, HasTables>(
            port.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const PortFlux<T> flux = boundary_flux(cells[port.cell], input[port.cell], port,
                                               boundary, ctrl->forcing_time, samples, sec);
        if (!finite_flux(flux)) {
            atomicOr(&ctrl->errors, err_invalid_flux);
        }
        fluxes[boundary.port] = flux;
        if (dt > T(0)) {
            Volume<T> volume = volumes[gid];
            const T inward = port.end == left_end ? flux.mass : -flux.mass;
            accumulate_val<T, UseKahan>(inward * dt, volume.net, volume.net_error);
            accumulate_val<T, UseKahan>(abs_scalar(inward) * dt, volume.gross, volume.gross_error);
            volumes[gid] = volume;
        }
    } else if (gid - options.boundaries < options.junctions) {
        const Junction junction = junctions[gid - options.boundaries];
        const Port first = ports[junction.ports[0]];
        const Port second = ports[junction.ports[1]];
        const Port third = ports[junction.ports[2]];
        const auto sec1 = cell_section_dev<T, HasTables>(
            first.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec2 = cell_section_dev<T, HasTables>(
            second.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec3 = cell_section_dev<T, HasTables>(
            third.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const JunctionFlux<T> flux = junction_flux(
            cells[first.cell], input[first.cell], first,
            cells[second.cell], input[second.cell], second,
            cells[third.cell], input[third.cell], third,
            sec1, sec2, sec3);
        if (!finite_flux(flux.first) || !finite_flux(flux.second) || !finite_flux(flux.third)) {
            atomicOr(&ctrl->errors, err_invalid_flux);
        }
        fluxes[junction.ports[0]] = flux.first;
        fluxes[junction.ports[1]] = flux.second;
        fluxes[junction.ports[2]] = flux.third;
    } else if (gid - options.boundaries - options.junctions < options.structures) {
        const Index sid = gid - options.boundaries - options.junctions;
        const Structure<T> st = structures[sid];
        if (st.group_count == 0u) {
            return;
        }
        const Port first = ports[st.ports[0]];
        const Port second = ports[st.ports[1]];
        const auto sec1 = cell_section_dev<T, HasTables>(
            first.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec2 = cell_section_dev<T, HasTables>(
            second.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const StructureFlux<T> flux = structure_group_flux(
            cells[first.cell], input[first.cell], first,
            cells[second.cell], input[second.cell], second,
            structures, sid, ctrl->forcing_time,
            cells, input, samples,
            cell_sections, section_tables, section_bins,
            HasTables ? options.section_tables : 0u,
            sec1, sec2);
        if (!finite_flux(flux.first) || !finite_flux(flux.second)) {
            atomicOr(&ctrl->errors, err_invalid_flux);
        }
        fluxes[st.ports[0]] = flux.first;
        fluxes[st.ports[1]] = flux.second;
    }
}

template<class T, bool HasTables, class Sec>
__device__ __forceinline__ PortFlux<T> left_face_dev(
    Index left, Cell<T> cell, detail::Water<T> water, Sec sec,
    const Cell<T>* __restrict__ cells, const State<T>* __restrict__ input,
    const PortFlux<T>* __restrict__ fluxes,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index section_table_count) {
    if (left & port_bit) {
        return fluxes[left & ~port_bit];
    }
    const Cell<T> section = cells[left];
    const auto left_sec = cell_section_dev<T, HasTables>(
        left, cell_sections, section_tables, section_bins, section_table_count);
    const detail::Water<T> neighbor = detail::water(section, input[left], left_sec);
    const InterfaceFlux<T> face = detail::reconstructed_flux(section, neighbor, cell, water, left_sec, sec);
    return {face.mass, face.right_momentum};
}

template<class T, bool HasTables, class Sec>
__device__ __forceinline__ InterfaceFlux<T> right_face_dev(
    Index right, Cell<T> cell, detail::Water<T> water, Sec sec,
    const Cell<T>* __restrict__ cells, const State<T>* __restrict__ input,
    const PortFlux<T>* __restrict__ fluxes,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index section_table_count) {
    if (right & port_bit) {
        const PortFlux<T> flux = fluxes[right & ~port_bit];
        return {flux.mass, flux.momentum, T(0)};
    }
    const Cell<T> section = cells[right];
    const auto right_sec = cell_section_dev<T, HasTables>(
        right, cell_sections, section_tables, section_bins, section_table_count);
    const detail::Water<T> neighbor = detail::water(section, input[right], right_sec);
    return detail::reconstructed_flux(cell, water, section, neighbor, sec, right_sec);
}

// The left and right face mass fluxes of cell i in the state `input`, ports from `fluxes`.
template<class T, bool HasTables>
__device__ __forceinline__ FaceMasses<T> cell_face_masses_dev(
    Index i, const Cell<T>* __restrict__ cells, const Links* __restrict__ links,
    const State<T>* __restrict__ input, const PortFlux<T>* __restrict__ fluxes,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index section_table_count) {
    const Cell<T> cell = cells[i];
    const auto sec = cell_section_dev<T, HasTables>(i, cell_sections, section_tables, section_bins, section_table_count);
    const detail::Water<T> water = detail::water(cell, input[i], sec);
    const Links link = links[i];
    const PortFlux<T> left = left_face_dev<T, HasTables>(
        link.left, cell, water, sec, cells, input, fluxes,
        cell_sections, section_tables, section_bins, section_table_count);
    const InterfaceFlux<T> right = right_face_dev<T, HasTables>(
        link.right, cell, water, sec, cells, input, fluxes,
        cell_sections, section_tables, section_bins, section_table_count);
    return {left.mass, right.mass};
}

__device__ __forceinline__ bool has_cell_source_dev(Index cell_index, Index source_count,
                                                    const Index* __restrict__ source_bits) {
    return source_count != 0u && (source_bits[cell_index >> 5] & (1u << (cell_index & 31u))) != 0u;
}

template<class T>
__device__ __forceinline__ T cell_lateral_q_dev(
    Index cell_index, T time, Index source_count,
    const Index* __restrict__ source_bits,
    const SourceSpan* __restrict__ source_spans,
    const LateralSource<T>* __restrict__ sources,
    const BoundarySample<T>* __restrict__ samples) {
    if (!has_cell_source_dev(cell_index, source_count, source_bits)) {
        return T(0);
    }
    const SourceSpan span = source_spans[cell_index];
    T q_lat = T(0);
    for (Index k = 0; k < span.count; ++k) {
        q_lat += detail::lateral_discharge(sources[span.first + k], time, samples);
    }
    return q_lat;
}

template<bool KeepDepth, class T, bool UseKahan, class Sec = NoSection>
__device__ __forceinline__ detail::UpdatedCell<T> advance_compensated_dev(
    Cell<T> cell, State<T> state, T& area_err,
    PortFlux<T> left, PortFlux<T> right, T dt, Sec sec = NoSection{}) {
    const T ratio = dt / cell.dx;
    T a = state.area;
    accumulate_val<T, UseKahan>(ratio * (left.mass - right.mass), a, area_err);
    T q = state.discharge + ratio * (left.momentum - right.momentum);
    if (a >= T(0) && a <= area(cell, detail::dry_depth<T>(), sec)) {
        return {{a, T(0)}, KeepDepth ? depth(cell, a, sec) : T(0)};
    }
    const bool has_drag = detail::has_friction(cell, sec) && q != T(0) && a > T(0);
    const T h = (KeepDepth || has_drag) ? depth(cell, a, sec) : T(0);
    if (has_drag) {
        q = detail::manning_discharge(cell, q, h, dt, sec);
    }
    return {{a, q}, h};
}

template<bool KeepDepth, class T, bool UseKahan, class Sec = NoSection>
__device__ __forceinline__ detail::UpdatedCell<T> advance_compensated_lateral_dev(
    Cell<T> cell, State<T> state, T u_streamwise, T& area_err,
    PortFlux<T> left, PortFlux<T> right, T q_lat, T dt,
    detail::LateralIncrement<T>& lat_out, Sec sec = NoSection{}) {
    const T ratio = dt / cell.dx;
    const T delta_a_face = ratio * (left.mass - right.mass);
    const T true_start_a = max_scalar(T(0), UseKahan ? (state.area - area_err) : state.area);
    const T a_avail = max_scalar(T(0), true_start_a + delta_a_face);
    lat_out = detail::resolve_lateral(cell, u_streamwise, a_avail, q_lat, dt);
    T a = state.area;
    if (lat_out.clamped_to_dry) {
        a = T(0);
        area_err = T(0);
    } else {
        accumulate_val<T, UseKahan>(delta_a_face, a, area_err);
        accumulate_val<T, UseKahan>(lat_out.delta_area, a, area_err);
    }
    T q = state.discharge + ratio * (left.momentum - right.momentum) + lat_out.delta_discharge;
    if (a >= T(0) && a <= area(cell, detail::dry_depth<T>(), sec)) {
        return {{a, T(0)}, KeepDepth ? depth(cell, a, sec) : T(0)};
    }
    const bool has_drag = detail::has_friction(cell, sec) && q != T(0) && a > T(0);
    const T h = (KeepDepth || has_drag) ? depth(cell, a, sec) : T(0);
    if (has_drag) {
        q = detail::manning_discharge(cell, q, h, dt, sec);
    }
    return {{a, q}, h};
}

template<class T>
__device__ __forceinline__ void atomic_add_scalar(T* address, T val) {
    atomicAdd(address, val);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
template<>
__device__ __forceinline__ void atomic_add_scalar<double>(double* address, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
}
#endif

template<class T, bool UseKahan, bool HasTables>
__global__ void storage_step_kernel(const Cell<T>* __restrict__ cells,
                                    const State<T>* __restrict__ state,
                                    const StorageCell<T>* __restrict__ storage_cells,
                                    const StorageLink<T>* __restrict__ storage_links,
                                    const BoundarySample<T>* __restrict__ bsamples,
                                    T* __restrict__ storage_vol,
                                    T* __restrict__ storage_mid,
                                    T* __restrict__ storage_q0,
                                    T* __restrict__ storage_q1,
                                    T* __restrict__ storage_lat,
                                    DeviceStorageSample<T>* __restrict__ storage_samples,
                                    const DeviceOptions<T>* __restrict__ opts_ptr,
                                    ControlBlock<T>* __restrict__ ctrl,
                                    Volume<T>* __restrict__ storage_vol_acc,
                                    Index second,
                                    Index phase,
                                    const CellSection<T>* __restrict__ cell_sections,
                                    const SectionTableHeader<T>* __restrict__ section_tables,
                                    const SectionBin<T>* __restrict__ section_bins) {
    const T dt = ctrl->dt;
    if (!(dt > T(0))) {
        return;
    }
    const DeviceOptions<T> options = *opts_ptr;
    const Index S = options.storage_cells;
    const Index L = options.storage_links;
    if (S == 0u) {
        return;
    }
    const Index tid = threadIdx.x;
    const Index stride = blockDim.x;
    T* q_buf = (phase == 0u) ? storage_q0 : storage_q1;
    const T* active_vol = (phase == 0u) ? storage_vol : storage_mid;
    const T stage_time = ctrl->forcing_time + (phase == 0u ? T(0) : dt);

    for (Index s = tid; s < S; s += stride) {
        q_buf[s] = T(0);
    }
    for (Index l = tid; l < L; l += stride) {
        const StorageLink<T> sl = storage_links[l];
        if (sl.mode == storage_link_river) {
            storage_lat[sl.source_idx] = T(0);
        }
    }
    __syncthreads();

    for (Index l = tid; l < L; l += stride) {
        const StorageLink<T> sl = storage_links[l];
        T za, surf_a, avail_a;
        if (sl.mode == storage_link_river) {
            const Cell<T> c = cells[sl.source_idx];
            const State<T> st = state[sl.source_idx];
            const auto sec = cell_section_dev<T, HasTables>(
                sl.source_idx, cell_sections, section_tables, section_bins, options.section_tables);
            const T h = depth(c, st.area, sec);
            za = c.bed + h;
            surf_a = river_cell_surface_area(c, h, sec);
            avail_a = st.area * c.dx;
        } else {
            const StorageCell<T> sc_a = storage_cells[sl.source_idx];
            const T va = active_vol[sl.source_idx];
            const auto sha = storage_stage_and_area(sc_a.first_sample, sc_a.sample_count, va, bsamples);
            za = sha.stage;
            surf_a = sha.area;
            avail_a = va;
        }
        const StorageCell<T> sc_b = storage_cells[sl.target_idx];
        const T vb = active_vol[sl.target_idx];
        const auto shb = storage_stage_and_area(sc_b.first_sample, sc_b.sample_count, vb, bsamples);
        const T q = storage_link_discharge(sl, za, surf_a, avail_a, shb.stage, shb.area, vb, stage_time, dt);
        if (!finite_scalar(q)) {
            atomicOr(&ctrl->errors, err_invalid_state);
        }
        if (sl.mode == storage_link_river) {
            atomic_add_scalar(&storage_lat[sl.source_idx], -q);
        } else {
            atomic_add_scalar(&q_buf[sl.source_idx], -q);
        }
        atomic_add_scalar(&q_buf[sl.target_idx], q);
    }
    __syncthreads();

    const bool final_phase = (second == 0u || phase == 1u);
    const bool write_sample = final_phase && (ctrl->write_sample != 0u);
    const std::size_t sample_base = write_sample ? (static_cast<std::size_t>(ctrl->interval) * S) : 0u;
    for (Index s = tid; s < S; s += stride) {
        const StorageCell<T> sc = storage_cells[s];
        const T v0 = storage_vol[s];
        const T q0 = storage_q0[s];
        const T r = sc.rainfall;
        T next_v;
        if (second == 0u) {
            next_v = max_scalar(T(0), v0 + dt * (q0 + r));
            storage_vol[s] = next_v;
        } else if (phase == 0u) {
            next_v = max_scalar(T(0), v0 + dt * (q0 + r));
            storage_mid[s] = next_v;
        } else {
            const T q1 = storage_q1[s];
            next_v = max_scalar(T(0), v0 + T(0.5) * dt * (q0 + q1 + T(2) * r));
            storage_vol[s] = next_v;
        }
        if (!finite_scalar(next_v)) {
            atomicOr(&ctrl->errors, err_invalid_state);
        }
        if (final_phase) {
            const T rain_vol = dt * r;
            if (rain_vol != T(0)) {
                Volume<T> vacc = storage_vol_acc[s];
                accumulate_val<T, UseKahan>(rain_vol, vacc.net, vacc.net_error);
                accumulate_val<T, UseKahan>(abs_scalar(rain_vol), vacc.gross, vacc.gross_error);
                storage_vol_acc[s] = vacc;
            }
            if (write_sample) {
                const auto sh = storage_stage_and_area(sc.first_sample, sc.sample_count, next_v, bsamples);
                storage_samples[sample_base + s] = {sh.stage, next_v};
            }
        }
    }
}

template<class T, bool UseKahan, bool HasTables>
__device__ __forceinline__ State<T> step_cell_dev(
    Index index, Cell<T> cell, T dt, T forcing_time, Index source_count,
    const Cell<T>* __restrict__ cells, const Links* __restrict__ links,
    const State<T>* __restrict__ input, const T* __restrict__ area_err_in,
    const PortFlux<T>* __restrict__ fluxes, const Index* __restrict__ source_bits,
    const SourceSpan* __restrict__ source_spans, const LateralSource<T>* __restrict__ sources,
    const BoundarySample<T>* __restrict__ samples,
    const T* __restrict__ storage_lat,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index section_table_count) {
    const State<T> state = input[index];
    const auto sec = cell_section_dev<T, HasTables>(
        index, cell_sections, section_tables, section_bins, section_table_count);
    const detail::Water<T> water = detail::water(cell, state, sec);
    const Links link = links[index];
    const PortFlux<T> left = left_face_dev<T, HasTables>(
        link.left, cell, water, sec, cells, input, fluxes,
        cell_sections, section_tables, section_bins, section_table_count);
    const InterfaceFlux<T> right = right_face_dev<T, HasTables>(
        link.right, cell, water, sec, cells, input, fluxes,
        cell_sections, section_tables, section_bins, section_table_count);
    T err = UseKahan ? area_err_in[index] : T(0);
    const bool has_src = source_count != 0u && has_cell_source_dev(index, source_count, source_bits);
    const bool has_st = storage_lat != nullptr;
    if (has_src || has_st) {
        const T q_src = has_src
            ? cell_lateral_q_dev(index, forcing_time, source_count,
                                 source_bits, source_spans, sources, samples)
            : T(0);
        const T q_st = has_st ? storage_lat[index] : T(0);
        detail::LateralIncrement<T> lat{};
        return advance_compensated_lateral_dev<false, T, UseKahan>(
            cell, state, water.u, err, left, {right.mass, right.left_momentum}, q_src + q_st, dt, lat, sec).state;
    }
    return advance_compensated_dev<false, T, UseKahan>(
        cell, state, err, left, {right.mass, right.left_momentum}, dt, sec).state;
}

template<class T, bool UseKahan, bool UseWarpShuffle, bool HasTables>
__global__ void update_cells_kernel(const Cell<T>* __restrict__ cells,
                                    const Links* __restrict__ links,
                                    const State<T>* __restrict__ input,
                                    State<T>* __restrict__ output,
                                    const T* __restrict__ area_err_in,
                                    T* __restrict__ area_err_out,
                                    const PortFlux<T>* __restrict__ fluxes,
                                    const DeviceOptions<T>* __restrict__ opts_ptr,
                                    ControlBlock<T>* __restrict__ ctrl,
                                    T* __restrict__ partials,
                                    const DeviceGauge<T>* __restrict__ gauges,
                                    DeviceSample<T>* __restrict__ samples,
                                    const Index* __restrict__ source_bits,
                                    const SourceSpan* __restrict__ source_spans,
                                    const LateralSource<T>* __restrict__ sources,
                                    const BoundarySample<T>* __restrict__ boundary_samples,
                                    Volume<T>* __restrict__ volumes,
                                    const T* __restrict__ storage_lat,
                                    const CellSection<T>* __restrict__ cell_sections,
                                    const SectionTableHeader<T>* __restrict__ section_tables,
                                    const SectionBin<T>* __restrict__ section_bins) {
    const T dt = ctrl->dt;
    if (!(dt > T(0))) {
        return;
    }
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    const Index lane = threadIdx.x & (warp_width - 1u);
    const Index cell_index = UseWarpShuffle ? (gid - (gid / warp_width) - 1u) : gid;
    const bool valid_cell = cell_index < options.cells;

    using SecT = std::conditional_t<HasTables, Section<T>, NoSection>;
    Cell<T> cell{};
    State<T> state{};
    Links link{};
    SecT sec{};
    detail::Water<T> water{};
    InterfaceFlux<T> right{};
    if (valid_cell) {
        cell = cells[cell_index];
        state = input[cell_index];
        link = links[cell_index];
        sec = cell_section_dev<T, HasTables>(
            cell_index, cell_sections, section_tables, section_bins, options.section_tables);
        water = detail::water(cell, state, sec);
        right = right_face_dev<T, HasTables>(
            link.right, cell, water, sec, cells, input, fluxes,
            cell_sections, section_tables, section_bins, options.section_tables);
    }

    T preceding_mass = T(0);
    T preceding_rmom = T(0);
    if constexpr (UseWarpShuffle) {
        preceding_mass = __shfl_up_sync(0xffffffffu, right.mass, 1);
        preceding_rmom = __shfl_up_sync(0xffffffffu, right.right_momentum, 1);
    }

    T rate = T(0);
    const bool active_lane = (!UseWarpShuffle || lane != 0u) && valid_cell;
    if (active_lane) {
        const PortFlux<T> left =
            (UseWarpShuffle && cell_index > 0u && link.left == cell_index - 1u)
                ? PortFlux<T>{preceding_mass, preceding_rmom}
                : left_face_dev<T, HasTables>(
                      link.left, cell, water, sec, cells, input, fluxes,
                      cell_sections, section_tables, section_bins, options.section_tables);
        T err = UseKahan ? area_err_in[cell_index] : T(0);
        detail::UpdatedCell<T> update;
        const bool has_src = options.sources != 0u && has_cell_source_dev(cell_index, options.sources, source_bits);
        const bool has_st = storage_lat != nullptr;
        if (has_src || has_st) {
            const T q_src = has_src
                ? cell_lateral_q_dev(cell_index, ctrl->forcing_time, options.sources,
                                     source_bits, source_spans, sources, boundary_samples)
                : T(0);
            const T q_st = has_st ? storage_lat[cell_index] : T(0);
            detail::LateralIncrement<T> lat{};
            update = advance_compensated_lateral_dev<true, T, UseKahan>(
                cell, state, water.u, err, left, {right.mass, right.left_momentum}, q_src + q_st, dt, lat, sec);
            if (has_src) {
                const SourceSpan span = source_spans[cell_index];
                const Index vol_idx = options.boundaries + span.volume_slot;
                Volume<T> vol = volumes[vol_idx];
                const T ext_vol = lat.volume - dt * q_st;
                accumulate_val<T, UseKahan>(ext_vol, vol.net, vol.net_error);
                accumulate_val<T, UseKahan>(abs_scalar(ext_vol), vol.gross, vol.gross_error);
                volumes[vol_idx] = vol;
            }
        } else {
            update = advance_compensated_dev<true, T, UseKahan>(
                cell, state, err, left, {right.mass, right.left_momentum}, dt, sec);
        }
        const State<T> next = update.state;
        rate = checked_rate(next, detail::rate(cell, detail::water(cell, update.h, next, sec), sec), &ctrl->errors);
        output[cell_index] = next;
        if constexpr (UseKahan) {
            area_err_out[cell_index] = err;
        }
        if (ctrl->flux_sample != no_sample) {
            // This step's fluxes are those of the state at the sample it starts from. Each output
            // gauge has exactly one writer.
            for (std::size_t j = cell_index; j < options.gauges; j += options.cells) {
                const DeviceGauge<T> gauge = gauges[j];
                const FaceMasses<T> faces = gauge.cell == cell_index
                    ? FaceMasses<T>{left.mass, right.mass}
                    : cell_face_masses_dev<T, HasTables>(gauge.cell, cells, links, input, fluxes,
                                                          cell_sections, section_tables, section_bins,
                                                          options.section_tables);
                samples[static_cast<std::size_t>(ctrl->flux_sample) * options.gauges + j].discharge =
                    gauge_discharge(faces.left, faces.right, gauge.position);
            }
        }
        if (ctrl->write_sample != 0u) {
            for (std::size_t j = cell_index; j < options.gauges; j += options.cells) {
                const Index gauge = gauges[j].cell;
                const Cell<T> section = cells[gauge];
                const auto gauge_sec =
                    gauge == cell_index
                        ? sec
                        : cell_section_dev<T, HasTables>(
                              gauge, cell_sections, section_tables, section_bins, options.section_tables);
                const State<T> gauge_state =
                    gauge == cell_index
                        ? next
                        : step_cell_dev<T, UseKahan, HasTables>(
                              gauge, section, dt, ctrl->forcing_time, options.sources,
                              cells, links, input, area_err_in, fluxes,
                              source_bits, source_spans, sources, boundary_samples, storage_lat,
                              cell_sections, section_tables, section_bins, options.section_tables);
                samples[static_cast<std::size_t>(ctrl->interval) * options.gauges + j].stage =
                    gauge_stage_dev(section, gauge_state, gauge_sec);
            }
        }
    }
    const T maximum = block_max<T, block_width>(rate);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = maximum;
    }
}

template<class T, bool HasTables>
__device__ __forceinline__ CellReconstruction<T> reconstruct_dev(
    Index gid, const Cell<T>* __restrict__ cells,
    const Links* __restrict__ links, const State<T>* __restrict__ input,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index section_table_count) {
    const Cell<T> cell = cells[gid];
    const State<T> state = input[gid];
    const Links link = links[gid];
    const bool has_left = (link.left & port_bit) == 0u;
    const bool has_right = (link.right & port_bit) == 0u;
    Cell<T> left = has_left ? cells[link.left] : cell;
    State<T> left_state = has_left ? input[link.left] : state;
    Cell<T> right = has_right ? cells[link.right] : cell;
    State<T> right_state = has_right ? input[link.right] : state;
    const auto sec = cell_section_dev<T, HasTables>(
        gid, cell_sections, section_tables, section_bins, section_table_count);
    auto sec_l = has_left
        ? cell_section_dev<T, HasTables>(link.left, cell_sections, section_tables, section_bins, section_table_count)
        : sec;
    auto sec_r = has_right
        ? cell_section_dev<T, HasTables>(link.right, cell_sections, section_tables, section_bins, section_table_count)
        : sec;
    // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot of its port side.
    bool has_far = false;
    if (reach_end(link)) {
        const Index far = far_cell(link, links[lone_neighbour(link)]);
        has_far = (far & port_bit) == 0u;
        if (has_far && has_left) {
            right = cells[far];
            right_state = input[far];
            sec_r = cell_section_dev<T, HasTables>(far, cell_sections, section_tables, section_bins, section_table_count);
        }
        if (has_far && has_right) {
            left = cells[far];
            left_state = input[far];
            sec_l = cell_section_dev<T, HasTables>(far, cell_sections, section_tables, section_bins, section_table_count);
        }
    }
    return reconstruct_cell(cell, state, has_left, left, left_state, has_right, right, right_state, has_far,
                            sec, sec_l, sec_r);
}

template<class T, bool HasTables>
__device__ __forceinline__ ReconstructedFace<T> endpoint_dev(
    Port port, const Cell<T>* __restrict__ cells,
    const Links* __restrict__ links, const State<T>* __restrict__ input,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index section_table_count) {
    return endpoint_face(port, reconstruct_dev<T, HasTables>(
        port.cell, cells, links, input,
        cell_sections, section_tables, section_bins, section_table_count));
}

template<class T>
__device__ __forceinline__ void store_port_flux_dev(
    Index port, PortFlux<T> flux, T correction,
    PortFlux<T>* __restrict__ fluxes, unsigned int* errors) {
    flux.momentum += correction;
    if (!finite_flux(flux)) {
        atomicOr(errors, err_invalid_flux);
    }
    fluxes[port] = flux;
}

// The left and right face mass fluxes of cell i in the state `input`, ports from `fluxes`.
template<class T, bool HasTables>
__device__ __forceinline__ FaceMasses<T> muscl_face_masses_dev(
    Index i, const Cell<T>* __restrict__ cells, const Links* __restrict__ links,
    const State<T>* __restrict__ input, const PortFlux<T>* __restrict__ fluxes,
    const CellSection<T>* __restrict__ cell_sections,
    const SectionTableHeader<T>* __restrict__ section_tables,
    const SectionBin<T>* __restrict__ section_bins,
    Index section_table_count) {
    const CellReconstruction<T> recon = reconstruct_dev<T, HasTables>(
        i, cells, links, input, cell_sections, section_tables, section_bins, section_table_count);
    const Links link = links[i];
    const auto sec = cell_section_dev<T, HasTables>(i, cell_sections, section_tables, section_bins, section_table_count);
    T left = T(0);
    if (link.left & port_bit) {
        left = fluxes[link.left & ~port_bit].mass;
    } else {
        const ReconstructedFace<T> neighbour = reconstruct_dev<T, HasTables>(
            link.left, cells, links, input, cell_sections, section_tables, section_bins, section_table_count).right;
        const auto sec_l = cell_section_dev<T, HasTables>(
            link.left, cell_sections, section_tables, section_bins, section_table_count);
        left = muscl_flux(neighbour, recon.left, sec_l, sec).mass;
    }
    T right = T(0);
    if (link.right & port_bit) {
        right = fluxes[link.right & ~port_bit].mass;
    } else {
        const ReconstructedFace<T> neighbour = reconstruct_dev<T, HasTables>(
            link.right, cells, links, input, cell_sections, section_tables, section_bins, section_table_count).left;
        const auto sec_r = cell_section_dev<T, HasTables>(
            link.right, cell_sections, section_tables, section_bins, section_table_count);
        right = muscl_flux(recon.right, neighbour, sec, sec_r).mass;
    }
    return {left, right};
}

template<class T, bool UseKahan, bool HasTables>
__global__ void rk_series_endpoints_kernel(const Cell<T>* __restrict__ cells,
                                           const Links* __restrict__ links,
                                           const Port* __restrict__ ports,
                                           const Boundary<T>* __restrict__ boundaries,
                                           const BoundarySample<T>* __restrict__ samples,
                                           const Junction* __restrict__ junctions,
                                           const Structure<T>* __restrict__ structures,
                                           const State<T>* __restrict__ input,
                                           PortFlux<T>* __restrict__ fluxes,
                                           const DeviceOptions<T>* __restrict__ opts_ptr,
                                           ControlBlock<T>* __restrict__ ctrl,
                                           Volume<T>* __restrict__ volumes,
                                           Index phase,
                                           const CellSection<T>* __restrict__ cell_sections,
                                           const SectionTableHeader<T>* __restrict__ section_tables,
                                           const SectionBin<T>* __restrict__ section_bins) {
    const T dt = ctrl->dt;
    // A step with no time to advance does nothing, except the pass after the last step, which
    // needs the endpoint fluxes of the final state for its gauges.
    if (!(dt > T(0)) && ctrl->flux_sample == no_sample) {
        return;
    }
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < options.boundaries) {
        const Boundary<T> boundary = boundaries[gid];
        const Port port = ports[boundary.port];
        const ReconstructedFace<T> face = endpoint_dev<T, HasTables>(
            port, cells, links, input, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec = cell_section_dev<T, HasTables>(
            port.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const T time = ctrl->forcing_time + (phase == 0u ? T(0) : dt);
        const PortFlux<T> flux = boundary_flux(face_geometry(face, cells[port.cell].manning),
                                               face_state(face, sec),
                                               port, boundary, time, samples, sec);
        store_port_flux_dev(boundary.port, flux, face.pressure_correction, fluxes, &ctrl->errors);
        if (dt > T(0)) {
            Volume<T> volume = volumes[gid];
            const T inward = port.end == left_end ? flux.mass : -flux.mass;
            accumulate_val<T, UseKahan>(inward * (T(0.5) * dt), volume.net, volume.net_error);
            accumulate_val<T, UseKahan>(abs_scalar(inward) * (T(0.5) * dt), volume.gross, volume.gross_error);
            volumes[gid] = volume;
        }
    } else if (gid - options.boundaries < options.junctions) {
        const Junction junction = junctions[gid - options.boundaries];
        const Port first = ports[junction.ports[0]];
        const Port second = ports[junction.ports[1]];
        const Port third = ports[junction.ports[2]];
        const ReconstructedFace<T> f1 = endpoint_dev<T, HasTables>(
            first, cells, links, input, cell_sections, section_tables, section_bins, options.section_tables);
        const ReconstructedFace<T> f2 = endpoint_dev<T, HasTables>(
            second, cells, links, input, cell_sections, section_tables, section_bins, options.section_tables);
        const ReconstructedFace<T> f3 = endpoint_dev<T, HasTables>(
            third, cells, links, input, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec1 = cell_section_dev<T, HasTables>(
            first.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec2 = cell_section_dev<T, HasTables>(
            second.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec3 = cell_section_dev<T, HasTables>(
            third.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const JunctionFlux<T> flux = junction_flux(
            face_geometry(f1), face_state(f1, sec1), first,
            face_geometry(f2), face_state(f2, sec2), second,
            face_geometry(f3), face_state(f3, sec3), third,
            sec1, sec2, sec3);
        store_port_flux_dev(junction.ports[0], flux.first, f1.pressure_correction, fluxes, &ctrl->errors);
        store_port_flux_dev(junction.ports[1], flux.second, f2.pressure_correction, fluxes, &ctrl->errors);
        store_port_flux_dev(junction.ports[2], flux.third, f3.pressure_correction, fluxes, &ctrl->errors);
    } else if (gid - options.boundaries - options.junctions < options.structures) {
        const Index sid = gid - options.boundaries - options.junctions;
        const Structure<T> st = structures[sid];
        if (st.group_count == 0u) {
            return;
        }
        const Port first = ports[st.ports[0]];
        const Port second = ports[st.ports[1]];
        const ReconstructedFace<T> f1 = endpoint_dev<T, HasTables>(
            first, cells, links, input, cell_sections, section_tables, section_bins, options.section_tables);
        const ReconstructedFace<T> f2 = endpoint_dev<T, HasTables>(
            second, cells, links, input, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec1 = cell_section_dev<T, HasTables>(
            first.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const auto sec2 = cell_section_dev<T, HasTables>(
            second.cell, cell_sections, section_tables, section_bins, options.section_tables);
        const T time = ctrl->forcing_time + (phase == 0u ? T(0) : dt);
        const StructureFlux<T> flux = structure_group_flux(
            face_geometry(f1), face_state(f1, sec1), first,
            face_geometry(f2), face_state(f2, sec2), second,
            structures, sid, time,
            cells, input, samples,
            cell_sections, section_tables, section_bins,
            HasTables ? options.section_tables : 0u,
            sec1, sec2);
        store_port_flux_dev(st.ports[0], flux.first, f1.pressure_correction, fluxes, &ctrl->errors);
        store_port_flux_dev(st.ports[1], flux.second, f2.pressure_correction, fluxes, &ctrl->errors);
    }
}

template<class T, bool UseKahan, bool UseWarpShuffle, bool HasTables>
__global__ void rk_predict_kernel(const Cell<T>* __restrict__ cells,
                                  const Links* __restrict__ links,
                                  const State<T>* __restrict__ input,
                                  State<T>* __restrict__ output,
                                  const PortFlux<T>* __restrict__ fluxes,
                                  const DeviceOptions<T>* __restrict__ opts_ptr,
                                  ControlBlock<T>* __restrict__ ctrl,
                                  const T* __restrict__ area_err_in,
                                  RKCarry<T>* __restrict__ carry_out,
                                  const Index* __restrict__ source_bits,
                                  const SourceSpan* __restrict__ source_spans,
                                  const LateralSource<T>* __restrict__ sources,
                                  const BoundarySample<T>* __restrict__ samples,
                                  Volume<T>* __restrict__ volumes,
                                  const T* __restrict__ storage_lat,
                                  const DeviceGauge<T>* __restrict__ gauges,
                                  DeviceSample<T>* __restrict__ gauge_samples,
                                  const CellSection<T>* __restrict__ cell_sections,
                                  const SectionTableHeader<T>* __restrict__ section_tables,
                                  const SectionBin<T>* __restrict__ section_bins) {
    const T dt = ctrl->dt;
    if (!(dt > T(0))) {
        return;
    }
    [[maybe_unused]] __shared__ ReconstructedFace<T> shared_left[UseWarpShuffle ? block_width : 1];
    const DeviceOptions<T> options = *opts_ptr;
    const Index tid = threadIdx.x;
    const Index gid = blockIdx.x * blockDim.x + tid;
    const Index lane = tid & (warp_width - 1u);
    const Index cell_index = UseWarpShuffle ? (gid - (gid / warp_width) - 1u) : gid;
    const bool valid_cell = cell_index < options.cells;

    using SecT = std::conditional_t<HasTables, Section<T>, NoSection>;
    Cell<T> cell{};
    State<T> stage_state{};
    Links link{};
    SecT sec{};
    CellReconstruction<T> recon{};
    if (valid_cell) {
        cell = cells[cell_index];
        stage_state = input[cell_index];
        link = links[cell_index];
        sec = cell_section_dev<T, HasTables>(
            cell_index, cell_sections, section_tables, section_bins, options.section_tables);
        const bool has_left = (link.left & port_bit) == 0u;
        const bool has_right = (link.right & port_bit) == 0u;
        auto sec_l = has_left
            ? cell_section_dev<T, HasTables>(link.left, cell_sections, section_tables, section_bins, options.section_tables)
            : sec;
        auto sec_r = has_right
            ? cell_section_dev<T, HasTables>(link.right, cell_sections, section_tables, section_bins, options.section_tables)
            : sec;
        Cell<T> left = has_left ? cells[link.left] : cell;
        State<T> left_state = has_left ? input[link.left] : stage_state;
        Cell<T> right = has_right ? cells[link.right] : cell;
        State<T> right_state = has_right ? input[link.right] : stage_state;
        // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot of its port side.
        bool has_far = false;
        if (reach_end(link)) {
            const Index far = far_cell(link, links[lone_neighbour(link)]);
            has_far = (far & port_bit) == 0u;
            if (has_far && has_left) {
                right = cells[far];
                right_state = input[far];
                sec_r = cell_section_dev<T, HasTables>(far, cell_sections, section_tables, section_bins, options.section_tables);
            }
            if (has_far && has_right) {
                left = cells[far];
                left_state = input[far];
                sec_l = cell_section_dev<T, HasTables>(far, cell_sections, section_tables, section_bins, options.section_tables);
            }
        }
        recon = reconstruct_cell(cell, stage_state, has_left, left, left_state,
                                 has_right, right, right_state, has_far, sec, sec_l, sec_r);
        if constexpr (UseWarpShuffle) {
            shared_left[tid] = recon.left;
        }
    }
    if constexpr (UseWarpShuffle) {
        __syncthreads();
    }

    InterfaceFlux<T> right{};
    if (valid_cell) {
        if (link.right & port_bit) {
            const PortFlux<T> flux = fluxes[link.right & ~port_bit];
            right = {flux.mass, flux.momentum, T(0)};
        } else {
            const auto sec_r = cell_section_dev<T, HasTables>(
                link.right, cell_sections, section_tables, section_bins, options.section_tables);
            if constexpr (UseWarpShuffle) {
                const Index next_tid = (lane + 1u < warp_width) ? (tid + 1u) : (tid + 2u);
                const ReconstructedFace<T> right_left =
                    (link.right == cell_index + 1u && next_tid < block_width)
                        ? shared_left[next_tid]
                        : reconstruct_dev<T, HasTables>(
                              link.right, cells, links, input,
                              cell_sections, section_tables, section_bins, options.section_tables).left;
                right = muscl_flux(recon.right, right_left, sec, sec_r);
            } else {
                const ReconstructedFace<T> right_left = reconstruct_dev<T, HasTables>(
                    link.right, cells, links, input,
                    cell_sections, section_tables, section_bins, options.section_tables).left;
                right = muscl_flux(recon.right, right_left, sec, sec_r);
            }
        }
    }

    T preceding_mass = T(0);
    T preceding_rmom = T(0);
    if constexpr (UseWarpShuffle) {
        preceding_mass = __shfl_up_sync(0xffffffffu, right.mass, 1);
        preceding_rmom = __shfl_up_sync(0xffffffffu, right.right_momentum, 1);
    }

    const bool active_lane = (!UseWarpShuffle || lane != 0u) && valid_cell;
    if (active_lane) {
        PortFlux<T> left;
        if (UseWarpShuffle && cell_index > 0u && link.left == cell_index - 1u) {
            left = {preceding_mass, preceding_rmom};
        } else if (link.left & port_bit) {
            left = fluxes[link.left & ~port_bit];
        } else {
            const ReconstructedFace<T> left_right = reconstruct_dev<T, HasTables>(
                link.left, cells, links, input,
                cell_sections, section_tables, section_bins, options.section_tables).right;
            const auto sec_l = cell_section_dev<T, HasTables>(
                link.left, cell_sections, section_tables, section_bins, options.section_tables);
            const InterfaceFlux<T> face = muscl_flux(left_right, recon.left, sec_l, sec);
            left = {face.mass, face.right_momentum};
        }
        const T ratio = dt / cell.dx;
        const T delta_a_face = ratio * (left.mass - right.mass);
        T a = stage_state.area;
        T err = UseKahan ? area_err_in[cell_index] : T(0);
        T delta_a_total = delta_a_face;
        T dq1 = ratio * (left.momentum - right.left_momentum);
        const bool has_src = options.sources != 0u && has_cell_source_dev(cell_index, options.sources, source_bits);
        const bool has_st = storage_lat != nullptr;
        if (has_src || has_st) {
            const T q_src = has_src
                ? cell_lateral_q_dev(cell_index, ctrl->forcing_time, options.sources,
                                     source_bits, source_spans, sources, samples)
                : T(0);
            const T q_st = has_st ? storage_lat[cell_index] : T(0);
            const T q_lat = q_src + q_st;
            const T true_start_a = max_scalar(T(0), UseKahan ? (stage_state.area - err) : stage_state.area);
            const T a_avail = max_scalar(T(0), true_start_a + delta_a_face);
            const T u = detail::water(cell, stage_state, sec).u;
            const auto lat = detail::resolve_lateral(cell, u, a_avail, q_lat, dt);
            if (lat.clamped_to_dry) {
                a = T(0);
                delta_a_total = -true_start_a;
            } else {
                delta_a_total = delta_a_face + lat.delta_area;
                accumulate_val<T, UseKahan>(delta_a_total, a, err);
            }
            dq1 += lat.delta_discharge;
            if (has_src) {
                const SourceSpan span = source_spans[cell_index];
                const Index vol_idx = options.boundaries + span.volume_slot;
                Volume<T> vol = volumes[vol_idx];
                const T ext_vol = lat.volume - dt * q_st;
                accumulate_val<T, UseKahan>(T(0.5) * ext_vol, vol.net, vol.net_error);
                accumulate_val<T, UseKahan>(T(0.5) * abs_scalar(ext_vol), vol.gross, vol.gross_error);
                volumes[vol_idx] = vol;
            }
        } else {
            accumulate_val<T, UseKahan>(delta_a_total, a, err);
        }
        const IMEXStage1<T> s1 = imex_stage1(cell, stage_state, a, dq1, dt, sec);
        const State<T> next{a, s1.q1};
        if (!valid_state(next)) {
            atomicOr(&ctrl->errors, err_invalid_rk_stage);
        }
        output[cell_index] = next;
        carry_out[cell_index] = {delta_a_total, s1.q_part, s1.theta};
        if (ctrl->flux_sample != no_sample) {
            // The predictor's fluxes are those of the state at the sample this step starts from.
            // Each output gauge has exactly one writer.
            for (std::size_t j = cell_index; j < options.gauges; j += options.cells) {
                const DeviceGauge<T> gauge = gauges[j];
                const FaceMasses<T> faces = gauge.cell == cell_index
                    ? FaceMasses<T>{left.mass, right.mass}
                    : muscl_face_masses_dev<T, HasTables>(gauge.cell, cells, links, input, fluxes,
                                                           cell_sections, section_tables, section_bins,
                                                           options.section_tables);
                gauge_samples[static_cast<std::size_t>(ctrl->flux_sample) * options.gauges + j].discharge =
                    gauge_discharge(faces.left, faces.right, gauge.position);
            }
        }
    }
}

template<class T, bool UseKahan, bool UseWarpShuffle, bool HasTables>
__global__ void rk_finish_kernel(const Cell<T>* __restrict__ cells,
                                 const Links* __restrict__ links,
                                 const State<T>* __restrict__ start_states,
                                 const State<T>* __restrict__ stage,
                                 State<T>* __restrict__ output,
                                 const PortFlux<T>* __restrict__ fluxes,
                                 const DeviceOptions<T>* __restrict__ opts_ptr,
                                 ControlBlock<T>* __restrict__ ctrl,
                                 const T* __restrict__ area_err_in,
                                 T* __restrict__ area_err_out,
                                 const RKCarry<T>* __restrict__ carry_in,
                                 T* __restrict__ partials,
                                 const Index* __restrict__ source_bits,
                                 const SourceSpan* __restrict__ source_spans,
                                 const LateralSource<T>* __restrict__ sources,
                                 const BoundarySample<T>* __restrict__ samples,
                                 Volume<T>* __restrict__ volumes,
                                 const T* __restrict__ storage_lat,
                                 const CellSection<T>* __restrict__ cell_sections,
                                 const SectionTableHeader<T>* __restrict__ section_tables,
                                 const SectionBin<T>* __restrict__ section_bins) {
    const T dt = ctrl->dt;
    if (!(dt > T(0))) {
        return;
    }
    [[maybe_unused]] __shared__ ReconstructedFace<T> shared_left[UseWarpShuffle ? block_width : 1];
    const DeviceOptions<T> options = *opts_ptr;
    const Index tid = threadIdx.x;
    const Index gid = blockIdx.x * blockDim.x + tid;
    const Index lane = tid & (warp_width - 1u);
    const Index cell_index = UseWarpShuffle ? (gid - (gid / warp_width) - 1u) : gid;
    const bool valid_cell = cell_index < options.cells;

    using SecT = std::conditional_t<HasTables, Section<T>, NoSection>;
    Cell<T> cell{};
    State<T> stage_state{};
    Links link{};
    SecT sec{};
    CellReconstruction<T> recon{};
    if (valid_cell) {
        cell = cells[cell_index];
        stage_state = stage[cell_index];
        link = links[cell_index];
        sec = cell_section_dev<T, HasTables>(
            cell_index, cell_sections, section_tables, section_bins, options.section_tables);
        const bool has_left = (link.left & port_bit) == 0u;
        const bool has_right = (link.right & port_bit) == 0u;
        auto sec_l = has_left
            ? cell_section_dev<T, HasTables>(link.left, cell_sections, section_tables, section_bins, options.section_tables)
            : sec;
        auto sec_r = has_right
            ? cell_section_dev<T, HasTables>(link.right, cell_sections, section_tables, section_bins, options.section_tables)
            : sec;
        Cell<T> left = has_left ? cells[link.left] : cell;
        State<T> left_state = has_left ? stage[link.left] : stage_state;
        Cell<T> right = has_right ? cells[link.right] : cell;
        State<T> right_state = has_right ? stage[link.right] : stage_state;
        // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot of its port side.
        bool has_far = false;
        if (reach_end(link)) {
            const Index far = far_cell(link, links[lone_neighbour(link)]);
            has_far = (far & port_bit) == 0u;
            if (has_far && has_left) {
                right = cells[far];
                right_state = stage[far];
                sec_r = cell_section_dev<T, HasTables>(far, cell_sections, section_tables, section_bins, options.section_tables);
            }
            if (has_far && has_right) {
                left = cells[far];
                left_state = stage[far];
                sec_l = cell_section_dev<T, HasTables>(far, cell_sections, section_tables, section_bins, options.section_tables);
            }
        }
        recon = reconstruct_cell(cell, stage_state, has_left, left, left_state,
                                 has_right, right, right_state, has_far, sec, sec_l, sec_r);
        if constexpr (UseWarpShuffle) {
            shared_left[tid] = recon.left;
        }
    }
    if constexpr (UseWarpShuffle) {
        __syncthreads();
    }

    InterfaceFlux<T> right{};
    if (valid_cell) {
        if (link.right & port_bit) {
            const PortFlux<T> flux = fluxes[link.right & ~port_bit];
            right = {flux.mass, flux.momentum, T(0)};
        } else {
            const auto sec_r = cell_section_dev<T, HasTables>(
                link.right, cell_sections, section_tables, section_bins, options.section_tables);
            if constexpr (UseWarpShuffle) {
                const Index next_tid = (lane + 1u < warp_width) ? (tid + 1u) : (tid + 2u);
                const ReconstructedFace<T> right_left =
                    (link.right == cell_index + 1u && next_tid < block_width)
                        ? shared_left[next_tid]
                        : reconstruct_dev<T, HasTables>(
                              link.right, cells, links, stage,
                              cell_sections, section_tables, section_bins, options.section_tables).left;
                right = muscl_flux(recon.right, right_left, sec, sec_r);
            } else {
                const ReconstructedFace<T> right_left = reconstruct_dev<T, HasTables>(
                    link.right, cells, links, stage,
                    cell_sections, section_tables, section_bins, options.section_tables).left;
                right = muscl_flux(recon.right, right_left, sec, sec_r);
            }
        }
    }

    T preceding_mass = T(0);
    T preceding_rmom = T(0);
    if constexpr (UseWarpShuffle) {
        preceding_mass = __shfl_up_sync(0xffffffffu, right.mass, 1);
        preceding_rmom = __shfl_up_sync(0xffffffffu, right.right_momentum, 1);
    }

    T rate = T(0);
    const bool active_lane = (!UseWarpShuffle || lane != 0u) && valid_cell;
    if (active_lane) {
        PortFlux<T> left;
        if (UseWarpShuffle && cell_index > 0u && link.left == cell_index - 1u) {
            left = {preceding_mass, preceding_rmom};
        } else if (link.left & port_bit) {
            left = fluxes[link.left & ~port_bit];
        } else {
            const ReconstructedFace<T> left_right = reconstruct_dev<T, HasTables>(
                link.left, cells, links, stage,
                cell_sections, section_tables, section_bins, options.section_tables).right;
            const auto sec_l = cell_section_dev<T, HasTables>(
                link.left, cell_sections, section_tables, section_bins, options.section_tables);
            const InterfaceFlux<T> face = muscl_flux(left_right, recon.left, sec_l, sec);
            left = {face.mass, face.right_momentum};
        }
        const T ratio = dt / cell.dx;
        const T delta_a_face2 = ratio * (left.mass - right.mass);
        T delta_a2 = delta_a_face2;
        T euler_area = stage_state.area + delta_a2;
        T dq2 = ratio * (left.momentum - right.left_momentum);
        const bool has_src = options.sources != 0u && has_cell_source_dev(cell_index, options.sources, source_bits);
        const bool has_st = storage_lat != nullptr;
        if (has_src || has_st) {
            const T q_src2 = has_src
                ? cell_lateral_q_dev(cell_index, ctrl->forcing_time + dt, options.sources,
                                     source_bits, source_spans, sources, samples)
                : T(0);
            const T q_st2 = has_st ? storage_lat[cell_index] : T(0);
            const T q_lat2 = q_src2 + q_st2;
            const T a_avail2 = max_scalar(T(0), stage_state.area + delta_a_face2);
            const T u2 = detail::water(cell, stage_state, sec).u;
            const auto lat2 = detail::resolve_lateral(cell, u2, a_avail2, q_lat2, dt);
            delta_a2 = lat2.clamped_to_dry ? -max_scalar(T(0), stage_state.area)
                                           : (delta_a_face2 + lat2.delta_area);
            euler_area = lat2.clamped_to_dry ? T(0) : (stage_state.area + delta_a2);
            dq2 += lat2.delta_discharge;
            if (has_src) {
                const SourceSpan span = source_spans[cell_index];
                const Index vol_idx = options.boundaries + span.volume_slot;
                Volume<T> vol = volumes[vol_idx];
                const T ext_vol2 = lat2.volume - dt * q_st2;
                accumulate_val<T, UseKahan>(T(0.5) * ext_vol2, vol.net, vol.net_error);
                accumulate_val<T, UseKahan>(T(0.5) * abs_scalar(ext_vol2), vol.gross, vol.gross_error);
                volumes[vol_idx] = vol;
            }
        }
        if (!(euler_area >= T(0) && finite_scalar(euler_area) && finite_scalar(dq2))) {
            atomicOr(&ctrl->errors, err_invalid_rk_stage);
        }
        const State<T> u0 = start_states[cell_index];
        const RKCarry<T> carry = carry_in[cell_index];
        T combined_area = u0.area;
        T err = UseKahan ? area_err_in[cell_index] : T(0);
        accumulate_val<T, UseKahan>(T(0.5) * (carry.delta_area + delta_a2), combined_area, err);
        const auto upd2 = imex_stage2<true>(
            cell, u0, carry.q_part, carry.theta, combined_area, euler_area, dq2, dt, sec);
        const State<T> next = upd2.state;
        rate = checked_rate(next, detail::rate(cell, detail::water(cell, upd2.h, next, sec), sec), &ctrl->errors);
        output[cell_index] = next;
        if constexpr (UseKahan) {
            area_err_out[cell_index] = err;
        }
    }
    const T maximum = block_max<T, block_width>(rate);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = maximum;
    }
}

template<class T>
__global__ void stream_triad_kernel(T* __restrict__ a, const T* __restrict__ b,
                                    const T* __restrict__ c, T scalar, std::size_t n) {
    const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid < n) {
        a[gid] = b[gid] + scalar * c[gid];
    }
}

template<class T, bool HasTables>
__global__ void rk_samples_kernel(const Cell<T>* __restrict__ cells,
                                  const State<T>* __restrict__ output,
                                  const DeviceOptions<T>* __restrict__ opts_ptr,
                                  const ControlBlock<T>* __restrict__ ctrl,
                                  const DeviceGauge<T>* __restrict__ gauges,
                                  DeviceSample<T>* __restrict__ samples,
                                  const CellSection<T>* __restrict__ cell_sections,
                                  const SectionTableHeader<T>* __restrict__ section_tables,
                                  const SectionBin<T>* __restrict__ section_bins) {
    if (ctrl->write_sample == 0u) {
        return;
    }
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < options.gauges) {
        const Index cell = gauges[gid].cell;
        const auto sec = cell_section_dev<T, HasTables>(
            cell, cell_sections, section_tables, section_bins, options.section_tables);
        samples[static_cast<std::size_t>(ctrl->interval) * options.gauges + gid].stage =
            gauge_stage_dev(cells[cell], output[cell], sec);
    }
}

// After the last step: each cell's face-mean mass flux in the final state, and the gauge
// discharges of the last sample, from the endpoint fluxes the pass computed first.
template<class T, bool HasTables>
__global__ void final_fluxes_kernel(const Cell<T>* __restrict__ cells,
                                    const Links* __restrict__ links,
                                    const State<T>* __restrict__ input,
                                    const PortFlux<T>* __restrict__ fluxes,
                                    const DeviceOptions<T>* __restrict__ opts_ptr,
                                    const ControlBlock<T>* __restrict__ ctrl,
                                    const DeviceGauge<T>* __restrict__ gauges,
                                    DeviceSample<T>* __restrict__ samples,
                                    T* __restrict__ final_flux,
                                    const CellSection<T>* __restrict__ cell_sections,
                                    const SectionTableHeader<T>* __restrict__ section_tables,
                                    const SectionBin<T>* __restrict__ section_bins) {
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= options.cells) {
        return;
    }
    const FaceMasses<T> own = cell_face_masses_dev<T, HasTables>(
        gid, cells, links, input, fluxes, cell_sections, section_tables, section_bins, options.section_tables);
    final_flux[gid] = gauge_discharge(own.left, own.right, T(0.5));
    for (std::size_t j = gid; j < options.gauges; j += options.cells) {
        const DeviceGauge<T> gauge = gauges[j];
        const FaceMasses<T> faces = gauge.cell == gid
            ? own
            : cell_face_masses_dev<T, HasTables>(gauge.cell, cells, links, input, fluxes, cell_sections,
                                                  section_tables, section_bins, options.section_tables);
        samples[static_cast<std::size_t>(ctrl->flux_sample) * options.gauges + j].discharge =
            gauge_discharge(faces.left, faces.right, gauge.position);
    }
}

template<class T, bool HasTables>
__global__ void rk_final_fluxes_kernel(const Cell<T>* __restrict__ cells,
                                       const Links* __restrict__ links,
                                       const State<T>* __restrict__ input,
                                       const PortFlux<T>* __restrict__ fluxes,
                                       const DeviceOptions<T>* __restrict__ opts_ptr,
                                       const ControlBlock<T>* __restrict__ ctrl,
                                       const DeviceGauge<T>* __restrict__ gauges,
                                       DeviceSample<T>* __restrict__ samples,
                                       T* __restrict__ final_flux,
                                       const CellSection<T>* __restrict__ cell_sections,
                                       const SectionTableHeader<T>* __restrict__ section_tables,
                                       const SectionBin<T>* __restrict__ section_bins) {
    const DeviceOptions<T> options = *opts_ptr;
    const Index gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= options.cells) {
        return;
    }
    const FaceMasses<T> own = muscl_face_masses_dev<T, HasTables>(
        gid, cells, links, input, fluxes, cell_sections, section_tables, section_bins, options.section_tables);
    final_flux[gid] = gauge_discharge(own.left, own.right, T(0.5));
    for (std::size_t j = gid; j < options.gauges; j += options.cells) {
        const DeviceGauge<T> gauge = gauges[j];
        const FaceMasses<T> faces = gauge.cell == gid
            ? own
            : muscl_face_masses_dev<T, HasTables>(gauge.cell, cells, links, input, fluxes, cell_sections,
                                                   section_tables, section_bins, options.section_tables);
        samples[static_cast<std::size_t>(ctrl->flux_sample) * options.gauges + j].discharge =
            gauge_discharge(faces.left, faces.right, gauge.position);
    }
}

template<class T>
T as_scalar(double value) {
    const T result = static_cast<T>(value);
    if (!std::isfinite(result)) {
        throw std::invalid_argument("input exceeds CUDA scalar range");
    }
    return result;
}

template<class T>
T positive_scalar(double value) {
    const T result = as_scalar<T>(value);
    if (!(result > T(0))) {
        throw std::invalid_argument("positive input is too small for CUDA precision");
    }
    return result;
}

Index as_index(std::size_t count) {
    if (count > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("CUDA grid or sample count exceeds 32-bit indexing");
    }
    return static_cast<Index>(count);
}

Index groups_for(std::size_t count, Index width) {
    return as_index(count / width + (count % width != 0));
}

std::size_t align256(std::size_t bytes) {
    return (bytes + 255u) & ~std::size_t{255u};
}

bool env_flag(const char* name) {
    const char* raw = std::getenv(name);
    return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
}

struct CudaGraphHandle {
    cudaGraphExec_t exec = nullptr;
    ~CudaGraphHandle() {
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
        }
    }
    CudaGraphHandle() = default;
    CudaGraphHandle(const CudaGraphHandle&) = delete;
    CudaGraphHandle& operator=(const CudaGraphHandle&) = delete;
};

class CudaWorkspace {
public:
    static CudaWorkspace& thread_local_instance() {
        thread_local CudaWorkspace ws;
        return ws;
    }

    void ensure(int device_id, std::size_t device_bytes, std::size_t pinned_bytes) {
        if (initialized_ && device_id != device_id_) {
            release();
        }
        if (!initialized_) {
            VENANT_CUDA_CHECK(cudaSetDevice(device_id));
            std::size_t stack_limit = 0;
            if (cudaDeviceGetLimit(&stack_limit, cudaLimitStackSize) == cudaSuccess && stack_limit < 8192u) {
                VENANT_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 8192u));
            }
            VENANT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
            VENANT_CUDA_CHECK(cudaEventCreate(&ev_start_));
            VENANT_CUDA_CHECK(cudaEventCreate(&ev_stop_));
            device_id_ = device_id;
            initialized_ = true;
        }
        if (device_bytes > d_cap_) {
            if (d_arena_ != nullptr) {
                VENANT_CUDA_CHECK(cudaFree(d_arena_));
                d_arena_ = nullptr;
                d_cap_ = 0;
            }
            const std::size_t alloc_bytes = std::max<std::size_t>(device_bytes, 16u * 1024u * 1024u);
            VENANT_CUDA_CHECK(cudaMalloc(&d_arena_, alloc_bytes));
            d_cap_ = alloc_bytes;
        }
        if (pinned_bytes > h_cap_) {
            if (h_pinned_ != nullptr) {
                VENANT_CUDA_CHECK(cudaFreeHost(h_pinned_));
                h_pinned_ = nullptr;
                h_cap_ = 0;
            }
            const std::size_t alloc_bytes = std::max<std::size_t>(pinned_bytes, 4u * 1024u * 1024u);
            VENANT_CUDA_CHECK(cudaMallocHost(&h_pinned_, alloc_bytes));
            h_cap_ = alloc_bytes;
        }
    }

    void trim_if_huge() {
        constexpr std::size_t max_retained = 512ULL * 1024ULL * 1024ULL;
        if (h_cap_ > max_retained && h_pinned_ != nullptr) {
            cudaFreeHost(h_pinned_);
            h_pinned_ = nullptr;
            h_cap_ = 0;
        }
    }

    ~CudaWorkspace() {
        release();
    }

    cudaStream_t stream() const { return stream_; }
    cudaEvent_t ev_start() const { return ev_start_; }
    cudaEvent_t ev_stop() const { return ev_stop_; }
    unsigned char* d_bytes() const { return static_cast<unsigned char*>(d_arena_); }
    unsigned char* h_bytes() const { return static_cast<unsigned char*>(h_pinned_); }

private:
    CudaWorkspace() = default;

    void release() {
        if (d_arena_ != nullptr) {
            cudaFree(d_arena_);
            d_arena_ = nullptr;
            d_cap_ = 0;
        }
        if (h_pinned_ != nullptr) {
            cudaFreeHost(h_pinned_);
            h_pinned_ = nullptr;
            h_cap_ = 0;
        }
        if (ev_start_ != nullptr) {
            cudaEventDestroy(ev_start_);
            ev_start_ = nullptr;
        }
        if (ev_stop_ != nullptr) {
            cudaEventDestroy(ev_stop_);
            ev_stop_ = nullptr;
        }
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        initialized_ = false;
    }

    bool initialized_ = false;
    int device_id_ = -1;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_start_ = nullptr;
    cudaEvent_t ev_stop_ = nullptr;
    void* d_arena_ = nullptr;
    std::size_t d_cap_ = 0;
    void* h_pinned_ = nullptr;
    std::size_t h_cap_ = 0;
};

void check_errors(unsigned int errors) {
    if (errors & err_invalid_rk_stage) {
        throw std::runtime_error("CUDA SSPRK2 stage produced a nonfinite hydraulic state or negative area");
    }
    if (errors & err_invalid_state) {
        throw std::runtime_error("CUDA solver found a nonfinite hydraulic state or negative area");
    }
    if (errors & err_invalid_step) {
        throw std::runtime_error("CUDA solver time step did not advance the clock, or the step counter overflowed");
    }
}

template<class T>
std::vector<State<double>> read_device_states_as_double(const State<T>* d_ptr, std::size_t count,
                                                        cudaStream_t stream) {
    std::vector<State<T>> raw(count);
    if (count > 0) {
        VENANT_CUDA_CHECK(cudaMemcpyAsync(raw.data(), d_ptr, count * sizeof(State<T>),
                                         cudaMemcpyDeviceToHost, stream));
        VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<State<double>> out;
    out.reserve(count);
    for (const auto& s : raw) {
        out.push_back({static_cast<double>(s.area), static_cast<double>(s.discharge)});
    }
    return out;
}

template<class T, bool UseKahan, bool UseWarpShuffle, bool HasTables>
Result solve_cuda_impl(const Case& input, const Options& options, Scheme scheme, bool use_graph) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        throw std::runtime_error("no CUDA device available");
    }
    int device_id = 0;
    VENANT_CUDA_CHECK(cudaGetDevice(&device_id));
    cudaDeviceProp prop{};
    VENANT_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    const bool second_order = scheme == Scheme::second_order;
    constexpr Index update_payload = UseWarpShuffle ? (block_width - block_width / warp_width) : block_width;
    const Index endpoint_groups = groups_for(
        input.boundaries.size() + input.junctions.size() + input.structures.size(), block_width);
    const Index update_groups = groups_for(input.cells.size(), update_payload);
    const Index initial_groups = groups_for(input.gauges.size(), block_width);
    const Index sample_groups = initial_groups;

    const auto times = sample_times(options);
    if (!input.gauges.empty() &&
        times.size() > std::numeric_limits<Index>::max() / input.gauges.size()) {
        throw std::invalid_argument("too many CUDA hydrograph samples");
    }
    if (!input.storage_cells.empty() &&
        times.size() > std::numeric_limits<Index>::max() / input.storage_cells.size()) {
        throw std::invalid_argument("too many CUDA storage samples");
    }
    const std::size_t sample_count = times.size() * input.gauges.size();
    const std::size_t storage_cell_count = input.storage_cells.size();
    const std::size_t storage_link_count = input.storage_links.size();
    const bool has_storage = storage_cell_count > 0;
    const std::size_t storage_sample_count = times.size() * storage_cell_count;
    const Index interval_count = as_index(times.size() - 1);

    std::vector<Index> source_bits((input.cells.size() + 31) / 32, 0);
    std::vector<SourceSpan> source_spans(input.sources.empty() ? 1 : input.cells.size(), {0, 0, 0});
    std::vector<LateralSource<T>> sorted_sources(input.sources.size());
    Index active_source_cells = 0;
    if (!input.sources.empty()) {
        for (const auto& src : input.sources) {
            source_spans[src.cell].count += 1;
            source_bits[src.cell >> 5] |= (1u << (src.cell & 31u));
        }
        Index offset = 0;
        for (std::size_t c = 0; c < input.cells.size(); ++c) {
            if (source_spans[c].count != 0) {
                source_spans[c].first = offset;
                source_spans[c].volume_slot = active_source_cells++;
                offset += source_spans[c].count;
                source_spans[c].count = 0;
            }
        }
    }
    const std::size_t volume_count = input.boundaries.size() + active_source_cells + storage_cell_count;

    // Arena slice offsets: [0 .. upload_bytes) are mirrored in pinned host memory
    // so all input arrays upload in a single coalesced PCIe DMA transaction.
    std::size_t cursor = 0;
    auto reserve_slice = [&](std::size_t count, std::size_t elem_size) {
        const std::size_t off = cursor;
        cursor += align256(std::max<std::size_t>(1, count) * elem_size);
        return off;
    };

    const std::size_t off_cells = reserve_slice(input.cells.size(), sizeof(Cell<T>));
    const std::size_t off_links = reserve_slice(input.links.size(), sizeof(Links));
    const std::size_t off_ports = reserve_slice(input.ports.size(), sizeof(Port));
    const std::size_t off_boundaries = reserve_slice(input.boundaries.size(), sizeof(Boundary<T>));
    const std::size_t off_bsamples = reserve_slice(input.boundary_samples.size(), sizeof(BoundarySample<T>));
    const std::size_t off_junctions = reserve_slice(input.junctions.size(), sizeof(Junction));
    const std::size_t off_structures = reserve_slice(input.structures.size(), sizeof(Structure<T>));
    const std::size_t off_state_a = reserve_slice(input.cells.size(), sizeof(State<T>));
    const std::size_t off_err_a = reserve_slice(UseKahan ? input.cells.size() : 1, sizeof(T));
    const std::size_t off_err_b = reserve_slice(UseKahan ? input.cells.size() : 1, sizeof(T));
    const std::size_t off_options = reserve_slice(1, sizeof(DeviceOptions<T>));
    const std::size_t off_ctrl = reserve_slice(1, sizeof(ControlBlock<T>));
    const std::size_t off_intervals = reserve_slice(interval_count, sizeof(Interval<T>));
    const std::size_t off_volumes = reserve_slice(volume_count, sizeof(Volume<T>));
    const std::size_t off_gauges = reserve_slice(input.gauges.size(), sizeof(DeviceGauge<T>));
    const std::size_t off_source_bits = reserve_slice(source_bits.size(), sizeof(Index));
    const std::size_t off_source_spans = reserve_slice(source_spans.size(), sizeof(SourceSpan));
    const std::size_t off_sources = reserve_slice(sorted_sources.size(), sizeof(LateralSource<T>));
    const std::size_t off_cell_sections = HasTables
        ? reserve_slice(input.cell_sections.size(), sizeof(CellSection<T>)) : 0;
    const std::size_t off_section_tables = (HasTables && !input.section_tables.empty())
        ? reserve_slice(input.section_tables.size(), sizeof(SectionTableHeader<T>)) : 0;
    const std::size_t off_section_bins = (HasTables && !input.section_bins.empty())
        ? reserve_slice(input.section_bins.size(), sizeof(SectionBin<T>)) : 0;
    const std::size_t off_storage_cells = has_storage
        ? reserve_slice(storage_cell_count, sizeof(StorageCell<T>)) : 0;
    const std::size_t off_storage_links = (has_storage && storage_link_count > 0)
        ? reserve_slice(storage_link_count, sizeof(StorageLink<T>)) : 0;
    const std::size_t off_storage_vol = has_storage
        ? reserve_slice(storage_cell_count, sizeof(T)) : 0;
    const std::size_t upload_bytes = cursor;

    const std::size_t off_state_b = reserve_slice(input.cells.size(), sizeof(State<T>));
    const std::size_t off_fluxes = reserve_slice(input.ports.size(), sizeof(PortFlux<T>));
    const std::size_t off_partials = reserve_slice(update_groups, sizeof(T));
    const std::size_t off_samples = reserve_slice(sample_count, sizeof(DeviceSample<T>));
    const std::size_t off_rk_stage = second_order ? reserve_slice(input.cells.size(), sizeof(State<T>)) : 0;
    const std::size_t off_rk_carry = second_order ? reserve_slice(input.cells.size(), sizeof(RKCarry<T>)) : 0;
    const std::size_t off_storage_mid = has_storage
        ? reserve_slice(storage_cell_count, sizeof(T)) : 0;
    const std::size_t off_storage_q0 = has_storage
        ? reserve_slice(storage_cell_count, sizeof(T)) : 0;
    const std::size_t off_storage_q1 = has_storage
        ? reserve_slice(storage_cell_count, sizeof(T)) : 0;
    const std::size_t off_storage_lat = has_storage
        ? reserve_slice(input.cells.size(), sizeof(T)) : 0;
    const std::size_t off_storage_samples = has_storage
        ? reserve_slice(storage_sample_count, sizeof(DeviceStorageSample<T>)) : 0;
    const auto off_record = options.trace ? reserve_slice(Trajectory::window,sizeof(ControlBlock<T>)) : 0;
    const std::size_t off_final_flux = reserve_slice(input.cells.size(), sizeof(T));
    const std::size_t total_device_bytes = cursor;

    // Pinned host layout: [0 .. upload_bytes) upload staging, plus readback slots
    std::size_t h_cursor = upload_bytes;
    auto reserve_host = [&](std::size_t count, std::size_t elem_size) {
        const std::size_t off = h_cursor;
        h_cursor += align256(std::max<std::size_t>(1, count) * elem_size);
        return off;
    };
    const std::size_t h_off_ctrl_rb = reserve_host(1, sizeof(ControlBlock<T>));
    const std::size_t h_off_final_ctrl = reserve_host(1, sizeof(ControlBlock<T>));
    const std::size_t h_off_final_flux_rb = reserve_host(input.cells.size(), sizeof(T));
    const std::size_t h_off_samples_rb = reserve_host(sample_count, sizeof(DeviceSample<T>));
    const std::size_t h_off_final_rb = reserve_host(input.cells.size(), sizeof(State<T>));
    const std::size_t h_off_err_rb = reserve_host(UseKahan ? input.cells.size() : 1, sizeof(T));
    const std::size_t h_off_vol_rb = reserve_host(volume_count, sizeof(Volume<T>));
    const std::size_t h_off_storage_samples_rb = has_storage
        ? reserve_host(storage_sample_count, sizeof(DeviceStorageSample<T>)) : 0;
    const std::size_t h_off_storage_final_rb = has_storage
        ? reserve_host(storage_cell_count, sizeof(T)) : 0;
    auto* trace = options.trace;
    const auto log_offset = trace ? reserve_host(Trajectory::window,sizeof(ControlBlock<T>)) : 0;
    const std::size_t total_pinned_bytes = h_cursor;

    auto& ws = CudaWorkspace::thread_local_instance();
    ws.ensure(device_id, total_device_bytes, total_pinned_bytes);
    unsigned char* h_base = ws.h_bytes();
    unsigned char* d_base = ws.d_bytes();
    cudaStream_t stream = ws.stream();

    auto h_ptr = [&](std::size_t off) -> void* { return h_base + off; };
    auto d_ptr = [&](std::size_t off) -> void* { return d_base + off; };

    auto* h_cells = static_cast<Cell<T>*>(h_ptr(off_cells));
    auto* h_states = static_cast<State<T>*>(h_ptr(off_state_a));
    auto* h_err_a = static_cast<T*>(h_ptr(off_err_a));
    auto* h_err_b = static_cast<T*>(h_ptr(off_err_b));
    for (std::size_t i = 0; i < input.cells.size(); ++i) {
        const auto& cell = input.cells[i];
        const auto& st = input.initial[i];
        h_cells[i] = {as_scalar<T>(cell.bed), positive_scalar<T>(cell.width),
                      as_scalar<T>(cell.side_slope), positive_scalar<T>(cell.dx),
                      as_scalar<T>(cell.manning), positive_scalar<T>(cell.cfl_dx),
                      as_scalar<T>(cell.storage_depth), as_scalar<T>(cell.storage_slope)};
        const T a0 = as_scalar<T>(st.area);
        h_states[i] = {a0, as_scalar<T>(st.discharge)};
        if constexpr (UseKahan) {
            h_err_a[i] = static_cast<T>(static_cast<double>(a0) - st.area);
            h_err_b[i] = T(0);
        }
    }
    if (!input.links.empty()) {
        std::memcpy(h_ptr(off_links), input.links.data(), input.links.size() * sizeof(Links));
    }
    if (!input.ports.empty()) {
        std::memcpy(h_ptr(off_ports), input.ports.data(), input.ports.size() * sizeof(Port));
    }
    if (!input.junctions.empty()) {
        std::memcpy(h_ptr(off_junctions), input.junctions.data(), input.junctions.size() * sizeof(Junction));
    }
    auto* h_gauges = static_cast<DeviceGauge<T>*>(h_ptr(off_gauges));
    for (std::size_t i = 0; i < input.gauges.size(); ++i) {
        h_gauges[i] = {input.gauges[i], static_cast<T>(input.gauge_positions[i])};
    }

    auto* h_bsamples = static_cast<BoundarySample<T>*>(h_ptr(off_bsamples));
    for (std::size_t i = 0; i < input.boundary_samples.size(); ++i) {
        h_bsamples[i] = {as_scalar<T>(input.boundary_samples[i].time),
                         as_scalar<T>(input.boundary_samples[i].value)};
    }
    auto* h_boundaries = static_cast<Boundary<T>*>(h_ptr(off_boundaries));
    for (std::size_t i = 0; i < input.boundaries.size(); ++i) {
        const auto& b = input.boundaries[i];
        h_boundaries[i] = {b.port, b.kind, as_scalar<T>(b.base), as_scalar<T>(b.amplitude),
                           as_scalar<T>(b.start), as_scalar<T>(b.duration),
                           b.first_sample, b.sample_count};
        for (Index j = 1; j < b.sample_count; ++j) {
            const Index idx = b.first_sample + j;
            if (!(h_bsamples[idx].time > h_bsamples[idx - 1].time)) {
                throw std::invalid_argument("boundary series times are indistinguishable in CUDA precision");
            }
        }
    }
    for (const auto& src : input.sources) {
        auto& span = source_spans[src.cell];
        sorted_sources[span.first + span.count] = {
            src.cell, src.reserved, as_scalar<T>(src.base), as_scalar<T>(src.amplitude),
            as_scalar<T>(src.start), as_scalar<T>(src.duration), as_scalar<T>(src.scale),
            src.first_sample, src.sample_count};
        span.count += 1;
        for (Index j = 1; j < src.sample_count; ++j) {
            const Index idx = src.first_sample + j;
            if (!(h_bsamples[idx].time > h_bsamples[idx - 1].time)) {
                throw std::invalid_argument("lateral source series times are indistinguishable in CUDA precision");
            }
        }
    }
    if (!source_bits.empty()) {
        std::memcpy(h_ptr(off_source_bits), source_bits.data(), source_bits.size() * sizeof(Index));
    }
    if (!source_spans.empty()) {
        std::memcpy(h_ptr(off_source_spans), source_spans.data(), source_spans.size() * sizeof(SourceSpan));
    }
    if (!sorted_sources.empty()) {
        std::memcpy(h_ptr(off_sources), sorted_sources.data(), sorted_sources.size() * sizeof(LateralSource<T>));
    }
    auto* h_structures = static_cast<Structure<T>*>(h_ptr(off_structures));
    for (std::size_t i = 0; i < input.structures.size(); ++i) {
        const auto& st = input.structures[i];
        h_structures[i] = {{st.ports[0], st.ports[1]}, st.kind, st.first_sample, st.sample_count,
                           st.sensor_cell, st.rtc_first_sample, st.rtc_sample_count, st.flags,
                           st.group_count, as_scalar<T>(st.crest), positive_scalar<T>(st.width),
                           positive_scalar<T>(st.discharge_coeff), as_scalar<T>(st.base),
                           as_scalar<T>(st.amplitude), as_scalar<T>(st.start),
                           as_scalar<T>(st.duration), as_scalar<T>(st.aux0), as_scalar<T>(st.aux1),
                           as_scalar<T>(st.aux2), as_scalar<T>(st.aux3), as_scalar<T>(st.aux4)};
        for (Index j = 1; j < st.sample_count; ++j) {
            const Index idx = st.first_sample + j;
            if (!(h_bsamples[idx].time > h_bsamples[idx - 1].time)) {
                throw std::invalid_argument("structure opening series times are indistinguishable in CUDA precision");
            }
        }
        for (Index j = 1; j < st.rtc_sample_count; ++j) {
            const Index idx = st.rtc_first_sample + j;
            if (!(h_bsamples[idx].time > h_bsamples[idx - 1].time)) {
                throw std::invalid_argument("structure RTC curve stages are indistinguishable in CUDA precision");
            }
        }
    }
    if (volume_count > 0) {
        std::memset(h_ptr(off_volumes), 0, volume_count * sizeof(Volume<T>));
    }
    auto* h_intervals = static_cast<Interval<T>*>(h_ptr(off_intervals));
    for (Index i = 0; i < interval_count; ++i) {
        h_intervals[i] = {as_scalar<T>(times[i]), positive_scalar<T>(times[i + 1] - times[i])};
    }

    if constexpr (HasTables) {
        auto* h_cell_sections = static_cast<CellSection<T>*>(h_ptr(off_cell_sections));
        for (std::size_t i = 0; i < input.cell_sections.size(); ++i) {
            const auto& cs = input.cell_sections[i];
            h_cell_sections[i] = {cs.table_id, cs.reserved,
                                  as_scalar<T>(cs.n_left),
                                  as_scalar<T>(cs.n_main),
                                  as_scalar<T>(cs.n_right)};
        }
        if (!input.section_tables.empty()) {
            auto* h_section_tables = static_cast<SectionTableHeader<T>*>(h_ptr(off_section_tables));
            for (std::size_t i = 0; i < input.section_tables.size(); ++i) {
                const auto& tbl = input.section_tables[i];
                h_section_tables[i] = {tbl.bin_offset, tbl.bin_count,
                                       positive_scalar<T>(tbl.dh),
                                       positive_scalar<T>(tbl.inv_dh)};
            }
        }
        if (!input.section_bins.empty()) {
            auto* h_section_bins = static_cast<SectionBin<T>*>(h_ptr(off_section_bins));
            for (std::size_t i = 0; i < input.section_bins.size(); ++i) {
                const auto& b = input.section_bins[i];
                h_section_bins[i] = {as_scalar<T>(b.area), as_scalar<T>(b.top_width),
                                     as_scalar<T>(b.i1_over_g), as_scalar<T>(b.a_left),
                                     as_scalar<T>(b.a_right), as_scalar<T>(b.k0_left),
                                     as_scalar<T>(b.k0_main), as_scalar<T>(b.k0_right)};
            }
        }
    }

    StorageCell<T>* h_storage_cells = has_storage
        ? static_cast<StorageCell<T>*>(h_ptr(off_storage_cells)) : nullptr;
    if (has_storage) {
        auto* h_storage_vol = static_cast<T*>(h_ptr(off_storage_vol));
        for (std::size_t i = 0; i < storage_cell_count; ++i) {
            const auto& sc = input.storage_cells[i];
            const T v0 = as_scalar<T>(sc.initial_volume);
            h_storage_cells[i] = {sc.first_sample, sc.sample_count, v0, as_scalar<T>(sc.rainfall)};
            h_storage_vol[i] = v0;
            if constexpr (sizeof(T) == 4) {
                for (Index j = 1; j < sc.sample_count; ++j) {
                    const Index idx = sc.first_sample + j;
                    if (!(h_bsamples[idx].time > h_bsamples[idx - 1].time) ||
                        !(h_bsamples[idx].value > h_bsamples[idx - 1].value)) {
                        throw std::invalid_argument(
                            "storage cell elevation or volume knots are indistinguishable in CUDA precision");
                    }
                }
            }
        }
        if (storage_link_count > 0) {
            auto* h_storage_links = static_cast<StorageLink<T>*>(h_ptr(off_storage_links));
            for (std::size_t i = 0; i < storage_link_count; ++i) {
                const auto& sl = input.storage_links[i];
                h_storage_links[i] = {
                    sl.mode, sl.law, sl.source_idx, sl.target_idx, sl.src_deg, sl.tgt_deg,
                    as_scalar<T>(sl.crest),
                    sl.law == storage_law_breach ? as_scalar<T>(sl.width) : positive_scalar<T>(sl.width),
                    positive_scalar<T>(sl.discharge_coeff),
                    as_scalar<T>(sl.aux0), as_scalar<T>(sl.aux1),
                    as_scalar<T>(sl.aux2), as_scalar<T>(sl.aux3)};
            }
        }
    }

    const T cfl = positive_scalar<T>(options.cfl);
    *static_cast<DeviceOptions<T>*>(h_ptr(off_options)) = {
        second_order ? std::min(cfl, T(second_order_cfl(input))) : cfl,
        positive_scalar<T>(options.max_step),
        as_index(input.cells.size()),
        as_index(input.boundaries.size()),
        as_index(input.junctions.size()),
        as_index(input.gauges.size()),
        interval_count,
        update_groups,
        as_index(input.sources.size()),
        as_index(input.structures.size()),
        HasTables ? as_index(input.section_tables.size()) : 0u,
        as_index(storage_cell_count),
        as_index(storage_link_count)};
    *static_cast<ControlBlock<T>*>(h_ptr(off_ctrl)) = {};

    auto* h_ctrl_rb = static_cast<ControlBlock<T>*>(h_ptr(h_off_ctrl_rb));
    *h_ctrl_rb = {};

    // Device typed pointers
    auto* d_cells = static_cast<const Cell<T>*>(d_ptr(off_cells));
    auto* d_links = static_cast<const Links*>(d_ptr(off_links));
    auto* d_ports = static_cast<const Port*>(d_ptr(off_ports));
    auto* d_boundaries = static_cast<const Boundary<T>*>(d_ptr(off_boundaries));
    auto* d_bsamples = static_cast<const BoundarySample<T>*>(d_ptr(off_bsamples));
    auto* d_junctions = static_cast<const Junction*>(d_ptr(off_junctions));
    auto* d_structures = static_cast<const Structure<T>*>(d_ptr(off_structures));
    auto* d_state_a = static_cast<State<T>*>(d_ptr(off_state_a));
    auto* d_state_b = static_cast<State<T>*>(d_ptr(off_state_b));
    auto* d_err_a = static_cast<T*>(d_ptr(off_err_a));
    auto* d_err_b = static_cast<T*>(d_ptr(off_err_b));
    auto* d_options = static_cast<const DeviceOptions<T>*>(d_ptr(off_options));
    auto* d_ctrl = static_cast<ControlBlock<T>*>(d_ptr(off_ctrl));
    auto* d_intervals = static_cast<const Interval<T>*>(d_ptr(off_intervals));
    auto* d_volumes = static_cast<Volume<T>*>(d_ptr(off_volumes));
    auto* d_gauges = static_cast<const DeviceGauge<T>*>(d_ptr(off_gauges));
    auto* d_final_flux = static_cast<T*>(d_ptr(off_final_flux));
    auto* d_source_bits = static_cast<const Index*>(d_ptr(off_source_bits));
    auto* d_source_spans = static_cast<const SourceSpan*>(d_ptr(off_source_spans));
    auto* d_sources = static_cast<const LateralSource<T>*>(d_ptr(off_sources));
    auto* d_cell_sections = HasTables
        ? static_cast<const CellSection<T>*>(d_ptr(off_cell_sections)) : nullptr;
    auto* d_section_tables = (HasTables && !input.section_tables.empty())
        ? static_cast<const SectionTableHeader<T>*>(d_ptr(off_section_tables)) : nullptr;
    auto* d_section_bins = (HasTables && !input.section_bins.empty())
        ? static_cast<const SectionBin<T>*>(d_ptr(off_section_bins)) : nullptr;
    auto* d_storage_cells = has_storage
        ? static_cast<const StorageCell<T>*>(d_ptr(off_storage_cells)) : nullptr;
    auto* d_storage_links = (has_storage && storage_link_count > 0)
        ? static_cast<const StorageLink<T>*>(d_ptr(off_storage_links)) : nullptr;
    auto* d_storage_vol = has_storage ? static_cast<T*>(d_ptr(off_storage_vol)) : nullptr;
    auto* d_storage_mid = has_storage ? static_cast<T*>(d_ptr(off_storage_mid)) : nullptr;
    auto* d_storage_q0 = has_storage ? static_cast<T*>(d_ptr(off_storage_q0)) : nullptr;
    auto* d_storage_q1 = has_storage ? static_cast<T*>(d_ptr(off_storage_q1)) : nullptr;
    auto* d_storage_lat = has_storage ? static_cast<T*>(d_ptr(off_storage_lat)) : nullptr;
    auto* d_storage_samples = has_storage
        ? static_cast<DeviceStorageSample<T>*>(d_ptr(off_storage_samples)) : nullptr;
    auto* d_storage_vol_acc = has_storage
        ? (d_volumes + input.boundaries.size() + active_source_cells) : nullptr;
    auto* d_fluxes = static_cast<PortFlux<T>*>(d_ptr(off_fluxes));
    auto* d_partials = static_cast<T*>(d_ptr(off_partials));
    auto* d_samples = static_cast<DeviceSample<T>*>(d_ptr(off_samples));
    auto* d_rk_stage = second_order ? static_cast<State<T>*>(d_ptr(off_rk_stage)) : nullptr;
    auto* d_rk_carry = second_order ? static_cast<RKCarry<T>*>(d_ptr(off_rk_carry)) : nullptr;

    // Single coalesced PCIe DMA upload of all input tables
    VENANT_CUDA_CHECK(cudaMemcpyAsync(d_base, h_base, upload_bytes, cudaMemcpyHostToDevice, stream));
    if (has_storage && !input.cells.empty()) {
        VENANT_CUDA_CHECK(cudaMemsetAsync(d_storage_lat, 0, input.cells.size() * sizeof(T), stream));
    }
    double total_gpu_ms = 0.0;
    VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_start(), stream));

    initial_cfl_kernel<T, HasTables><<<update_groups, block_width, 0, stream>>>(
        d_cells, d_state_a, d_options, d_partials, d_ctrl,
        d_cell_sections, d_section_tables, d_section_bins);
    if (initial_groups != 0) {
        initial_samples_kernel<T, HasTables><<<initial_groups, block_width, 0, stream>>>(
            d_cells, d_state_a, d_options, d_gauges, d_samples,
            d_cell_sections, d_section_tables, d_section_bins);
    }
    VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_stop(), stream));
    VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
    {
        float init_ms = 0.0f;
        VENANT_CUDA_CHECK(cudaEventElapsedTime(&init_ms, ws.ev_start(), ws.ev_stop()));
        total_gpu_ms += static_cast<double>(init_ms);
    }

    auto* recorded = static_cast<ControlBlock<T>*>(h_ptr(log_offset));
    auto* d_record = static_cast<ControlBlock<T>*>(d_ptr(off_record));
    const unsigned batch_steps = trace ? Trajectory::window : options.batch_steps != 0
        ? options.batch_steps
        : static_cast<unsigned>(std::clamp<std::size_t>(
              2'000'000 / std::max<std::size_t>(1, input.cells.size()), 64, 512));

    const unsigned storage_threads =
        (std::max(input.storage_cells.size(), input.storage_links.size()) <= 32u) ? 32u : 256u;

    auto enqueue_batch = [&](unsigned start_parity) {
        for (unsigned step = 0; step < batch_steps; ++step) {
            const bool alternate = ((start_parity ^ step) & 1u) != 0u;
            State<T>* in_state = alternate ? d_state_b : d_state_a;
            State<T>* out_state = alternate ? d_state_a : d_state_b;
            T* in_err = alternate ? d_err_b : d_err_a;
            T* out_err = alternate ? d_err_a : d_err_b;

            choose_step_kernel<T><<<1, block_width, 0, stream>>>(
                d_options, d_ctrl, d_partials, d_intervals, trace ? d_record+step : nullptr);
            if (second_order) {
                if (endpoint_groups != 0) {
                    rk_series_endpoints_kernel<T, UseKahan, HasTables><<<endpoint_groups, block_width, 0, stream>>>(
                        d_cells, d_links, d_ports, d_boundaries, d_bsamples, d_junctions, d_structures,
                        in_state, d_fluxes, d_options, d_ctrl, d_volumes, 0u,
                        d_cell_sections, d_section_tables, d_section_bins);
                }
                if (has_storage) {
                    storage_step_kernel<T, UseKahan, HasTables><<<1, storage_threads, 0, stream>>>(
                        d_cells, in_state, d_storage_cells, d_storage_links, d_bsamples,
                        d_storage_vol, d_storage_mid, d_storage_q0, d_storage_q1,
                        d_storage_lat, d_storage_samples, d_options, d_ctrl,
                        d_storage_vol_acc, 1u, 0u,
                        d_cell_sections, d_section_tables, d_section_bins);
                }
                rk_predict_kernel<T, UseKahan, UseWarpShuffle, HasTables><<<update_groups, block_width, 0, stream>>>(
                    d_cells, d_links, in_state, d_rk_stage, d_fluxes, d_options, d_ctrl,
                    in_err, d_rk_carry, d_source_bits, d_source_spans, d_sources, d_bsamples, d_volumes,
                    d_storage_lat, d_gauges, d_samples, d_cell_sections, d_section_tables, d_section_bins);
                if (endpoint_groups != 0) {
                    rk_series_endpoints_kernel<T, UseKahan, HasTables><<<endpoint_groups, block_width, 0, stream>>>(
                        d_cells, d_links, d_ports, d_boundaries, d_bsamples, d_junctions, d_structures,
                        d_rk_stage, d_fluxes, d_options, d_ctrl, d_volumes, 1u,
                        d_cell_sections, d_section_tables, d_section_bins);
                }
                if (has_storage) {
                    storage_step_kernel<T, UseKahan, HasTables><<<1, storage_threads, 0, stream>>>(
                        d_cells, d_rk_stage, d_storage_cells, d_storage_links, d_bsamples,
                        d_storage_vol, d_storage_mid, d_storage_q0, d_storage_q1,
                        d_storage_lat, d_storage_samples, d_options, d_ctrl,
                        d_storage_vol_acc, 1u, 1u,
                        d_cell_sections, d_section_tables, d_section_bins);
                }
                rk_finish_kernel<T, UseKahan, UseWarpShuffle, HasTables><<<update_groups, block_width, 0, stream>>>(
                    d_cells, d_links, in_state, d_rk_stage, out_state, d_fluxes, d_options, d_ctrl,
                    in_err, out_err, d_rk_carry, d_partials, d_source_bits, d_source_spans,
                    d_sources, d_bsamples, d_volumes, d_storage_lat,
                    d_cell_sections, d_section_tables, d_section_bins);
                if (sample_groups != 0) {
                    rk_samples_kernel<T, HasTables><<<sample_groups, block_width, 0, stream>>>(
                        d_cells, out_state, d_options, d_ctrl, d_gauges, d_samples,
                        d_cell_sections, d_section_tables, d_section_bins);
                }
            } else {
                if (endpoint_groups != 0) {
                    endpoint_series_fluxes_kernel<T, UseKahan, HasTables><<<endpoint_groups, block_width, 0, stream>>>(
                        d_cells, d_ports, d_boundaries, d_bsamples, d_junctions, d_structures,
                        in_state, d_fluxes, d_options, d_ctrl, d_volumes,
                        d_cell_sections, d_section_tables, d_section_bins);
                }
                if (has_storage) {
                    storage_step_kernel<T, UseKahan, HasTables><<<1, storage_threads, 0, stream>>>(
                        d_cells, in_state, d_storage_cells, d_storage_links, d_bsamples,
                        d_storage_vol, d_storage_mid, d_storage_q0, d_storage_q1,
                        d_storage_lat, d_storage_samples, d_options, d_ctrl,
                        d_storage_vol_acc, 0u, 0u,
                        d_cell_sections, d_section_tables, d_section_bins);
                }
                update_cells_kernel<T, UseKahan, UseWarpShuffle, HasTables><<<update_groups, block_width, 0, stream>>>(
                    d_cells, d_links, in_state, out_state, in_err, out_err, d_fluxes,
                    d_options, d_ctrl, d_partials, d_gauges, d_samples,
                    d_source_bits, d_source_spans, d_sources, d_bsamples, d_volumes,
                    d_storage_lat, d_cell_sections, d_section_tables, d_section_bins);
            }
        }
        if (trace) {
            VENANT_CUDA_CHECK(cudaMemcpyAsync(recorded,d_record,batch_steps*sizeof(ControlBlock<T>),
                                               cudaMemcpyDeviceToHost,stream));
        }
        VENANT_CUDA_CHECK(cudaMemcpyAsync(h_ctrl_rb, d_ctrl, sizeof(ControlBlock<T>),
                                         cudaMemcpyDeviceToHost, stream));
    };

    CudaGraphHandle graph_handles[2];
    const auto snapshot_bytes = align256(input.cells.size()*(sizeof(State<T>)+(UseKahan ? sizeof(T) : 0)));
    const auto capacity = Trajectory::effective_budget()/snapshot_bytes;
    const auto per_page = std::clamp<std::size_t>((8u << 20)/snapshot_bytes,1,32);
    std::shared_ptr<void> page;
    if (trace) {
        trace->compensated = UseKahan;
        trace->cuda_device = device_id;
    }
    while (h_ctrl_rb->interval < interval_count) {
        const std::uint64_t previous_steps = h_ctrl_rb->steps;
        const unsigned parity = static_cast<unsigned>(previous_steps & 1u);
        if (trace && trace->snapshots.size() < capacity) {
            const auto used = trace->snapshots.size();
            const auto offset = (used % per_page)*snapshot_bytes;
            if (offset == 0) {
                void* storage = nullptr;
                VENANT_CUDA_CHECK(cudaMalloc(&storage,std::min(capacity-used,per_page)*snapshot_bytes));
                const int owning_device = device_id;
                page.reset(storage,[owning_device](void* ptr) {
                    int prev = -1;
                    const bool sw = (cudaGetDevice(&prev) == cudaSuccess && prev != owning_device);
                    if (sw) (void)cudaSetDevice(owning_device);
                    (void)cudaFree(ptr);
                    if (sw) (void)cudaSetDevice(prev);
                });
            }
            auto* dst = static_cast<unsigned char*>(page.get())+offset;
            const auto bytes = input.cells.size()*sizeof(State<T>);
            VENANT_CUDA_CHECK(cudaMemcpyAsync(dst,d_state_a,bytes,cudaMemcpyDeviceToDevice,stream));
            if constexpr (UseKahan)
                VENANT_CUDA_CHECK(cudaMemcpyAsync(dst+bytes,d_err_a,input.cells.size()*sizeof(T),
                                                   cudaMemcpyDeviceToDevice,stream));
            trace->snapshots.push_back({page,offset});
        } else if (trace) {
            trace->checkpoints.emplace_back(read_device_states_as_double(d_state_a, input.cells.size(), stream));
            if constexpr (UseKahan) {
                std::vector<T> err(input.cells.size());
                VENANT_CUDA_CHECK(cudaMemcpyAsync(err.data(), d_err_a, err.size() * sizeof(T),
                                                 cudaMemcpyDeviceToHost, stream));
                VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
                trace->errors.emplace_back(err.begin(),err.end());
            }
        }
        if (trace && has_storage) {
            std::vector<T> svol(storage_cell_count);
            VENANT_CUDA_CHECK(cudaMemcpyAsync(svol.data(), d_storage_vol,
                                             storage_cell_count * sizeof(T),
                                             cudaMemcpyDeviceToHost, stream));
            VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
            trace->storage_checkpoints.emplace_back(svol.begin(), svol.end());
        }
        if (use_graph) {
            if (graph_handles[parity].exec == nullptr) {
                cudaGraph_t graph = nullptr;
                VENANT_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                enqueue_batch(parity);
                VENANT_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 12000
                const cudaError_t inst_err = cudaGraphInstantiate(&graph_handles[parity].exec, graph, 0);
#else
                const cudaError_t inst_err =
                    cudaGraphInstantiate(&graph_handles[parity].exec, graph, nullptr, nullptr, 0);
#endif
                cudaGraphDestroy(graph);
                VENANT_CUDA_CHECK(inst_err);
            }
            VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_start(), stream));
            VENANT_CUDA_CHECK(cudaGraphLaunch(graph_handles[parity].exec, stream));
            VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_stop(), stream));
        } else {
            VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_start(), stream));
            enqueue_batch(parity);
            VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_stop(), stream));
        }
        VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
        {
            float batch_ms = 0.0f;
            VENANT_CUDA_CHECK(cudaEventElapsedTime(&batch_ms, ws.ev_start(), ws.ev_stop()));
            total_gpu_ms += static_cast<double>(batch_ms);
        }

        if (h_ctrl_rb->errors & err_invalid_flux) {
            const std::uint64_t failing_step = h_ctrl_rb->steps > 0 ? (h_ctrl_rb->steps - 1u) : 0u;
            const State<T>* active_in = (failing_step & 1u) ? d_state_b : d_state_a;
            const double t0 = static_cast<double>(h_ctrl_rb->forcing_time);
            std::string detail = describe_flux_failure(
                input, read_device_states_as_double(active_in, input.cells.size(), stream), t0);
            if (second_order &&
                detail.find("no failing boundary or junction port") != std::string::npos) {
                detail = describe_flux_failure(
                    input, read_device_states_as_double(d_rk_stage, input.cells.size(), stream),
                    t0 + static_cast<double>(h_ctrl_rb->dt));
            }
            throw std::runtime_error(
                "CUDA solver found an unsupported or nonfinite boundary or junction flux (" +
                detail + ")");
        }
        check_errors(h_ctrl_rb->errors);
        if (trace) {
            for (std::size_t j = 0; j < h_ctrl_rb->steps - previous_steps; ++j) {
                const auto& q = recorded[j];
                trace->steps.push_back({q.forcing_time, q.dt, q.write_sample ? q.interval : 0});
            }
        }
        if (h_ctrl_rb->interval < interval_count && h_ctrl_rb->steps == previous_steps) {
            throw std::runtime_error("CUDA command batch did not advance the simulation");
        }
    }

    const bool odd_final = (h_ctrl_rb->steps & 1u) != 0u;
    const State<T>* d_final_state = odd_final ? d_state_b : d_state_a;
    const T* d_final_err = odd_final ? d_err_b : d_err_a;

    // The fluxes of the final state give the last sample's gauge discharges and each cell's
    // face-mean flux. The pass's clock names the last sample and has no time to advance.
    {
        auto* h_final_ctrl = static_cast<ControlBlock<T>*>(h_ptr(h_off_final_ctrl));
        *h_final_ctrl = *h_ctrl_rb;
        h_final_ctrl->elapsed = T(0);
        h_final_ctrl->dt = T(0);
        h_final_ctrl->forcing_time = as_scalar<T>(times.back());
        h_final_ctrl->write_sample = 0u;
        h_final_ctrl->flux_sample = interval_count;
        VENANT_CUDA_CHECK(cudaMemcpyAsync(d_ctrl, h_final_ctrl, sizeof(ControlBlock<T>),
                                         cudaMemcpyHostToDevice, stream));
        VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_start(), stream));
        if (endpoint_groups != 0) {
            if (second_order) {
                rk_series_endpoints_kernel<T, UseKahan, HasTables><<<endpoint_groups, block_width, 0, stream>>>(
                    d_cells, d_links, d_ports, d_boundaries, d_bsamples, d_junctions, d_structures,
                    d_final_state, d_fluxes, d_options, d_ctrl, d_volumes, 0u,
                    d_cell_sections, d_section_tables, d_section_bins);
            } else {
                endpoint_series_fluxes_kernel<T, UseKahan, HasTables><<<endpoint_groups, block_width, 0, stream>>>(
                    d_cells, d_ports, d_boundaries, d_bsamples, d_junctions, d_structures,
                    d_final_state, d_fluxes, d_options, d_ctrl, d_volumes,
                    d_cell_sections, d_section_tables, d_section_bins);
            }
        }
        const Index cell_groups = groups_for(input.cells.size(), block_width);
        if (cell_groups != 0) {
            if (second_order) {
                rk_final_fluxes_kernel<T, HasTables><<<cell_groups, block_width, 0, stream>>>(
                    d_cells, d_links, d_final_state, d_fluxes, d_options, d_ctrl, d_gauges, d_samples,
                    d_final_flux, d_cell_sections, d_section_tables, d_section_bins);
            } else {
                final_fluxes_kernel<T, HasTables><<<cell_groups, block_width, 0, stream>>>(
                    d_cells, d_links, d_final_state, d_fluxes, d_options, d_ctrl, d_gauges, d_samples,
                    d_final_flux, d_cell_sections, d_section_tables, d_section_bins);
            }
        }
        VENANT_CUDA_CHECK(cudaGetLastError());
        VENANT_CUDA_CHECK(cudaEventRecord(ws.ev_stop(), stream));
        VENANT_CUDA_CHECK(cudaMemcpyAsync(h_final_ctrl, d_ctrl, sizeof(ControlBlock<T>),
                                         cudaMemcpyDeviceToHost, stream));
        VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
        float final_ms = 0.0f;
        VENANT_CUDA_CHECK(cudaEventElapsedTime(&final_ms, ws.ev_start(), ws.ev_stop()));
        total_gpu_ms += static_cast<double>(final_ms);
        if (h_final_ctrl->errors & err_invalid_flux) {
            throw std::runtime_error(
                "CUDA solver found an unsupported or nonfinite boundary or junction flux (" +
                describe_flux_failure(input, read_device_states_as_double(d_final_state, input.cells.size(), stream),
                                      times.back()) + ")");
        }
    }
    auto* h_final_flux_rb = static_cast<T*>(h_ptr(h_off_final_flux_rb));

    auto* h_samples_rb = static_cast<DeviceSample<T>*>(h_ptr(h_off_samples_rb));
    auto* h_final_rb = static_cast<State<T>*>(h_ptr(h_off_final_rb));
    auto* h_err_rb = static_cast<T*>(h_ptr(h_off_err_rb));
    auto* h_vol_rb = static_cast<Volume<T>*>(h_ptr(h_off_vol_rb));
    auto* h_storage_samples_rb = has_storage
        ? static_cast<DeviceStorageSample<T>*>(h_ptr(h_off_storage_samples_rb)) : nullptr;
    auto* h_storage_final_rb = has_storage
        ? static_cast<T*>(h_ptr(h_off_storage_final_rb)) : nullptr;

    if (sample_count > 0) {
        VENANT_CUDA_CHECK(cudaMemcpyAsync(h_samples_rb, d_samples,
                                         sample_count * sizeof(DeviceSample<T>),
                                         cudaMemcpyDeviceToHost, stream));
    }
    if (!input.cells.empty()) {
        VENANT_CUDA_CHECK(cudaMemcpyAsync(h_final_flux_rb, d_final_flux, input.cells.size() * sizeof(T),
                                         cudaMemcpyDeviceToHost, stream));
        VENANT_CUDA_CHECK(cudaMemcpyAsync(h_final_rb, d_final_state,
                                         input.cells.size() * sizeof(State<T>),
                                         cudaMemcpyDeviceToHost, stream));
        if constexpr (UseKahan) {
            VENANT_CUDA_CHECK(cudaMemcpyAsync(h_err_rb, d_final_err,
                                             input.cells.size() * sizeof(T),
                                             cudaMemcpyDeviceToHost, stream));
        }
    }
    if (volume_count > 0) {
        VENANT_CUDA_CHECK(cudaMemcpyAsync(h_vol_rb, d_volumes,
                                         volume_count * sizeof(Volume<T>),
                                         cudaMemcpyDeviceToHost, stream));
    }
    if (has_storage) {
        if (storage_sample_count > storage_cell_count) {
            VENANT_CUDA_CHECK(cudaMemcpyAsync(
                h_storage_samples_rb + storage_cell_count,
                d_storage_samples + storage_cell_count,
                (storage_sample_count - storage_cell_count) * sizeof(DeviceStorageSample<T>),
                cudaMemcpyDeviceToHost, stream));
        }
        VENANT_CUDA_CHECK(cudaMemcpyAsync(h_storage_final_rb, d_storage_vol,
                                         storage_cell_count * sizeof(T),
                                         cudaMemcpyDeviceToHost, stream));
    }
    VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));

    Result result;
    result.device = std::string(prop.name) + (std::is_same_v<T, double> ? " (CUDA FP64)" : " (CUDA)");
    if (second_order) {
        result.device += " (MUSCL SSPRK2)";
    }
    result.gpu_seconds = 1e-3 * total_gpu_ms;
    result.steps = h_ctrl_rb->steps;

    for (std::size_t i = 0; i < volume_count; ++i) {
        const Volume<T> vol = h_vol_rb[i];
        if (!std::isfinite(vol.net) || !std::isfinite(vol.gross)) {
            throw std::runtime_error("CUDA boundary volume exceeds scalar range");
        }
        if constexpr (UseKahan) {
            result.boundary_volume += static_cast<double>(vol.net) - static_cast<double>(vol.net_error);
            result.gross_boundary_volume +=
                static_cast<double>(vol.gross) - static_cast<double>(vol.gross_error);
        } else {
            result.boundary_volume += static_cast<double>(vol.net);
            result.gross_boundary_volume += static_cast<double>(vol.gross);
        }
    }

    result.samples.reserve(sample_count);
    for (std::size_t i = 0; i < sample_count; ++i) {
        const DeviceSample<T> sample = h_samples_rb[i];
        if (!std::isfinite(sample.stage) || !std::isfinite(sample.discharge)) {
            throw std::runtime_error("CUDA solver generated a nonfinite hydrograph sample");
        }
        result.samples.push_back({static_cast<double>(sample.stage),
                                  static_cast<double>(sample.discharge)});
    }

    result.final.reserve(input.cells.size());
    for (std::size_t i = 0; i < input.cells.size(); ++i) {
        if constexpr (UseKahan) {
            if (!std::isfinite(h_err_rb[i])) {
                throw std::runtime_error("CUDA solver generated a nonfinite area compensation");
            }
            const double area_val =
                std::max(0.0, static_cast<double>(h_final_rb[i].area) - static_cast<double>(h_err_rb[i]));
            result.final.push_back({area_val, static_cast<double>(h_final_rb[i].discharge)});
        } else {
            const double area_val = std::max(0.0, static_cast<double>(h_final_rb[i].area));
            result.final.push_back({area_val, static_cast<double>(h_final_rb[i].discharge)});
        }
    }

    result.final_flux.reserve(input.cells.size());
    for (std::size_t i = 0; i < input.cells.size(); ++i) {
        if (!std::isfinite(h_final_flux_rb[i])) {
            throw std::runtime_error("CUDA solver generated a nonfinite final face flux");
        }
        result.final_flux.push_back(static_cast<double>(h_final_flux_rb[i]));
    }

    if (has_storage) {
        result.storage_samples.reserve(storage_sample_count);
        for (std::size_t s = 0; s < storage_cell_count; ++s) {
            const auto& sc = h_storage_cells[s];
            const auto sh = storage_stage_and_area(sc.first_sample, sc.sample_count, sc.initial_volume, h_bsamples);
            if (!std::isfinite(sh.stage) || !std::isfinite(sc.initial_volume)) {
                throw std::runtime_error("CUDA solver generated a nonfinite storage sample");
            }
            result.storage_samples.push_back({static_cast<double>(sh.stage),
                                              static_cast<double>(sc.initial_volume)});
        }
        for (std::size_t i = storage_cell_count; i < storage_sample_count; ++i) {
            const DeviceStorageSample<T> sample = h_storage_samples_rb[i];
            if (!std::isfinite(sample.stage) || !std::isfinite(sample.volume)) {
                throw std::runtime_error("CUDA solver generated a nonfinite storage sample");
            }
            result.storage_samples.push_back({static_cast<double>(sample.stage),
                                              static_cast<double>(sample.volume)});
        }
        result.storage_final.reserve(storage_cell_count);
        for (std::size_t s = 0; s < storage_cell_count; ++s) {
            const T vol = h_storage_final_rb[s];
            if (!std::isfinite(vol)) {
                throw std::runtime_error("CUDA solver generated a nonfinite storage volume");
            }
            result.storage_final.push_back(std::max(0.0, static_cast<double>(vol)));
        }
    }

    ws.trim_if_huge();
    return result;
}

template<class T, bool UseKahan, bool UseWarpShuffle>
Result dispatch_cuda_tables(const Case& input, const Options& options, Scheme scheme, bool use_graph) {
    if (!input.cell_sections.empty()) {
        return solve_cuda_impl<T, UseKahan, UseWarpShuffle, true>(input, options, scheme, use_graph);
    }
    return solve_cuda_impl<T, UseKahan, UseWarpShuffle, false>(input, options, scheme, use_graph);
}

} // namespace

bool cuda_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return count > 0;
}

double cuda_stream_triad_gbps(std::size_t n_floats) {
    if (!cuda_available() || n_floats == 0) {
        return 0.0;
    }
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    const std::size_t bytes = n_floats * sizeof(float);
    VENANT_CUDA_CHECK(cudaMalloc(&d_a, bytes));
    VENANT_CUDA_CHECK(cudaMalloc(&d_b, bytes));
    VENANT_CUDA_CHECK(cudaMalloc(&d_c, bytes));
    VENANT_CUDA_CHECK(cudaMemset(d_a, 0, bytes));
    VENANT_CUDA_CHECK(cudaMemset(d_b, 1, bytes));
    VENANT_CUDA_CHECK(cudaMemset(d_c, 2, bytes));
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    VENANT_CUDA_CHECK(cudaEventCreate(&ev0));
    VENANT_CUDA_CHECK(cudaEventCreate(&ev1));
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n_floats + threads - 1) / threads);
    std::vector<double> samples;
    for (int iter = 0; iter < 11; ++iter) {
        VENANT_CUDA_CHECK(cudaEventRecord(ev0));
        stream_triad_kernel<float><<<blocks, threads>>>(d_a, d_b, d_c, 3.0f, n_floats);
        VENANT_CUDA_CHECK(cudaEventRecord(ev1));
        VENANT_CUDA_CHECK(cudaEventSynchronize(ev1));
        if (iter >= 2) {
            float ms = 0.0f;
            VENANT_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (ms > 0.0f) {
                samples.push_back((3.0 * static_cast<double>(bytes)) / (static_cast<double>(ms) * 1e6));
            }
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Result solve_cuda(const Case& input, const Options& options, Scheme scheme) {
    const bool use_graph = !env_flag("VENANT_CUDA_NO_GRAPH");
    const bool use_kahan = !env_flag("VENANT_CUDA_NO_KAHAN");
    const bool use_shuffle = !env_flag("VENANT_CUDA_NO_SHUFFLE");
    if (use_kahan) {
        if (use_shuffle) {
            return dispatch_cuda_tables<float, true, true>(input, options, scheme, use_graph);
        }
        return dispatch_cuda_tables<float, true, false>(input, options, scheme, use_graph);
    }
    if (use_shuffle) {
        return dispatch_cuda_tables<float, false, true>(input, options, scheme, use_graph);
    }
    return dispatch_cuda_tables<float, false, false>(input, options, scheme, use_graph);
}

Result solve_cuda_fp64(const Case& input, const Options& options, Scheme scheme) {
    const bool use_graph = !env_flag("VENANT_CUDA_NO_GRAPH");
    const bool use_shuffle = !env_flag("VENANT_CUDA_NO_SHUFFLE");
    if (use_shuffle) {
        return dispatch_cuda_tables<double, false, true>(input, options, scheme, use_graph);
    }
    return dispatch_cuda_tables<double, false, false>(input, options, scheme, use_graph);
}

} // namespace venant

namespace venant {

int cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess) return count;
    cudaGetLastError();
    return 0;
}

Result solve_cuda_pair(Case& input, const Options& options, Scheme scheme, std::size_t members, bool fp64) {
    const auto first_count = members / 2;
    auto split = [=](auto& table, auto& tail) {
        if (table.size() % members) throw std::invalid_argument("unequal sweep table lengths");
        const auto offset = table.size() / members * first_count;
        tail.assign(table.begin() + offset, table.end());
        table.resize(offset);
        return as_index(offset);
    };
    Case second;
    const auto cells = split(input.cells, second.cells);
    const auto ports = split(input.ports, second.ports);
    const auto samples = split(input.boundary_samples, second.boundary_samples);
    split(input.links, second.links);
    split(input.initial, second.initial);
    split(input.junctions, second.junctions);
    split(input.structures, second.structures);
    split(input.boundaries, second.boundaries);
    split(input.sources, second.sources);
    split(input.gauges, second.gauges);
    split(input.gauge_positions, second.gauge_positions);
    const auto first_storage_cells = split(input.storage_cells, second.storage_cells);
    split(input.storage_links, second.storage_links);
    if (!input.cell_sections.empty()) {
        split(input.cell_sections, second.cell_sections);
    }
    second.section_tables = input.section_tables;
    second.section_bins = input.section_bins;
    for (auto& link : second.links) {
        link.left -= (link.left & port_bit) ? ports : cells;
        link.right -= (link.right & port_bit) ? ports : cells;
    }
    for (auto& port : second.ports) port.cell -= cells;
    for (auto& gauge : second.gauges) gauge -= cells;
    for (auto& j : second.junctions)
        for (auto& id : j.ports) id -= ports;
    for (auto& st : second.structures) {
        st.ports[0] -= ports;
        st.ports[1] -= ports;
        if (st.sample_count) st.first_sample -= samples;
        if (st.sensor_cell != invalid_section) st.sensor_cell -= cells;
        if (st.rtc_sample_count) st.rtc_first_sample -= samples;
    }
    for (auto& b : second.boundaries) {
        b.port -= ports;
        if (b.sample_count) b.first_sample -= samples;
    }
    for (auto& src : second.sources) {
        src.cell -= cells;
        if (src.sample_count) src.first_sample -= samples;
    }
    for (auto& sc : second.storage_cells) {
        if (sc.sample_count) sc.first_sample -= samples;
    }
    for (auto& sl : second.storage_links) {
        sl.source_idx -= (sl.mode == storage_link_river) ? cells : first_storage_cells;
        sl.target_idx -= first_storage_cells;
    }
    // Revalidate the cut before uploading. A graph edge across the split
    // would otherwise turn into an out-of-range device pointer.
    auto run = [&](const Case& shard, int device) {
        VENANT_CUDA_CHECK(cudaSetDevice(device));
        validate(shard, options);
        return fp64 ? solve_cuda_fp64(shard, options, scheme) : solve_cuda(shard, options, scheme);
    };
    auto remote = std::async(std::launch::async, [&] { return run(second, 1); });
    int previous = 0;
    VENANT_CUDA_CHECK(cudaGetDevice(&previous));
    Result a;
    try {
        a = run(input, 0);
    } catch (...) {
        cudaSetDevice(previous);
        throw;
    }
    VENANT_CUDA_CHECK(cudaSetDevice(previous));
    auto b = remote.get();
    Result both;
    both.device = a.device + " (devices 0+1)";
    both.gpu_seconds = std::max(a.gpu_seconds, b.gpu_seconds);
    both.steps = std::max(a.steps, b.steps);
    both.boundary_volume = a.boundary_volume + b.boundary_volume;
    both.gross_boundary_volume = a.gross_boundary_volume + b.gross_boundary_volume;
    both.final = std::move(a.final);
    both.final.insert(both.final.end(), b.final.begin(), b.final.end());
    both.final_flux = std::move(a.final_flux);
    both.final_flux.insert(both.final_flux.end(), b.final_flux.begin(), b.final_flux.end());
    both.samples.reserve(a.samples.size() + b.samples.size());
    const auto na = input.gauges.size(), nb = second.gauges.size();
    for (std::size_t t = 0; t * na < a.samples.size(); ++t) {
        both.samples.insert(both.samples.end(), a.samples.begin() + t * na, a.samples.begin() + (t + 1) * na);
        both.samples.insert(both.samples.end(), b.samples.begin() + t * nb, b.samples.begin() + (t + 1) * nb);
    }
    both.storage_final = std::move(a.storage_final);
    both.storage_final.insert(both.storage_final.end(), b.storage_final.begin(), b.storage_final.end());
    both.storage_samples.reserve(a.storage_samples.size() + b.storage_samples.size());
    const auto sa = input.storage_cells.size(), sb = second.storage_cells.size();
    if (sa > 0 || sb > 0) {
        const auto n_times = sa > 0 ? (a.storage_samples.size() / sa) : (b.storage_samples.size() / sb);
        for (std::size_t t = 0; t < n_times; ++t) {
            both.storage_samples.insert(both.storage_samples.end(),
                                        a.storage_samples.begin() + t * sa,
                                        a.storage_samples.begin() + (t + 1) * sa);
            both.storage_samples.insert(both.storage_samples.end(),
                                        b.storage_samples.begin() + t * sb,
                                        b.storage_samples.begin() + (t + 1) * sb);
        }
    }
    return both;
}

} // namespace venant

#include "venant/device_record.hpp"

namespace venant {
namespace {

template<class T>
__global__ void restore_state(reverse::Frame<T>* frames, const State<T>* states, Index n, bool compensated) {
    const Index i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) {
        frames[i].u = states[i];
        frames[i].error = compensated ? reinterpret_cast<const T*>(states+n)[i] : T(0);
    }
}

template<class T>
__global__ void va_rtc_kernel(reverse::Grid<T> w) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    reverse::apply_rtc_sensors(w, i);
}

template<class T>
__global__ void va_storage_fwd_kernel(reverse::Grid<T> w) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    reverse::storage_forward(w, i);
}

template<class T>
__global__ void va_storage_obs_kernel(reverse::Grid<T> w) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    reverse::inject_storage(w, i);
}

template<class T>
__global__ void va_storage_bar_kernel(reverse::Grid<T> w) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    reverse::transpose_storage(w, i);
}

template<class T, reverse::Pass pass>
__global__ void __launch_bounds__(reverse::group) transpose_kernel(reverse::Grid<T> w) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (pass == reverse::prepare_faces) reverse::prepare(w,i);
    if constexpr (pass == reverse::advance) reverse::evolve(w,i);
    if constexpr (pass == reverse::observation) reverse::inject(w,i);
    if constexpr (pass == reverse::update_bar) reverse::transpose_update(w,i);
    if constexpr (pass == reverse::face_bar) reverse::transpose_faces(w,i);
    if constexpr (pass == reverse::recon_bar) reverse::transpose_reconstruction(w,i);
    if constexpr (pass == reverse::clock_bar) {
        __shared__ reverse::Peak<T> peaks[reverse::group];
        reverse::transpose_time(w,i,peaks);
    }
}

template<class T>
void cuda_pullback(const Trajectory& tr, Adjoint& g, const double* stage, const double* discharge,
                   const double* storage_stage, const double* storage_volume) {
    reverse::Record<T> r(tr, g, stage, discharge, storage_stage, storage_volume);
    std::size_t offset = 0;
    auto reserve = [&](std::size_t count, std::size_t size) {
        const std::size_t begin = offset;
        offset += align256(std::max<std::size_t>(count,1) * size);
        return begin;
    };
    const auto ns = reserve(r.nodes.size(),sizeof(reverse::Node<T>));
    // A window of steps, its end state, and the end state of the zero-length tick.
    const auto fs = reserve(r.nodes.size()*(Trajectory::window+2),sizeof(reverse::Frame<T>));
    const auto es = reserve(r.ends.size(),sizeof(reverse::End));
    const auto ls = reserve(r.loads.size(),sizeof(reverse::Load<T>));
    const auto ts = reserve(r.ticks.size(),sizeof(reverse::Tick<T>));
    const auto os = reserve(r.obs.size(),sizeof(reverse::Observation<T>));
    const auto cs = reserve(r.events.size(),sizeof(reverse::Event<T>));
    const auto rs = reserve(r.rating_samples.size(),sizeof(BoundarySample<T>));
    const auto ss = reserve(r.structs.size(),sizeof(reverse::StructNode<T>));
    const auto sts = reserve(r.section_tables.size(),sizeof(SectionTableHeader<T>));
    const auto sbs = reserve(r.section_bins.size(),sizeof(SectionBin<T>));
    const bool has_storage = r.p.storage_count > 0;
    const auto sns = has_storage ? reserve(r.storage_nodes.size(), sizeof(reverse::StorageNode<T>)) : 0;
    const auto sfs = has_storage
        ? reserve(r.storage_nodes.size() * (Trajectory::window + 2), sizeof(reverse::StorageFrame<T>)) : 0;
    const auto sls = (has_storage && !r.storage_links.empty())
        ? reserve(r.storage_links.size(), sizeof(reverse::StorageLinkNode<T>)) : 0;
    const auto sobs = (has_storage && !r.storage_obs.empty())
        ? reserve(r.storage_obs.size(), sizeof(reverse::StorageObs<T>)) : 0;
    struct ScopedCudaDevice {
        int prev = -1;
        bool switched = false;
        explicit ScopedCudaDevice(int target) {
            int cur = 0;
            VENANT_CUDA_CHECK(cudaGetDevice(&cur));
            if (cur != target) {
                prev = cur;
                VENANT_CUDA_CHECK(cudaSetDevice(target));
                switched = true;
            }
        }
        ~ScopedCudaDevice() {
            if (switched) (void)cudaSetDevice(prev);
        }
    } dev_guard(tr.cuda_device);
    const int device = tr.cuda_device;
    auto& ws = CudaWorkspace::thread_local_instance();
    ws.ensure(device,offset,1);
    const auto stream = ws.stream();
    auto* base = ws.d_bytes();
    reverse::Grid<T> w{{}, reinterpret_cast<reverse::Node<T>*>(base+ns),
                       reinterpret_cast<reverse::Frame<T>*>(base+fs),
                       reinterpret_cast<reverse::End*>(base+es),
                       reinterpret_cast<reverse::Load<T>*>(base+ls),
                       reinterpret_cast<reverse::Tick<T>*>(base+ts),
                       reinterpret_cast<reverse::Observation<T>*>(base+os),
                       reinterpret_cast<reverse::Event<T>*>(base+cs),
                       reinterpret_cast<const BoundarySample<T>*>(base+rs),
                       reinterpret_cast<reverse::StructNode<T>*>(base+ss),
                       r.section_tables.empty() ? nullptr : reinterpret_cast<const SectionTableHeader<T>*>(base+sts),
                       r.section_bins.empty() ? nullptr : reinterpret_cast<const SectionBin<T>*>(base+sbs),
                       has_storage ? reinterpret_cast<reverse::StorageNode<T>*>(base+sns) : nullptr,
                       has_storage ? reinterpret_cast<reverse::StorageFrame<T>*>(base+sfs) : nullptr,
                       (has_storage && !r.storage_links.empty())
                           ? reinterpret_cast<reverse::StorageLinkNode<T>*>(base+sls) : nullptr,
                       (has_storage && !r.storage_obs.empty())
                           ? reinterpret_cast<const reverse::StorageObs<T>*>(base+sobs) : nullptr};
    auto upload = [&](std::size_t start,const auto& values) {
        if (!values.empty())
            VENANT_CUDA_CHECK(cudaMemcpyAsync(base+start,values.data(),values.size()*sizeof(values[0]),
                                              cudaMemcpyHostToDevice,stream));
    };
    upload(ns,r.nodes);
    upload(es,r.ends);
    upload(ls,r.loads);
    upload(ts,r.ticks);
    upload(os,r.obs);
    upload(cs,r.events);
    upload(rs,r.rating_samples);
    upload(ss,r.structs);
    upload(sts,r.section_tables);
    upload(sbs,r.section_bins);
    if (has_storage) {
        upload(sns, r.storage_nodes);
        upload(sls, r.storage_links);
        upload(sobs, r.storage_obs);
    }
    r.execute([&](const Trajectory::Snapshot* checkpoint) {
        if (checkpoint) {
            const auto* src = static_cast<const unsigned char*>(checkpoint->page.get())+checkpoint->offset;
            restore_state<T><<<groups_for(r.p.n,block_width),block_width,0,stream>>>(
                w.frames,reinterpret_cast<const State<T>*>(src),r.p.n,tr.compensated);
        } else {
            upload(fs,r.initial);
        }
        if (has_storage) {
            upload(sfs, r.storage_initial);
        }
    }, [&](reverse::Pass pass, Index count) {
        w.p = r.p;
        const auto groups = groups_for(count,reverse::group);
#define VA_LAUNCH(name) case reverse::name: \
    transpose_kernel<T,reverse::name><<<groups,reverse::group,0,stream>>>(w); break
        switch (pass) {
            VA_LAUNCH(prepare_faces);
            VA_LAUNCH(advance);
            VA_LAUNCH(observation);
            VA_LAUNCH(update_bar);
            VA_LAUNCH(face_bar);
            VA_LAUNCH(recon_bar);
            case reverse::rtc_bar:
                va_rtc_kernel<T><<<1, 1, 0, stream>>>(w);
                break;
            VA_LAUNCH(clock_bar);
            case reverse::storage_fwd:
                va_storage_fwd_kernel<T><<<1, 1, 0, stream>>>(w);
                break;
            case reverse::storage_obs:
                va_storage_obs_kernel<T><<<1, 1, 0, stream>>>(w);
                break;
            case reverse::storage_bar:
                va_storage_bar_kernel<T><<<1, 1, 0, stream>>>(w);
                break;
        }
#undef VA_LAUNCH
    }, [&](bool paged) {
        VENANT_CUDA_CHECK(cudaGetLastError());
        if (paged || has_storage) VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
    });
    VENANT_CUDA_CHECK(cudaMemcpyAsync(r.nodes.data(),w.nodes,r.nodes.size()*sizeof(r.nodes[0]),
                                     cudaMemcpyDeviceToHost,stream));
    if (!r.loads.empty())
        VENANT_CUDA_CHECK(cudaMemcpyAsync(r.loads.data(),w.loads,r.loads.size()*sizeof(r.loads[0]),
                                         cudaMemcpyDeviceToHost,stream));
    if (!r.structs.empty())
        VENANT_CUDA_CHECK(cudaMemcpyAsync(r.structs.data(),w.structs,r.structs.size()*sizeof(r.structs[0]),
                                         cudaMemcpyDeviceToHost,stream));
    if (!r.storage_nodes.empty())
        VENANT_CUDA_CHECK(cudaMemcpyAsync(r.storage_nodes.data(), w.snodes,
                                         r.storage_nodes.size() * sizeof(r.storage_nodes[0]),
                                         cudaMemcpyDeviceToHost, stream));
    if (!r.storage_links.empty())
        VENANT_CUDA_CHECK(cudaMemcpyAsync(r.storage_links.data(), w.slinks,
                                         r.storage_links.size() * sizeof(r.storage_links[0]),
                                         cudaMemcpyDeviceToHost, stream));
    VENANT_CUDA_CHECK(cudaStreamSynchronize(stream));
    r.collect(g);
}
} // namespace

void reverse_cuda(const Trajectory& tr, Adjoint& g, const double* stage, const double* discharge,
                  const double* storage_stage, const double* storage_volume) {
    if (tr.backend == Trajectory::Backend::cuda64)
        cuda_pullback<double>(tr, g, stage, discharge, storage_stage, storage_volume);
    else
        cuda_pullback<float>(tr, g, stage, discharge, storage_stage, storage_volume);
}

} // namespace venant
