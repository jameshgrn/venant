#include <metal_stdlib>
#include "venant/physics.hpp"

using namespace metal;
using namespace venant;

// Buffer indices and wire types match metal.mm.
enum BufferSlot : uint {
    cell_slot, link_slot, port_slot, boundary_slot, junction_slot,
    state_in_slot, state_out_slot, flux_slot, options_slot, clock_slot,
    partial_slot, interval_slot, volume_slot, gauge_slot, sample_slot, error_slot,
    rk_stage_slot, boundary_sample_slot,
    area_err_in_slot, area_err_out_slot, rk_delta_area_slot,
    source_bits_slot, source_span_slot, source_slot, structure_slot,
    cell_section_slot, section_table_slot, section_bin_slot,
    storage_lat_slot, final_flux_slot, rk_phase_slot
};

struct DeviceOptions {
    float cfl;
    float max_step;
    uint cells;
    uint boundaries;
    uint junctions;
    uint gauges;
    uint intervals;
    uint partials;
    uint sources;
    uint structures;
    uint section_tables;
};

struct Clock {
    float elapsed;
    float dt;
    float forcing_time;
    uint interval;
    uint write_sample;
    uint steps;
    // The sample whose gauge discharges this step's first fluxes provide, the step starting at it,
    // or no_sample. The pass after the last step names the last sample with dt zero.
    uint flux_sample;
};

// A raw gauge: its cell, and where it sits there from 0 at the left face to 1 at the right.
struct GaugeEntry {
    uint cell;
    float position;
};

constant uint no_sample = 0xffffffffu;

struct Interval {
    float start;
    float duration;
};

struct Volume {
    float net;
    float net_error;
    float gross;
    float gross_error;
};

struct StorageOptions {
    uint storage_count;
    uint storage_link_count;
    uint second_order;
    uint volume_index;
};

constant uint invalid_state = 1;
constant uint invalid_flux = 2;
constant uint invalid_step = 4;
constant uint invalid_rk_stage = 8;

constant bool has_tables [[function_constant(0)]];
constant bool has_storage [[function_constant(1)]];

inline Section<float> cell_sec(uint idx, uint table_count,
                               device const CellSection<float>* cs,
                               device const SectionTableHeader<float>* st,
                               device const SectionBin<float>* sb) {
    if (!has_tables || table_count == 0) {
        return inactive_section<float>();
    }
    return make_section<float>(st, sb, table_count, cs[idx]);
}

inline float group_max(float value, threadgroup float* wave_max, uint lane,
                       uint wave, uint wave_width, uint group_width) {
    const float reduced = simd_max(value);
    if (lane == 0) {
        wave_max[wave] = reduced;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Only lane zero of wave zero consumes the result.
    if (wave == 0) {
        return simd_max(lane < group_width / wave_width ? wave_max[lane] : 0.0f);
    }
    return 0.0f;
}

inline float checked_rate(State<float> state, float rate, device atomic_uint& errors) {
    if (!isfinite(rate) || !isfinite(state.area) || !isfinite(state.discharge) ||
        state.area < 0.0f || rate < 0.0f) {
        atomic_fetch_or_explicit(&errors, invalid_state, memory_order_relaxed);
        return 0.0f;
    }
    return rate;
}

kernel void initial_cfl(device const Cell<float>* cells [[buffer(cell_slot)]],
                        device const State<float>* input [[buffer(state_in_slot)]],
                        device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                        device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                        device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                        constant DeviceOptions& options [[buffer(options_slot)]],
                        device float* partials [[buffer(partial_slot)]],
                        device atomic_uint& errors [[buffer(error_slot)]],
                        uint gid [[thread_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint wave [[simdgroup_index_in_threadgroup]],
                        uint wave_width [[threads_per_simdgroup]],
                        uint group_width [[threads_per_threadgroup]]) {
    float rate = 0.0f;
    if (gid < options.cells) {
        const auto state = input[gid];
        const auto sec = cell_sec(gid, options.section_tables, cell_sections, section_tables, section_bins);
        rate = checked_rate(state, cfl_rate(cells[gid], state, sec), errors);
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        partials[group] = maximum;
    }
}

kernel void choose_step(constant DeviceOptions& options [[buffer(options_slot)]],
                        device Clock& clock [[buffer(clock_slot)]],
                        device const float* partials [[buffer(partial_slot)]],
                        device const Interval* intervals [[buffer(interval_slot)]],
                        device atomic_uint& errors [[buffer(error_slot)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint wave [[simdgroup_index_in_threadgroup]],
                        uint wave_width [[threads_per_simdgroup]],
                        uint group_width [[threads_per_threadgroup]]) {
    // Keep this condition uniform across the group. A previous dispatch wrote errors.
    if (clock.interval == options.intervals ||
        atomic_load_explicit(&errors, memory_order_relaxed) != 0) {
        if (tid == 0) {
            clock.dt = 0.0f;
            clock.write_sample = 0;
            clock.flux_sample = no_sample;
        }
        return;
    }
    float rate = 0.0f;
    for (uint i = tid; i < options.partials; i += group_width) {
        rate = max(rate, partials[i]);
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        const auto interval = intervals[clock.interval];
        const float limit = maximum > 0.0f ? min(options.max_step, options.cfl / maximum)
                                          : options.max_step;
        const float remaining = interval.duration - clock.elapsed;
        const float dt = min(remaining, limit);
        const float next = clock.elapsed + dt;
        if (!(dt > 0.0f) || !(next > clock.elapsed) || clock.steps == 0xffffffffu) {
            atomic_fetch_or_explicit(&errors, invalid_step, memory_order_relaxed);
            clock.dt = 0.0f;
            clock.write_sample = 0;
            clock.flux_sample = no_sample;
            return;
        }
        // The first step starts at sample 0, and a step after one that wrote a sample starts at it.
        clock.flux_sample = clock.steps == 0 || clock.write_sample ? clock.interval : no_sample;
        clock.dt = dt;
        clock.forcing_time = interval.start + clock.elapsed;
        clock.write_sample = dt == remaining || next >= interval.duration;
        clock.elapsed = clock.write_sample ? 0.0f : next;
        clock.interval += clock.write_sample;
        clock.steps += 1;
    }
}

inline bool finite_flux(PortFlux<float> flux) {
    return isfinite(flux.mass) && isfinite(flux.momentum);
}

inline void accumulate(float value, thread float& total, thread float& error) {
    const float adjusted = value - error;
    const float next = total + adjusted;
    error = (next - total) - adjusted;
    total = next;
}

kernel void endpoint_series_fluxes(device const Cell<float>* cells [[buffer(cell_slot)]],
                            device const Port* ports [[buffer(port_slot)]],
                            device const Boundary<float>* boundaries [[buffer(boundary_slot)]],
                            device const BoundarySample<float>* samples [[buffer(boundary_sample_slot)]],
                            device const Junction* junctions [[buffer(junction_slot)]],
                            device const Structure<float>* structures [[buffer(structure_slot)]],
                            device const State<float>* input [[buffer(state_in_slot)]],
                            device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                            device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                            device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                            device PortFlux<float>* fluxes [[buffer(flux_slot)]],
                            constant DeviceOptions& options [[buffer(options_slot)]],
                            device const Clock& clock [[buffer(clock_slot)]],
                            device Volume* volumes [[buffer(volume_slot)]],
                            device atomic_uint& errors [[buffer(error_slot)]],
                            uint gid [[thread_position_in_grid]]) {
    const float dt = clock.dt;
    // A step with no time to advance does nothing, except the pass after the last step, which
    // needs the endpoint fluxes of the final state for its gauges.
    if (dt <= 0.0f && clock.flux_sample == no_sample) {
        return;
    }
    if (gid < options.boundaries) {
        const auto boundary = boundaries[gid];
        const auto port = ports[boundary.port];
        const auto sec = cell_sec(port.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto flux = boundary_flux(cells[port.cell], input[port.cell], port,
                                        boundary, clock.forcing_time, samples, sec);
        if (!finite_flux(flux)) {
            atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
        }
        fluxes[boundary.port] = flux;
        if (dt > 0.0f) {
            auto volume = volumes[gid];
            const float inward = port.end == left_end ? flux.mass : -flux.mass;
            accumulate(inward * dt, volume.net, volume.net_error);
            accumulate(abs(inward) * dt, volume.gross, volume.gross_error);
            volumes[gid] = volume;
        }
    } else if (gid - options.boundaries < options.junctions) {
        const auto junction = junctions[gid - options.boundaries];
        const auto first = ports[junction.ports[0]];
        const auto second = ports[junction.ports[1]];
        const auto third = ports[junction.ports[2]];
        const auto s1 = cell_sec(first.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto s2 = cell_sec(second.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto s3 = cell_sec(third.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto flux = junction_flux(cells[first.cell], input[first.cell], first,
                                        cells[second.cell], input[second.cell], second,
                                        cells[third.cell], input[third.cell], third,
                                        s1, s2, s3);
        if (!finite_flux(flux.first) || !finite_flux(flux.second) || !finite_flux(flux.third)) {
            atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
        }
        fluxes[junction.ports[0]] = flux.first;
        fluxes[junction.ports[1]] = flux.second;
        fluxes[junction.ports[2]] = flux.third;
    } else if (gid - options.boundaries - options.junctions < options.structures) {
        const uint sid = gid - options.boundaries - options.junctions;
        const auto st = structures[sid];
        if (st.group_count == 0) {
            return;
        }
        const auto first = ports[st.ports[0]];
        const auto second = ports[st.ports[1]];
        const auto s1 = cell_sec(first.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto s2 = cell_sec(second.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto flux = structure_group_flux(cells[first.cell], input[first.cell], first,
                                               cells[second.cell], input[second.cell], second,
                                               structures, sid, clock.forcing_time,
                                               cells, input, samples,
                                               cell_sections, section_tables, section_bins,
                                               has_tables ? options.section_tables : 0u,
                                               s1, s2);
        if (!finite_flux(flux.first) || !finite_flux(flux.second)) {
            atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
        }
        fluxes[st.ports[0]] = flux.first;
        fluxes[st.ports[1]] = flux.second;
    }
}

inline PortFlux<float> left_face(uint left, Cell<float> cell, venant::detail::Water<float> water,
                                 Section<float> sec, uint section_table_count,
                                 device const Cell<float>* cells, device const State<float>* input,
                                 device const PortFlux<float>* fluxes,
                                 device const CellSection<float>* cell_sections,
                                 device const SectionTableHeader<float>* section_tables,
                                 device const SectionBin<float>* section_bins) {
    if (left & port_bit) {
        return fluxes[left & ~port_bit];
    }
    const auto section = cells[left];
    const auto left_sec = cell_sec(left, section_table_count, cell_sections, section_tables, section_bins);
    const auto neighbor = venant::detail::water(section, input[left], left_sec);
    const auto face = venant::detail::reconstructed_flux(section, neighbor, cell, water, left_sec, sec);
    return {face.mass, face.right_momentum};
}

inline InterfaceFlux<float> right_face(uint right, Cell<float> cell, venant::detail::Water<float> water,
                                       Section<float> sec, uint section_table_count,
                                       device const Cell<float>* cells, device const State<float>* input,
                                       device const PortFlux<float>* fluxes,
                                       device const CellSection<float>* cell_sections,
                                       device const SectionTableHeader<float>* section_tables,
                                       device const SectionBin<float>* section_bins) {
    if (right & port_bit) {
        const auto flux = fluxes[right & ~port_bit];
        return {flux.mass, flux.momentum, 0.0f};
    }
    const auto section = cells[right];
    const auto right_sec = cell_sec(right, section_table_count, cell_sections, section_tables, section_bins);
    const auto neighbor = venant::detail::water(section, input[right], right_sec);
    return venant::detail::reconstructed_flux(cell, water, section, neighbor, sec, right_sec);
}

inline bool has_cell_source(uint cell_index, uint source_count, device const uint* source_bits) {
    return source_count != 0 && (source_bits[cell_index >> 5] & (1u << (cell_index & 31u))) != 0u;
}

inline float cell_lateral_q(uint cell_index, float time, uint source_count,
                            device const uint* source_bits,
                            device const SourceSpan* source_spans,
                            device const LateralSource<float>* sources,
                            device const BoundarySample<float>* samples) {
    if (!has_cell_source(cell_index, source_count, source_bits)) {
        return 0.0f;
    }
    const auto span = source_spans[cell_index];
    float q_lat = 0.0f;
    for (uint k = 0; k < span.count; ++k) {
        q_lat += venant::detail::lateral_discharge(sources[span.first + k], time, samples);
    }
    return q_lat;
}

template<bool KeepDepth>
inline venant::detail::UpdatedCell<float> advance_compensated(
    Cell<float> cell, State<float> state, thread float& area_err,
    PortFlux<float> left, PortFlux<float> right, float dt, Section<float> sec) {
    const float ratio = dt / cell.dx;
    float a = state.area;
    accumulate(ratio * (left.mass - right.mass), a, area_err);
    float q = state.discharge + ratio * (left.momentum - right.momentum);
    if (a >= 0.0f && a <= area(cell, venant::detail::dry_depth<float>(), sec)) {
        return {{a, 0.0f}, KeepDepth ? depth(cell, a, sec) : 0.0f};
    }
    const bool has_drag = venant::detail::has_friction(cell, sec) && q != 0.0f && a > 0.0f;
    const float h = KeepDepth || has_drag ? depth(cell, a, sec) : 0.0f;
    if (has_drag) {
        q = venant::detail::manning_discharge(cell, q, h, dt, sec);
    }
    return {{a, q}, h};
}

template<bool KeepDepth>
inline venant::detail::UpdatedCell<float> advance_compensated_lateral(
    Cell<float> cell, State<float> state, float u_streamwise, thread float& area_err,
    PortFlux<float> left, PortFlux<float> right, float q_lat, float dt,
    thread venant::detail::LateralIncrement<float>& lat_out, Section<float> sec) {
    const float ratio = dt / cell.dx;
    const float delta_a_face = ratio * (left.mass - right.mass);
    const float true_start_a = max(0.0f, state.area - area_err);
    const float a_avail = max(0.0f, true_start_a + delta_a_face);
    lat_out = venant::detail::resolve_lateral(cell, u_streamwise, a_avail, q_lat, dt);
    float a = state.area;
    if (lat_out.clamped_to_dry) {
        a = 0.0f;
        area_err = 0.0f;
    } else {
        accumulate(delta_a_face, a, area_err);
        accumulate(lat_out.delta_area, a, area_err);
    }
    float q = state.discharge + ratio * (left.momentum - right.momentum) + lat_out.delta_discharge;
    if (a >= 0.0f && a <= area(cell, venant::detail::dry_depth<float>(), sec)) {
        return {{a, 0.0f}, KeepDepth ? depth(cell, a, sec) : 0.0f};
    }
    const bool has_drag = venant::detail::has_friction(cell, sec) && q != 0.0f && a > 0.0f;
    const float h = KeepDepth || has_drag ? depth(cell, a, sec) : 0.0f;
    if (has_drag) {
        q = venant::detail::manning_discharge(cell, q, h, dt, sec);
    }
    return {{a, q}, h};
}

inline State<float> step_cell(uint index, Cell<float> cell, Section<float> sec, float dt, float forcing_time,
                              uint source_count, uint section_table_count, device const Cell<float>* cells,
                              device const Links* links, device const State<float>* input,
                              device const float* area_err_in, device const PortFlux<float>* fluxes,
                              device const uint* source_bits, device const SourceSpan* source_spans,
                              device const LateralSource<float>* sources,
                              device const BoundarySample<float>* samples,
                              device const float* storage_lat,
                              device const CellSection<float>* cell_sections,
                              device const SectionTableHeader<float>* section_tables,
                              device const SectionBin<float>* section_bins) {
    const auto state = input[index];
    const auto water = venant::detail::water(cell, state, sec);
    const auto link = links[index];
    const auto left = left_face(link.left, cell, water, sec, section_table_count, cells, input, fluxes,
                                cell_sections, section_tables, section_bins);
    const auto right = right_face(link.right, cell, water, sec, section_table_count, cells, input, fluxes,
                                  cell_sections, section_tables, section_bins);
    float err = area_err_in[index];
    const bool has_src = source_count != 0 && has_cell_source(index, source_count, source_bits);
    if (has_src || has_storage) {
        const float q_src = has_src ? cell_lateral_q(index, forcing_time, source_count,
                                                     source_bits, source_spans, sources, samples)
                                    : 0.0f;
        const float q_st = has_storage ? storage_lat[index] : 0.0f;
        venant::detail::LateralIncrement<float> lat{};
        return advance_compensated_lateral<false>(
            cell, state, water.u, err, left, {right.mass, right.left_momentum}, q_src + q_st, dt, lat, sec).state;
    }
    return advance_compensated<false>(cell, state, err, left, {right.mass, right.left_momentum}, dt, sec).state;
}

inline float gauge_stage(Cell<float> cell, State<float> state, Section<float> sec) {
    return cell.bed + depth(cell, state.area, sec);
}

// The left and right face mass fluxes of cell i in the state `input`, ports from `fluxes`.
inline float2 cell_face_masses(uint i, uint section_table_count, device const Cell<float>* cells,
                               device const Links* links, device const State<float>* input,
                               device const PortFlux<float>* fluxes,
                               device const CellSection<float>* cell_sections,
                               device const SectionTableHeader<float>* section_tables,
                               device const SectionBin<float>* section_bins) {
    const auto cell = cells[i];
    const auto sec = cell_sec(i, section_table_count, cell_sections, section_tables, section_bins);
    const auto water = venant::detail::water(cell, input[i], sec);
    const auto link = links[i];
    const auto left = left_face(link.left, cell, water, sec, section_table_count, cells, input, fluxes,
                                cell_sections, section_tables, section_bins);
    const auto right = right_face(link.right, cell, water, sec, section_table_count, cells, input, fluxes,
                                  cell_sections, section_tables, section_bins);
    return {left.mass, right.mass};
}

kernel void update_cells(device const Cell<float>* cells [[buffer(cell_slot)]],
                         device const Links* links [[buffer(link_slot)]],
                         device const State<float>* input [[buffer(state_in_slot)]],
                         device State<float>* output [[buffer(state_out_slot)]],
                         device const float* area_err_in [[buffer(area_err_in_slot)]],
                         device float* area_err_out [[buffer(area_err_out_slot)]],
                         device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                         device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                         device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                         device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                         constant DeviceOptions& options [[buffer(options_slot)]],
                         device const Clock& clock [[buffer(clock_slot)]],
                         device float* partials [[buffer(partial_slot)]],
                         device const GaugeEntry* gauges [[buffer(gauge_slot)]],
                         device float2* samples [[buffer(sample_slot)]],
                         device const uint* source_bits [[buffer(source_bits_slot)]],
                         device const SourceSpan* source_spans [[buffer(source_span_slot)]],
                         device const LateralSource<float>* sources [[buffer(source_slot)]],
                         device const BoundarySample<float>* boundary_samples [[buffer(boundary_sample_slot)]],
                         device Volume* volumes [[buffer(volume_slot)]],
                         device const float* storage_lat [[buffer(storage_lat_slot)]],
                         device atomic_uint& errors [[buffer(error_slot)]],
                         uint gid [[thread_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint wave [[simdgroup_index_in_threadgroup]],
                         uint wave_width [[threads_per_simdgroup]],
                         uint group_width [[threads_per_threadgroup]]) {
    const float dt = clock.dt;
    if (dt <= 0.0f) {
        return;
    }
    // Lane zero computes the preceding cell's right face as a halo. The other
    // lanes advance cells, including at SIMD-group edges, without a second flux.
    const uint cell_index = gid - gid / wave_width - 1;
    const bool valid_cell = cell_index < options.cells;
    Cell<float> cell{};
    State<float> state{};
    Links link{};
    Section<float> sec = inactive_section<float>();
    venant::detail::Water<float> water{};
    InterfaceFlux<float> right{};
    if (valid_cell) {
        cell = cells[cell_index];
        state = input[cell_index];
        link = links[cell_index];
        sec = cell_sec(cell_index, options.section_tables, cell_sections, section_tables, section_bins);
        water = venant::detail::water(cell, state, sec);
        right = right_face(link.right, cell, water, sec, options.section_tables, cells, input, fluxes,
                           cell_sections, section_tables, section_bins);
    }
    const float2 preceding = simd_shuffle_up(float2(right.mass, right.right_momentum), 1);

    float rate = 0.0f;
    if (lane != 0 && valid_cell) {
        // A reciprocal contiguous link guarantees that the previous lane's
        // right face belongs to this cell. Other links follow the index table.
        const auto left = cell_index > 0 && link.left == cell_index - 1
                              ? PortFlux<float>{preceding.x, preceding.y}
                              : left_face(link.left, cell, water, sec, options.section_tables, cells, input, fluxes,
                                          cell_sections, section_tables, section_bins);
        float err = area_err_in[cell_index];
        venant::detail::UpdatedCell<float> update;
        const bool has_src = options.sources != 0 && has_cell_source(cell_index, options.sources, source_bits);
        if (has_src || has_storage) {
            const float q_src = has_src
                                    ? cell_lateral_q(cell_index, clock.forcing_time, options.sources,
                                                     source_bits, source_spans, sources, boundary_samples)
                                    : 0.0f;
            const float q_st = has_storage ? storage_lat[cell_index] : 0.0f;
            venant::detail::LateralIncrement<float> lat{};
            update = advance_compensated_lateral<true>(
                cell, state, water.u, err, left, {right.mass, right.left_momentum}, q_src + q_st, dt, lat, sec);
            if (has_src) {
                const auto span = source_spans[cell_index];
                const uint vol_idx = options.boundaries + span.volume_slot;
                auto vol = volumes[vol_idx];
                const float src_vol = has_storage ? (lat.volume - dt * q_st) : lat.volume;
                accumulate(src_vol, vol.net, vol.net_error);
                accumulate(abs(src_vol), vol.gross, vol.gross_error);
                volumes[vol_idx] = vol;
            }
        } else {
            update = advance_compensated<true>(cell, state, err, left,
                                               {right.mass, right.left_momentum}, dt, sec);
        }
        const auto next = update.state;
        rate = checked_rate(next, venant::detail::rate(cell, venant::detail::water(cell, update.h, next, sec), sec), errors);
        output[cell_index] = next;
        area_err_out[cell_index] = err;
        if (clock.flux_sample != no_sample) {
            // This step's fluxes are those of the state at the sample it starts from. Each output
            // gauge has exactly one writer.
            for (ulong j = cell_index; j < options.gauges; j += options.cells) {
                const auto gauge = gauges[j];
                const float2 faces = gauge.cell == cell_index
                                         ? float2(left.mass, right.mass)
                                         : cell_face_masses(gauge.cell, options.section_tables, cells, links, input,
                                                            fluxes, cell_sections, section_tables, section_bins);
                samples[clock.flux_sample * options.gauges + j].y =
                    venant::gauge_discharge(faces.x, faces.y, gauge.position);
            }
        }
        if (clock.write_sample) {
            // Recompute the sparse gauge updates from the old state without reading
            // another thread's new state. Each output gauge has exactly one writer.
            for (ulong j = cell_index; j < options.gauges; j += options.cells) {
                const uint gauge = gauges[j].cell;
                const auto section = cells[gauge];
                const auto gauge_sec = gauge == cell_index
                                           ? sec
                                           : cell_sec(gauge, options.section_tables, cell_sections, section_tables, section_bins);
                const auto gauge_state = gauge == cell_index
                                             ? next
                                             : step_cell(gauge, section, gauge_sec, dt, clock.forcing_time,
                                                         options.sources, options.section_tables,
                                                         cells, links, input, area_err_in, fluxes,
                                                         source_bits, source_spans, sources, boundary_samples,
                                                         storage_lat,
                                                         cell_sections, section_tables, section_bins);
                samples[clock.interval * options.gauges + j].x = gauge_stage(section, gauge_state, gauge_sec);
            }
        }
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        partials[group] = maximum;
    }
}

kernel void initial_samples(device const Cell<float>* cells [[buffer(cell_slot)]],
                            device const State<float>* input [[buffer(state_in_slot)]],
                            device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                            device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                            device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                            constant DeviceOptions& options [[buffer(options_slot)]],
                            device const GaugeEntry* gauges [[buffer(gauge_slot)]],
                            device float2* samples [[buffer(sample_slot)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < options.gauges) {
        const auto cell = gauges[gid].cell;
        const auto sec = cell_sec(cell, options.section_tables, cell_sections, section_tables, section_bins);
        samples[gid].x = gauge_stage(cells[cell], input[cell], sec);
    }
}

// After the last step: each cell's face-mean mass flux in the final state, and the gauge
// discharges of the last sample, from the endpoint fluxes the pass computed first.
kernel void final_fluxes(device const Cell<float>* cells [[buffer(cell_slot)]],
                         device const Links* links [[buffer(link_slot)]],
                         device const State<float>* input [[buffer(state_in_slot)]],
                         device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                         device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                         device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                         device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                         constant DeviceOptions& options [[buffer(options_slot)]],
                         device const Clock& clock [[buffer(clock_slot)]],
                         device const GaugeEntry* gauges [[buffer(gauge_slot)]],
                         device float2* samples [[buffer(sample_slot)]],
                         device float* final_flux [[buffer(final_flux_slot)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= options.cells) {
        return;
    }
    const float2 own = cell_face_masses(gid, options.section_tables, cells, links, input, fluxes,
                                        cell_sections, section_tables, section_bins);
    final_flux[gid] = venant::gauge_discharge(own.x, own.y, 0.5f);
    for (ulong j = gid; j < options.gauges; j += options.cells) {
        const auto gauge = gauges[j];
        const float2 faces = gauge.cell == gid
                                 ? own
                                 : cell_face_masses(gauge.cell, options.section_tables, cells, links, input,
                                                    fluxes, cell_sections, section_tables, section_bins);
        samples[clock.flux_sample * options.gauges + j].y = venant::gauge_discharge(faces.x, faces.y, gauge.position);
    }
}

kernel void storage_step(device const Cell<float>* cells [[buffer(cell_slot)]],
                         device const StorageCell<float>* storage_cells [[buffer(link_slot)]],
                         device const StorageLink<float>* storage_links [[buffer(port_slot)]],
                         device float* storage_vol [[buffer(boundary_slot)]],
                         device float* storage_mid [[buffer(junction_slot)]],
                         device const State<float>* input [[buffer(state_in_slot)]],
                         device atomic_float* storage_q0 [[buffer(flux_slot)]],
                         constant DeviceOptions& options [[buffer(options_slot)]],
                         device const Clock& clock [[buffer(clock_slot)]],
                         device atomic_float* storage_q1 [[buffer(partial_slot)]],
                         device float2* storage_samples [[buffer(interval_slot)]],
                         device Volume* volumes [[buffer(volume_slot)]],
                         constant StorageOptions& storage_opts [[buffer(gauge_slot)]],
                         device atomic_uint& errors [[buffer(error_slot)]],
                         device const BoundarySample<float>* boundary_samples [[buffer(boundary_sample_slot)]],
                         device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                         device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                         device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                         device atomic_float* storage_lat [[buffer(storage_lat_slot)]],
                         constant uint& phase [[buffer(rk_phase_slot)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tcount [[threads_per_threadgroup]]) {
    const float dt = clock.dt;
    if (dt <= 0.0f) {
        return;
    }
    const uint S = storage_opts.storage_count;
    const uint L = storage_opts.storage_link_count;
    const float t = clock.forcing_time + (phase == 0 ? 0.0f : dt);
    device atomic_float* q_buf = phase == 0 ? storage_q0 : storage_q1;
    device const float* vol_in = phase == 0 ? storage_vol : storage_mid;

    for (uint s = tid; s < S; s += tcount) {
        atomic_store_explicit(&q_buf[s], 0.0f, memory_order_relaxed);
    }
    for (uint l = tid; l < L; l += tcount) {
        const auto sl = storage_links[l];
        if (sl.mode == storage_link_river) {
            atomic_store_explicit(&storage_lat[sl.source_idx], 0.0f, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint l = tid; l < L; l += tcount) {
        const auto sl = storage_links[l];
        float za = 0.0f;
        float surf_a = 0.0f;
        float avail_a = 0.0f;
        if (sl.mode == storage_link_river) {
            const auto c = cells[sl.source_idx];
            const auto st = input[sl.source_idx];
            const auto sec = cell_sec(sl.source_idx, options.section_tables,
                                      cell_sections, section_tables, section_bins);
            const float h = depth(c, st.area, sec);
            za = c.bed + h;
            surf_a = river_cell_surface_area(c, h, sec);
            avail_a = st.area * c.dx;
        } else {
            const auto sc_a = storage_cells[sl.source_idx];
            const float va = vol_in[sl.source_idx];
            const auto sha = storage_stage_and_area(sc_a.first_sample, sc_a.sample_count,
                                                    va, boundary_samples);
            za = sha.stage;
            surf_a = sha.area;
            avail_a = va;
        }
        const auto sc_b = storage_cells[sl.target_idx];
        const float vb = vol_in[sl.target_idx];
        const auto shb = storage_stage_and_area(sc_b.first_sample, sc_b.sample_count,
                                                vb, boundary_samples);
        const float q = storage_link_discharge(sl, za, surf_a, avail_a,
                                               shb.stage, shb.area, vb, t, dt);
        if (!isfinite(q)) {
            atomic_fetch_or_explicit(&errors, invalid_state, memory_order_relaxed);
        }
        if (sl.mode == storage_link_river) {
            atomic_fetch_add_explicit(&storage_lat[sl.source_idx], -q, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&q_buf[sl.source_idx], -q, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&q_buf[sl.target_idx], q, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    const bool final_phase = storage_opts.second_order == 0 || phase != 0;
    float local_rain_net = 0.0f;
    float local_rain_gross = 0.0f;
    for (uint s = tid; s < S; s += tcount) {
        const auto sc = storage_cells[s];
        const float v0 = storage_vol[s];
        const float q0 = atomic_load_explicit(&storage_q0[s], memory_order_relaxed);
        const float r = sc.rainfall;
        float v_raw = 0.0f;
        if (storage_opts.second_order == 0) {
            v_raw = v0 + dt * (q0 + r);
        } else if (phase == 0) {
            v_raw = v0 + dt * (q0 + r);
        } else {
            const float q1 = atomic_load_explicit(&storage_q1[s], memory_order_relaxed);
            v_raw = v0 + 0.5f * dt * (q0 + q1 + 2.0f * r);
        }
        const float v_next = venant::detail::larger(0.0f, v_raw);
        if (!isfinite(v_raw)) {
            atomic_fetch_or_explicit(&errors, invalid_state, memory_order_relaxed);
        }
        if (storage_opts.second_order != 0 && phase == 0) {
            storage_mid[s] = v_next;
        } else {
            storage_vol[s] = v_next;
        }
        if (final_phase) {
            if (r != 0.0f) {
                local_rain_net += dt * r;
                local_rain_gross += dt * abs(r);
            }
            if (clock.write_sample != 0) {
                const auto sh = storage_stage_and_area(sc.first_sample, sc.sample_count,
                                                       v_next, boundary_samples);
                storage_samples[ulong(clock.interval) * ulong(S) + ulong(s)] = float2(sh.stage, v_next);
            }
        }
    }
    if (final_phase) {
        threadgroup float tg_net[256];
        threadgroup float tg_gross[256];
        tg_net[tid] = local_rain_net;
        tg_gross[tid] = local_rain_gross;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            Volume vol = volumes[storage_opts.volume_index];
            for (uint i = 0; i < tcount; ++i) {
                if (tg_net[i] != 0.0f) {
                    accumulate(tg_net[i], vol.net, vol.net_error);
                }
                if (tg_gross[i] != 0.0f) {
                    accumulate(tg_gross[i], vol.gross, vol.gross_error);
                }
            }
            volumes[storage_opts.volume_index] = vol;
        }
    }
}

kernel void save_storage(device const float* storage_vol [[buffer(boundary_slot)]],
                         device float* out [[buffer(rk_phase_slot)]],
                         constant uint& count [[buffer(gauge_slot)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < count) {
        out[gid] = storage_vol[gid];
    }
}

#include "muscl.metal"

kernel void save_clock(device const Clock& state [[buffer(clock_slot)]],
                       device Clock& record [[buffer(rk_phase_slot)]]) {
    record = state;
}

#include "venant/device_pullback.hpp"

kernel void save_state(device const State<float>* u [[buffer(state_in_slot)]],
                       device const float* err [[buffer(area_err_in_slot)]],
                       constant DeviceOptions& options [[buffer(options_slot)]],
                       device float* page [[buffer(rk_phase_slot)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < options.cells) {
        page[3*i] = u[i].area;
        page[3*i+1] = u[i].discharge;
        page[3*i+2] = err[i];
    }
}

kernel void restore_state(constant reverse::Launch& p [[buffer(0)]],
                          device reverse::Frame<float>* frames [[buffer(2)]],
                          device const float* page [[buffer(10)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        frames[i].u = State<float>{page[3*i],page[3*i+1]};
        frames[i].error = page[3*i+2];
    }
}

#define VA_KERNEL(NAME, BODY) \
kernel void va_##NAME(constant reverse::Launch& p [[buffer(0)]], \
              device reverse::Node<float>* nodes [[buffer(1)]], \
              device reverse::Frame<float>* frames [[buffer(2)]], \
              device const reverse::End* ends [[buffer(3)]], \
              device reverse::Load<float>* loads [[buffer(4)]], \
              device const reverse::Tick<float>* ticks [[buffer(5)]], \
              device const reverse::Observation<float>* obs [[buffer(6)]], \
              device reverse::Event<float>* time_bar [[buffer(7)]], \
              device const BoundarySample<float>* rating_samples [[buffer(8)]], \
              device reverse::StructNode<float>* structs [[buffer(9)]], \
              device const SectionTableHeader<float>* section_tables [[buffer(11)]], \
              device const SectionBin<float>* section_bins [[buffer(12)]], \
              device reverse::StorageNode<float>* snodes [[buffer(13)]], \
              device reverse::StorageFrame<float>* sframes [[buffer(14)]], \
              device reverse::StorageLinkNode<float>* slinks [[buffer(15)]], \
              device const reverse::StorageObs<float>* sobs [[buffer(16)]], \
              uint i [[thread_position_in_grid]]) { \
    reverse::Grid<float> w{p,nodes,frames,ends,loads,ticks,obs,time_bar,rating_samples,structs,section_tables,section_bins,snodes,sframes,slinks,sobs}; \
    BODY \
}

VA_KERNEL(prepare, reverse::prepare(w,i);)
VA_KERNEL(evolve, reverse::evolve(w,i);)
VA_KERNEL(inject, reverse::inject(w,i);)
VA_KERNEL(update, reverse::transpose_update(w,i);)
VA_KERNEL(faces, reverse::transpose_faces(w,i);)
VA_KERNEL(recon, reverse::transpose_reconstruction(w,i);)
VA_KERNEL(rtc, reverse::apply_rtc_sensors(w,i);)
VA_KERNEL(time, threadgroup reverse::Peak<float> peaks[reverse::group]; reverse::transpose_time(w,i,peaks);)
VA_KERNEL(storage_fwd, reverse::storage_forward(w,i);)
VA_KERNEL(storage_obs, reverse::inject_storage(w,i);)
VA_KERNEL(storage_bar, reverse::transpose_storage(w,i);)
