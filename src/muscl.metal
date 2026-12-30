#include "venant/muscl.hpp"

using Face = ReconstructedFace<float>;
using Reconstruction = CellReconstruction<float>;

inline Reconstruction reconstruct(uint gid, uint section_table_count,
                                  device const Cell<float>* cells,
                                  device const Links* links, device const State<float>* input,
                                  device const CellSection<float>* cell_sections,
                                  device const SectionTableHeader<float>* section_tables,
                                  device const SectionBin<float>* section_bins) {
    const auto cell = cells[gid];
    const auto state = input[gid];
    const auto link = links[gid];
    const bool has_left = (link.left & port_bit) == 0;
    const bool has_right = (link.right & port_bit) == 0;
    auto left = has_left ? cells[link.left] : cell;
    auto left_state = has_left ? input[link.left] : state;
    auto right = has_right ? cells[link.right] : cell;
    auto right_state = has_right ? input[link.right] : state;
    const auto sec = cell_sec(gid, section_table_count, cell_sections, section_tables, section_bins);
    auto left_sec = has_left
                        ? cell_sec(link.left, section_table_count, cell_sections, section_tables, section_bins)
                        : sec;
    auto right_sec = has_right
                         ? cell_sec(link.right, section_table_count, cell_sections, section_tables, section_bins)
                         : sec;
    // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot of its port side.
    bool has_far = false;
    if (venant::reach_end(link)) {
        const uint far = venant::far_cell(link, links[venant::lone_neighbour(link)]);
        has_far = (far & port_bit) == 0;
        if (has_far && has_left) {
            right = cells[far];
            right_state = input[far];
            right_sec = cell_sec(far, section_table_count, cell_sections, section_tables, section_bins);
        }
        if (has_far && has_right) {
            left = cells[far];
            left_state = input[far];
            left_sec = cell_sec(far, section_table_count, cell_sections, section_tables, section_bins);
        }
    }
    return venant::reconstruct_cell(cell, state, has_left, left, left_state,
                                    has_right, right, right_state, has_far,
                                    sec, left_sec, right_sec);
}

inline Face endpoint(Port port, uint section_table_count, device const Cell<float>* cells,
                     device const Links* links, device const State<float>* input,
                     device const CellSection<float>* cell_sections,
                     device const SectionTableHeader<float>* section_tables,
                     device const SectionBin<float>* section_bins) {
    return venant::endpoint_face(port, reconstruct(port.cell, section_table_count, cells, links, input,
                                                   cell_sections, section_tables, section_bins));
}

// The left and right face mass fluxes of cell i in the state `input`, ports from `fluxes`.
inline float2 muscl_face_masses(uint i, uint section_table_count,
                                device const Cell<float>* cells, device const Links* links,
                                device const State<float>* input, device const PortFlux<float>* fluxes,
                                device const CellSection<float>* cell_sections,
                                device const SectionTableHeader<float>* section_tables,
                                device const SectionBin<float>* section_bins) {
    const auto recon = reconstruct(i, section_table_count, cells, links, input,
                                   cell_sections, section_tables, section_bins);
    const auto link = links[i];
    const auto sec = cell_sec(i, section_table_count, cell_sections, section_tables, section_bins);
    float left = 0.0f;
    if (link.left & port_bit) {
        left = fluxes[link.left & ~port_bit].mass;
    } else {
        const auto neighbour = reconstruct(link.left, section_table_count, cells, links, input,
                                           cell_sections, section_tables, section_bins);
        const auto left_sec = cell_sec(link.left, section_table_count, cell_sections, section_tables, section_bins);
        left = venant::muscl_flux(neighbour.right, recon.left, left_sec, sec).mass;
    }
    float right = 0.0f;
    if (link.right & port_bit) {
        right = fluxes[link.right & ~port_bit].mass;
    } else {
        const auto neighbour = reconstruct(link.right, section_table_count, cells, links, input,
                                           cell_sections, section_tables, section_bins);
        const auto right_sec = cell_sec(link.right, section_table_count, cell_sections, section_tables, section_bins);
        right = venant::muscl_flux(recon.right, neighbour.left, sec, right_sec).mass;
    }
    return {left, right};
}

inline void store_port_flux(uint port, PortFlux<float> flux, float correction,
                            device PortFlux<float>* fluxes, device atomic_uint& errors) {
    flux.momentum += correction;
    if (!finite_flux(flux)) {
        atomic_fetch_or_explicit(&errors, invalid_flux, memory_order_relaxed);
    }
    fluxes[port] = flux;
}

kernel void rk_series_endpoints(device const Cell<float>* cells [[buffer(cell_slot)]],
                         device const Links* links [[buffer(link_slot)]],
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
                         constant uint& phase [[buffer(rk_phase_slot)]],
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
        const auto face = endpoint(port, options.section_tables, cells, links, input,
                                   cell_sections, section_tables, section_bins);
        const auto sec = cell_sec(port.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const float time = clock.forcing_time + (phase == 0 ? 0.0f : dt);
        const auto flux = boundary_flux(venant::face_geometry(face, cells[port.cell].manning),
                                        venant::face_state(face, sec),
                                        port, boundary, time, samples, sec);
        store_port_flux(boundary.port, flux, face.pressure_correction, fluxes, errors);
        if (dt > 0.0f) {
            // The RK combination uses both endpoint mass fluxes with equal weight.
            auto volume = volumes[gid];
            const float inward = port.end == left_end ? flux.mass : -flux.mass;
            accumulate(inward * (0.5f * dt), volume.net, volume.net_error);
            accumulate(abs(inward) * (0.5f * dt), volume.gross, volume.gross_error);
            volumes[gid] = volume;
        }
    } else if (gid - options.boundaries < options.junctions) {
        const auto junction = junctions[gid - options.boundaries];
        const auto first = ports[junction.ports[0]];
        const auto second = ports[junction.ports[1]];
        const auto third = ports[junction.ports[2]];
        const auto f1 = endpoint(first, options.section_tables, cells, links, input,
                                 cell_sections, section_tables, section_bins);
        const auto f2 = endpoint(second, options.section_tables, cells, links, input,
                                 cell_sections, section_tables, section_bins);
        const auto f3 = endpoint(third, options.section_tables, cells, links, input,
                                 cell_sections, section_tables, section_bins);
        const auto s1 = cell_sec(first.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto s2 = cell_sec(second.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto s3 = cell_sec(third.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto flux = junction_flux(venant::face_geometry(f1), venant::face_state(f1, s1), first,
                                        venant::face_geometry(f2), venant::face_state(f2, s2), second,
                                        venant::face_geometry(f3), venant::face_state(f3, s3), third,
                                        s1, s2, s3);
        store_port_flux(junction.ports[0], flux.first, f1.pressure_correction, fluxes, errors);
        store_port_flux(junction.ports[1], flux.second, f2.pressure_correction, fluxes, errors);
        store_port_flux(junction.ports[2], flux.third, f3.pressure_correction, fluxes, errors);
    } else if (gid - options.boundaries - options.junctions < options.structures) {
        const uint sid = gid - options.boundaries - options.junctions;
        const auto st = structures[sid];
        if (st.group_count == 0) {
            return;
        }
        const auto first = ports[st.ports[0]];
        const auto second = ports[st.ports[1]];
        const auto f1 = endpoint(first, options.section_tables, cells, links, input,
                                 cell_sections, section_tables, section_bins);
        const auto f2 = endpoint(second, options.section_tables, cells, links, input,
                                 cell_sections, section_tables, section_bins);
        const auto s1 = cell_sec(first.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const auto s2 = cell_sec(second.cell, options.section_tables, cell_sections, section_tables, section_bins);
        const float time = clock.forcing_time + (phase == 0 ? 0.0f : dt);
        const auto flux = structure_group_flux(venant::face_geometry(f1), venant::face_state(f1, s1), first,
                                               venant::face_geometry(f2), venant::face_state(f2, s2), second,
                                               structures, sid, time,
                                               cells, input, samples,
                                               cell_sections, section_tables, section_bins,
                                               has_tables ? options.section_tables : 0u,
                                               s1, s2);
        store_port_flux(st.ports[0], flux.first, f1.pressure_correction, fluxes, errors);
        store_port_flux(st.ports[1], flux.second, f2.pressure_correction, fluxes, errors);
    }
}

kernel void rk_predict(device const Cell<float>* cells [[buffer(cell_slot)]],
                       device const Links* links [[buffer(link_slot)]],
                       device const State<float>* input [[buffer(state_in_slot)]],
                       device State<float>* output [[buffer(rk_stage_slot)]],
                       device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                       device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                       device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                       device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                       constant DeviceOptions& options [[buffer(options_slot)]],
                       device const Clock& clock [[buffer(clock_slot)]],
                       device const float* area_err_in [[buffer(area_err_in_slot)]],
                       device RKCarry<float>* carry_out [[buffer(rk_delta_area_slot)]],
                       device const uint* source_bits [[buffer(source_bits_slot)]],
                       device const SourceSpan* source_spans [[buffer(source_span_slot)]],
                       device const LateralSource<float>* sources [[buffer(source_slot)]],
                       device const BoundarySample<float>* samples [[buffer(boundary_sample_slot)]],
                       device Volume* volumes [[buffer(volume_slot)]],
                       device const float* storage_lat [[buffer(storage_lat_slot)]],
                       device const GaugeEntry* gauges [[buffer(gauge_slot)]],
                       device float2* gauge_samples [[buffer(sample_slot)]],
                       device atomic_uint& errors [[buffer(error_slot)]],
                       uint gid [[thread_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint wave_width [[threads_per_simdgroup]],
                       uint group_width [[threads_per_threadgroup]]) {
    const float dt = clock.dt;
    if (dt <= 0.0f) {
        return;
    }
    threadgroup Face shared_left[256];
    const uint cell_index = gid - gid / wave_width - 1;
    const bool valid_cell = cell_index < options.cells;
    Cell<float> cell{};
    State<float> stage_state{};
    Links link{};
    Section<float> sec = inactive_section<float>();
    Reconstruction recon{};
    if (valid_cell) {
        cell = cells[cell_index];
        stage_state = input[cell_index];
        link = links[cell_index];
        const bool has_left = (link.left & port_bit) == 0;
        const bool has_right = (link.right & port_bit) == 0;
        sec = cell_sec(cell_index, options.section_tables, cell_sections, section_tables, section_bins);
        auto left_sec = has_left
                            ? cell_sec(link.left, options.section_tables, cell_sections, section_tables, section_bins)
                            : sec;
        auto right_sec = has_right
                             ? cell_sec(link.right, options.section_tables, cell_sections, section_tables, section_bins)
                             : sec;
        auto left = has_left ? cells[link.left] : cell;
        auto left_state = has_left ? input[link.left] : stage_state;
        auto right = has_right ? cells[link.right] : cell;
        auto right_state = has_right ? input[link.right] : stage_state;
        // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot of its port side.
        bool has_far = false;
        if (venant::reach_end(link)) {
            const uint far = venant::far_cell(link, links[venant::lone_neighbour(link)]);
            has_far = (far & port_bit) == 0;
            if (has_far && has_left) {
                right = cells[far];
                right_state = input[far];
                right_sec = cell_sec(far, options.section_tables, cell_sections, section_tables, section_bins);
            }
            if (has_far && has_right) {
                left = cells[far];
                left_state = input[far];
                left_sec = cell_sec(far, options.section_tables, cell_sections, section_tables, section_bins);
            }
        }
        recon = venant::reconstruct_cell(cell, stage_state, has_left, left, left_state,
                                         has_right, right, right_state, has_far,
                                         sec, left_sec, right_sec);
        shared_left[tid] = recon.left;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    InterfaceFlux<float> right{};
    if (valid_cell) {
        if (link.right & port_bit) {
            const auto flux = fluxes[link.right & ~port_bit];
            right = {flux.mass, flux.momentum, 0.0f};
        } else {
            const uint next_tid = lane + 1 < wave_width ? tid + 1 : tid + 2;
            const Face right_left = link.right == cell_index + 1 && next_tid < group_width
                                        ? shared_left[next_tid]
                                        : reconstruct(link.right, options.section_tables, cells, links, input,
                                                      cell_sections, section_tables, section_bins).left;
            const auto right_sec = cell_sec(link.right, options.section_tables, cell_sections, section_tables, section_bins);
            right = venant::muscl_flux(recon.right, right_left, sec, right_sec);
        }
    }
    const float2 preceding = simd_shuffle_up(float2(right.mass, right.right_momentum), 1);

    if (lane != 0 && valid_cell) {
        PortFlux<float> left;
        if (cell_index > 0 && link.left == cell_index - 1) {
            left = {preceding.x, preceding.y};
        } else if (link.left & port_bit) {
            left = fluxes[link.left & ~port_bit];
        } else {
            const Face left_right = reconstruct(link.left, options.section_tables, cells, links, input,
                                                cell_sections, section_tables, section_bins).right;
            const auto left_sec = cell_sec(link.left, options.section_tables, cell_sections, section_tables, section_bins);
            const auto face = venant::muscl_flux(left_right, recon.left, left_sec, sec);
            left = {face.mass, face.right_momentum};
        }
        const float ratio = dt / cell.dx;
        const float delta_a_face = ratio * (left.mass - right.mass);
        float a = stage_state.area;
        float err = area_err_in[cell_index];
        float delta_a_total = delta_a_face;
        float dq1 = ratio * (left.momentum - right.left_momentum);
        const bool has_src = options.sources != 0 && has_cell_source(cell_index, options.sources, source_bits);
        if (has_src || has_storage) {
            const float q_src = has_src
                                    ? cell_lateral_q(cell_index, clock.forcing_time, options.sources,
                                                     source_bits, source_spans, sources, samples)
                                    : 0.0f;
            const float q_st = has_storage ? storage_lat[cell_index] : 0.0f;
            const float q_lat = q_src + q_st;
            const float true_start_a = max(0.0f, stage_state.area - err);
            const float a_avail = max(0.0f, true_start_a + delta_a_face);
            const float u = venant::detail::water(cell, stage_state, sec).u;
            const auto lat = venant::detail::resolve_lateral(cell, u, a_avail, q_lat, dt);
            if (lat.clamped_to_dry) {
                a = 0.0f;
                delta_a_total = -true_start_a;
            } else {
                delta_a_total = delta_a_face + lat.delta_area;
                accumulate(delta_a_total, a, err);
            }
            dq1 += lat.delta_discharge;
            if (has_src) {
                const auto span = source_spans[cell_index];
                const uint vol_idx = options.boundaries + span.volume_slot;
                auto vol = volumes[vol_idx];
                const float src_vol = has_storage ? (lat.volume - dt * q_st) : lat.volume;
                accumulate(0.5f * src_vol, vol.net, vol.net_error);
                accumulate(0.5f * abs(src_vol), vol.gross, vol.gross_error);
                volumes[vol_idx] = vol;
            }
        } else {
            accumulate(delta_a_total, a, err);
        }
        const auto s1 = venant::imex_stage1(cell, stage_state, a, dq1, dt, sec);
        const State<float> next{a, s1.q1};
        if (!venant::valid_state(next)) {
            atomic_fetch_or_explicit(&errors, invalid_rk_stage, memory_order_relaxed);
        }
        output[cell_index] = next;
        carry_out[cell_index] = {delta_a_total, s1.q_part, s1.theta};
        if (clock.flux_sample != no_sample) {
            // The predictor's fluxes are those of the state at the sample this step starts from.
            // Each output gauge has exactly one writer.
            for (ulong j = cell_index; j < options.gauges; j += options.cells) {
                const auto gauge = gauges[j];
                const float2 faces = gauge.cell == cell_index
                    ? float2(left.mass, right.mass)
                    : muscl_face_masses(gauge.cell, options.section_tables, cells, links, input, fluxes,
                                        cell_sections, section_tables, section_bins);
                gauge_samples[clock.flux_sample * options.gauges + j].y =
                    venant::gauge_discharge(faces.x, faces.y, gauge.position);
            }
        }
    }
}

kernel void rk_finish(device const Cell<float>* cells [[buffer(cell_slot)]],
                      device const Links* links [[buffer(link_slot)]],
                      device const State<float>* start_states [[buffer(state_in_slot)]],
                      device const State<float>* stage [[buffer(rk_stage_slot)]],
                      device State<float>* output [[buffer(state_out_slot)]],
                      device const PortFlux<float>* fluxes [[buffer(flux_slot)]],
                      device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                      device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                      device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                      constant DeviceOptions& options [[buffer(options_slot)]],
                      device const Clock& clock [[buffer(clock_slot)]],
                      device const float* area_err_in [[buffer(area_err_in_slot)]],
                      device float* area_err_out [[buffer(area_err_out_slot)]],
                      device const RKCarry<float>* carry_in [[buffer(rk_delta_area_slot)]],
                      device float* partials [[buffer(partial_slot)]],
                      device const uint* source_bits [[buffer(source_bits_slot)]],
                      device const SourceSpan* source_spans [[buffer(source_span_slot)]],
                      device const LateralSource<float>* sources [[buffer(source_slot)]],
                      device const BoundarySample<float>* samples [[buffer(boundary_sample_slot)]],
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
    threadgroup Face shared_left[256];
    const uint cell_index = gid - gid / wave_width - 1;
    const bool valid_cell = cell_index < options.cells;
    Cell<float> cell{};
    State<float> stage_state{};
    Links link{};
    Section<float> sec = inactive_section<float>();
    Reconstruction recon{};
    if (valid_cell) {
        cell = cells[cell_index];
        stage_state = stage[cell_index];
        link = links[cell_index];
        const bool has_left = (link.left & port_bit) == 0;
        const bool has_right = (link.right & port_bit) == 0;
        sec = cell_sec(cell_index, options.section_tables, cell_sections, section_tables, section_bins);
        auto left_sec = has_left
                            ? cell_sec(link.left, options.section_tables, cell_sections, section_tables, section_bins)
                            : sec;
        auto right_sec = has_right
                             ? cell_sec(link.right, options.section_tables, cell_sections, section_tables, section_bins)
                             : sec;
        auto left = has_left ? cells[link.left] : cell;
        auto left_state = has_left ? stage[link.left] : stage_state;
        auto right = has_right ? cells[link.right] : cell;
        auto right_state = has_right ? stage[link.right] : stage_state;
        // A reach-end cell carries the cell beyond its only neighbour, if any, in the slot of its port side.
        bool has_far = false;
        if (venant::reach_end(link)) {
            const uint far = venant::far_cell(link, links[venant::lone_neighbour(link)]);
            has_far = (far & port_bit) == 0;
            if (has_far && has_left) {
                right = cells[far];
                right_state = stage[far];
                right_sec = cell_sec(far, options.section_tables, cell_sections, section_tables, section_bins);
            }
            if (has_far && has_right) {
                left = cells[far];
                left_state = stage[far];
                left_sec = cell_sec(far, options.section_tables, cell_sections, section_tables, section_bins);
            }
        }
        recon = venant::reconstruct_cell(cell, stage_state, has_left, left, left_state,
                                         has_right, right, right_state, has_far,
                                         sec, left_sec, right_sec);
        shared_left[tid] = recon.left;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    InterfaceFlux<float> right{};
    if (valid_cell) {
        if (link.right & port_bit) {
            const auto flux = fluxes[link.right & ~port_bit];
            right = {flux.mass, flux.momentum, 0.0f};
        } else {
            const uint next_tid = lane + 1 < wave_width ? tid + 1 : tid + 2;
            const Face right_left = link.right == cell_index + 1 && next_tid < group_width
                                        ? shared_left[next_tid]
                                        : reconstruct(link.right, options.section_tables, cells, links, stage,
                                                      cell_sections, section_tables, section_bins).left;
            const auto right_sec = cell_sec(link.right, options.section_tables, cell_sections, section_tables, section_bins);
            right = venant::muscl_flux(recon.right, right_left, sec, right_sec);
        }
    }
    const float2 preceding = simd_shuffle_up(float2(right.mass, right.right_momentum), 1);

    float rate = 0.0f;
    if (lane != 0 && valid_cell) {
        PortFlux<float> left;
        if (cell_index > 0 && link.left == cell_index - 1) {
            left = {preceding.x, preceding.y};
        } else if (link.left & port_bit) {
            left = fluxes[link.left & ~port_bit];
        } else {
            const Face left_right = reconstruct(link.left, options.section_tables, cells, links, stage,
                                                cell_sections, section_tables, section_bins).right;
            const auto left_sec = cell_sec(link.left, options.section_tables, cell_sections, section_tables, section_bins);
            const auto face = venant::muscl_flux(left_right, recon.left, left_sec, sec);
            left = {face.mass, face.right_momentum};
        }
        const float ratio = dt / cell.dx;
        const float delta_a_face2 = ratio * (left.mass - right.mass);
        float delta_a2 = delta_a_face2;
        float euler_area = stage_state.area + delta_a2;
        float dq2 = ratio * (left.momentum - right.left_momentum);
        const bool has_src = options.sources != 0 && has_cell_source(cell_index, options.sources, source_bits);
        if (has_src || has_storage) {
            const float q_src2 = has_src
                                     ? cell_lateral_q(cell_index, clock.forcing_time + dt, options.sources,
                                                      source_bits, source_spans, sources, samples)
                                     : 0.0f;
            const float q_st2 = has_storage ? storage_lat[cell_index] : 0.0f;
            const float q_lat2 = q_src2 + q_st2;
            const float a_avail2 = max(0.0f, stage_state.area + delta_a_face2);
            const float u2 = venant::detail::water(cell, stage_state, sec).u;
            const auto lat2 = venant::detail::resolve_lateral(cell, u2, a_avail2, q_lat2, dt);
            delta_a2 = lat2.clamped_to_dry ? -max(0.0f, stage_state.area) : (delta_a_face2 + lat2.delta_area);
            euler_area = lat2.clamped_to_dry ? 0.0f : (stage_state.area + delta_a2);
            dq2 += lat2.delta_discharge;
            if (has_src) {
                const auto span = source_spans[cell_index];
                const uint vol_idx = options.boundaries + span.volume_slot;
                auto vol = volumes[vol_idx];
                const float src_vol = has_storage ? (lat2.volume - dt * q_st2) : lat2.volume;
                accumulate(0.5f * src_vol, vol.net, vol.net_error);
                accumulate(0.5f * abs(src_vol), vol.gross, vol.gross_error);
                volumes[vol_idx] = vol;
            }
        }
        if (!(euler_area >= 0.0f && isfinite(euler_area) && isfinite(dq2))) {
            atomic_fetch_or_explicit(&errors, invalid_rk_stage, memory_order_relaxed);
        }
        const auto u0 = start_states[cell_index];
        const auto carry = carry_in[cell_index];
        float combined_area = u0.area;
        float err = area_err_in[cell_index];
        accumulate(0.5f * (carry.delta_area + delta_a2), combined_area, err);
        const auto upd2 = venant::imex_stage2<true>(
            cell, u0, carry.q_part, carry.theta, combined_area, euler_area, dq2, dt, sec);
        const State<float> next = upd2.state;
        rate = checked_rate(next, venant::detail::rate(cell, venant::detail::water(cell, upd2.h, next, sec), sec), errors);
        output[cell_index] = next;
        area_err_out[cell_index] = err;
    }
    threadgroup float wave_max[32];
    const float maximum = group_max(rate, wave_max, lane, wave, wave_width, group_width);
    if (tid == 0) {
        partials[group] = maximum;
    }
}

kernel void rk_samples(device const Cell<float>* cells [[buffer(cell_slot)]],
                       device const State<float>* output [[buffer(state_out_slot)]],
                       device const CellSection<float>* cell_sections [[buffer(cell_section_slot)]],
                       device const SectionTableHeader<float>* section_tables [[buffer(section_table_slot)]],
                       device const SectionBin<float>* section_bins [[buffer(section_bin_slot)]],
                       constant DeviceOptions& options [[buffer(options_slot)]],
                       device const Clock& clock [[buffer(clock_slot)]],
                       device const GaugeEntry* gauges [[buffer(gauge_slot)]],
                       device float2* samples [[buffer(sample_slot)]],
                       uint gid [[thread_position_in_grid]]) {
    if (clock.write_sample && gid < options.gauges) {
        const auto cell = gauges[gid].cell;
        const auto sec = cell_sec(cell, options.section_tables, cell_sections, section_tables, section_bins);
        samples[clock.interval * options.gauges + gid].x = gauge_stage(cells[cell], output[cell], sec);
    }
}

// After the last step: each cell's face-mean mass flux in the final state, and the gauge
// discharges of the last sample, from the endpoint fluxes the pass computed first.
kernel void rk_final_fluxes(device const Cell<float>* cells [[buffer(cell_slot)]],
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
    const float2 own = muscl_face_masses(gid, options.section_tables, cells, links, input, fluxes,
                                         cell_sections, section_tables, section_bins);
    final_flux[gid] = venant::gauge_discharge(own.x, own.y, 0.5f);
    for (ulong j = gid; j < options.gauges; j += options.cells) {
        const auto gauge = gauges[j];
        const float2 faces = gauge.cell == gid
                                 ? own
                                 : muscl_face_masses(gauge.cell, options.section_tables, cells, links, input, fluxes,
                                                     cell_sections, section_tables, section_bins);
        samples[clock.flux_sample * options.gauges + j].y = venant::gauge_discharge(faces.x, faces.y, gauge.position);
    }
}
