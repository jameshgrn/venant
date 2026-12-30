#pragma once

#include "venant/adjoint.hpp"
#include "venant/device_pullback.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace venant::reverse {

enum Pass {
    prepare_faces, advance, observation, update_bar, face_bar, recon_bar, rtc_bar, clock_bar,
    storage_fwd, storage_obs, storage_bar
};

// Evaluate a forcing and expose the same interpolation coefficients for
// both its time derivative and its sparse parameter transpose.
template<class T, class B>
Load<T> forcing(const B& b, const Case& c, T t, double bar = 0., Adjoint* grad = nullptr,
                double* base_bar = nullptr) {
    if (!b.sample_count) {
        const T x = b.duration > 0 ? (t-T(b.start))/T(b.duration) : T(0);
        const bool on = x > 0 && x < 1;
        const T y = on ? T(4)*x*(1-x) : T(0);
        if (base_bar) *base_bar += bar;
        return {T(b.base)+T(b.amplitude)*y*y,
                on ? T(b.amplitude)*T(8)*y*(1-T(2)*x)/T(b.duration) : T(0),0};
    }
    auto lo = b.first_sample, hi = lo + b.sample_count-1;
    const auto& s = c.boundary_samples;
    if (t <= T(s[lo].time)) hi = lo;
    else if (t >= T(s[hi].time)) lo = hi;
    while (hi-lo > 1) {
        const auto m = lo+(hi-lo)/2;
        if (t < T(s[m].time)) hi=m;
        else lo=m;
    }
    const T dt = T(s[hi].time)-T(s[lo].time);
    const T f = lo == hi ? 0 : (t-T(s[lo].time))/dt;
    if (grad) {
        grad->samples[lo] += (1-f)*bar;
        grad->samples[hi] += f*bar;
    }
    const T dv = T(s[hi].value)-T(s[lo].value);
    return {T(s[lo].value)+f*dv,lo==hi ? T(0) : dv/dt,0};
}

template<class T> struct Record {
    const Trajectory& trace;
    Launch p{};
    std::vector<Node<T>> nodes;
    std::vector<End> ends;
    std::vector<Event<T>> events;
    std::vector<Tick<T>> ticks;
    std::vector<Load<T>> loads;
    std::vector<Observation<T>> obs;
    // Gauge discharge cotangents enter the first-stage faces of the steps that start at samples.
    // No step follows the last sample, so a tick of zero length at the end time is appended for it.
    bool seeded = false;
    std::vector<Frame<T>> initial;
    std::vector<BoundarySample<T>> rating_samples;
    std::vector<StructNode<T>> structs;
    std::vector<SectionTableHeader<T>> section_tables;
    std::vector<SectionBin<T>> section_bins;
    std::vector<StorageNode<T>> storage_nodes;
    std::vector<StorageLinkNode<T>> storage_links;
    std::vector<StorageObs<T>> storage_obs;
    std::vector<StorageFrame<T>> storage_initial;

    Record(const Trajectory& tr, const Adjoint& gradient, const double* stage, const double* discharge,
           const double* storage_stage = nullptr, const double* storage_volume = nullptr)
        : trace(tr), nodes(tr.input.cells.size()), ends(tr.input.ports.size()),
          ticks(tr.steps.size()), initial(tr.checkpoints.empty() ? 0 : nodes.size()),
          rating_samples(tr.input.boundary_samples.size()), structs(tr.input.structures.size()),
          section_tables(tr.input.section_tables.size()), section_bins(tr.input.section_bins.size()),
          storage_nodes(tr.input.storage_cells.size()), storage_links(tr.input.storage_links.size()),
          storage_initial(tr.storage_checkpoints.empty() ? 0 : tr.input.storage_cells.size()) {
        const Case& c = tr.input;
        if (nodes.size() > none/(Trajectory::window+2) || ticks.size() >= none)
            throw std::invalid_argument("adjoint grid exceeds device index range");
        p.n = Index(nodes.size());
        p.second = tr.scheme == Scheme::second_order;
        p.compensated = tr.compensated;
        p.section_table_count = c.cell_sections.empty() ? 0 : Index(c.section_tables.size());
        p.struct_count = Index(c.structures.size());
        p.rtc_count = 0;
        p.storage_count = Index(c.storage_cells.size());
        p.storage_link_count = Index(c.storage_links.size());
        for (std::size_t i = 0; i < c.section_tables.size(); ++i) {
            const auto& h = c.section_tables[i];
            section_tables[i] = {h.bin_offset, h.bin_count, T(h.dh), T(h.inv_dh)};
        }
        for (std::size_t i = 0; i < c.section_bins.size(); ++i) {
            const auto& b = c.section_bins[i];
            section_bins[i] = {T(b.area), T(b.top_width), T(b.i1_over_g), T(b.a_left),
                               T(b.a_right), T(b.k0_left), T(b.k0_main), T(b.k0_right)};
        }
        for (Index i=0; i<p.n; ++i) {
            const auto& cell = c.cells[i];
            auto& n = nodes[i];
            n.cell = {T(cell.bed),T(cell.width),T(cell.side_slope),T(cell.dx),T(cell.manning),
                      T(cell.cfl_dx),T(cell.storage_depth),T(cell.storage_slope)};
            if (!c.cell_sections.empty()) {
                const auto& cs = c.cell_sections[i];
                n.section = {cs.table_id, cs.reserved, T(cs.n_left), T(cs.n_main), T(cs.n_right)};
            } else {
                n.section = {invalid_section, 0, T(0), T(0), T(0)};
            }
            n.sec_bar[0] = n.sec_bar[1] = n.sec_bar[2] = T(0);
            n.links = c.links[i];
            n.source = n.gauge = none;
            n.bar[0] = T(gradient.initial[i].area);
            n.bar[1] = T(gradient.initial[i].discharge);
        }
        for (auto i : c.gauges) if (nodes[i].gauge == none) nodes[i].gauge = p.obs_count++;
        const auto times = sample_times(tr.options);
        const auto frames = times.size();
        if (p.obs_count && frames > none/p.obs_count) throw std::invalid_argument("too many adjoint observations");
        obs.resize(frames*p.obs_count);
        for (std::size_t i=0; i<c.gauges.size(); ++i) {
            const double position = c.gauge_positions[i];
            for (std::size_t t=0; t<frames; ++t) {
                auto& y = obs[t*p.obs_count+nodes[c.gauges[i]].gauge];
                // The host pulls back the stage of the first sample.
                if (stage && t) y.stage += T(stage[t*c.gauges.size()+i]);
                if (discharge) {
                    const double bar = discharge[t*c.gauges.size()+i];
                    y.left += T((1-position)*bar);
                    y.right += T(position*bar);
                }
            }
        }
        seeded = discharge && p.obs_count;
        p.seed = none;
        if (seeded) ticks.push_back({});
        for (std::size_t i=0; i<c.boundary_samples.size(); ++i) {
            rating_samples[i] = {T(c.boundary_samples[i].time), T(c.boundary_samples[i].value)};
        }
        for (std::size_t i=0; i<c.structures.size(); ++i) {
            const auto& s = c.structures[i];
            structs[i] = {s.kind, s.flags, s.group_count, s.sensor_cell,
                          s.first_sample, s.sample_count, s.rtc_first_sample, s.rtc_sample_count,
                          none, none, none, 0,
                          T(s.crest), T(s.width), T(s.discharge_coeff), T(s.base),
                          T(s.aux0), T(s.aux1), T(s.aux2), T(s.aux3), T(s.aux4),
                          {T(0), T(0), T(0), T(0)}, T(0)};
        }
        for (Index i=0; i<ends.size(); ++i) {
            ends[i].port = c.ports[i];
            ends[i].kind = end_junction;
            ends[i].force = none;
        }
        for (const auto& j : c.junctions)
            for (auto i : j.ports) std::copy(j.ports,j.ports+3,ends[i].ids);
        for (Index sid=0; sid<c.structures.size(); ++sid) {
            const auto& s = c.structures[sid];
            if (s.group_count == 0) continue;
            for (auto i : s.ports) {
                ends[i].kind = end_structure;
                ends[i].ids[0] = s.ports[0];
                ends[i].ids[1] = s.ports[1];
                ends[i].ids[2] = sid;
            }
        }
        // Allocate each event's loads contiguously, including distributed
        // sources with multiple contributions in the same cell.
        for (const auto& b : c.boundaries) {
            ends[b.port].kind = b.kind;
            if (b.kind == rating_boundary) {
                ends[b.port].ids[0] = b.first_sample;
                ends[b.port].ids[1] = b.sample_count;
            }
        }
        for (const auto& s : c.sources) nodes[s.cell].source = 0;
        const T cfl = T(p.second ? std::min(tr.options.cfl,second_order_cfl(c)) : tr.options.cfl);
        Index begin = 0;
        do {
            const Index end = tr.event_ends.empty() ? p.n : tr.event_ends[events.size()];
            const auto first = p.count;
            for (Index i=begin; i<end; ++i) {
                for (Index side=0; side<2; ++side) {
                    const Index link = side ? nodes[i].links.right : nodes[i].links.left;
                    if (!(link & port_bit)) continue;
                    const Index pid = link & ~port_bit;
                    auto& e = ends[pid];
                    if (e.kind == rating_boundary) {
                        e.force = p.count;
                        p.count += 2;
                    } else if (e.kind < end_structure) {
                        e.force = p.count++;
                    } else if (e.kind == end_structure && e.ids[0] == pid) {
                        const Index leader = e.ids[2];
                        const Index gcount = c.structures[leader].group_count > 0 ? c.structures[leader].group_count : 1;
                        for (Index g = 0; g < gcount; ++g) {
                            const Index sid = leader + g;
                            const auto& st = c.structures[sid];
                            if (st.sensor_cell != invalid_section && st.rtc_sample_count >= 2) {
                                structs[sid].rtc_slot = p.count;
                                p.count += 2;
                                p.rtc_count++;
                            } else if (st.kind == gate_structure || st.kind == tide_gate_structure ||
                                       st.kind == pump_structure) {
                                structs[sid].force_slot = p.count++;
                            }
                            if (st.kind == pump_structure && st.sample_count >= 2) {
                                structs[sid].curve_slot = p.count;
                                p.count += 2;
                            }
                        }
                    }
                }
                if (nodes[i].source != none) nodes[i].source = p.count++;
            }
            const T threshold = tr.event_ends.empty() ? T(0) : cfl*(1-64*std::numeric_limits<T>::epsilon());
            events.push_back({begin,end,first,p.count,threshold,T(0),T(0),T(0)});
            begin = end;
        } while (begin < p.n);
        if (p.storage_count) {
            auto cell_event = [&](Index ci) -> Index {
                for (Index ev = 0; ev < events.size(); ++ev) {
                    if (ci >= events[ev].begin && ci < events[ev].end) return ev;
                }
                return 0;
            };
            std::vector<Index> s_ev(p.storage_count, 0);
            for (const auto& sl : c.storage_links) {
                if (sl.mode == storage_link_river) s_ev[sl.target_idx] = cell_event(sl.source_idx);
            }
            for (Index s = 0; s < p.storage_count; ++s) {
                const auto& sc = c.storage_cells[s];
                const T init_bar = s < gradient.storage_initial.size() ? T(gradient.storage_initial[s]) : T(0);
                storage_nodes[s] = {sc.first_sample, sc.sample_count, s_ev[s], 0,
                                    T(sc.rainfall), init_bar, T(0), T(0), T(0), T(0)};
            }
            for (Index l = 0; l < p.storage_link_count; ++l) {
                const auto& sl = c.storage_links[l];
                const Index ev = sl.mode == storage_link_river ? cell_event(sl.source_idx) : s_ev[sl.target_idx];
                storage_links[l] = {sl.mode, sl.law, sl.source_idx, sl.target_idx, sl.src_deg, sl.tgt_deg, ev, 0,
                                    T(sl.crest), T(sl.width), T(sl.discharge_coeff),
                                    T(sl.aux0), T(sl.aux1), T(sl.aux2), T(sl.aux3), {T(0), T(0), T(0)}};
            }
            storage_obs.resize(frames * p.storage_count);
            for (std::size_t t = 1; t < frames; ++t) {
                for (Index s = 0; s < p.storage_count; ++s) {
                    auto& ob = storage_obs[t * p.storage_count + s];
                    if (storage_stage) ob.stage_bar += T(storage_stage[t * p.storage_count + s]);
                    if (storage_volume) ob.vol_bar += T(storage_volume[t * p.storage_count + s]);
                }
            }
        }
        if (p.count && ticks.size() > none/2/p.count) throw std::invalid_argument("too many adjoint loads");
        loads.resize(2*ticks.size()*p.count);
        for (std::size_t i=0; i<ticks.size(); ++i) {
            const bool tail = i == tr.steps.size();
            const auto step = tail ? Step{times.back(), 0.0, 0} : tr.steps[i];
            ticks[i] = {T(step.time),T(step.dt),Index(step.sample),
                        Index(!tail && !step.sample && T(step.dt)<T(tr.options.max_step))};
            for (Index phase=0; phase<=p.second; ++phase) {
                const T t = T(step.time)+phase*T(step.dt);
                const auto base = (2*i+phase)*p.count;
                for (const auto& b : c.boundaries) {
                    if (b.kind != rating_boundary) {
                        loads[base+ends[b.port].force] = forcing(b,c,t);
                    }
                }
                for (std::size_t sid = 0; sid < c.structures.size(); ++sid) {
                    const auto& st = c.structures[sid];
                    if (structs[sid].force_slot != none) {
                        if (st.kind == pump_structure) {
                            Structure<double> pulse_only = st;
                            pulse_only.first_sample = 0;
                            pulse_only.sample_count = 0;
                            loads[base + structs[sid].force_slot] = forcing(pulse_only, c, t);
                        } else {
                            loads[base + structs[sid].force_slot] = forcing(st, c, t);
                        }
                    }
                }
                for (const auto& s : c.sources) {
                    auto& load = loads[base+nodes[s.cell].source];
                    const auto f = forcing(s,c,t);
                    load.value += T(s.scale)*f.value;
                    load.slope += T(s.scale)*f.slope;
                }
            }
        }
    }

    template<class Begin, class Run, class Finish>
    void execute(Begin begin, Run run, Finish finish) {
        const auto steps = trace.steps.size();
        const auto resident = trace.snapshots.size();
        const auto total_blocks = resident + trace.checkpoints.size();
        const auto expected_blocks = (steps + Trajectory::window - 1) / Trajectory::window;
        if (total_blocks != expected_blocks ||
            (p.compensated && trace.errors.size() != trace.checkpoints.size()) ||
            (p.storage_count && trace.storage_checkpoints.size() != total_blocks)) {
            throw std::logic_error("device checkpoint block count mismatch");
        }
        for (auto block=total_blocks; block-- > 0;) {
            const auto first = block*Trajectory::window;
            // The last block also replays the zero-length tick, in the frame after a full window.
            const auto length = std::min<std::size_t>(Trajectory::window,steps-first) +
                                (block+1 == total_blocks ? ticks.size()-steps : 0);
            if (block >= resident) {
                const auto page = block-resident;
                for (Index i=0; i<p.n; ++i) {
                    const auto u = trace.checkpoints[page][i];
                    initial[i].u = {T(u.area),T(u.discharge)};
                    initial[i].error = p.compensated ? T(trace.errors[page][i]) : T(0);
                }
            }
            if (p.storage_count) {
                for (Index s=0; s<p.storage_count; ++s) {
                    storage_initial[s] = {T(trace.storage_checkpoints[block][s]), T(0), {T(0), T(0)}};
                }
            }
            begin(block < resident ? &trace.snapshots[block] : nullptr);
            for (Index k=0; k<length; ++k) {
                p.step=Index(first+k);
                p.slot=k;
                for (p.phase=0; p.phase<=p.second; ++p.phase) {
                    run(Pass::prepare_faces,p.n);
                    if (p.storage_count) run(Pass::storage_fwd,1);
                    run(Pass::advance,p.n);
                }
            }
            for (Index k=Index(length); k-- > 0;) {
                p.step=Index(first+k);
                p.slot=k;
                // The first step starts at sample 0, and a step after one that ends at a sample
                // starts at it.
                p.seed = !seeded ? none : (p.step == 0 ? 0 : (ticks[p.step-1].sample ? ticks[p.step-1].sample : none));
                if (ticks[p.step].sample && p.obs_count) run(Pass::observation,p.n);
                if (ticks[p.step].sample && p.storage_count) run(Pass::storage_obs,1);
                for (Index j=0; j<=p.second; ++j) {
                    p.phase = p.second-j;
                    const Index upd_lanes = p.phase ? 3 : (p.section_table_count ? 18 : 15);
                    const Index recon_lanes = p.section_table_count ? 11 : 8;
                    run(Pass::update_bar, upd_lanes * p.n);
                    run(Pass::face_bar, 16 * p.n);
                    run(Pass::recon_bar, recon_lanes * p.n);
                    if (p.rtc_count) run(Pass::rtc_bar, 1);
                    if (p.storage_count) run(Pass::storage_bar, 1);
                }
                run(Pass::clock_bar,Index(events.size())*group);
            }
            finish(block >= resident);
        }
    }

    void collect(Adjoint& g) {
        const auto& c = trace.input;
        for (Index i=0; i<p.n; ++i) {
            const auto* b = nodes[i].bar;
            g.initial[i] = {b[0],b[1]};
            g.cells[i] = {b[2],b[3],b[4],0,b[5],0,b[6],b[7]};
            if (i < g.cell_sections.size()) {
                g.cell_sections[i] = {nodes[i].sec_bar[0], nodes[i].sec_bar[1], nodes[i].sec_bar[2]};
            }
        }
        for (std::size_t j=0; j<c.structures.size(); ++j) {
            g.structures[j] = {structs[j].bar[0], structs[j].bar[1], structs[j].bar[2], structs[j].bar[3]};
        }
        g.storage_initial.resize(c.storage_cells.size());
        g.storage_rainfall.resize(c.storage_cells.size());
        for (std::size_t s = 0; s < c.storage_cells.size(); ++s) {
            g.storage_initial[s] = storage_nodes[s].bar;
            g.storage_rainfall[s] = storage_nodes[s].rain_bar;
        }
        g.storage_links.resize(c.storage_links.size());
        for (std::size_t l = 0; l < c.storage_links.size(); ++l) {
            g.storage_links[l] = {storage_links[l].bar[0], storage_links[l].bar[1], storage_links[l].bar[2]};
        }
        for (std::size_t i=0; i<ticks.size(); ++i) {
            for (Index phase=0; phase<=p.second; ++phase) {
                const auto base = (2*i+phase)*p.count;
                const T t = ticks[i].time+phase*ticks[i].dt;
                for (std::size_t j=0; j<c.boundaries.size(); ++j) {
                    const auto& b = c.boundaries[j];
                    if (b.kind == rating_boundary) {
                        const auto l0 = loads[base+ends[b.port].force];
                        const auto l1 = loads[base+ends[b.port].force+1];
                        const Index seg_lo = b.first_sample + static_cast<Index>(l0.value);
                        const Index seg_hi = b.first_sample + static_cast<Index>(l1.value);
                        if (seg_lo < g.samples.size()) g.samples[seg_lo] += l0.bar;
                        if (seg_hi < g.samples.size()) g.samples[seg_hi] += l1.bar;
                    } else {
                        forcing(b,c,t,loads[base+ends[b.port].force].bar,&g,&g.boundaries[j]);
                    }
                }
                for (std::size_t j=0; j<c.structures.size(); ++j) {
                    const auto& st = c.structures[j];
                    const auto& sn = structs[j];
                    if (sn.force_slot != none) {
                        if (st.kind == pump_structure) {
                            Structure<double> pulse_only = st;
                            pulse_only.first_sample = 0;
                            pulse_only.sample_count = 0;
                            forcing(pulse_only, c, t, loads[base + sn.force_slot].bar, &g, &g.structures[j].base);
                        } else {
                            forcing(st, c, t, loads[base + sn.force_slot].bar, &g, &g.structures[j].base);
                        }
                    }
                    if (sn.rtc_slot != none) {
                        const auto l0 = loads[base + sn.rtc_slot];
                        const auto l1 = loads[base + sn.rtc_slot + 1];
                        const Index seg_lo = st.rtc_first_sample + static_cast<Index>(l0.value);
                        const Index seg_hi = st.rtc_first_sample + static_cast<Index>(l1.value);
                        if (seg_lo < g.samples.size()) g.samples[seg_lo] += l0.bar;
                        if (seg_hi < g.samples.size()) g.samples[seg_hi] += l1.bar;
                    }
                    if (sn.curve_slot != none) {
                        const auto l0 = loads[base + sn.curve_slot];
                        const auto l1 = loads[base + sn.curve_slot + 1];
                        const Index seg_lo = st.first_sample + static_cast<Index>(l0.value);
                        const Index seg_hi = st.first_sample + static_cast<Index>(l1.value);
                        if (seg_lo < g.samples.size()) g.samples[seg_lo] += l0.bar;
                        if (seg_hi < g.samples.size()) g.samples[seg_hi] += l1.bar;
                    }
                }
                for (std::size_t j=0; j<c.sources.size(); ++j) {
                    const auto& s = c.sources[j];
                    const double bar = loads[base+nodes[s.cell].source].bar;
                    const auto f = forcing(s,c,t,bar*s.scale,&g,&g.bases[j]);
                    g.scales[j] += bar*f.value;
                }
            }
        }
    }
};

} // namespace venant::reverse
