#pragma once

#include "venant/adjoint.hpp"
#include "venant/device_pullback.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace venant::reverse {

enum Pass { prepare_faces, advance, observation, update_bar, face_bar, recon_bar, clock_bar };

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
    std::vector<State<T>> obs;
    std::vector<Frame<T>> initial;

    Record(const Trajectory& tr, const Adjoint& gradient, const double* stage, const double* discharge)
        : trace(tr), nodes(tr.input.cells.size()), ends(tr.input.ports.size()),
          ticks(tr.steps.size()), initial(tr.checkpoints.empty() ? 0 : nodes.size()) {
        const Case& c = tr.input;
        if (nodes.size() > none/(Trajectory::window+1) || ticks.size() >= none)
            throw std::invalid_argument("adjoint grid exceeds device index range");
        p.n = Index(nodes.size());
        p.second = tr.scheme == Scheme::second_order;
        p.compensated = tr.compensated;
        for (Index i=0; i<p.n; ++i) {
            const auto& cell = c.cells[i];
            auto& n = nodes[i];
            n.cell = {T(cell.bed),T(cell.width),T(cell.side_slope),T(cell.dx),T(cell.manning),
                      T(cell.cfl_dx),T(cell.storage_depth),T(cell.storage_slope)};
            n.links = c.links[i];
            n.source = n.gauge = none;
            n.bar[0] = T(gradient.initial[i].area);
            n.bar[1] = T(gradient.initial[i].discharge);
        }
        for (auto i : c.gauges) if (nodes[i].gauge == none) nodes[i].gauge = p.obs_count++;
        const auto frames = sample_times(tr.options).size();
        if (p.obs_count && frames > none/p.obs_count) throw std::invalid_argument("too many adjoint observations");
        obs.resize(frames*p.obs_count);
        for (std::size_t i=0; i<c.gauges.size(); ++i) {
            for (std::size_t t=1; t<frames; ++t) {
                auto& y = obs[t*p.obs_count+nodes[c.gauges[i]].gauge];
                if (stage) y.area += T(stage[t*c.gauges.size()+i]);
                if (discharge) y.discharge += T(discharge[t*c.gauges.size()+i]);
            }
        }
        for (Index i=0; i<ends.size(); ++i) {
            ends[i].port = c.ports[i];
            ends[i].kind = none;
        }
        for (const auto& j : c.junctions)
            for (auto i : j.ports) std::copy(j.ports,j.ports+3,ends[i].ids);
        // Allocate each event's loads contiguously, including distributed
        // sources with multiple contributions in the same cell.
        for (const auto& b : c.boundaries) ends[b.port].kind = b.kind;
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
                    auto& e = ends[link & ~port_bit];
                    if (e.kind != none) e.force = p.count++;
                }
                if (nodes[i].source != none) nodes[i].source = p.count++;
            }
            const T threshold = tr.event_ends.empty() ? T(0) : cfl*(1-64*std::numeric_limits<T>::epsilon());
            events.push_back({begin,end,first,p.count,threshold,T(0)});
            begin = end;
        } while (begin < p.n);
        if (p.count && ticks.size() > none/2/p.count) throw std::invalid_argument("too many adjoint loads");
        loads.resize(2*ticks.size()*p.count);
        for (std::size_t i=0; i<ticks.size(); ++i) {
            const auto& step = tr.steps[i];
            ticks[i] = {T(step.dt),Index(step.sample),Index(!step.sample && T(step.dt)<T(tr.options.max_step))};
            for (Index phase=0; phase<=p.second; ++phase) {
                const T t = T(step.time)+phase*T(step.dt);
                const auto base = (2*i+phase)*p.count;
                for (const auto& b : c.boundaries)
                    loads[base+ends[b.port].force] = forcing(b,c,t);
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
        const auto resident = trace.snapshots.size();
        const auto total_blocks = resident + trace.checkpoints.size();
        const auto expected_blocks = (ticks.size() + Trajectory::window - 1) / Trajectory::window;
        if (total_blocks != expected_blocks ||
            (p.compensated && trace.errors.size() != trace.checkpoints.size())) {
            throw std::logic_error("device checkpoint block count mismatch");
        }
        for (auto block=total_blocks; block-- > 0;) {
            const auto first = block*Trajectory::window;
            const auto length = std::min<std::size_t>(Trajectory::window,ticks.size()-first);
            if (block >= resident) {
                const auto page = block-resident;
                for (Index i=0; i<p.n; ++i) {
                    const auto u = trace.checkpoints[page][i];
                    initial[i].u = {T(u.area),T(u.discharge)};
                    initial[i].error = p.compensated ? T(trace.errors[page][i]) : T(0);
                }
            }
            begin(block < resident ? &trace.snapshots[block] : nullptr);
            for (Index k=0; k<length; ++k) {
                p.step=Index(first+k);
                p.slot=k;
                for (p.phase=0; p.phase<=p.second; ++p.phase) {
                    run(prepare_faces,p.n);
                    run(advance,p.n);
                }
            }
            for (Index k=Index(length); k-- > 0;) {
                p.step=Index(first+k);
                p.slot=k;
                if (ticks[p.step].sample && p.obs_count) run(observation,p.n);
                for (Index j=0; j<=p.second; ++j) {
                    p.phase = p.second-j;
                    run(update_bar,(p.phase ? 2 : 15)*p.n);
                    run(face_bar,16*p.n);
                    run(recon_bar,8*p.n);
                }
                run(clock_bar,Index(events.size())*group);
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
        }
        for (std::size_t i=0; i<ticks.size(); ++i) {
            for (Index phase=0; phase<=p.second; ++phase) {
                const auto base = (2*i+phase)*p.count;
                const T t = T(trace.steps[i].time)+phase*ticks[i].dt;
                for (std::size_t j=0; j<c.boundaries.size(); ++j) {
                    const auto& b = c.boundaries[j];
                    forcing(b,c,t,loads[base+ends[b.port].force].bar,&g,&g.boundaries[j]);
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
