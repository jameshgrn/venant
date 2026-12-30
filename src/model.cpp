#include "venant/model.hpp"
#include "venant/muscl.hpp"
#include "venant/physics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace venant {

void set_cfl_lengths(Case& input) {
    const std::size_t count = input.cells.size();
    for (std::size_t i = 0; i < count; ++i) {
        auto& cell = input.cells[i];
        cell.cfl_dx = cell.dx;
        if (i >= input.links.size()) {
            continue;
        }
        const auto [left, right] = input.links[i];
        if (!(left & port_bit) && left < count) {
            cell.cfl_dx = std::min(cell.cfl_dx, input.cells[left].dx);
        }
        if (!(right & port_bit) && right < count) {
            cell.cfl_dx = std::min(cell.cfl_dx, input.cells[right].dx);
        }
    }
    for (const auto& junction : input.junctions) {
        bool valid = true;
        for (Index port_id : junction.ports) {
            if (port_id >= input.ports.size() || input.ports[port_id].cell >= count) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            continue;
        }
        double min_dx = input.cells[input.ports[junction.ports[0]].cell].dx;
        min_dx = std::min(min_dx, input.cells[input.ports[junction.ports[1]].cell].dx);
        min_dx = std::min(min_dx, input.cells[input.ports[junction.ports[2]].cell].dx);
        for (Index port_id : junction.ports) {
            auto& cell = input.cells[input.ports[port_id].cell];
            cell.cfl_dx = std::min(cell.cfl_dx, min_dx);
        }
    }
    for (const auto& s : input.structures) {
        if (s.ports[0] >= input.ports.size() || s.ports[1] >= input.ports.size()) {
            continue;
        }
        const Index c0 = input.ports[s.ports[0]].cell;
        const Index c1 = input.ports[s.ports[1]].cell;
        if (c0 >= count || c1 >= count) {
            continue;
        }
        const double min_dx = std::min(input.cells[c0].dx, input.cells[c1].dx);
        input.cells[c0].cfl_dx = std::min(input.cells[c0].cfl_dx, min_dx);
        input.cells[c1].cfl_dx = std::min(input.cells[c1].cfl_dx, min_dx);
    }
}

std::vector<double> sample_times(const Options& options) {
    const double duration = options.duration;
    const double interval = options.sample_interval;
    if (!std::isfinite(duration) || !std::isfinite(interval) || duration <= 0 || interval <= 0) {
        throw std::invalid_argument("duration and sample interval must be finite and positive");
    }
    if (duration / interval > 1'000'000) {
        throw std::invalid_argument("too many hydrograph samples");
    }
    std::vector<double> times{0.0};
    for (std::size_t i = 1; i * interval < duration; ++i) {
        times.push_back(i * interval);
    }
    times.push_back(duration);
    return times;
}

void validate(const Case& input, const Options& options) {
    sample_times(options);
    if (!std::isfinite(options.cfl) || options.cfl <= 0 || options.cfl > 0.5 ||
        !std::isfinite(options.max_step) || options.max_step <= 0 ||
        options.batch_steps > 4096 || options.cpu_threads > 1024) {
        throw std::invalid_argument("invalid CFL, maximum step, batch size, or CPU thread count");
    }

    const std::size_t count = input.cells.size();
    if (count == 0 || count >= port_bit || input.ports.size() >= port_bit ||
        input.initial.size() != count || input.links.size() != count) {
        throw std::invalid_argument("inconsistent cell, state, or link tables");
    }
    if (!input.cell_sections.empty() && input.cell_sections.size() != count) {
        throw std::invalid_argument("cell_sections size must match cell count or be empty");
    }
    if (input.section_tables.size() >= port_bit || input.section_bins.size() >= port_bit) {
        throw std::invalid_argument("section table or bin count exceeds 32-bit index capacity");
    }
    for (std::size_t ti = 0; ti < input.section_tables.size(); ++ti) {
        const auto& hdr = input.section_tables[ti];
        if (hdr.bin_count < 2 || hdr.bin_offset >= input.section_bins.size() ||
            hdr.bin_count > input.section_bins.size() - hdr.bin_offset ||
            !std::isfinite(hdr.dh) || hdr.dh <= 0 ||
            !std::isfinite(hdr.inv_dh) || hdr.inv_dh <= 0) {
            throw std::invalid_argument("invalid section table header at index " + std::to_string(ti));
        }
        for (Index bi = 0; bi < hdr.bin_count; ++bi) {
            const auto& bin = input.section_bins[hdr.bin_offset + bi];
            if (!std::isfinite(bin.area) || bin.area < 0 ||
                !std::isfinite(bin.top_width) || bin.top_width < 0 ||
                !std::isfinite(bin.i1_over_g) || bin.i1_over_g < 0 ||
                !std::isfinite(bin.a_left) || bin.a_left < 0 ||
                !std::isfinite(bin.a_right) || bin.a_right < 0 ||
                bin.a_left + bin.a_right > bin.area * (1.0 + 1e-9) + 1e-12 ||
                !std::isfinite(bin.k0_left) || bin.k0_left < 0 ||
                !std::isfinite(bin.k0_main) || bin.k0_main < 0 ||
                !std::isfinite(bin.k0_right) || bin.k0_right < 0) {
                throw std::invalid_argument("invalid section table bin at table " + std::to_string(ti));
            }
            if (bi > 0 && !(bin.area > input.section_bins[hdr.bin_offset + bi - 1].area)) {
                throw std::invalid_argument("section table areas must be strictly increasing at table " + std::to_string(ti));
            }
        }
        const auto& b0 = input.section_bins[hdr.bin_offset];
        const auto& blast = input.section_bins[hdr.bin_offset + hdr.bin_count - 1];
        if (b0.area != 0.0 || b0.i1_over_g != 0.0 || !(blast.top_width > 0.0)) {
            throw std::invalid_argument("section table must start at zero area/pressure and end with positive top width");
        }
    }
    for (Index i = 0; i < count; ++i) {
        if (!input.cell_sections.empty()) {
            const auto& cs = input.cell_sections[i];
            if (cs.table_id != invalid_section) {
                if (cs.table_id >= input.section_tables.size() ||
                    !std::isfinite(cs.n_left) || cs.n_left < 0 ||
                    !std::isfinite(cs.n_main) || cs.n_main < 0 ||
                    !std::isfinite(cs.n_right) || cs.n_right < 0) {
                    throw std::invalid_argument("invalid cell section mapping at cell " + std::to_string(i));
                }
                const bool any_viscous = cs.n_left > 0 || cs.n_main > 0 || cs.n_right > 0;
                if (any_viscous && !(cs.n_left > 0 && cs.n_main > 0 && cs.n_right > 0)) {
                    throw std::invalid_argument(
                        "tabulated cell section requires all zone Manning values > 0 (or all 0 for frictionless) at cell " +
                        std::to_string(i));
                }
            }
        }
        const auto& cell = input.cells[i];
        const auto& state = input.initial[i];
        if (!std::isfinite(cell.bed) || !std::isfinite(cell.width) || cell.width <= 0 ||
            !std::isfinite(cell.side_slope) || cell.side_slope < 0 ||
            !std::isfinite(cell.dx) || cell.dx <= 0 ||
            !std::isfinite(cell.cfl_dx) || cell.cfl_dx <= 0 || cell.cfl_dx > cell.dx ||
            !std::isfinite(cell.manning) || cell.manning < 0 ||
            !std::isfinite(cell.storage_depth) || cell.storage_depth < 0 ||
            !std::isfinite(cell.storage_slope) || cell.storage_slope < 0 ||
            !std::isfinite(state.area) || state.area < 0 || !std::isfinite(state.discharge) ||
            (state.area == 0 && state.discharge != 0)) {
            throw std::invalid_argument("invalid section or initial state at cell " + std::to_string(i));
        }
        const auto links = input.links[i];
        for (Index end : {left_end, right_end}) {
            const Index link = end == left_end ? links.left : links.right;
            if (link & port_bit) {
                const Index port = link & ~port_bit;
                if (port >= input.ports.size() || input.ports[port].cell != i ||
                    input.ports[port].end != end) {
                    throw std::invalid_argument("cell link does not match its endpoint");
                }
                continue;
            }
            if (link >= count || link == i || cell.cfl_dx > input.cells[link].dx ||
                (end == left_end ? input.links[link].right : input.links[link].left) != i) {
                throw std::invalid_argument("invalid interior link or CFL length");
            }
        }
    }

    std::vector<bool> assigned(input.ports.size());
    const auto assign = [&](Index id) -> Port {
        if (id >= input.ports.size() || assigned[id]) {
            throw std::invalid_argument("invalid or duplicate endpoint assignment");
        }
        const auto port = input.ports[id];
        if (port.cell >= count || port.end > right_end ||
            (port.end == left_end ? input.links[port.cell].left : input.links[port.cell].right)
                != (port_bit | id)) {
            throw std::invalid_argument("endpoint is missing its cell link");
        }
        assigned[id] = true;
        return port;
    };
    for (const auto& junction : input.junctions) {
        unsigned right_ends = 0;
        for (Index port : junction.ports) {
            right_ends += assign(port).end == right_end;
        }
        if (right_ends == 0 || right_ends == 3) {
            throw std::invalid_argument("a three-way junction needs both left and right reach ends");
        }
        for (Index port_a : junction.ports) {
            const double cfl_dx = input.cells[input.ports[port_a].cell].cfl_dx;
            for (Index port_b : junction.ports) {
                if (cfl_dx > input.cells[input.ports[port_b].cell].dx) {
                    throw std::invalid_argument("invalid junction CFL length");
                }
            }
        }
    }
    for (std::size_t sid = 0; sid < input.structures.size(); ) {
        const auto& leader = input.structures[sid];
        if (leader.group_count == 0 || leader.group_count > input.structures.size() - sid) {
            throw std::invalid_argument("invalid parallel structure group_count at structure " + std::to_string(sid));
        }
        const auto p0 = assign(leader.ports[0]);
        const auto p1 = assign(leader.ports[1]);
        if (input.cells[p0.cell].cfl_dx > input.cells[p1.cell].dx ||
            input.cells[p1.cell].cfl_dx > input.cells[p0.cell].dx) {
            throw std::invalid_argument("invalid structure CFL length");
        }
        for (Index g = 0; g < leader.group_count; ++g) {
            const auto& s = input.structures[sid + g];
            if (g > 0 && (s.group_count != 0 || s.ports[0] != leader.ports[0] || s.ports[1] != leader.ports[1])) {
                throw std::invalid_argument("parallel structure follower must have group_count=0 and match leader ports");
            }
            if (s.kind > pump_structure || !std::isfinite(s.crest) ||
                !std::isfinite(s.width) || s.width <= 0 ||
                !std::isfinite(s.discharge_coeff) || s.discharge_coeff <= 0 ||
                !std::isfinite(s.base) ||
                !std::isfinite(s.amplitude) || !std::isfinite(s.start) ||
                !std::isfinite(s.duration) || s.duration < 0 ||
                !std::isfinite(s.aux0) || !std::isfinite(s.aux1) || !std::isfinite(s.aux2) ||
                !std::isfinite(s.aux3) || !std::isfinite(s.aux4) ||
                (s.amplitude != 0 && s.duration == 0)) {
                throw std::invalid_argument("invalid inline hydraulic structure parameters");
            }
            if (s.kind == weir_structure || s.kind == gate_structure || s.kind == tide_gate_structure) {
                if (s.base < 0 || (s.base + s.amplitude < 0) || s.flags != 0) {
                    throw std::invalid_argument("invalid weir/gate structure parameters");
                }
            } else if (s.kind == culvert_structure) {
                if (s.base <= 0 || s.amplitude != 0 || s.sample_count != 0 ||
                    s.aux0 < 0 || s.aux1 < 0 || s.aux2 <= 0 || s.aux3 < 0 ||
                    (s.flags & ~structure_flag_circular) != 0) {
                    throw std::invalid_argument("invalid culvert structure parameters");
                }
                if ((s.flags & structure_flag_circular) && std::abs(s.width - s.base) > 1e-9 * std::max(1.0, s.width)) {
                    throw std::invalid_argument("circular culvert requires width == height (diameter)");
                }
            } else if (s.kind == bridge_structure) {
                if (!(s.base > s.crest) || s.amplitude != 0 || s.sample_count != 0 || s.flags != 0 ||
                    s.aux1 < 0 || (s.aux1 > 0 && s.aux2 <= 0) || s.aux3 < 0) {
                    throw std::invalid_argument("invalid bridge structure parameters");
                }
            } else if (s.kind == pump_structure) {
                if (s.base < 0 || (s.base + s.amplitude < 0) || s.flags != 0 ||
                    s.aux0 <= 0 || s.aux1 < 0) {
                    throw std::invalid_argument("invalid pump structure parameters");
                }
            }

            // Sensor-driven RTC validation (allowed on gate, tide_gate, pump).
            if (s.sensor_cell != invalid_section || s.rtc_sample_count > 0) {
                const bool rtc_allowed = (s.kind == gate_structure || s.kind == tide_gate_structure ||
                                          s.kind == pump_structure);
                const std::size_t rfirst = s.rtc_first_sample;
                const std::size_t rlen = s.rtc_sample_count;
                if (!rtc_allowed || s.sensor_cell >= count || rlen < 2 ||
                    input.boundary_samples.size() >= port_bit || rfirst >= input.boundary_samples.size() ||
                    rlen > input.boundary_samples.size() - rfirst) {
                    throw std::invalid_argument("invalid structure RTC sensor or control curve span");
                }
                if (s.kind != pump_structure && s.sample_count > 0) {
                    throw std::invalid_argument("gate/tide_gate cannot combine RTC sensor curve with time opening series");
                }
                for (std::size_t i = rfirst; i < rfirst + rlen; ++i) {
                    const auto sample = input.boundary_samples[i];
                    if (!std::isfinite(sample.time) || !std::isfinite(sample.value) || sample.value < 0 ||
                        (i != rfirst && !(sample.time > input.boundary_samples[i - 1].time))) {
                        throw std::invalid_argument(
                            "structure RTC curve requires strictly increasing sensor stages and non-negative control values");
                    }
                }
            }

            if (s.sample_count == 0) continue;
            const std::size_t first = s.first_sample;
            const std::size_t length = s.sample_count;
            if (s.kind == pump_structure) {
                if (length < 2 || input.boundary_samples.size() >= port_bit ||
                    first >= input.boundary_samples.size() || length > input.boundary_samples.size() - first) {
                    throw std::invalid_argument("invalid pump head-discharge curve span");
                }
                for (std::size_t i = first; i < first + length; ++i) {
                    const auto sample = input.boundary_samples[i];
                    if (!std::isfinite(sample.time) || !std::isfinite(sample.value) || sample.value < 0 ||
                        (i != first && !(sample.time > input.boundary_samples[i - 1].time))) {
                        throw std::invalid_argument(
                            "pump head-discharge curve requires strictly increasing heads and non-negative discharges");
                    }
                }
                continue;
            }
            if (s.kind == weir_structure || s.amplitude != 0 || length < 2 ||
                input.boundary_samples.size() >= port_bit || first >= input.boundary_samples.size() ||
                length > input.boundary_samples.size() - first) {
                throw std::invalid_argument("invalid structure opening series span");
            }
            const auto end = first + length;
            for (auto i = first; i < end; ++i) {
                const auto sample = input.boundary_samples[i];
                if (!std::isfinite(sample.time) || !std::isfinite(sample.value) || sample.value < 0 ||
                    (i != first && !(sample.time > input.boundary_samples[i - 1].time))) {
                    throw std::invalid_argument(
                        "structure opening series needs finite non-negative openings and increasing times");
                }
            }
            if (input.boundary_samples[first].time > 0 || input.boundary_samples[end - 1].time < options.duration) {
                throw std::invalid_argument("structure opening series must cover the simulation time");
            }
        }
        sid += leader.group_count;
    }
    for (const auto& boundary : input.boundaries) {
        const auto bport = assign(boundary.port);
        if (boundary.kind > rating_boundary || !std::isfinite(boundary.base) ||
            !std::isfinite(boundary.amplitude) || !std::isfinite(boundary.start) ||
            !std::isfinite(boundary.duration) || boundary.duration < 0 ||
            (boundary.amplitude != 0 && boundary.duration == 0)) {
            throw std::invalid_argument("invalid boundary hydrograph");
        }
        if (boundary.kind == normal_boundary) {
            bool port_has_friction = input.cells[bport.cell].manning > 0;
            if (!input.cell_sections.empty() && input.cell_sections[bport.cell].table_id != invalid_section) {
                port_has_friction = input.cell_sections[bport.cell].n_main > 0;
            }
            if (!port_has_friction) {
                throw std::invalid_argument("normal-depth boundary requires positive Manning roughness on port cell");
            }
            if (boundary.sample_count == 0 && (boundary.base <= 0 || boundary.base + boundary.amplitude <= 0)) {
                throw std::invalid_argument("normal-depth boundary requires positive slope");
            }
        }
        if (boundary.kind == rating_boundary) {
            const std::size_t first = boundary.first_sample;
            const std::size_t length = boundary.sample_count;
            if (boundary.amplitude != 0 || length < 2 ||
                input.boundary_samples.size() >= port_bit || first >= input.boundary_samples.size() ||
                length > input.boundary_samples.size() - first) {
                throw std::invalid_argument("rating-curve boundary requires at least 2 (stage, discharge) samples");
            }
            const auto end = first + length;
            for (auto i = first; i < end; ++i) {
                const auto sample = input.boundary_samples[i];
                if (!std::isfinite(sample.time) || !std::isfinite(sample.value) || sample.value < 0 ||
                    (i != first && (!(sample.time > input.boundary_samples[i - 1].time) ||
                                    sample.value < input.boundary_samples[i - 1].value))) {
                    throw std::invalid_argument(
                        "rating-curve boundary requires strictly increasing stages and non-negative non-decreasing discharges");
                }
            }
            continue;
        }
        if (boundary.sample_count == 0) continue;
        const std::size_t first = boundary.first_sample;
        const std::size_t length = boundary.sample_count;
        if (boundary.kind == wall_boundary || boundary.amplitude != 0 || length < 2 ||
            input.boundary_samples.size() >= port_bit || first >= input.boundary_samples.size() ||
            length > input.boundary_samples.size() - first) {
            throw std::invalid_argument("invalid boundary series span");
        }
        const auto end = first + length;
        for (auto i = first; i < end; ++i) {
            const auto sample = input.boundary_samples[i];
            if (!std::isfinite(sample.time) || !std::isfinite(sample.value) ||
                (boundary.kind == normal_boundary && sample.value <= 0) ||
                (i != first && !(sample.time > input.boundary_samples[i - 1].time))) {
                throw std::invalid_argument("boundary series needs finite values and increasing times");
            }
        }
        if (input.boundary_samples[first].time > 0 || input.boundary_samples[end - 1].time < options.duration) {
            throw std::invalid_argument("boundary series must cover the simulation time");
        }
    }
    for (bool used : assigned) {
        if (!used) {
            throw std::invalid_argument("unassigned endpoint");
        }
    }
    for (Index gauge : input.gauges) {
        if (gauge >= count) {
            throw std::invalid_argument("gauge references an invalid cell");
        }
    }
    if (input.gauge_positions.size() != input.gauges.size()) {
        throw std::invalid_argument("each gauge needs a position in its cell");
    }
    for (double position : input.gauge_positions) {
        if (!(position >= 0.0 && position <= 1.0)) {
            throw std::invalid_argument("gauge position must lie in [0, 1], from the cell's left face to its right");
        }
    }
    if (input.sources.size() >= port_bit) {
        throw std::invalid_argument("too many lateral sources");
    }
    for (const auto& src : input.sources) {
        if (src.cell >= count) {
            throw std::invalid_argument("lateral source references an invalid cell");
        }
        if (!std::isfinite(src.base) || !std::isfinite(src.amplitude) ||
            !std::isfinite(src.start) || !std::isfinite(src.duration) ||
            !std::isfinite(src.scale) || src.duration < 0 ||
            (src.amplitude != 0 && src.duration == 0)) {
            throw std::invalid_argument("invalid lateral source hydrograph");
        }
        if (src.sample_count == 0) continue;
        const std::size_t first = src.first_sample;
        const std::size_t length = src.sample_count;
        if (src.amplitude != 0 || length < 2 ||
            input.boundary_samples.size() >= port_bit ||
            first >= input.boundary_samples.size() ||
            length > input.boundary_samples.size() - first) {
            throw std::invalid_argument("invalid lateral source series span");
        }
        const auto end = first + length;
        for (auto i = first; i < end; ++i) {
            const auto sample = input.boundary_samples[i];
            if (!std::isfinite(sample.time) || !std::isfinite(sample.value) ||
                (i != first && !(sample.time > input.boundary_samples[i - 1].time))) {
                throw std::invalid_argument("lateral source series needs finite values and increasing times");
            }
        }
        if (input.boundary_samples[first].time > 0 || input.boundary_samples[end - 1].time < options.duration) {
            throw std::invalid_argument("lateral source series must cover the simulation time");
        }
    }
    if (input.storage_cells.size() >= port_bit || input.storage_links.size() >= port_bit) {
        throw std::invalid_argument("storage cell or link count exceeds 32-bit index capacity");
    }
    for (std::size_t si = 0; si < input.storage_cells.size(); ++si) {
        const auto& sc = input.storage_cells[si];
        if (!std::isfinite(sc.initial_volume) || sc.initial_volume < 0 || !std::isfinite(sc.rainfall)) {
            throw std::invalid_argument("invalid storage cell initial volume or rainfall at index " + std::to_string(si));
        }
        const std::size_t first = sc.first_sample;
        const std::size_t length = sc.sample_count;
        if (length < 2 || input.boundary_samples.size() >= port_bit ||
            first >= input.boundary_samples.size() || length > input.boundary_samples.size() - first) {
            throw std::invalid_argument("invalid storage cell hypsometric curve span at index " + std::to_string(si));
        }
        for (std::size_t k = first; k < first + length; ++k) {
            const auto pt = input.boundary_samples[k];
            if (!std::isfinite(pt.time) || !std::isfinite(pt.value) || pt.value < 0 ||
                (k == first && pt.value != 0.0) ||
                (k != first && (!(pt.time > input.boundary_samples[k - 1].time) ||
                                !(pt.value > input.boundary_samples[k - 1].value)))) {
                throw std::invalid_argument(
                    "storage cell curve requires strictly increasing elevations and volumes starting at 0");
            }
        }
    }
    for (std::size_t li = 0; li < input.storage_links.size(); ++li) {
        const auto& l = input.storage_links[li];
        if (l.mode > storage_link_basin || l.law > storage_law_culvert ||
            l.target_idx >= input.storage_cells.size() ||
            (l.mode == storage_link_river && l.source_idx >= count) ||
            (l.mode == storage_link_basin && (l.source_idx >= input.storage_cells.size() || l.source_idx == l.target_idx))) {
            throw std::invalid_argument("invalid storage link endpoints or mode at index " + std::to_string(li));
        }
        if (!std::isfinite(l.crest) || !std::isfinite(l.width) || !std::isfinite(l.discharge_coeff) ||
            l.discharge_coeff <= 0 || !std::isfinite(l.aux0) || !std::isfinite(l.aux1) ||
            !std::isfinite(l.aux2) || !std::isfinite(l.aux3)) {
            throw std::invalid_argument("invalid storage link numeric parameters at index " + std::to_string(li));
        }
        if (l.law == storage_law_breach) {
            if (l.width < 0 || l.aux1 < 0 || (l.width + l.aux1) <= 0 || l.aux3 < 0) {
                throw std::invalid_argument("invalid breach storage link parameters at index " + std::to_string(li));
            }
        } else {
            if (l.width <= 0) {
                throw std::invalid_argument("storage link width must be positive at index " + std::to_string(li));
            }
            if (l.law == storage_law_orifice && l.aux0 <= 0) {
                throw std::invalid_argument("orifice storage link requires positive opening height");
            }
            if (l.law == storage_law_culvert && (l.aux0 <= 0 || l.aux1 < 0 || l.aux2 < 0 || l.aux3 < 0)) {
                throw std::invalid_argument("culvert storage link requires height > 0 and non-negative length/manning/loss");
            }
        }
    }
}

namespace {

std::string fmt6(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6) << value;
    return out.str();
}

const char* end_label(Index end) {
    return end == left_end ? "left" : "right";
}

const char* kind_label(Index kind) {
    if (kind == discharge_boundary) return "discharge";
    if (kind == stage_boundary) return "stage";
    if (kind == normal_boundary) return "normal";
    if (kind == rating_boundary) return "rating";
    return "wall";
}

template<class T>
bool is_finite_flux(PortFlux<T> flux) {
    return std::isfinite(flux.mass) && std::isfinite(flux.momentum);
}

template<class T>
std::string describe_adjacent_failure(Cell<T> cell, State<T> st, Port port) {
    if (!std::isfinite(st.area) || !std::isfinite(st.discharge) || st.area < T(0)) {
        return "has nonfinite or negative adjacent state (area=" +
               fmt6(static_cast<double>(st.area)) + ", discharge=" +
               fmt6(static_cast<double>(st.discharge)) + ")";
    }
    const auto w = detail::water(cell, st);
    if (!(w.h > detail::dry_depth<T>())) {
        return "has dry adjacent state (depth=" + fmt6(static_cast<double>(w.h)) +
               " m, bed=" + fmt6(static_cast<double>(cell.bed)) +
               " m)";
    }
    const T a_conv = conveyance_area(cell, w.h);
    const T c = detail::wave_speed(a_conv, cell.width, cell.side_slope,
                                   cell.storage_depth, cell.storage_slope, w.h, w.u);
    const T absu = detail::fabs(w.u);
    if (!std::isfinite(c) || !std::isfinite(w.u) || !(absu < c)) {
        const double fr = c > T(0) ? static_cast<double>(absu / c) :
                                     std::numeric_limits<double>::infinity();
        return "has supercritical adjacent state (depth=" + fmt6(static_cast<double>(w.h)) +
               " m, |u|=" + fmt6(static_cast<double>(absu)) +
               " m/s, c=" + fmt6(static_cast<double>(c)) +
               " m/s, Fr=" + fmt6(fr) + " >= 1)";
    }
    const T k = detail::impedance(cell, st, w, detail::outward_sign<T>(port));
    if (!std::isfinite(k) || !(k > T(0))) {
        return "has nonpositive characteristic impedance (k=" +
               fmt6(static_cast<double>(k)) + ")";
    }
    return {};
}

template<class T>
std::pair<Cell<T>, State<T>> port_face_state(const std::vector<Cell<T>>& cells,
                                             const std::vector<State<T>>& states,
                                             const std::vector<Links>& links,
                                             Port port, bool muscl_endpoint) {
    const auto cell = cells[port.cell];
    const auto st = states[port.cell];
    if (!muscl_endpoint || port.cell >= links.size()) {
        return {cell, st};
    }
    const auto link = links[port.cell];
    const bool has_left = (link.left & port_bit) == 0 && link.left < cells.size();
    const bool has_right = (link.right & port_bit) == 0 && link.right < cells.size();
    const Index near = lone_neighbour(link);
    const Index far = reach_end(link) && near < links.size() ? far_cell(link, links[near]) : port_bit;
    const bool has_far = (far & port_bit) == 0 && far < cells.size();
    const auto recon = reconstruct_cell(
        cell, st,
        has_left, has_left ? cells[link.left] : has_far ? cells[far] : cell,
        has_left ? states[link.left] : has_far ? states[far] : st,
        has_right, has_right ? cells[link.right] : has_far ? cells[far] : cell,
        has_right ? states[link.right] : has_far ? states[far] : st,
        has_far);
    const auto face = endpoint_face(port, recon);
    return {face_geometry(face, cell.manning), face_state(face)};
}

template<class T>
std::string diagnose_in_precision(const Case& input, const std::vector<State<double>>& state_d,
                                  double time_d, bool fp32_note, bool muscl_endpoint) {
    const std::size_t cell_count = input.cells.size();
    if (state_d.size() != cell_count) {
        return "at t=" + fmt6(time_d) + " s: state vector size (" + std::to_string(state_d.size()) +
               ") does not match cell count (" + std::to_string(cell_count) + ")";
    }

    std::vector<Cell<T>> cells;
    std::vector<State<T>> states;
    std::vector<Boundary<T>> boundaries;
    std::vector<Structure<T>> structures;
    std::vector<BoundarySample<T>> samples;
    cells.reserve(cell_count);
    states.reserve(cell_count);
    boundaries.reserve(input.boundaries.size());
    structures.reserve(input.structures.size());
    samples.reserve(input.boundary_samples.size());

    for (const auto& c : input.cells) {
        cells.push_back({static_cast<T>(c.bed), static_cast<T>(c.width),
                         static_cast<T>(c.side_slope), static_cast<T>(c.dx),
                         static_cast<T>(c.manning), static_cast<T>(c.cfl_dx),
                         static_cast<T>(c.storage_depth), static_cast<T>(c.storage_slope)});
    }
    for (const auto& s : state_d) {
        states.push_back({static_cast<T>(s.area), static_cast<T>(s.discharge)});
    }
    for (const auto& b : input.boundaries) {
        boundaries.push_back({b.port, b.kind, static_cast<T>(b.base), static_cast<T>(b.amplitude),
                              static_cast<T>(b.start), static_cast<T>(b.duration),
                              b.first_sample, b.sample_count});
    }
    for (const auto& s : input.structures) {
        structures.push_back({{s.ports[0], s.ports[1]}, s.kind, s.first_sample, s.sample_count,
                              s.sensor_cell, s.rtc_first_sample, s.rtc_sample_count, s.flags,
                              s.group_count, static_cast<T>(s.crest), static_cast<T>(s.width),
                              static_cast<T>(s.discharge_coeff), static_cast<T>(s.base),
                              static_cast<T>(s.amplitude), static_cast<T>(s.start),
                              static_cast<T>(s.duration), static_cast<T>(s.aux0),
                              static_cast<T>(s.aux1), static_cast<T>(s.aux2),
                              static_cast<T>(s.aux3), static_cast<T>(s.aux4)});
    }
    for (const auto& pt : input.boundary_samples) {
        samples.push_back({static_cast<T>(pt.time), static_cast<T>(pt.value)});
    }

    const T time_t = static_cast<T>(time_d);
    const BoundarySample<T>* samples_ptr = samples.empty() ? nullptr : samples.data();
    std::string suffix;
    if (muscl_endpoint) {
        suffix += " [MUSCL endpoint face]";
    }
    if (fp32_note) {
        suffix += " [in FP32]";
    }

    for (std::size_t idx = 0; idx < boundaries.size(); ++idx) {
        const auto boundary = boundaries[idx];
        if (boundary.port >= input.ports.size()) {
            continue;
        }
        const auto port = input.ports[boundary.port];
        if (port.cell >= cell_count) {
            continue;
        }
        const auto [cell, st] = port_face_state(cells, states, input.links, port, muscl_endpoint);
        const auto flux = boundary_flux(cell, st, port, boundary, time_t, samples_ptr);
        if (is_finite_flux(flux)) {
            continue;
        }
        std::string prefix = "at t=" + fmt6(time_d) + " s: boundary " + std::to_string(idx) +
                             " (port " + std::to_string(boundary.port) + ", cell " +
                             std::to_string(port.cell) + " " + end_label(port.end) +
                             ", kind=" + kind_label(boundary.kind) + ") ";
        if (boundary.kind == wall_boundary) {
            return prefix + "produced nonfinite wall flux (area=" +
                   fmt6(static_cast<double>(st.area)) + ", discharge=" +
                   fmt6(static_cast<double>(st.discharge)) + ")" + suffix;
        }
        const std::string adj = describe_adjacent_failure(cell, st, port);
        if (!adj.empty()) {
            return prefix + adj + suffix;
        }
        const auto w = detail::water(cell, st);
        const T sign = detail::outward_sign<T>(port);
        const T k = detail::impedance(cell, st, w, sign);
        if (boundary.kind == rating_boundary) {
            return prefix + "produced nonfinite rating-curve flux" + suffix;
        }
        const T prescribed = detail::forcing(boundary, time_t, samples_ptr);
        if (boundary.kind == normal_boundary) {
            return prefix + "produced nonfinite normal-depth flux (slope=" +
                   fmt6(static_cast<double>(prescribed)) + ", manning=" +
                   fmt6(static_cast<double>(cell.manning)) + ")" + suffix;
        }
        if (boundary.kind == stage_boundary) {
            const T h = prescribed - cell.bed;
            return prefix + "prescribed depth=" + fmt6(static_cast<double>(h)) +
                   " m <= 1e-5 m (stage=" + fmt6(static_cast<double>(prescribed)) +
                   " m, bed=" + fmt6(static_cast<double>(cell.bed)) + " m)" + suffix;
        }
        const T h = w.h + sign * (st.discharge - prescribed) / k;
        return prefix + "prescribed discharge=" + fmt6(static_cast<double>(prescribed)) +
               " m^3/s yields port depth=" + fmt6(static_cast<double>(h)) +
               " m <= 1e-5 m (adjacent depth=" + fmt6(static_cast<double>(w.h)) + " m)" + suffix;
    }

    for (std::size_t idx = 0; idx < input.junctions.size(); ++idx) {
        const auto junction = input.junctions[idx];
        bool valid_ports = true;
        for (Index pid : junction.ports) {
            if (pid >= input.ports.size() || input.ports[pid].cell >= cell_count) {
                valid_ports = false;
                break;
            }
        }
        if (!valid_ports) {
            continue;
        }
        const Port p1 = input.ports[junction.ports[0]];
        const Port p2 = input.ports[junction.ports[1]];
        const Port p3 = input.ports[junction.ports[2]];
        const auto [c1, s1] = port_face_state(cells, states, input.links, p1, muscl_endpoint);
        const auto [c2, s2] = port_face_state(cells, states, input.links, p2, muscl_endpoint);
        const auto [c3, s3] = port_face_state(cells, states, input.links, p3, muscl_endpoint);
        const auto jflux = junction_flux(c1, s1, p1, c2, s2, p2, c3, s3, p3);
        if (is_finite_flux(jflux.first) && is_finite_flux(jflux.second) &&
            is_finite_flux(jflux.third)) {
            continue;
        }
        const Port ports_arr[3]{p1, p2, p3};
        const Cell<T> cells_arr[3]{c1, c2, c3};
        const State<T> states_arr[3]{s1, s2, s3};
        std::string details;
        for (int k = 0; k < 3; ++k) {
            const std::string adj = describe_adjacent_failure(cells_arr[k], states_arr[k], ports_arr[k]);
            if (!adj.empty()) {
                if (!details.empty()) {
                    details += "; ";
                }
                details += "port " + std::to_string(junction.ports[k]) + " (cell " +
                           std::to_string(ports_arr[k].cell) + " " + end_label(ports_arr[k].end) +
                           ") " + adj;
            }
        }
        if (details.empty()) {
            const auto w1 = detail::water(c1, s1);
            const auto w2 = detail::water(c2, s2);
            const auto w3 = detail::water(c3, s3);
            const T sig1 = detail::outward_sign<T>(p1);
            const T sig2 = detail::outward_sign<T>(p2);
            const T sig3 = detail::outward_sign<T>(p3);
            const T k1 = detail::impedance(c1, s1, w1, sig1);
            const T k2 = detail::impedance(c2, s2, w2, sig2);
            const T k3 = detail::impedance(c3, s3, w3, sig3);
            const T diff2 = (c1.bed - c2.bed) + (w1.h - w2.h);
            const T diff3 = (c1.bed - c3.bed) + (w1.h - w3.h);
            const T base1 = sig1 * s1.discharge;
            const T base2 = sig2 * s2.discharge;
            const T base3 = sig3 * s3.discharge;
            const T k_sum = k1 + k2 + k3;
            if (k_sum > T(0)) {
                const T shift1 = (base1 + base2 + base3 - k2 * diff2 - k3 * diff3) / k_sum;
                const T h_ports[3]{w1.h + shift1, w2.h + shift1 + diff2, w3.h + shift1 + diff3};
                for (int k = 0; k < 3; ++k) {
                    if (!(h_ports[k] > detail::dry_depth<T>())) {
                        if (!details.empty()) {
                            details += "; ";
                        }
                        details += "port " + std::to_string(junction.ports[k]) + " (cell " +
                                   std::to_string(ports_arr[k].cell) + " " + end_label(ports_arr[k].end) +
                                   ") common-stage depth=" + fmt6(static_cast<double>(h_ports[k])) +
                                   " m <= 1e-5 m (bed=" + fmt6(static_cast<double>(cells_arr[k].bed)) + " m)";
                    }
                }
            }
        }
        if (details.empty()) {
            details = "nonfinite port flux";
        }
        return "at t=" + fmt6(time_d) + " s: junction " + std::to_string(idx) +
               " (ports " + std::to_string(junction.ports[0]) + ", " +
               std::to_string(junction.ports[1]) + ", " + std::to_string(junction.ports[2]) +
               "; cells " + std::to_string(p1.cell) + ", " + std::to_string(p2.cell) + ", " +
               std::to_string(p3.cell) + ") produced nonfinite flux (" +
               details + ")" + suffix;
    }

    const CellSection<T>* no_cell_sections = nullptr;
    const SectionTableHeader<T>* no_sec_tables = nullptr;
    const SectionBin<T>* no_sec_bins = nullptr;
    for (std::size_t idx = 0; idx < structures.size(); ++idx) {
        const auto s = structures[idx];
        if (s.group_count == 0) {
            continue;
        }
        if (s.ports[0] >= input.ports.size() || s.ports[1] >= input.ports.size()) {
            continue;
        }
        const Port p1 = input.ports[s.ports[0]];
        const Port p2 = input.ports[s.ports[1]];
        if (p1.cell >= cell_count || p2.cell >= cell_count) {
            continue;
        }
        const auto [c1, s1] = port_face_state(cells, states, input.links, p1, muscl_endpoint);
        const auto [c2, s2] = port_face_state(cells, states, input.links, p2, muscl_endpoint);
        const auto sflux = structure_group_flux(
            c1, s1, p1, c2, s2, p2, structures.data(), static_cast<Index>(idx), time_t,
            cells.data(), states.data(), samples_ptr,
            no_cell_sections, no_sec_tables, no_sec_bins, Index{0});
        if (is_finite_flux(sflux.first) && is_finite_flux(sflux.second)) {
            continue;
        }
        return "at t=" + fmt6(time_d) + " s: structure " + std::to_string(idx) +
               " (ports " + std::to_string(s.ports[0]) + ", " + std::to_string(s.ports[1]) +
               "; cells " + std::to_string(p1.cell) + ", " + std::to_string(p2.cell) +
               ") produced nonfinite flux" + suffix;
    }

    return {};
}

} // namespace

std::string describe_flux_failure(const Case& input, const std::vector<State<double>>& state, double time) {
    for (bool muscl : {false, true}) {
        if (auto msg = diagnose_in_precision<double>(input, state, time, false, muscl); !msg.empty()) {
            return msg;
        }
        if (auto msg = diagnose_in_precision<float>(input, state, time, true, muscl); !msg.empty()) {
            return msg;
        }
    }
    return "at t=" + fmt6(time) + " s: no failing boundary or junction port identified for supplied state";
}

#if !defined(VENANT_HAS_METAL) || !VENANT_HAS_METAL
bool metal_available() {
    return false;
}

double metal_stream_triad_gbps(std::size_t) {
    return 0.0;
}

Result solve_metal(const Case&, const Options&, const std::filesystem::path&, Scheme) {
    throw std::runtime_error("Metal backend is unavailable in this build");
}
#endif

#if !defined(VENANT_HAS_CUDA) || !VENANT_HAS_CUDA
bool cuda_available() {
    return false;
}

double cuda_stream_triad_gbps(std::size_t) {
    return 0.0;
}

Result solve_cuda(const Case&, const Options&, Scheme) {
    throw std::runtime_error("CUDA backend is unavailable in this build");
}

Result solve_cuda_fp64(const Case&, const Options&, Scheme) {
    throw std::runtime_error("CUDA FP64 backend is unavailable in this build");
}
#endif

} // namespace venant

namespace venant {
namespace {
struct GvfSection {
    const Cell<double>& c;
    Section<double> sec;
    double q;
    double perimeter_slope;
    double floor;

    GvfSection(const Cell<double>& cell, double flow, Section<double> section = inactive_section<double>())
        : c(cell), sec(section), q(std::abs(flow)), perimeter_slope(2 * std::hypot(1., c.side_slope)) {
        if (!(std::isfinite(c.bed) && std::isfinite(c.width) && c.width > 0 &&
              std::isfinite(c.side_slope) && c.side_slope >= 0 &&
              std::isfinite(c.dx) && c.dx > 0 &&
              std::isfinite(c.manning) && c.manning >= 0 && std::isfinite(q))) {
            throw std::invalid_argument("invalid section or discharge in warm start");
        }
        double h = 0.0;
        if (sec.active()) {
            h = q > 0.0 ? detail::table_critical_depth_primal(sec, q) : 0.0;
        } else {
            // Rectangular critical depth is an upper bound for a trapezoid.
            const double k = q * q / detail::gravity<double>();
            h = std::cbrt(k / (c.width * c.width));
            if (c.side_slope && h > 0) {
                for (int it = 0; it < 64; ++it) {
                    const double a = h * (c.width + h * c.side_slope);
                    const double b = c.width + 2 * h * c.side_slope;
                    const double dh = (a * a * a - k * b) / (3 * a * a * b - 2 * k * c.side_slope);
                    h -= dh;
                    if (std::abs(dh) < 1e-13 * (1 + h)) break;
                }
            }
        }
        floor = std::max(1e-3, 1.05 * h);
    }

    double energy_val(double z, double distance, double inflow) const {
        const double h = z - c.bed;
        if (sec.active()) {
            const auto p = detail::table_hydraulics(sec, h);
            const double head = p.area > 0.0
                ? p.beta * q * (q + inflow) / (2.0 * detail::gravity<double>() * p.area * p.area)
                : 0.0;
            const double sf = (!p.inviscid && p.conveyance > 0.0) ? (q * q) / (p.conveyance * p.conveyance) : 0.0;
            return z + head + distance * sf;
        }
        const double a = h * (c.width + h * c.side_slope);
        const double p = c.width + perimeter_slope * h;
        const double head = q * (q + inflow) / (2 * detail::gravity<double>() * a * a);
        const double drag = c.manning * (q / a);
        const double r = p / a;
        const double loss = distance * drag * drag * r * std::cbrt(r);
        return z + head + loss;
    }

    // Specific energy including signed half-step friction and lateral mixing.
    std::pair<double, double> energy(double z, double distance, double inflow) const {
        if (sec.active()) {
            const double e0 = energy_val(z, distance, inflow);
            const double h = z - c.bed;
            const double eps = std::max(1e-6 * std::max(1.0, h), 1e-7);
            const double z_lo = std::max(c.bed + 1e-4, z - eps);
            const double z_hi = z + eps;
            const double slope = (energy_val(z_hi, distance, inflow) - energy_val(z_lo, distance, inflow)) /
                                 (z_hi - z_lo);
            return {e0, slope};
        }
        const double h = z - c.bed;
        const double a = h * (c.width + h * c.side_slope);
        const double p = c.width + perimeter_slope * h;
        const double dlog_a = (c.width + 2 * h * c.side_slope) / a;
        const double head = q * (q + inflow) / (2 * detail::gravity<double>() * a * a);
        const double drag = c.manning * (q / a);
        const double r = p / a;
        const double loss = distance * drag * drag * r * std::cbrt(r);
        return {z + head + loss,
                1 - 2 * head * dlog_a + loss * (4 * perimeter_slope / p - 10 * dlog_a) / 3};
    }
};

double gvf_step(const GvfSection& prev, const GvfSection& next, double z, double ds, bool upstream,
                bool reversal) {
    if (prev.q == 0.0 && next.q == 0.0) {
        // Hydrostatic zero-flow arm: propagate flat pool only while wet,
        // leaving perched sills and cells upstream of a dry sill at zero depth.
        return z > prev.c.bed ? std::max(z, next.c.bed) : next.c.bed;
    }
    const double sign = upstream ? 1 : -1;
    const double dq = reversal ? 0 : std::max(0., sign * (prev.q - next.q));
    const double rhs = prev.energy(std::max(z, prev.c.bed + prev.floor), sign * ds / 2, sign * dq).first;
    auto energy = [&](double eta) { return next.energy(eta, -sign * ds / 2, -sign * dq); };
    double lo = next.c.bed + next.floor;
    double hi = lo + std::abs(rhs - lo) + 1;
    for (int it = 0; it < 64 && (energy(hi).first < rhs || energy(hi).second <= 0); ++it)
        hi += hi - lo;
    // Find the rising limb for a downstream step with strong drag.
    if (!upstream && energy(lo).second < 0) {
        double right = hi;
        for (int i = 0; i < 48; ++i) {
            const double mid = (lo + right) / 2;
            if (energy(mid).second < 0) lo = mid;
            else right = mid;
        }
        lo = right;
    }
    if (energy(lo).first >= rhs) return lo;
    double eta = std::clamp(z, lo, hi);
    for (int it = 0; it < 80; ++it) {
        const auto [e, slope] = energy(eta);
        const double residual = e - rhs;
        if (std::abs(residual) < 2e-13 * (1 + std::abs(eta))) return eta;
        if (residual > 0) hi = eta;
        else lo = eta;
        const double trial = (std::isfinite(slope) && slope > 0.0) ? eta - residual / slope : (lo + hi) / 2;
        eta = (trial > lo && trial < hi) ? trial : (lo + hi) / 2;
    }
    if (hi - lo < 1e-9 * (1 + std::abs(lo))) return 0.5 * (lo + hi);
    throw std::runtime_error("failed to converge in warm start");
}
} // namespace

double integrate_gvf(const std::vector<Cell<double>>& cells,
                     const std::vector<CellSection<double>>& cell_sections,
                     const std::vector<SectionTableHeader<double>>& section_tables,
                     const std::vector<SectionBin<double>>& section_bins,
                     bool from_right, double stage,
                     double q_left, double q_right, const double* q, double* stages) {
    if (!std::isfinite(stage) || !std::isfinite(q_left) || !std::isfinite(q_right)) {
        throw std::invalid_argument("nonfinite stage or endpoint discharge in warm start");
    }
    const auto n = cells.size();
    if (!cell_sections.empty() && cell_sections.size() != n) {
        throw std::invalid_argument("cell_sections size must match cell count in warm start");
    }
    const auto sec_for = [&](size_t idx) -> Section<double> {
        if (cell_sections.empty() || section_tables.empty() || section_bins.empty()) {
            return inactive_section<double>();
        }
        return make_section<double>(section_tables.data(), section_bins.data(),
                                    static_cast<Index>(section_tables.size()), cell_sections[idx]);
    };
    const auto index = [&](size_t k) { return from_right ? n - 1 - k : k; };
    const auto flow = [&](size_t k) { return k == n ? (from_right ? q_left : q_right) : q[index(k)]; };
    double prev_q = from_right ? q_right : q_left;
    size_t prev = index(0);
    for (size_t k = 0; k <= n; ++k) {
        const auto i = k == n ? prev : index(k);
        const double curr_q = flow(k);
        const double ds = ((k > 0 ? cells[prev].dx : 0) + (k < n ? cells[i].dx : 0)) * 0.5;
        stage = gvf_step({cells[prev], prev_q, sec_for(prev)}, {cells[i], curr_q, sec_for(i)},
                         stage, ds, from_right == (prev_q + curr_q >= 0), prev_q * curr_q < 0);
        if (k < n) stages[i] = stage;
        prev = i;
        prev_q = curr_q;
    }
    return stage;
}

double integrate_gvf(const std::vector<Cell<double>>& cells, bool from_right, double stage,
                     double q_left, double q_right, const double* q, double* stages) {
    static const std::vector<CellSection<double>> empty_cs;
    static const std::vector<SectionTableHeader<double>> empty_st;
    static const std::vector<SectionBin<double>> empty_sb;
    return integrate_gvf(cells, empty_cs, empty_st, empty_sb, from_right, stage, q_left, q_right, q, stages);
}
} // namespace venant
