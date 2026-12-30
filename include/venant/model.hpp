#pragma once

#include "venant/types.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace venant {

struct Case {
    std::vector<Cell<double>> cells;
    std::vector<State<double>> initial;
    std::vector<Links> links;
    std::vector<Port> ports;
    std::vector<Junction> junctions;
    std::vector<Boundary<double>> boundaries;
    std::vector<Index> gauges;
    // Where each gauge sits in its cell, from 0 at the left face to 1 at the right face. A gauge
    // reports the mass flux linear between its cell's two faces.
    std::vector<double> gauge_positions;
    std::vector<BoundarySample<double>> boundary_samples;
    std::vector<LateralSource<double>> sources;
    std::vector<Structure<double>> structures;
    std::vector<CellSection<double>> cell_sections;
    std::vector<SectionTableHeader<double>> section_tables;
    std::vector<SectionBin<double>> section_bins;
    std::vector<StorageCell<double>> storage_cells;
    std::vector<StorageLink<double>> storage_links;
};

struct Trajectory;

// On equally spaced stencils the 2.15 face transport bound leaves
// headroom at CFL 0.45. Retain the more conservative limit wherever a
// shorter neighbor constrains the local step, including across junctions.
inline double second_order_cfl(const Case& input) {
    for (const auto& cell : input.cells)
        if (cell.cfl_dx != cell.dx) return 0.40;
    return 0.45;
}

struct Options {
    double duration = 72.0 * 3600.0;
    double sample_interval = 900.0;
    double max_step = 180.0;
    double cfl = 0.45;
    unsigned cpu_threads = 0;
    unsigned batch_steps = 0;
    Trajectory* trace = nullptr;
};

// Both from the state at the sample time: the stage of the gauge's cell, and the face mass flux
// at the gauge's position in that cell (not the cell's stored discharge, the momentum variable).
struct Sample {
    double stage;
    double discharge;
};

struct StorageSample {
    double stage;
    double volume;
};

struct Result {
    std::string device;
    double gpu_seconds = 0.0;
    std::uint64_t steps = 0;
    double boundary_volume = 0.0; // Time integral of inward flow over external ports.
    double gross_boundary_volume = 0.0; // Time integral of absolute flow at each external port.
    std::vector<Sample> samples; // Time-major, then in Case::gauges order, including t=0.
    std::vector<State<double>> final;
    std::vector<double> final_flux; // Mean of each cell's two face mass fluxes at the final state.
    std::vector<StorageSample> storage_samples; // Time-major, then in Case::storage_cells order, including t=0.
    std::vector<double> storage_final;
};

// Run only validated cases. Both implementations clip steps at output times.
double integrate_gvf(const std::vector<Cell<double>>& cells, bool from_right, double stage,
                     double q_left, double q_right, const double* q, double* stages);
double integrate_gvf(const std::vector<Cell<double>>& cells,
                     const std::vector<CellSection<double>>& cell_sections,
                     const std::vector<SectionTableHeader<double>>& section_tables,
                     const std::vector<SectionBin<double>>& section_bins,
                     bool from_right, double stage,
                     double q_left, double q_right, const double* q, double* stages);
void set_cfl_lengths(Case& input);
void validate(const Case& input, const Options& options);
std::string describe_flux_failure(const Case& input, const std::vector<State<double>>& state, double time);
std::vector<double> sample_times(const Options& options);
enum class Scheme { first_order, second_order };
enum class VerifyTarget { cpu_only, metal, cuda, cuda_fp64 };

bool metal_available();
bool cuda_available();
#if VENANT_HAS_CUDA
int cuda_device_count();
Result solve_cuda_pair(Case& input, const Options& options, Scheme scheme, std::size_t members, bool fp64);
#endif
double metal_stream_triad_gbps(std::size_t n_floats = 67'108'864);
double cuda_stream_triad_gbps(std::size_t n_floats = 67'108'864);

Result solve_cpu(const Case& input, const Options& options, Scheme scheme = Scheme::first_order);
Result solve_cpu_fp32(const Case& input, const Options& options, Scheme scheme = Scheme::first_order);
Result solve_cpu_ensemble(const Case& input, const Options& options, Scheme scheme,
                          std::size_t members, bool fp32);
Result solve_metal(const Case& input, const Options& options,
                   const std::filesystem::path& metallib,
                   Scheme scheme = Scheme::first_order);
Result solve_cuda(const Case& input, const Options& options, Scheme scheme = Scheme::first_order);
Result solve_cuda_fp64(const Case& input, const Options& options, Scheme scheme = Scheme::first_order);

Case make_network(Index cell_count, std::uint64_t seed, double duration);
Case make_split_rejoin(Index cell_count, std::uint64_t seed, double duration);
void verify(const std::filesystem::path& metallib, VerifyTarget target);
void verify_second_order(const std::filesystem::path& metallib, VerifyTarget target);

} // namespace venant
