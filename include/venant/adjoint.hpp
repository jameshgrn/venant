#pragma once

#include "venant/model.hpp"

#include <array>
#include <cstdlib>
#include <memory>

namespace venant {

struct Step {
    double time;
    double dt;
    std::size_t sample; // zero unless the step ends at an output
};

struct Trajectory {
    static constexpr unsigned window = 24;
    enum class Backend { cpu, metal, cuda, cuda64 };
    Backend backend = Backend::cpu;
    int cuda_device = 0;
    std::filesystem::path library;
    bool compensated = false;
    // The adaptive step count is unknown up front. Grow in bounded pages
    // owned by this trajectory, independent of reusable solve workspaces.
    struct Snapshot {
        std::shared_ptr<void> page;
        std::size_t offset;
    };
    std::vector<Snapshot> snapshots;
    static constexpr std::size_t budget = 512u * 1024u * 1024u;
    static std::size_t effective_budget() {
        if (const char* raw = std::getenv("VENANT_TRACE_BUDGET_BYTES");
            raw != nullptr && *raw != '\0') {
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(raw, &end, 10);
            if (end != raw) return static_cast<std::size_t>(parsed);
        }
        return budget;
    }
    std::vector<std::vector<double>> errors;
    std::vector<Index> event_ends;
    Case input;
    Options options;
    Scheme scheme;
    std::vector<Step> steps;
    std::vector<std::vector<State<double>>> checkpoints;
    std::vector<std::vector<double>> storage_checkpoints;
};

struct StructureGrad {
    double crest = 0.0;
    double width = 0.0;
    double discharge_coeff = 0.0;
    double base = 0.0;
};

struct SectionGrad {
    double n_left = 0.0;
    double n_main = 0.0;
    double n_right = 0.0;
};

struct StorageLinkGrad {
    double crest = 0.0;
    double width = 0.0;
    double discharge_coeff = 0.0;
};

struct Adjoint {
    std::vector<Cell<double>> cells;
    std::vector<State<double>> initial;
    std::vector<double> boundaries, samples, bases, scales;
    std::vector<StructureGrad> structures;
    std::vector<SectionGrad> cell_sections;
    std::vector<double> storage_initial;
    std::vector<double> storage_rainfall;
    std::vector<StorageLinkGrad> storage_links;
};

using DeviceReverse = void(const Trajectory&, Adjoint&, const double*, const double*,
                           const double*, const double*);
DeviceReverse reverse_metal;
DeviceReverse reverse_cuda;

Adjoint pullback(const Trajectory& trace, const double* stage, const double* discharge,
                 const double* area_end, const double* discharge_end,
                 const double* storage_stage = nullptr, const double* storage_volume = nullptr);

} // namespace venant
