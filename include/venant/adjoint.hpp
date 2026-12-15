#pragma once

#include "venant/model.hpp"

#include <array>

namespace venant {

struct Step {
    double time;
    double dt;
    std::size_t sample; // zero unless the step ends at an output
};

struct Trajectory {
    static constexpr unsigned window = 24;
    Case input;
    Options options;
    Scheme scheme;
    std::vector<Step> steps;
    std::vector<std::vector<State<double>>> checkpoints;
};

struct Adjoint {
    std::vector<Cell<double>> cells;
    std::vector<State<double>> initial;
    std::vector<double> boundaries, samples, bases, scales;
};

Adjoint pullback(const Trajectory& trace, const double* stage, const double* discharge,
                 const double* area_end, const double* discharge_end);

} // namespace venant
