#include "venant/model.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
    using namespace venant;

    std::filesystem::path metallib = VENANT_METALLIB;
    std::filesystem::path output_csv;
    std::string backend = cuda_available() ? "cuda" : (metal_available() ? "metal" : "cpu");
    Scheme scheme = Scheme::first_order;
    Index count = 3'200;
    double dx = 0.625;
    double sim_time = 60.0;
    double fixed_dt = 1.0 / 32.0;
    bool adaptive = false;
    unsigned cpu_threads = 0;

    if (argc >= 3 && std::string_view(argv[1]).rfind("--", 0) != 0) {
        // Legacy positional interface: venant_ritter METALLIB OUTPUT_CSV [ADAPTIVE_END_S]
        if (argc != 3 && argc != 4) {
            std::cerr << "usage: venant_ritter METALLIB OUTPUT_CSV [ADAPTIVE_END_S]\n";
            return 2;
        }
        metallib = argv[1];
        output_csv = argv[2];
        backend = "metal";
        if (argc == 4) {
            adaptive = true;
            sim_time = std::stod(argv[3]);
        }
    } else {
        for (int i = 1; i < argc; ++i) {
            const std::string_view flag = argv[i];
            if (flag == "--adaptive") {
                adaptive = true;
                continue;
            }
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << flag << '\n';
                return 2;
            }
            const std::string_view val = argv[++i];
            if (flag == "--output") output_csv = val;
            else if (flag == "--metallib") metallib = val;
            else if (flag == "--backend") backend = std::string(val);
            else if (flag == "--scheme") scheme = (val == "second") ? Scheme::second_order : Scheme::first_order;
            else if (flag == "--nx") count = static_cast<Index>(std::stoul(std::string(val)));
            else if (flag == "--dx") dx = std::stod(std::string(val));
            else if (flag == "--sim-time") sim_time = std::stod(std::string(val));
            else if (flag == "--dt") fixed_dt = std::stod(std::string(val));
            else if (flag == "--cpu-threads") cpu_threads = static_cast<unsigned>(std::stoul(std::string(val)));
            else {
                std::cerr << "unknown option " << flag << '\n';
                return 2;
            }
        }
        if (output_csv.empty()) {
            std::cerr << "usage: venant_ritter --output CSV [--nx NX] [--dx DX] [--sim-time T] "
                         "[--dt DT] [--adaptive] [--backend metal|cuda|cuda-fp64|cpu|cpu-fp32]\n";
            return 2;
        }
    }

    const double width = 4.0 * dx;
    Case input;
    input.cells.resize(count, {0.0, width, 0.0, dx, 0.0, dx});
    input.initial.resize(count);
    input.links.resize(count);
    input.ports = {{0, left_end}, {count - 1, right_end}};
    input.boundaries = {{0, wall_boundary, 0.0, 0.0, 0.0, 0.0},
                        {1, wall_boundary, 0.0, 0.0, 0.0, 0.0}};
    for (Index i = 0; i < count; ++i) {
        input.initial[i].area = i < count / 2 ? width : 0.0;
        input.links[i] = {i == 0 ? port_bit : i - 1, i + 1 == count ? (port_bit | 1u) : i + 1};
    }

    Options options;
    options.duration = sim_time;
    options.sample_interval = sim_time;
    options.max_step = adaptive ? 10.0 : fixed_dt;
    options.cpu_threads = cpu_threads;
    validate(input, options);

    const auto start = std::chrono::steady_clock::now();
    Result result;
    if (backend == "metal") result = solve_metal(input, options, metallib, scheme);
    else if (backend == "cuda") result = solve_cuda(input, options, scheme);
    else if (backend == "cuda-fp64") result = solve_cuda_fp64(input, options, scheme);
    else if (backend == "cpu-fp32") result = solve_cpu_fp32(input, options, scheme);
    else if (backend == "cpu") result = solve_cpu(input, options, scheme);
    else throw std::invalid_argument("unknown backend " + backend);
    const double solver_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const auto expected_fixed_steps = static_cast<std::uint64_t>(std::llround(sim_time / fixed_dt));
    if ((!adaptive && result.steps != expected_fixed_steps) || result.final.size() != count) {
        throw std::runtime_error("unexpected Ritter result shape or step count");
    }

    std::ofstream out(output_csv);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(10) << "depth_m,unit_discharge_m2_s\n";
    for (const auto& cell : result.final) {
        out << cell.area / width << ',' << cell.discharge / width << '\n';
    }
    out.close();
    std::cout << std::setprecision(10) << "solver_seconds=" << solver_seconds
              << " gpu_seconds=" << result.gpu_seconds
              << " steps=" << result.steps
              << " device=\"" << result.device << "\"\n";
    return 0;
}
