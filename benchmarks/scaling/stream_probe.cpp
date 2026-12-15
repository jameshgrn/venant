#include "venant/model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

namespace {

double run_cpu_triad(std::size_t n_floats, unsigned num_threads) {
    if (n_floats == 0 || num_threads == 0) {
        return 0.0;
    }
    std::vector<float> a(n_floats);
    std::vector<float> b(n_floats);
    std::vector<float> c(n_floats);

    // Parallel first-touch page initialization for dual-socket NUMA locality.
    {
        std::vector<std::thread> init_workers;
        init_workers.reserve(num_threads);
        for (unsigned t = 0; t < num_threads; ++t) {
            const std::size_t begin = (t * n_floats) / num_threads;
            const std::size_t end = ((t + 1) * n_floats) / num_threads;
            init_workers.emplace_back([&, begin, end]() {
                for (std::size_t i = begin; i < end; ++i) {
                    a[i] = 0.0f;
                    b[i] = 1.0f;
                    c[i] = 2.0f;
                }
            });
        }
        for (auto& w : init_workers) {
            w.join();
        }
    }

    constexpr int total_iters = 9;
    std::atomic<int> phase{0};
    std::atomic<unsigned> arrived{0};
    std::vector<std::thread> workers;
    workers.reserve(num_threads > 1 ? num_threads - 1 : 0);

    auto triad_slice = [&](unsigned tid, float scalar) {
        const std::size_t begin = (tid * n_floats) / num_threads;
        const std::size_t end = ((tid + 1) * n_floats) / num_threads;
        float* __restrict__ pa = a.data();
        const float* __restrict__ pb = b.data();
        const float* __restrict__ pc = c.data();
        for (std::size_t i = begin; i < end; ++i) {
            pa[i] = pb[i] + scalar * pc[i];
        }
    };

    for (unsigned t = 1; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (int iter = 1; iter <= total_iters; ++iter) {
                while (phase.load(std::memory_order_acquire) < iter) {
                }
                triad_slice(t, 3.0f + 0.001f * static_cast<float>(iter));
                arrived.fetch_add(1u, std::memory_order_acq_rel);
                while (phase.load(std::memory_order_acquire) == iter) {
                }
            }
        });
    }

    std::vector<double> samples;
    for (int iter = 1; iter <= total_iters; ++iter) {
        arrived.store(0u, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        phase.store(iter, std::memory_order_release);
        triad_slice(0, 3.0f + 0.001f * static_cast<float>(iter));
        while (arrived.load(std::memory_order_acquire) < num_threads - 1) {
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        phase.store(-iter, std::memory_order_release);
        if (iter >= 3 && dt > 0.0) {
            samples.push_back((3.0 * static_cast<double>(n_floats) * sizeof(float)) / (dt * 1e9));
        }
    }
    for (auto& w : workers) {
        w.join();
    }
    // Prevent dead-store elimination across iterations.
    if (a[n_floats / 2] < -1e9f) {
        std::cerr << a[n_floats / 2];
    }
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

unsigned default_cpu_threads() {
    for (const char* var : {"VENANT_CPU_THREADS", "SLURM_CPUS_PER_TASK"}) {
        if (const char* raw = std::getenv(var); raw != nullptr && *raw != '\0') {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(raw, &end, 10);
            if (end != raw && parsed > 0 && parsed <= 4096) {
                return static_cast<unsigned>(parsed);
            }
        }
    }
    return std::max(1u, std::thread::hardware_concurrency());
}

} // namespace

int main(int argc, char** argv) {
    const std::size_t n_floats = argc > 1 ? static_cast<std::size_t>(std::stoull(argv[1])) : 67'108'864ULL;
    const unsigned hw_threads = default_cpu_threads();
    const unsigned mt_threads = argc > 2 ? static_cast<unsigned>(std::stoul(argv[2])) : hw_threads;

    const double cpu_1t = run_cpu_triad(n_floats, 1u);
    const double cpu_mt = run_cpu_triad(n_floats, mt_threads);

    std::string gpu_backend = "none";
    double gpu_gbps = 0.0;
    if (venant::cuda_available()) {
        gpu_backend = "cuda";
        gpu_gbps = venant::cuda_stream_triad_gbps(n_floats);
    } else if (venant::metal_available()) {
        gpu_backend = "metal";
        gpu_gbps = venant::metal_stream_triad_gbps(n_floats);
    }

    std::cout << std::fixed << std::setprecision(3)
              << "{\"n_floats\": " << n_floats
              << ", \"working_set_mb\": " << (3.0 * static_cast<double>(n_floats) * sizeof(float)) / (1024.0 * 1024.0)
              << ", \"cpu_threads\": " << mt_threads
              << ", \"cpu_1t_gbps\": " << cpu_1t
              << ", \"cpu_mt_gbps\": " << cpu_mt
              << ", \"gpu_backend\": \"" << gpu_backend << "\""
              << ", \"gpu_gbps\": " << gpu_gbps
              << "}\n";
    return 0;
}
