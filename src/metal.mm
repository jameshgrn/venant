#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "venant/adjoint.hpp"
#include "venant/muscl.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace venant {
namespace {

// Buffer indices and wire types match solver.metal.
enum BufferSlot : Index {
    cell_slot, link_slot, port_slot, boundary_slot, junction_slot,
    state_in_slot, state_out_slot, flux_slot, options_slot, clock_slot,
    partial_slot, interval_slot, volume_slot, gauge_slot, sample_slot, error_slot,
    rk_stage_slot, boundary_sample_slot,
    area_err_in_slot, area_err_out_slot, rk_delta_area_slot,
    source_bits_slot, source_span_slot, source_slot, structure_slot,
    cell_section_slot, section_table_slot, section_bin_slot,
    storage_lat_slot, final_flux_slot, buffer_count, rk_phase_slot = buffer_count
};

struct DeviceOptions {
    float cfl;
    float max_step;
    Index cells;
    Index boundaries;
    Index junctions;
    Index gauges;
    Index intervals;
    Index partials;
    Index sources;
    Index structures;
    Index section_tables;
};

struct Clock {
    float elapsed;
    float dt;
    float forcing_time;
    Index interval;
    Index write_sample;
    Index steps;
    Index flux_sample;
};

struct DeviceGauge {
    Index cell;
    float position;
};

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

struct DeviceSample {
    float stage;
    float discharge;
};

struct StorageOptions {
    Index storage_count;
    Index storage_link_count;
    Index second_order;
    Index volume_index;
};

struct DeviceStorageSample {
    float stage;
    float volume;
};

static_assert(rk_phase_slot < 31);
static_assert(sizeof(Index) == 4 && sizeof(float) == 4);
static_assert(sizeof(Cell<float>) == 32 && sizeof(State<float>) == 8);
static_assert(sizeof(CellSection<float>) == 20);
static_assert(sizeof(SectionTableHeader<float>) == 16);
static_assert(sizeof(SectionBin<float>) == 32);
static_assert(sizeof(Links) == 8 && sizeof(Port) == 8 && sizeof(Junction) == 12);
static_assert(sizeof(Boundary<float>) == 32 && sizeof(BoundarySample<float>) == 8);
static_assert(sizeof(LateralSource<float>) == 36 && sizeof(SourceSpan) == 12);
static_assert(sizeof(Structure<float>) == 88);
static_assert(sizeof(StorageCell<float>) == 16);
static_assert(sizeof(StorageLink<float>) == 52);
static_assert(sizeof(PortFlux<float>) == 8);
static_assert(sizeof(DeviceOptions) == 44 && sizeof(Clock) == 28 && sizeof(DeviceGauge) == 8);
static_assert(sizeof(Interval) == 8 && sizeof(Volume) == 16 && sizeof(DeviceSample) == 8);
static_assert(sizeof(StorageOptions) == 16 && sizeof(DeviceStorageSample) == 8);

std::string error_text(NSError* error) {
    if (const char* text = [[error localizedDescription] UTF8String]) {
        return text;
    }
    return "unknown Metal error";
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name,
                                     MTLFunctionConstantValues* constants = nil) {
    NSError* error = nil;
    id<MTLFunction> function = constants
        ? [library newFunctionWithName:name constantValues:constants error:&error]
        : [library newFunctionWithName:name];
    if (!function) {
        std::string message = std::string("missing Metal function ") + [name UTF8String];
        if (error) {
            message += ": " + error_text(error);
        }
        throw std::runtime_error(message);
    }
    id<MTLComputePipelineState> result = [device newComputePipelineStateWithFunction:function error:&error];
    if (!result) {
        throw std::runtime_error(std::string("Metal pipeline ") + [name UTF8String] + ": " + error_text(error));
    }
    return result;
}

MTLFunctionConstantValues* pipeline_constants(bool use_tables, bool use_storage) {
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&use_tables type:MTLDataTypeBool atIndex:0];
    [constants setConstantValue:&use_storage type:MTLDataTypeBool atIndex:1];
    return constants;
}

struct ForwardPipelines {
    id<MTLComputePipelineState> reduction = nil;
    id<MTLComputePipelineState> choose = nil;
    id<MTLComputePipelineState> endpoints = nil;
    id<MTLComputePipelineState> update = nil;
    id<MTLComputePipelineState> initial = nil;
    id<MTLComputePipelineState> predict = nil;
    id<MTLComputePipelineState> sample = nil;
    id<MTLComputePipelineState> storage_step = nil;
    id<MTLComputePipelineState> final_fluxes = nil;
    id<MTLComputePipelineState> save_clock = nil;
    id<MTLComputePipelineState> save_state = nil;
    id<MTLComputePipelineState> save_storage = nil;
};

struct CachedLibrary {
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> choose = nil;
    id<MTLComputePipelineState> save_clock = nil;
    id<MTLComputePipelineState> save_state = nil;
    id<MTLComputePipelineState> save_storage = nil;
    struct Specialized {
        id<MTLComputePipelineState> reduction = nil;
        id<MTLComputePipelineState> initial = nil;
        id<MTLComputePipelineState> endpoints_first = nil;
        id<MTLComputePipelineState> update_first = nil;
        id<MTLComputePipelineState> endpoints_second = nil;
        id<MTLComputePipelineState> predict_second = nil;
        id<MTLComputePipelineState> update_second = nil;
        id<MTLComputePipelineState> sample_second = nil;
        id<MTLComputePipelineState> final_first = nil;
        id<MTLComputePipelineState> final_second = nil;
        id<MTLComputePipelineState> storage_step = nil;
    } specialized[4];
};

ForwardPipelines forward_pipelines(id<MTLDevice> device, const std::filesystem::path& metallib,
                                   bool second_order, bool use_tables, bool use_storage,
                                   bool need_trace) {
    static auto& mu = *new std::mutex();
    static auto& cache = *new std::unordered_map<std::string, CachedLibrary>();
    std::lock_guard<std::mutex> lock(mu);

    const std::string key = metallib.string();
    auto it = cache.find(key);
    if (it == cache.end()) {
        NSString* library_path = [NSString stringWithUTF8String:metallib.c_str()];
        if (!library_path) {
            throw std::invalid_argument("invalid Metal library path");
        }
        NSError* library_error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:library_path]
                                                     error:&library_error];
        if (!library) {
            throw std::runtime_error("could not load " + metallib.string() + ": " + error_text(library_error));
        }
        CachedLibrary entry;
        entry.library = library;
        it = cache.emplace(key, std::move(entry)).first;
    }
    auto& entry = it->second;

    MTLFunctionConstantValues* constants = nil;
    auto get_plain = [&](__strong id<MTLComputePipelineState>& slot, NSString* name) -> id<MTLComputePipelineState> {
        if (!slot) {
            slot = pipeline(device, entry.library, name);
        }
        return slot;
    };
    auto get_specialized = [&](__strong id<MTLComputePipelineState>& slot, NSString* name) -> id<MTLComputePipelineState> {
        if (!slot) {
            if (!constants) {
                constants = pipeline_constants(use_tables, use_storage);
            }
            slot = pipeline(device, entry.library, name, constants);
        }
        return slot;
    };

    auto& spec = entry.specialized[(use_tables ? 2 : 0) | (use_storage ? 1 : 0)];
    ForwardPipelines out;
    out.reduction = get_specialized(spec.reduction, @"initial_cfl");
    out.choose = get_plain(entry.choose, @"choose_step");
    out.initial = get_specialized(spec.initial, @"initial_samples");
    if (second_order) {
        out.endpoints = get_specialized(spec.endpoints_second, @"rk_series_endpoints");
        out.update = get_specialized(spec.update_second, @"rk_finish");
        out.predict = get_specialized(spec.predict_second, @"rk_predict");
        out.sample = get_specialized(spec.sample_second, @"rk_samples");
        out.final_fluxes = get_specialized(spec.final_second, @"rk_final_fluxes");
    } else {
        out.endpoints = get_specialized(spec.endpoints_first, @"endpoint_series_fluxes");
        out.update = get_specialized(spec.update_first, @"update_cells");
        out.final_fluxes = get_specialized(spec.final_first, @"final_fluxes");
    }
    if (use_storage) {
        out.storage_step = get_specialized(spec.storage_step, @"storage_step");
    }
    if (need_trace) {
        out.save_clock = get_plain(entry.save_clock, @"save_clock");
        out.save_state = get_plain(entry.save_state, @"save_state");
        if (use_storage) {
            out.save_storage = get_plain(entry.save_storage, @"save_storage");
        }
    }
    return out;
}

template<class T>
id<MTLBuffer> buffer(id<MTLDevice> device, std::size_t count, NSString* label) {
    count = std::max(std::size_t{1}, count);
    if (count > [device maxBufferLength] / sizeof(T)) {
        throw std::runtime_error(std::string("Metal buffer exceeds device limit: ") + [label UTF8String]);
    }
    id<MTLBuffer> result = [device newBufferWithLength:count * sizeof(T)
                                              options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
    if (!result) {
        throw std::runtime_error(std::string("could not allocate Metal buffer ") + [label UTF8String]);
    }
    [result setLabel:label];
    return result;
}

template<class T>
T* contents(id<MTLBuffer> buffer) {
    return static_cast<T*>([buffer contents]);
}

template<class T>
id<MTLBuffer> upload(id<MTLDevice> device, const std::vector<T>& input, NSString* label) {
    auto result = buffer<T>(device, input.size(), label);
    std::copy(input.begin(), input.end(), contents<T>(result));
    return result;
}

float as_float(double value) {
    const float result = static_cast<float>(value);
    if (!std::isfinite(result)) {
        throw std::invalid_argument("input exceeds Metal FP32 range");
    }
    return result;
}

float positive_float(double value) {
    const float result = as_float(value);
    if (!(result > 0.0f)) {
        throw std::invalid_argument("positive input is too small for Metal FP32");
    }
    return result;
}

Index as_index(std::size_t count) {
    if (count > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("Metal grid or sample count exceeds 32-bit indexing");
    }
    return static_cast<Index>(count);
}

NSUInteger threadgroup_width(id<MTLComputePipelineState> pipeline) {
    const NSUInteger wave_width = [pipeline threadExecutionWidth];
    const NSUInteger limit = std::min({NSUInteger{256}, [pipeline maxTotalThreadsPerThreadgroup],
                                         wave_width * std::min(wave_width, NSUInteger{32})});
    return limit / wave_width * wave_width;
}

NSUInteger groups_for(std::size_t count, NSUInteger width) {
    return count / width + (count % width != 0);
}

void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
              NSUInteger groups, NSUInteger width) {
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

std::vector<State<double>> read_states_as_double(id<MTLBuffer> buf, std::size_t count) {
    const auto* raw = contents<State<float>>(buf);
    std::vector<State<double>> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back({static_cast<double>(raw[i].area),
                       static_cast<double>(raw[i].discharge)});
    }
    return out;
}

void check_errors(Index errors) {
    if (errors & 8) {
        throw std::runtime_error("Metal SSPRK2 stage produced a nonfinite hydraulic state or negative area");
    }
    if (errors & 1) {
        throw std::runtime_error("Metal solver found a nonfinite hydraulic state or negative area");
    }
    if (errors & 4) {
        throw std::runtime_error("Metal solver time step did not advance the clock, or the step counter overflowed");
    }
}

} // namespace

bool metal_available() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device != nil;
    }
}

double metal_stream_triad_gbps(std::size_t n_floats) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || n_floats == 0) {
            return 0.0;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSString* src = @"#include <metal_stdlib>\n"
                         "using namespace metal;\n"
                         "kernel void triad(device float* a [[buffer(0)]],\n"
                         "                  device const float* b [[buffer(1)]],\n"
                         "                  device const float* c [[buffer(2)]],\n"
                         "                  constant uint& n [[buffer(3)]],\n"
                         "                  uint gid [[thread_position_in_grid]]) {\n"
                         "    if (gid < n) a[gid] = b[gid] + 3.0f * c[gid];\n"
                         "}\n";
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            throw std::runtime_error("Metal triad compile failed: " + error_text(err));
        }
        id<MTLComputePipelineState> pso = pipeline(device, lib, @"triad");
        id<MTLBuffer> buf_a = buffer<float>(device, n_floats, @"triad_a");
        id<MTLBuffer> buf_b = buffer<float>(device, n_floats, @"triad_b");
        id<MTLBuffer> buf_c = buffer<float>(device, n_floats, @"triad_c");
        auto* pa = contents<float>(buf_a);
        auto* pb = contents<float>(buf_b);
        auto* pc = contents<float>(buf_c);
        for (std::size_t i = 0; i < n_floats; ++i) {
            pa[i] = 0.0f;
            pb[i] = 1.0f;
            pc[i] = 2.0f;
        }
        const Index n32 = as_index(n_floats);
        const NSUInteger width = 256;
        const NSUInteger groups = groups_for(n_floats, width);
        std::vector<double> samples;
        for (int iter = 0; iter < 11; ++iter) {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_a offset:0 atIndex:0];
            [enc setBuffer:buf_b offset:0 atIndex:1];
            [enc setBuffer:buf_c offset:0 atIndex:2];
            [enc setBytes:&n32 length:sizeof(n32) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (iter >= 2) {
                const double dt = [cmd GPUEndTime] - [cmd GPUStartTime];
                if (dt > 0.0) {
                    samples.push_back((3.0 * static_cast<double>(n_floats) * sizeof(float)) / (dt * 1e9));
                }
            }
        }
        if (samples.empty()) return 0.0;
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }
}

Result solve_metal(const Case& input, const Options& options, const std::filesystem::path& metallib,
                   Scheme scheme) {
    @autoreleasepool {
        const bool second_order = scheme == Scheme::second_order;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            throw std::runtime_error("no Metal device available");
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            throw std::runtime_error("could not create Metal command queue");
        }
        const Index section_table_count = input.cell_sections.empty()
            ? Index{0}
            : as_index(input.section_tables.size());
        const bool use_tables = section_table_count != 0;
        const std::size_t storage_count = input.storage_cells.size();
        const bool use_storage = storage_count != 0;
        const Index storage_count_u32 = as_index(storage_count);
        const Index storage_link_count_u32 = as_index(input.storage_links.size());
        const auto pipes = forward_pipelines(
            device, metallib, second_order, use_tables, use_storage, options.trace != nullptr);
        const auto reduction = pipes.reduction;
        const auto choose = pipes.choose;
        const auto endpoints = pipes.endpoints;
        const auto update = pipes.update;
        const auto initial = pipes.initial;
        const auto predict = pipes.predict;
        const auto sample = pipes.sample;
        const auto storage_step_pipe = pipes.storage_step;
        const auto save_storage_pipe = pipes.save_storage;
        if (second_order && [predict threadExecutionWidth] != [update threadExecutionWidth]) {
            throw std::runtime_error("mismatched Metal SIMD width");
        }
        const NSUInteger choose_width = threadgroup_width(choose);
        const NSUInteger endpoint_width = threadgroup_width(endpoints);
        // Both reductions write one maximum per group. During the update, lane
        // zero in each SIMD group is a halo and does not advance a cell.
        const NSUInteger reduction_width = std::min(threadgroup_width(reduction), threadgroup_width(update));
        const NSUInteger max_update_width = second_order
            ? std::min({reduction_width, threadgroup_width(predict)})
            : reduction_width;
        // Keep small grids distributed across the GPU. Larger groups
        // amortize the shared face halo once enough groups are resident.
        const NSUInteger update_width = second_order && input.cells.size() < 64 * max_update_width
            ? std::min(max_update_width, 2 * [update threadExecutionWidth])
            : max_update_width;
        const NSUInteger update_payload = update_width - update_width / [update threadExecutionWidth];
        const NSUInteger initial_width = threadgroup_width(initial);
        const NSUInteger sample_width = second_order ? threadgroup_width(sample) : initial_width;
        const NSUInteger endpoint_groups = groups_for(
            input.boundaries.size() + input.junctions.size() + input.structures.size(), endpoint_width);
        const NSUInteger update_groups = groups_for(input.cells.size(), update_payload);
        const NSUInteger initial_groups = groups_for(input.gauges.size(), initial_width);
        const NSUInteger sample_groups = groups_for(input.gauges.size(), sample_width);

        const auto times = sample_times(options);
        if (!input.gauges.empty() && times.size() > std::numeric_limits<Index>::max() / input.gauges.size()) {
            throw std::invalid_argument("too many Metal hydrograph samples");
        }
        if (use_storage && times.size() > std::numeric_limits<Index>::max() / storage_count) {
            throw std::invalid_argument("too many Metal storage samples");
        }
        const auto sample_count = times.size() * input.gauges.size();
        const auto storage_sample_count = times.size() * storage_count;
        const auto interval_count = as_index(times.size() - 1);

        std::vector<Index> source_bits((input.cells.size() + 31) / 32, 0);
        std::vector<SourceSpan> source_spans(input.sources.empty() ? 1 : input.cells.size(), {0, 0, 0});
        std::vector<LateralSource<float>> sorted_sources(input.sources.size());
        Index active_source_cells = 0;
        if (!input.sources.empty()) {
            for (const auto& src : input.sources) {
                source_spans[src.cell].count += 1;
                source_bits[src.cell >> 5] |= (1u << (src.cell & 31u));
            }
            Index offset = 0;
            for (std::size_t c = 0; c < input.cells.size(); ++c) {
                if (source_spans[c].count != 0) {
                    source_spans[c].first = offset;
                    source_spans[c].volume_slot = active_source_cells++;
                    offset += source_spans[c].count;
                    source_spans[c].count = 0;
                }
            }
        }

        id<MTLBuffer> buffers[buffer_count]{};
        buffers[cell_slot] = buffer<Cell<float>>(device, input.cells.size(), @"Cell geometry");
        buffers[link_slot] = upload(device, input.links, @"Cell connectivity");
        buffers[port_slot] = upload(device, input.ports, @"Reach endpoints");
        buffers[boundary_slot] = buffer<Boundary<float>>(device, input.boundaries.size(), @"Boundary forcing");
        buffers[boundary_sample_slot] = buffer<BoundarySample<float>>(
            device, input.boundary_samples.size(), @"Boundary time series");
        buffers[junction_slot] = upload(device, input.junctions, @"Junctions");
        buffers[structure_slot] = buffer<Structure<float>>(device, input.structures.size(), @"Hydraulic structures");
        buffers[cell_section_slot] = buffer<CellSection<float>>(device, input.cell_sections.size(), @"Cell sections");
        buffers[section_table_slot] = buffer<SectionTableHeader<float>>(
            device, input.section_tables.size(), @"Section tables");
        buffers[section_bin_slot] = buffer<SectionBin<float>>(device, input.section_bins.size(), @"Section bins");
        buffers[state_in_slot] = buffer<State<float>>(device, input.cells.size(), @"State A");
        buffers[state_out_slot] = buffer<State<float>>(device, input.cells.size(), @"State B");
        buffers[flux_slot] = buffer<PortFlux<float>>(device, input.ports.size(), @"Endpoint fluxes");
        buffers[options_slot] = buffer<DeviceOptions>(device, 1, @"Solver options");
        buffers[clock_slot] = buffer<Clock>(device, 1, @"Clock");
        buffers[partial_slot] = buffer<float>(device, update_groups, @"CFL partial maxima");
        buffers[interval_slot] = buffer<Interval>(device, interval_count, @"Output intervals");
        const std::size_t volume_count = input.boundaries.size() + active_source_cells + (use_storage ? 1 : 0);
        const Index storage_vol_index = as_index(input.boundaries.size() + active_source_cells);
        buffers[volume_slot] = buffer<Volume>(device, volume_count, @"Boundary volumes");
        std::vector<DeviceGauge> gauges;
        gauges.reserve(input.gauges.size());
        for (std::size_t i = 0; i < input.gauges.size(); ++i) {
            gauges.push_back({input.gauges[i], static_cast<float>(input.gauge_positions[i])});
        }
        buffers[gauge_slot] = upload(device, gauges, @"Gauge locations");
        buffers[final_flux_slot] = buffer<float>(device, input.cells.size(), @"Final face fluxes");
        buffers[sample_slot] = buffer<DeviceSample>(device, sample_count, @"Hydrograph samples");
        buffers[error_slot] = buffer<Index>(device, 1, @"Solver errors");
        buffers[area_err_in_slot] = buffer<float>(device, input.cells.size(), @"Area error A");
        buffers[area_err_out_slot] = buffer<float>(device, input.cells.size(), @"Area error B");
        buffers[source_bits_slot] = upload(device, source_bits, @"Lateral source bitset");
        buffers[storage_lat_slot] = buffer<float>(
            device, use_storage ? input.cells.size() : 1, @"Storage lateral exchange");
        std::fill_n(contents<float>(buffers[storage_lat_slot]), use_storage ? input.cells.size() : 1, 0.0f);
        if (second_order) {
            buffers[rk_stage_slot] = buffer<State<float>>(device, input.cells.size(), @"RK predictor");
            buffers[rk_delta_area_slot] = buffer<RKCarry<float>>(device, input.cells.size(), @"RK predictor carry");
        }
        id<MTLBuffer> storage_cells_buf = nil;
        id<MTLBuffer> storage_links_buf = nil;
        id<MTLBuffer> storage_vol_buf = nil;
        id<MTLBuffer> storage_mid_buf = nil;
        id<MTLBuffer> storage_q0_buf = nil;
        id<MTLBuffer> storage_q1_buf = nil;
        id<MTLBuffer> storage_samples_buf = nil;
        if (use_storage) {
            storage_cells_buf = buffer<StorageCell<float>>(device, storage_count, @"Storage cells");
            storage_links_buf = buffer<StorageLink<float>>(device, input.storage_links.size(), @"Storage links");
            storage_vol_buf = buffer<float>(device, storage_count, @"Storage volumes");
            storage_mid_buf = buffer<float>(device, storage_count, @"Storage RK mid volumes");
            storage_q0_buf = buffer<float>(device, storage_count, @"Storage net flows phase 0");
            storage_q1_buf = buffer<float>(device, storage_count, @"Storage net flows phase 1");
            storage_samples_buf = buffer<DeviceStorageSample>(device, storage_sample_count, @"Storage samples");
        }

        auto* cells = contents<Cell<float>>(buffers[cell_slot]);
        auto* states = contents<State<float>>(buffers[state_in_slot]);
        auto* area_errs_in = contents<float>(buffers[area_err_in_slot]);
        auto* area_errs_out = contents<float>(buffers[area_err_out_slot]);
        for (std::size_t i = 0; i < input.cells.size(); ++i) {
            const auto cell = input.cells[i];
            const auto state = input.initial[i];
            cells[i] = {as_float(cell.bed), positive_float(cell.width), as_float(cell.side_slope),
                        positive_float(cell.dx), as_float(cell.manning), positive_float(cell.cfl_dx),
                        as_float(cell.storage_depth), as_float(cell.storage_slope)};
            const float a0 = as_float(state.area);
            states[i] = {a0, as_float(state.discharge)};
            area_errs_in[i] = static_cast<float>(static_cast<double>(a0) - state.area);
            area_errs_out[i] = 0.0f;
        }
        auto* boundaries = contents<Boundary<float>>(buffers[boundary_slot]);
        auto* boundary_samples = contents<BoundarySample<float>>(buffers[boundary_sample_slot]);
        for (std::size_t i = 0; i < input.boundary_samples.size(); ++i) {
            const auto sample = input.boundary_samples[i];
            boundary_samples[i] = {as_float(sample.time), as_float(sample.value)};
        }
        auto* volumes = contents<Volume>(buffers[volume_slot]);
        for (std::size_t i = 0; i < volume_count; ++i) {
            volumes[i] = {};
        }
        for (std::size_t i = 0; i < input.boundaries.size(); ++i) {
            const auto boundary = input.boundaries[i];
            boundaries[i] = {boundary.port, boundary.kind, as_float(boundary.base), as_float(boundary.amplitude),
                             as_float(boundary.start), as_float(boundary.duration),
                             boundary.first_sample, boundary.sample_count};
            for (Index j = 1; j < boundary.sample_count; ++j) {
                const Index index = boundary.first_sample + j;
                if (!(boundary_samples[index].time > boundary_samples[index - 1].time)) {
                    throw std::invalid_argument("boundary series times are indistinguishable in Metal FP32");
                }
            }
        }
        for (const auto& src : input.sources) {
            auto& span = source_spans[src.cell];
            sorted_sources[span.first + span.count] = {
                src.cell, src.reserved, as_float(src.base), as_float(src.amplitude),
                as_float(src.start), as_float(src.duration), as_float(src.scale),
                src.first_sample, src.sample_count
            };
            span.count += 1;
            for (Index j = 1; j < src.sample_count; ++j) {
                const Index index = src.first_sample + j;
                if (!(boundary_samples[index].time > boundary_samples[index - 1].time)) {
                    throw std::invalid_argument("lateral source series times are indistinguishable in Metal FP32");
                }
            }
        }
        buffers[source_span_slot] = upload(device, source_spans, @"Lateral source spans");
        buffers[source_slot] = upload(device, sorted_sources, @"Lateral sources");
        auto* structures = contents<Structure<float>>(buffers[structure_slot]);
        for (std::size_t i = 0; i < input.structures.size(); ++i) {
            const auto& st = input.structures[i];
            structures[i] = {{st.ports[0], st.ports[1]}, st.kind, st.first_sample, st.sample_count,
                             st.sensor_cell, st.rtc_first_sample, st.rtc_sample_count, st.flags,
                             st.group_count, as_float(st.crest), positive_float(st.width),
                             positive_float(st.discharge_coeff), as_float(st.base),
                             as_float(st.amplitude), as_float(st.start), as_float(st.duration),
                             as_float(st.aux0), as_float(st.aux1), as_float(st.aux2),
                             as_float(st.aux3), as_float(st.aux4)};
            for (Index j = 1; j < st.sample_count; ++j) {
                const Index index = st.first_sample + j;
                if (!(boundary_samples[index].time > boundary_samples[index - 1].time)) {
                    throw std::invalid_argument("structure opening series times are indistinguishable in Metal FP32");
                }
            }
            for (Index j = 1; j < st.rtc_sample_count; ++j) {
                const Index index = st.rtc_first_sample + j;
                if (!(boundary_samples[index].time > boundary_samples[index - 1].time)) {
                    throw std::invalid_argument("structure RTC sensor stages are indistinguishable in Metal FP32");
                }
            }
        }
        if (use_storage) {
            auto* storage_cells = contents<StorageCell<float>>(storage_cells_buf);
            auto* storage_vol = contents<float>(storage_vol_buf);
            auto* storage_mid = contents<float>(storage_mid_buf);
            auto* storage_q0 = contents<float>(storage_q0_buf);
            auto* storage_q1 = contents<float>(storage_q1_buf);
            auto* storage_samples_raw = contents<DeviceStorageSample>(storage_samples_buf);
            for (std::size_t i = 0; i < storage_count; ++i) {
                const auto& sc = input.storage_cells[i];
                for (Index j = 1; j < sc.sample_count; ++j) {
                    const Index index = sc.first_sample + j;
                    if (!(boundary_samples[index].time > boundary_samples[index - 1].time) ||
                        !(boundary_samples[index].value > boundary_samples[index - 1].value)) {
                        throw std::invalid_argument(
                            "storage cell elevation-volume knots are indistinguishable in Metal FP32");
                    }
                }
                const float v0 = as_float(sc.initial_volume);
                storage_cells[i] = {sc.first_sample, sc.sample_count, v0, as_float(sc.rainfall)};
                storage_vol[i] = v0;
                storage_mid[i] = v0;
                storage_q0[i] = 0.0f;
                storage_q1[i] = 0.0f;
                const auto sh = storage_stage_and_area<float>(
                    sc.first_sample, sc.sample_count, v0, boundary_samples);
                storage_samples_raw[i] = {sh.stage, v0};
            }
            auto* storage_links = contents<StorageLink<float>>(storage_links_buf);
            if (input.storage_links.empty()) {
                storage_links[0] = {};
            } else {
                for (std::size_t i = 0; i < input.storage_links.size(); ++i) {
                    const auto& sl = input.storage_links[i];
                    const float width_f = sl.law == storage_law_breach
                        ? as_float(sl.width)
                        : positive_float(sl.width);
                    const float aux0_f = (sl.law == storage_law_orifice || sl.law == storage_law_culvert)
                        ? positive_float(sl.aux0)
                        : as_float(sl.aux0);
                    storage_links[i] = {
                        sl.mode, sl.law, sl.source_idx, sl.target_idx, sl.src_deg, sl.tgt_deg,
                        as_float(sl.crest), width_f, positive_float(sl.discharge_coeff),
                        aux0_f, as_float(sl.aux1), as_float(sl.aux2), as_float(sl.aux3)
                    };
                }
            }
        }
        const StorageOptions storage_opts{
            storage_count_u32, storage_link_count_u32,
            second_order ? Index{1} : Index{0}, storage_vol_index
        };
        auto* cell_sections = contents<CellSection<float>>(buffers[cell_section_slot]);
        if (input.cell_sections.empty()) {
            cell_sections[0] = {invalid_section, 0, 0.0f, 0.0f, 0.0f};
        } else {
            for (std::size_t i = 0; i < input.cell_sections.size(); ++i) {
                const auto& cs = input.cell_sections[i];
                cell_sections[i] = {cs.table_id, cs.reserved, as_float(cs.n_left),
                                    as_float(cs.n_main), as_float(cs.n_right)};
            }
        }
        auto* section_tables = contents<SectionTableHeader<float>>(buffers[section_table_slot]);
        if (input.section_tables.empty()) {
            section_tables[0] = {0, 0, 0.0f, 0.0f};
        } else {
            for (std::size_t i = 0; i < input.section_tables.size(); ++i) {
                const auto& hdr = input.section_tables[i];
                section_tables[i] = {hdr.bin_offset, hdr.bin_count,
                                     positive_float(hdr.dh), positive_float(hdr.inv_dh)};
            }
        }
        auto* section_bins = contents<SectionBin<float>>(buffers[section_bin_slot]);
        if (input.section_bins.empty()) {
            section_bins[0] = {};
        } else {
            for (std::size_t i = 0; i < input.section_bins.size(); ++i) {
                const auto& b = input.section_bins[i];
                section_bins[i] = {as_float(b.area), as_float(b.top_width), as_float(b.i1_over_g),
                                   as_float(b.a_left), as_float(b.a_right),
                                   as_float(b.k0_left), as_float(b.k0_main), as_float(b.k0_right)};
            }
        }
        auto* intervals = contents<Interval>(buffers[interval_slot]);
        for (Index i = 0; i < interval_count; ++i) {
            intervals[i] = {as_float(times[i]), positive_float(times[i + 1] - times[i])};
        }
        const float cfl = positive_float(options.cfl);
        *contents<DeviceOptions>(buffers[options_slot]) = {
            second_order ? std::min(cfl, float(second_order_cfl(input))) : cfl, positive_float(options.max_step), as_index(input.cells.size()),
            as_index(input.boundaries.size()), as_index(input.junctions.size()), as_index(input.gauges.size()),
            interval_count, as_index(update_groups), as_index(input.sources.size()),
            as_index(input.structures.size()), section_table_count
        };
        auto* clock = contents<Clock>(buffers[clock_slot]);
        auto* errors = contents<Index>(buffers[error_slot]);
        *clock = {};
        *errors = 0;

        Result result;
        result.device = [[device name] UTF8String];
        if (second_order) {
            result.device += " (MUSCL SSPRK2)";
        }
        auto* trace = options.trace;
        const auto save = pipes.save_clock;
        const auto snapshot = pipes.save_state;
        const auto bytes = 3 * input.cells.size() * sizeof(float);
        const unsigned windows = bytes <= (8u << 20) ? 4 : 1;
        id<MTLBuffer> clocks = nil;
        id<MTLBuffer> storage_page = nil;
        if (trace) {
            trace->compensated = true;
            clocks = buffer<Clock>(device, windows * Trajectory::window, @"Step clocks");
            if (use_storage) {
                storage_page = buffer<float>(device, windows * storage_count, @"Storage checkpoints");
            }
        }
        const NSUInteger storage_max_width = use_storage
            ? std::min<NSUInteger>(256, threadgroup_width(storage_step_pipe))
            : 1;
        const NSUInteger storage_items = std::max<NSUInteger>(storage_count, input.storage_links.size());
        const NSUInteger storage_width = (storage_items <= 32)
            ? std::min<NSUInteger>(32, storage_max_width)
            : storage_max_width;
        auto dispatch_storage = [&](id<MTLComputeCommandEncoder> enc) {
            static constexpr Index kStorageSlots[8] = {
                link_slot, port_slot, boundary_slot, junction_slot,
                flux_slot, partial_slot, interval_slot, gauge_slot
            };
            [enc setBuffer:storage_cells_buf offset:0 atIndex:link_slot];
            [enc setBuffer:storage_links_buf offset:0 atIndex:port_slot];
            [enc setBuffer:storage_vol_buf offset:0 atIndex:boundary_slot];
            [enc setBuffer:storage_mid_buf offset:0 atIndex:junction_slot];
            [enc setBuffer:storage_q0_buf offset:0 atIndex:flux_slot];
            [enc setBuffer:storage_q1_buf offset:0 atIndex:partial_slot];
            [enc setBuffer:storage_samples_buf offset:0 atIndex:interval_slot];
            [enc setBytes:&storage_opts length:sizeof(storage_opts) atIndex:gauge_slot];
            dispatch(enc, storage_step_pipe, 1, storage_width);
            for (Index slot : kStorageSlots) {
                [enc setBuffer:buffers[slot] offset:0 atIndex:slot];
            }
        };
        const unsigned default_steps = trace ? Trajectory::window : options.batch_steps != 0
            ? options.batch_steps
            : static_cast<unsigned>(std::clamp<std::size_t>(
                  2'000'000 / std::max<std::size_t>(1, input.cells.size()), 64, 512));
        while (clock->interval < interval_count) {
            @autoreleasepool {
                id<MTLCommandBuffer> commands = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                if (!commands || !encoder) {
                    throw std::runtime_error("could not encode Metal command batch");
                }
                for (Index slot = 0; slot < buffer_count; ++slot) {
                    if (buffers[slot]) {
                        [encoder setBuffer:buffers[slot] offset:0 atIndex:slot];
                    }
                }
                const auto previous_steps = clock->steps;
                const bool resident = trace && trace->snapshots.size()+windows <= Trajectory::effective_budget()/bytes;
                const auto batch_steps = resident ? windows*Trajectory::window : default_steps;
                id<MTLBuffer> page = nil;
                if (resident) {
                    page = buffer<float>(device,windows*3*input.cells.size(),@"Checkpoints");
                } else if (trace) {
                    trace->checkpoints.emplace_back(read_states_as_double(buffers[state_in_slot], input.cells.size()));
                    const auto* err = contents<float>(buffers[area_err_in_slot]);
                    trace->errors.emplace_back(err, err + input.cells.size());
                }
                if (previous_steps == 0) {
                    dispatch(encoder, reduction, update_groups, update_width);
                    if (initial_groups != 0) {
                        dispatch(encoder, initial, initial_groups, initial_width);
                    }
                }
                for (unsigned step = 0; step < batch_steps; ++step) {
                    const bool alternate = (previous_steps ^ step) & 1;
                    id<MTLBuffer> in_buf = buffers[alternate ? state_out_slot : state_in_slot];
                    id<MTLBuffer> out_buf = buffers[alternate ? state_in_slot : state_out_slot];
                    [encoder setBuffer:in_buf offset:0 atIndex:state_in_slot];
                    [encoder setBuffer:out_buf offset:0 atIndex:state_out_slot];
                    [encoder setBuffer:buffers[alternate ? area_err_out_slot : area_err_in_slot]
                                offset:0 atIndex:area_err_in_slot];
                    [encoder setBuffer:buffers[alternate ? area_err_in_slot : area_err_out_slot]
                                offset:0 atIndex:area_err_out_slot];
                    if (resident && step % Trajectory::window == 0) {
                        [encoder setBuffer:page offset:(step/Trajectory::window)*bytes atIndex:rk_phase_slot];
                        dispatch(encoder,snapshot,groups_for(input.cells.size(),128),128);
                    }
                    if (trace && use_storage && step % Trajectory::window == 0) {
                        [encoder setBuffer:storage_vol_buf offset:0 atIndex:boundary_slot];
                        [encoder setBuffer:storage_page
                                    offset:(step / Trajectory::window) * storage_count * sizeof(float)
                                   atIndex:rk_phase_slot];
                        [encoder setBytes:&storage_count_u32 length:sizeof(storage_count_u32) atIndex:gauge_slot];
                        dispatch(encoder, save_storage_pipe, groups_for(storage_count, 128), 128);
                        [encoder setBuffer:buffers[boundary_slot] offset:0 atIndex:boundary_slot];
                        [encoder setBuffer:buffers[gauge_slot] offset:0 atIndex:gauge_slot];
                    }
                    // The previous update supplied the CFL partials for this step.
                    dispatch(encoder, choose, 1, choose_width);
                    if (trace) {
                        [encoder setBuffer:clocks offset:step * sizeof(Clock) atIndex:rk_phase_slot];
                        dispatch(encoder, save, 1, 1);
                    }
                    if (second_order) {
                        if (endpoint_groups != 0 || use_storage) {
                            const Index phase = 0;
                            [encoder setBytes:&phase length:sizeof(phase) atIndex:rk_phase_slot];
                            if (endpoint_groups != 0) {
                                dispatch(encoder, endpoints, endpoint_groups, endpoint_width);
                            }
                            if (use_storage) {
                                dispatch_storage(encoder);
                            }
                        }
                        dispatch(encoder, predict, update_groups, update_width);
                        if (endpoint_groups != 0 || use_storage) {
                            [encoder setBuffer:buffers[rk_stage_slot] offset:0 atIndex:state_in_slot];
                            const Index phase = 1;
                            [encoder setBytes:&phase length:sizeof(phase) atIndex:rk_phase_slot];
                            if (endpoint_groups != 0) {
                                dispatch(encoder, endpoints, endpoint_groups, endpoint_width);
                            }
                            if (use_storage) {
                                dispatch_storage(encoder);
                            }
                            [encoder setBuffer:in_buf offset:0 atIndex:state_in_slot];
                        }
                        dispatch(encoder, update, update_groups, update_width);
                        if (sample_groups != 0) {
                            dispatch(encoder, sample, sample_groups, sample_width);
                        }
                    } else {
                        if (endpoint_groups != 0) {
                            dispatch(encoder, endpoints, endpoint_groups, endpoint_width);
                        }
                        if (use_storage) {
                            const Index phase = 0;
                            [encoder setBytes:&phase length:sizeof(phase) atIndex:rk_phase_slot];
                            dispatch_storage(encoder);
                        }
                        dispatch(encoder, update, update_groups, update_width);
                    }
                }
                [encoder endEncoding];
                [commands commit];
                [commands waitUntilCompleted];
                if ([commands status] != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error("Metal command batch failed: " + error_text([commands error]));
                }
                result.gpu_seconds += [commands GPUEndTime] - [commands GPUStartTime];
                if (*errors & 2) {
                    const Index failing_step = clock->steps > 0 ? clock->steps - 1 : 0;
                    id<MTLBuffer> active_in = buffers[(failing_step & 1) ? state_out_slot : state_in_slot];
                    const double t0 = static_cast<double>(clock->forcing_time);
                    std::string detail = describe_flux_failure(
                        input, read_states_as_double(active_in, input.cells.size()), t0);
                    if (second_order &&
                        detail.find("no failing boundary or junction port") != std::string::npos) {
                        detail = describe_flux_failure(
                            input, read_states_as_double(buffers[rk_stage_slot], input.cells.size()),
                            t0 + static_cast<double>(clock->dt));
                    }
                    throw std::runtime_error(
                        "Metal solver found an unsupported or nonfinite boundary or junction flux (" +
                        detail + ")");
                }
                check_errors(*errors);
                if (trace) {
                    if (resident) {
                        std::shared_ptr<void> owner((__bridge_retained void*)page, [](void* ptr) {
                            CFRelease(ptr);
                        });
                        for (unsigned j=0; j<clock->steps-previous_steps; j+=Trajectory::window)
                            trace->snapshots.push_back({owner,(j/Trajectory::window)*bytes});
                    }
                    if (use_storage) {
                        const auto* raw_storage = contents<float>(storage_page);
                        for (unsigned j = 0; j < clock->steps - previous_steps; j += Trajectory::window) {
                            const float* src = raw_storage + (j / Trajectory::window) * storage_count;
                            trace->storage_checkpoints.emplace_back(src, src + storage_count);
                        }
                    }
                    const auto* recorded = contents<Clock>(clocks);
                    for (unsigned j = 0; j < clock->steps - previous_steps; ++j) {
                        const auto& q = recorded[j];
                        trace->steps.push_back({q.forcing_time, q.dt, q.write_sample ? q.interval : 0});
                    }
                }
                if (clock->interval < interval_count && clock->steps == previous_steps) {
                    throw std::runtime_error("Metal command batch did not advance the simulation");
                }
            }
        }
        result.steps = clock->steps;
        // The fluxes of the final state give the last sample's gauge discharges and each cell's
        // face-mean flux. The pass's clock names the last sample and has no time to advance.
        @autoreleasepool {
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            if (!commands || !encoder) {
                throw std::runtime_error("could not encode the Metal final flux pass");
            }
            for (Index slot = 0; slot < buffer_count; ++slot) {
                if (buffers[slot]) {
                    [encoder setBuffer:buffers[slot] offset:0 atIndex:slot];
                }
            }
            id<MTLBuffer> final_state = buffers[(result.steps & 1) ? state_out_slot : state_in_slot];
            [encoder setBuffer:final_state offset:0 atIndex:state_in_slot];
            id<MTLBuffer> final_clock = buffer<Clock>(device, 1, @"Final clock");
            *contents<Clock>(final_clock) = {0.0f, 0.0f, as_float(times.back()), interval_count, 0,
                                             clock->steps, interval_count};
            [encoder setBuffer:final_clock offset:0 atIndex:clock_slot];
            if (endpoint_groups != 0) {
                const Index phase = 0;
                [encoder setBytes:&phase length:sizeof(phase) atIndex:rk_phase_slot];
                dispatch(encoder, endpoints, endpoint_groups, endpoint_width);
            }
            const NSUInteger final_width = threadgroup_width(pipes.final_fluxes);
            dispatch(encoder, pipes.final_fluxes, groups_for(input.cells.size(), final_width), final_width);
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            if ([commands status] != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("Metal final flux pass failed: " + error_text([commands error]));
            }
            result.gpu_seconds += [commands GPUEndTime] - [commands GPUStartTime];
            if (*errors & 2) {
                throw std::runtime_error(
                    "Metal solver found an unsupported or nonfinite boundary or junction flux (" +
                    describe_flux_failure(input, read_states_as_double(final_state, input.cells.size()),
                                          times.back()) + ")");
            }
        }
        const auto* final_flux = contents<float>(buffers[final_flux_slot]);
        result.final_flux.reserve(input.cells.size());
        for (std::size_t i = 0; i < input.cells.size(); ++i) {
            if (!std::isfinite(final_flux[i])) {
                throw std::runtime_error("Metal solver generated a nonfinite final face flux");
            }
            result.final_flux.push_back(final_flux[i]);
        }
        for (std::size_t i = 0; i < volume_count; ++i) {
            const auto volume = volumes[i];
            if (!std::isfinite(volume.net) || !std::isfinite(volume.gross)) {
                throw std::runtime_error("Metal boundary volume exceeds FP32 range");
            }
            result.boundary_volume += static_cast<double>(volume.net) - volume.net_error;
            result.gross_boundary_volume += static_cast<double>(volume.gross) - volume.gross_error;
        }
        const auto* samples = contents<DeviceSample>(buffers[sample_slot]);
        result.samples.reserve(sample_count);
        for (std::size_t i = 0; i < sample_count; ++i) {
            const auto sample = samples[i];
            if (!std::isfinite(sample.stage) || !std::isfinite(sample.discharge)) {
                throw std::runtime_error("Metal solver generated a nonfinite hydrograph sample");
            }
            result.samples.push_back({sample.stage, sample.discharge});
        }
        const auto* final = contents<State<float>>(buffers[(result.steps & 1) ? state_out_slot : state_in_slot]);
        const auto* final_err = contents<float>(buffers[(result.steps & 1) ? area_err_out_slot : area_err_in_slot]);
        result.final.reserve(input.cells.size());
        for (std::size_t i = 0; i < input.cells.size(); ++i) {
            if (!std::isfinite(final_err[i])) {
                throw std::runtime_error("Metal solver generated a nonfinite area compensation");
            }
            const double area = std::max(0.0, static_cast<double>(final[i].area) - final_err[i]);
            result.final.push_back({area, final[i].discharge});
        }
        if (use_storage) {
            const auto* s_samples = contents<DeviceStorageSample>(storage_samples_buf);
            result.storage_samples.reserve(storage_sample_count);
            for (std::size_t i = 0; i < storage_sample_count; ++i) {
                const auto s = s_samples[i];
                if (!std::isfinite(s.stage) || !std::isfinite(s.volume)) {
                    throw std::runtime_error("Metal solver generated a nonfinite storage sample");
                }
                result.storage_samples.push_back({s.stage, s.volume});
            }
            const auto* s_final = contents<float>(storage_vol_buf);
            result.storage_final.reserve(storage_count);
            for (std::size_t i = 0; i < storage_count; ++i) {
                if (!std::isfinite(s_final[i])) {
                    throw std::runtime_error("Metal solver generated a nonfinite final storage volume");
                }
                result.storage_final.push_back(s_final[i]);
            }
        }
        return result;
    }
}

} // namespace venant

#include "venant/device_record.hpp"

namespace venant {
void reverse_metal(const Trajectory& tr, Adjoint& g, const double* stage, const double* discharge,
                   const double* storage_stage, const double* storage_volume) {
    @autoreleasepool {
        reverse::Record<float> r(tr,g,stage,discharge,storage_stage,storage_volume);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError* error = nil;
        auto path = [NSString stringWithUTF8String:tr.library.c_str()];
        if (!path || [path length] == 0) {
            throw std::runtime_error("Metal pullback setup failed: invalid metallib path");
        }
        auto library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        if (!library || !queue) throw std::runtime_error("Metal pullback setup failed: "+error_text(error));
        id<MTLComputePipelineState> pipes[] = {
            pipeline(device,library,@"va_prepare"), pipeline(device,library,@"va_evolve"),
            pipeline(device,library,@"va_inject"), pipeline(device,library,@"va_update"),
            pipeline(device,library,@"va_faces"), pipeline(device,library,@"va_recon"),
            pipeline(device,library,@"va_rtc"), pipeline(device,library,@"va_time"),
            pipeline(device,library,@"va_storage_fwd"), pipeline(device,library,@"va_storage_obs"),
            pipeline(device,library,@"va_storage_bar")};
        auto nodes = upload(device,r.nodes,@"Pullback nodes");
        // A window of steps, its end state, and the end state of the zero-length tick.
        auto frames = buffer<reverse::Frame<float>>(device,r.nodes.size()*(Trajectory::window+2),@"Replay");
        auto loads = upload(device,r.loads,@"Forcing");
        auto time = upload(device,r.events,@"Clock adjoints");
        auto rsamples = upload(device,r.rating_samples,@"Rating samples");
        auto structs = upload(device,r.structs,@"Structure adjoints");
        auto sec_tables = upload(device,r.section_tables,@"Section tables");
        if (r.section_tables.empty()) *contents<SectionTableHeader<float>>(sec_tables) = {0, 0, 0.0f, 0.0f};
        auto sec_bins = upload(device,r.section_bins,@"Section bins");
        if (r.section_bins.empty()) *contents<SectionBin<float>>(sec_bins) = {};
        auto snodes = upload(device,r.storage_nodes,@"Storage adjoint nodes");
        if (r.storage_nodes.empty()) *contents<reverse::StorageNode<float>>(snodes) = {};
        auto sframes = buffer<reverse::StorageFrame<float>>(
            device,std::max<std::size_t>(1,r.storage_nodes.size())*(Trajectory::window+2),@"Storage replay");
        if (r.storage_nodes.empty()) *contents<reverse::StorageFrame<float>>(sframes) = {};
        auto slinks = upload(device,r.storage_links,@"Storage link adjoints");
        if (r.storage_links.empty()) *contents<reverse::StorageLinkNode<float>>(slinks) = {};
        auto sobs = upload(device,r.storage_obs,@"Storage observations");
        if (r.storage_obs.empty()) *contents<reverse::StorageObs<float>>(sobs) = {};
        id<MTLBuffer> buffers[] = {nodes,frames,upload(device,r.ends,@"Ports"),loads,
                                   upload(device,r.ticks,@"Steps"),upload(device,r.obs,@"Observations"),
                                   time,rsamples,structs};
        auto restore = pipeline(device,library,@"restore_state");
        NSMutableArray<id<MTLCommandBuffer>>* pending = [NSMutableArray array];
        auto drain = [&] {
            [pending.lastObject waitUntilCompleted];
            for (id<MTLCommandBuffer> batch in pending)
                if ([batch status] != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error("Metal pullback failed: "+error_text([batch error]));
            [pending removeAllObjects];
        };
        id<MTLCommandBuffer> commands;
        id<MTLComputeCommandEncoder> enc;
        r.execute([&](const Trajectory::Snapshot* checkpoint) {
            if (!checkpoint)
                std::copy(r.initial.begin(),r.initial.end(),contents<reverse::Frame<float>>(frames));
            if (r.p.storage_count)
                std::copy(r.storage_initial.begin(),r.storage_initial.end(),contents<reverse::StorageFrame<float>>(sframes));
            commands = [queue commandBuffer];
            enc = [commands computeCommandEncoder];
            if (!enc) throw std::runtime_error("failed to encode Metal reverse step");
            for (unsigned i=0; i<9; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:1+i];
            [enc setBuffer:sec_tables offset:0 atIndex:11];
            [enc setBuffer:sec_bins offset:0 atIndex:12];
            [enc setBuffer:snodes offset:0 atIndex:13];
            [enc setBuffer:sframes offset:0 atIndex:14];
            [enc setBuffer:slinks offset:0 atIndex:15];
            [enc setBuffer:sobs offset:0 atIndex:16];
            if (checkpoint) {
                [enc setBytes:&r.p length:sizeof(r.p) atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)checkpoint->page.get() offset:checkpoint->offset atIndex:10];
                dispatch(enc,restore,groups_for(r.p.n,128),128);
            }
        }, [&](reverse::Pass pass, Index count) {
            [enc setBytes:&r.p length:sizeof(r.p) atIndex:0];
            dispatch(enc,pipes[pass],groups_for(count,reverse::group),reverse::group);
        }, [&](bool paged) {
            [enc endEncoding];
            [commands commit];
            [pending addObject:commands];
            if (paged || r.p.storage_count > 0 || pending.count >= 32) drain();
        });
        drain();
        std::copy_n(contents<reverse::Node<float>>(nodes),r.nodes.size(),r.nodes.data());
        std::copy_n(contents<reverse::Load<float>>(loads),r.loads.size(),r.loads.data());
        if (!r.structs.empty())
            std::copy_n(contents<reverse::StructNode<float>>(structs),r.structs.size(),r.structs.data());
        if (!r.storage_nodes.empty())
            std::copy_n(contents<reverse::StorageNode<float>>(snodes),r.storage_nodes.size(),r.storage_nodes.data());
        if (!r.storage_links.empty())
            std::copy_n(contents<reverse::StorageLinkNode<float>>(slinks),r.storage_links.size(),r.storage_links.data());
        r.collect(g);
    }
}
} // namespace venant
