#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VenantCell {
    double bed;
    double width;
    double side_slope;
    double dx;
    double manning;
    double cfl_dx;
    double storage_depth;
    double storage_slope;
} VenantCell;

typedef struct VenantState {
    double area;
    double discharge;
} VenantState;

typedef struct VenantLinks {
    uint32_t left;
    uint32_t right;
} VenantLinks;

typedef struct VenantPort {
    uint32_t cell;
    uint32_t end;
} VenantPort;

typedef struct VenantJunction {
    uint32_t ports[3];
} VenantJunction;

typedef struct VenantBoundary {
    uint32_t port;
    uint32_t kind;
    double base;
    double amplitude;
    double start;
    double duration;
    uint32_t first_sample;
    uint32_t sample_count;
} VenantBoundary;

typedef struct VenantBoundarySample {
    double time;
    double value;
} VenantBoundarySample;

typedef struct VenantLateralSource {
    uint32_t cell;
    uint32_t reserved;
    double base;
    double amplitude;
    double start;
    double duration;
    double scale;
    uint32_t first_sample;
    uint32_t sample_count;
} VenantLateralSource;

typedef struct VenantStructure {
    uint32_t ports[2];
    uint32_t kind;
    uint32_t first_sample;
    uint32_t sample_count;
    uint32_t sensor_cell;
    uint32_t rtc_first_sample;
    uint32_t rtc_sample_count;
    uint32_t flags;
    uint32_t group_count;
    double crest;
    double width;
    double discharge_coeff;
    double base;
    double amplitude;
    double start;
    double duration;
    double aux0;
    double aux1;
    double aux2;
    double aux3;
    double aux4;
} VenantStructure;

typedef struct VenantStructureGrad {
    double crest;
    double width;
    double discharge_coeff;
    double base;
} VenantStructureGrad;

typedef struct VenantCellSection {
    uint32_t table_id;
    uint32_t reserved;
    double n_left;
    double n_main;
    double n_right;
} VenantCellSection;

typedef struct VenantSectionTable {
    uint32_t bin_offset;
    uint32_t bin_count;
    double dh;
    double inv_dh;
} VenantSectionTable;

typedef struct VenantSectionBin {
    double area;
    double top_width;
    double i1_over_g;
    double a_left;
    double a_right;
    double k0_left;
    double k0_main;
    double k0_right;
} VenantSectionBin;

typedef struct VenantSectionGrad {
    double n_left;
    double n_main;
    double n_right;
} VenantSectionGrad;

typedef struct VenantStorageCell {
    uint32_t first_sample;
    uint32_t sample_count;
    double initial_volume;
    double rainfall;
} VenantStorageCell;

typedef struct VenantStorageLink {
    uint32_t mode;
    uint32_t law;
    uint32_t source_idx;
    uint32_t target_idx;
    uint32_t src_deg;
    uint32_t tgt_deg;
    double crest;
    double width;
    double discharge_coeff;
    double aux0;
    double aux1;
    double aux2;
    double aux3;
} VenantStorageLink;

typedef struct VenantStorageSample {
    double stage;
    double volume;
} VenantStorageSample;

typedef struct VenantStorageLinkGrad {
    double crest;
    double width;
    double discharge_coeff;
} VenantStorageLinkGrad;

typedef struct VenantSample {
    double stage;
    double discharge;
} VenantSample;

typedef struct VenantCaseView {
    const VenantCell* cells;
    size_t cell_count;
    const VenantState* initial;
    size_t initial_count;
    const VenantLinks* links;
    size_t link_count;
    const VenantPort* ports;
    size_t port_count;
    const VenantJunction* junctions;
    size_t junction_count;
    const VenantBoundary* boundaries;
    size_t boundary_count;
    const uint32_t* gauges;
    size_t gauge_count;
    // Each gauge's position in its cell, from 0 at the left face to 1 at the right face.
    const double* gauge_positions;
    size_t gauge_position_count;
    const VenantBoundarySample* boundary_samples;
    size_t boundary_sample_count;
    const VenantLateralSource* sources;
    size_t source_count;
    const VenantStructure* structures;
    size_t structure_count;
    const VenantCellSection* cell_sections;
    size_t cell_section_count;
    const VenantSectionTable* section_tables;
    size_t section_table_count;
    const VenantSectionBin* section_bins;
    size_t section_bin_count;
    const VenantStorageCell* storage_cells;
    size_t storage_cell_count;
    const VenantStorageLink* storage_links;
    size_t storage_link_count;
} VenantCaseView;

enum VenantBackend {
    VENANT_BACKEND_METAL = 0,
    VENANT_BACKEND_CPU_FP64 = 1,
    VENANT_BACKEND_CPU_FP32 = 2,
    VENANT_BACKEND_CUDA = 3,
    VENANT_BACKEND_CUDA_FP64 = 4,
};

enum VenantScheme {
    VENANT_SCHEME_FIRST_ORDER = 0,
    VENANT_SCHEME_SECOND_ORDER = 1,
};

typedef struct VenantSolveOptions {
    double duration;
    double sample_interval;
    double max_step;
    double cfl;
    uint32_t cpu_threads;
    uint32_t batch_steps;
    int32_t backend;
    int32_t scheme;
    const char* metallib_path;
} VenantSolveOptions;

typedef struct VenantStats {
    uint64_t steps;
    double gpu_seconds;
    double boundary_volume;
    double gross_boundary_volume;
    char device[128];
} VenantStats;

int venant_backend_available(int32_t backend);

int venant_sample_times(double duration, double sample_interval,
                       size_t* out_count, double* out_times,
                       char* err_buf, size_t err_cap);

int venant_compute_cfl_lengths(size_t cell_count, VenantCell* cells,
                              size_t link_count, const VenantLinks* links,
                              size_t port_count, const VenantPort* ports,
                              size_t junction_count, const VenantJunction* junctions,
                              size_t structure_count, const VenantStructure* structures,
                              char* err_buf, size_t err_cap);

// Integrate a single reach from a known end stage along signed centre discharges.
int venant_warm_start(const VenantCell* cells, size_t count, int from_end,
                      double stage, double q_left, double q_right, const double* q,
                      double* stages, double* far_stage, char* err_buf, size_t err_cap);
int venant_warm_start_tabulated(const VenantCell* cells, size_t count,
                                const VenantCellSection* cell_sections, size_t cell_section_count,
                                const VenantSectionTable* section_tables, size_t section_table_count,
                                const VenantSectionBin* section_bins, size_t section_bin_count,
                                int from_end, double stage, double q_left, double q_right,
                                const double* q, double* stages, double* far_stage,
                                char* err_buf, size_t err_cap);

// The caller owns the retained trajectory until venant_release_trajectory.
// All output gradients use the input table order.
int venant_record(void** trajectory, const VenantCaseView* case_view,
                  const VenantSolveOptions* options,
                  VenantSample* out_samples, size_t out_sample_capacity,
                  VenantState* out_final, size_t out_final_capacity,
                  double* out_final_flux, size_t out_final_flux_capacity,
                  VenantStorageSample* out_storage_samples, size_t out_storage_sample_capacity,
                  double* out_storage_final, size_t out_storage_final_capacity,
                  VenantStats* out_stats, char* err_buf, size_t err_cap);
void venant_release_trajectory(void* trajectory);
int venant_pullback(const void* trajectory, const double* stage, const double* discharge,
                    const double* final_area, const double* final_discharge,
                    const double* storage_stage, const double* storage_volume,
                    VenantCell* cells, VenantState* initial, double* boundaries, double* samples,
                    double* source_bases, double* source_scales, VenantStructureGrad* structures,
                    VenantSectionGrad* cell_sections,
                    double* storage_initial, double* storage_rainfall,
                    VenantStorageLinkGrad* storage_links,
                    char* err_buf, size_t err_cap);

// out_final holds each cell's final area and stored discharge (the momentum variable a hot start
// resumes from); out_final_flux the mean of each cell's two face mass fluxes at the final state,
// the discharge a gauge at the cell centre reports.
int venant_solve(const VenantCaseView* case_view,
                const VenantSolveOptions* options,
                VenantSample* out_samples, size_t out_sample_capacity,
                VenantState* out_final, size_t out_final_capacity,
                double* out_final_flux, size_t out_final_flux_capacity,
                VenantStorageSample* out_storage_samples, size_t out_storage_sample_capacity,
                double* out_storage_final, size_t out_storage_final_capacity,
                VenantStats* out_stats,
                char* err_buf, size_t err_cap);

// Each packed member has the same table lengths. Independent CUDA shards
// can choose different time steps while retaining time-major gauge order.
int venant_cuda_device_count(void);
int venant_select_cuda_device(int device, char* err_buf, size_t err_cap);
// Exclusive cell ends of disjoint events in a packed GPU trajectory.
int venant_partition_trace(void* trajectory, const uint32_t* ends, size_t count,
                           char* err_buf, size_t err_cap);
int venant_sweep_ensemble(size_t members, const VenantCaseView* case_view,
                const VenantSolveOptions* options,
                VenantSample* out_samples, size_t out_sample_capacity,
                VenantState* out_final, size_t out_final_capacity,
                double* out_final_flux, size_t out_final_flux_capacity,
                VenantStorageSample* out_storage_samples, size_t out_storage_sample_capacity,
                double* out_storage_final, size_t out_storage_final_capacity,
                VenantStats* out_stats,
                char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
