#pragma once

#ifndef __METAL_VERSION__
#include <cstdint>
#endif

#ifdef __CUDACC__
#define VENANT_HD __host__ __device__
#else
#define VENANT_HD
#endif

namespace venant {

#ifdef __METAL_VERSION__
using Index = uint;
#else
using Index = std::uint32_t;
#endif

// Link values with port_bit set index the endpoint table. Other values index cells.
enum : Index {
    port_bit = 0x80000000u,
    left_end = 0,
    right_end = 1,
    discharge_boundary = 0,
    stage_boundary = 1,
    wall_boundary = 2,
    normal_boundary = 3,
    rating_boundary = 4,
    weir_structure = 0,
    gate_structure = 1,
    tide_gate_structure = 2,
    culvert_structure = 3,
    bridge_structure = 4,
    pump_structure = 5,
    structure_flag_circular = 1u,
    storage_link_river = 0,
    storage_link_basin = 1,
    storage_law_weir = 0,
    storage_law_orifice = 1,
    storage_law_breach = 2,
    storage_law_culvert = 3,
    invalid_section = 0xffffffffu,
};

template<class T>
struct Cell {
    T bed;
    T width;
    T side_slope;
    T dx;
    T manning;
    T cfl_dx; // Minimum length of this cell and its adjacent cells, including across junctions.
#ifdef __METAL_VERSION__
    T storage_depth;
    T storage_slope;
#else
    T storage_depth = T(0);
    T storage_slope = T(0);
#endif
};

template<class T>
struct State {
    T area;
    T discharge; // Positive toward the right along the reach.
};

struct Links {
    Index left;
    Index right;
};

struct Port {
    Index cell;
    Index end;
};

struct Junction {
    Index ports[3];
};

template<class T>
struct Structure {
    Index ports[2];
    Index kind;
    Index first_sample;
    Index sample_count;
    Index sensor_cell;
    Index rtc_first_sample;
    Index rtc_sample_count;
    Index flags;
    Index group_count;
    T crest;
    T width;
    T discharge_coeff;
    T base;
    T amplitude;
    T start;
    T duration;
    T aux0;
    T aux1;
    T aux2;
    T aux3;
    T aux4;
};

template<class T>
struct Boundary {
    Index port;
    Index kind;
    T base;
    T amplitude;
    T start;
    T duration;
    Index first_sample = 0;
    Index sample_count = 0;
};

template<class T>
struct BoundarySample {
    T time;
    T value; // Elevation in metres or discharge in cubic metres per second.
};

template<class T>
struct LateralSource {
    Index cell;
    Index reserved = 0;
    T base = T(0);
    T amplitude = T(0);
    T start = T(0);
    T duration = T(0);
    T scale = T(1);
    Index first_sample = 0;
    Index sample_count = 0;
};

struct SourceSpan {
    Index first;
    Index count;
    Index volume_slot;
};

template<class T>
struct StorageCell {
    Index first_sample;
    Index sample_count;
    T initial_volume;
    T rainfall;
};

template<class T>
struct StorageLink {
    Index mode;
    Index law;
    Index source_idx;
    Index target_idx;
    Index src_deg;
    Index tgt_deg;
    T crest;
    T width;
    T discharge_coeff;
    T aux0;
    T aux1;
    T aux2;
    T aux3;
};

template<class T>
struct PortFlux {
    T mass;     // Along the reach, even at a left endpoint.
    T momentum; // Momentum flux less the adjacent cell's hydrostatic pressure.
};

template<class T>
struct InterfaceFlux {
    T mass;
    T left_momentum;
    T right_momentum;
};

template<class T>
struct JunctionFlux {
    PortFlux<T> first;
    PortFlux<T> second;
    PortFlux<T> third;
};

template<class T>
struct StructureFlux {
    PortFlux<T> first;
    PortFlux<T> second;
};

template<class T>
struct ReconstructedFace {
    T bed;
    T width;
    T side_slope;
    T depth;
    T velocity;
    T pressure_correction;
    T storage_depth;
    T storage_slope;
};

template<class T>
struct CellReconstruction {
    ReconstructedFace<T> left;
    ReconstructedFace<T> right;
};

template<class T>
struct CellSection {
    Index table_id;
    Index reserved;
    T n_left;
    T n_main;
    T n_right;
};

template<class T>
struct SectionTableHeader {
    Index bin_offset;
    Index bin_count;
    T dh;
    T inv_dh;
};

template<class T>
struct SectionBin {
    T area;
    T top_width;
    T i1_over_g;
    T a_left;
    T a_right;
    T k0_left;
    T k0_main;
    T k0_right;
};

} // namespace venant
