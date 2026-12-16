"""Behavioral and edge-case tests for SWOT-free `thalweg` geometry, QP, and compound transect helpers."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.benchmark
pytest.importorskip("requests")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.thalweg_hydraulics import (  # noqa: E402
    assert_no_hydrodem_priors,
    fit_compound_transect,
    lag_routed_offtake_discharge,
    local_xy_m_to_latlon,
    measure_polygon_open_water_area_m2,
    raycast_polygon_channel_widths,
    solve_monotone_network_profile_qp,
    strip_banned_hydrodem_fields,
)


def test_hydrodem_ban_guard_rejects_burned_dem_attributes() -> None:
    dirty = {"comid": 23791305, "maxelevsmo": 2275.0, "minelevsmo": 2275.0, "slope": 1.2e-4}
    with pytest.raises(ValueError, match="Burned-in HydroDEM keys"):
        assert_no_hydrodem_priors([dirty])

    clean = strip_banned_hydrodem_fields(dirty)
    assert "maxelevsmo" not in clean
    assert "minelevsmo" not in clean
    assert_no_hydrodem_priors([clean])


def test_raycast_polygon_widths_subtracts_island_and_ignores_oxbow() -> None:
    lat0, lon0 = 44.50, -123.20

    def _rect_ring(x0: float, x1: float, y0: float, y1: float) -> list[tuple[float, float]]:
        xs = np.array([x0, x1, x1, x0, x0], dtype=np.float64)
        ys = np.array([y0, y0, y1, y1, y0], dtype=np.float64)
        la, lo = local_xy_m_to_latlon(xs, ys, lat0, lon0)
        return [(float(lo[i]), float(la[i])) for i in range(5)]

    # Main channel 200 m wide (y in [-100, +100]), mid-channel island 40 m wide (y in [-20, +20] for x > 0),
    # plus a disconnected oxbow pond 500 m north (y in [600, 750], > max_island_gap_m = 260 m).
    outer_ring = _rect_ring(-1_000.0, 1_000.0, -100.0, 100.0)
    island_hole = _rect_ring(100.0, 900.0, -20.0, 20.0)
    oxbow_ring = _rect_ring(-1_000.0, 1_000.0, 600.0, 750.0)
    rings = [outer_ring, island_hole, oxbow_ring]

    sample_x = np.array([-500.0, 500.0], dtype=np.float64)
    sample_y = np.array([0.0, 0.0], dtype=np.float64)
    s_lat, s_lon = local_xy_m_to_latlon(sample_x, sample_y, lat0, lon0)
    widths = raycast_polygon_channel_widths(
        s_lat,
        s_lon,
        np.array([1.0, 1.0]),
        np.array([0.0, 0.0]),
        rings,
        max_island_gap_m=260.0,
    )
    assert widths[0] == pytest.approx(200.0, rel=1e-3)
    # At x = +500 m, the 40 m island splits the 200 m channel into two 80 m threads -> 160 m wet width
    assert widths[1] == pytest.approx(160.0, rel=1e-3)

    # Open-water area inside main-channel bbox [-1000..1000, -150..150]: 2000*200 - 800*40 = 368,000 m^2
    c_lat, c_lon = local_xy_m_to_latlon(np.array([-1_000.0, 1_000.0]), np.array([-150.0, 150.0]), lat0, lon0)
    area_m2 = measure_polygon_open_water_area_m2(
        (float(c_lon[0]), float(c_lat[0]), float(c_lon[1]), float(c_lat[1])),
        [outer_ring, island_hole],
        grid_spacing_m=10.0,
    )
    assert area_m2 == pytest.approx(368_000.0, rel=0.02)


def test_monotone_network_profile_qp_enforces_downslope_across_confluence() -> None:
    # Y-network: nodes 0 -> 2 and 1 -> 2, then 2 -> 3 -> 4
    nodes = [0, 1, 2, 3, 4]
    u_edges = [0, 1, 2, 3]
    v_edges = [2, 2, 3, 4]
    lengths = [5_000.0, 4_000.0, 5_000.0, 5_000.0]
    slopes = [2.0e-4, 2.5e-4, 0.0, 1.5e-4]
    min_drops = [0.25, 0.20, 0.25, 0.25]
    # Deliberately pin node 3 slightly higher than node 2 with loose sigma to force active inequality constraint
    pins = {0: (20.0, 0.05), 1: (19.8, 0.05), 3: (19.6, 0.80), 4: (17.5, 0.05)}
    z = solve_monotone_network_profile_qp(nodes, u_edges, v_edges, lengths, slopes, min_drops, pins)
    for u, v, dmin in zip(u_edges, v_edges, min_drops):
        assert z[u] - z[v] >= dmin - 1e-6


def test_lag_routed_offtake_discharge_shift_and_hinge() -> None:
    t_src = np.array([0.0, 86_400.0, 172_800.0, 259_200.0])
    q_src = np.array([10_000.0, 20_000.0, 35_000.0, 25_000.0])
    # 172.8 km downstream at c = 2.0 m/s -> exact 86,400 s (1 day) travel lag
    q_off = lag_routed_offtake_discharge(
        np.array([86_400.0, 172_800.0, 259_200.0]),
        t_src,
        q_src,
        inflow_s_m=200_000.0,
        offtake_s_m=27_200.0,
        celerity_m_per_s=2.0,
        base_fraction=0.30,
        hinge_q_m3_s=25_000.0,
        excess_fraction=0.20,
    )
    # At t=1d, lagged Q is Q(0)=10k -> 0.3*10k = 3000; at t=3d, lagged Q is Q(2d)=35k -> 0.3*35k + 0.2*10k = 12,500
    assert q_off[0] == pytest.approx(3_000.0)
    assert q_off[1] == pytest.approx(6_000.0)
    assert q_off[2] == pytest.approx(12_500.0)


def test_fit_compound_transect_separates_active_channel_from_wooded_floodplain() -> None:
    # 600 m wide main channel (invert 80 m, banks at 90 m, n = 0.030) flanked by 4.4 km wooded floodplain (n = 0.18)
    stations = np.array([0.0, 2_200.0, 2_250.0, 2_800.0, 2_850.0, 5_000.0])
    elevs = np.array([94.0, 90.0, 80.0, 80.0, 90.0, 94.0])
    roughness = np.array([[0.0, 0.18], [2_200.0, 0.030], [2_850.0, 0.18]])

    comp = fit_compound_transect(stations, elevs, stage_range=(84.0, 93.5), roughness=roughness)
    assert 500.0 <= comp.width_m <= 750.0
    assert comp.side_slope < 15.0
    assert comp.storage_slope > 100.0
    assert 8.0 <= comp.storage_depth_m <= 11.5
    assert comp.max_total_area_rel_error < 0.04
    assert comp.max_conveyance_rel_error < 0.05
