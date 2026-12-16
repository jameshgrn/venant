"""Fast unit tests for 923-km Lower Mississippi bed-perturbation and cross-section primitives."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.benchmark
pytest.importorskip("matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.mississippi_900km.experiments import (  # noqa: E402
    CalibratedBaseline,
    build_perturbed_network,
    invert_from_hydraulic_bed,
)
from benchmarks.mississippi_900km.model import (  # noqa: E402
    BED_KNOTS_KM,
    MANNING_KNOTS_KM,
    N_CELLS,
    TOTAL_LEN_M,
    X_UP_KM,
    PriorGeometry,
    member_channel_arrays,
    rbf_weights,
    sample_informed_prior,
    unconstrained_to_physical,
)
import pytest  # noqa: E402


def _synthetic_prior_geometry() -> PriorGeometry:
    dx_m = TOTAL_LEN_M / N_CELLS
    dist_m = (np.arange(N_CELLS, dtype=np.float64) + 0.5) * dx_m
    x_km = X_UP_KM - dist_m / 1_000.0
    wse_p50 = 0.038 * np.maximum(x_km, 0.0)
    wse_p05 = wse_p50 - 3.5
    wse_p95 = wse_p50 + 5.0
    # Synthetic scour trough around 150 km
    h_hyd = 13.0 + 8.0 * np.exp(-0.5 * ((x_km - 150.0) / 80.0) ** 2)
    w0 = np.full(N_CELLS, 680.0, dtype=np.float64)
    ss = np.full(N_CELLS, 4.0, dtype=np.float64)
    d50 = h_hyd * 1.08
    bed = wse_p50 - d50
    return PriorGeometry(
        dx_m=dx_m,
        cell_dist_m=dist_m,
        cell_x_km=x_km,
        bed_invert_m=bed,
        bottom_width_m=w0,
        side_slope=ss,
        manning_rel_factor=np.ones(N_CELLS, dtype=np.float64),
        d_p50_m=d50,
        h_hyd_p50_m=d50 * (w0 + ss * d50) / (w0 + 2.0 * ss * d50),
        z_hyd_bed_m=wse_p50 - d50 * (w0 + ss * d50) / (w0 + 2.0 * ss * d50),
        thalweg_m=bed - 7.0,
        wse_p05_m=wse_p05,
        wse_p50_m=wse_p50,
        wse_p95_m=wse_p95,
        batture_weight=np.where(x_km > 381.0, 1.0, 0.15),
        bed_basis=rbf_weights(x_km, BED_KNOTS_KM, 45.0),
        manning_basis=rbf_weights(x_km, MANNING_KNOTS_KM, 52.0),
    )


def test_rbf_weights_partition_of_unity_far_extrapolation() -> None:
    x_eval = np.linspace(-10.0, 912.0, 923)
    knots_lower_only = np.linspace(-10.0, 381.0, 80)
    w = rbf_weights(x_eval, knots_lower_only, length_scale_km=3.0)
    assert np.isfinite(w).all()
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-12)


def test_invert_from_hydraulic_bed_round_trip() -> None:
    geom = _synthetic_prior_geometry()
    target_z_hyd = geom.z_hyd_bed_m + 3.5 * np.exp(-0.5 * ((geom.cell_x_km - 160.0) / 70.0) ** 2)
    bed_inv = invert_from_hydraulic_bed(geom, target_z_hyd)
    d50 = geom.wse_p50_m - bed_inv
    area = d50 * (geom.bottom_width_m + geom.side_slope * d50)
    topw = geom.bottom_width_m + 2.0 * geom.side_slope * d50
    recovered_z_hyd = geom.wse_p50_m - area / topw
    np.testing.assert_allclose(recovered_z_hyd, target_z_hyd, atol=1e-9)


def test_bankfull_geodetic_elevation_preserved_under_bed_fill() -> None:
    geom = _synthetic_prior_geometry()
    u0 = np.median(sample_informed_prior(16, np.random.default_rng(7)), axis=1)
    phys = unconstrained_to_physical(u0)

    base_ch = member_channel_arrays(geom, phys)
    z_bankfull_base = base_ch["bed"] + base_ch["storage_depth"]

    raised_bed = base_ch["bed"] + 4.0
    pert_ch = member_channel_arrays(geom, phys, bed_override_m=raised_bed, preserve_bankfull_elevation=True)
    z_bankfull_pert = pert_ch["bed"] + pert_ch["storage_depth"]
    np.testing.assert_allclose(z_bankfull_pert, z_bankfull_base, atol=1e-10)

    with pytest.raises(ValueError, match="bed_override_m must have shape"):
        member_channel_arrays(geom, phys, bed_override_m=np.zeros(10))


def test_build_perturbed_network_callable_and_conflict_error() -> None:
    geom = _synthetic_prior_geometry()
    u0 = np.median(sample_informed_prior(8, np.random.default_rng(11)), axis=1)
    phys = unconstrained_to_physical(u0)
    base_ch = member_channel_arrays(geom, phys)
    t_s = np.array([0.0, 3600.0, 7200.0], dtype=np.float64)
    forcing = {
        "grid_times_s": t_s,
        "q_arkansas_city": np.full(3, 18_000.0),
        "q_upper_ungauged": np.full(3, 400.0),
        "q_yazoo": np.full(3, 800.0),
        "q_big_black": np.full(3, 150.0),
        "q_homochitto": np.full(3, 50.0),
        "q_orcc_outflow": np.full(3, 4_200.0),
        "wse_pilots_east_egm08": np.full(3, 0.05),
    }
    baseline = CalibratedBaseline(geom=geom, forcing=forcing, phys_post=phys, base_channels=base_ch)

    with pytest.raises(ValueError, match="specify at most one"):
        build_perturbed_network(baseline, bed_m=base_ch["bed"], delta_bed_m=np.zeros(N_CELLS))

    net, ch = build_perturbed_network(
        baseline,
        delta_bed_m=lambda x_km: 2.5 * np.exp(-0.5 * ((x_km - 200.0) / 50.0) ** 2),
    )
    assert len(net.to_case().cells) == N_CELLS
    diags = net.inspect(duration=7200.0)
    assert not [d for d in diags if d.severity == "error"]
    assert float(np.max(ch["bed"] - base_ch["bed"])) == pytest.approx(2.5, abs=0.02)
