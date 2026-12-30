"""Tests for uniform-dH tabulated compound cross-sections, multi-zone Manning n, and adjoints."""

from __future__ import annotations

import numpy as np
import pytest

import venant
from venant._core import _metal_available


def _compound_transect() -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    # Symmetric-ish compound valley:
    # Left floodplain:  x in [0, 80],   z drops 6 -> 3
    # Main channel:     x in [80, 110], z drops 3 -> 0 (flat 20 m bed [85, 105]) -> 3
    # Right floodplain: x in [110, 210], z rises 3 -> 7
    x = np.array([0.0, 20.0, 80.0, 85.0, 105.0, 110.0, 190.0, 210.0], dtype=np.float64)
    z = np.array([6.0, 3.2, 3.0, 0.0, 0.0, 3.0, 3.3, 7.0], dtype=np.float64)
    return x, z, (80.0, 110.0)


def _narrow_transect() -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    x = np.array([0.0, 10.0, 25.0, 35.0, 45.0], dtype=np.float64)
    z = np.array([8.0, 3.5, 0.0, 3.5, 8.0], dtype=np.float64)
    return x, z, (10.0, 35.0)


def test_cross_section_geometry_conveyance_beta_and_inversion() -> None:
    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(
        x,
        z,
        manning=(0.08, 0.025, 0.10),
        banks=banks,
        max_depth=8.0,
        bins=80,
    )

    # Exact A(H) <-> H(A) round-trip across in-bank, overbank, and above-max_depth extrapolation.
    depths = np.array([0.0, 0.15, 1.5, 2.95, 3.05, 4.5, 7.9, 8.0, 10.5], dtype=np.float64)
    areas = sec.area(depths)
    recovered = sec.depth(areas)
    assert np.allclose(recovered, depths, atol=1e-12, rtol=1e-12)

    # Matches surveyed transect_properties closely on in-bank and overbank stages.
    sub_n = np.array([[0.0, 0.08], [80.0, 0.025], [110.0, 0.10]], dtype=np.float64)
    check_h = np.array([1.0, 2.5, 4.0, 5.5], dtype=np.float64)
    ref_a, ref_b, ref_k = venant.transect_properties(x, z, check_h, manning=sub_n)
    tab_a, tab_b, tab_k, tab_beta = sec.hydraulics(check_h)
    assert np.allclose(tab_a, ref_a, rtol=1e-2)
    assert np.allclose(tab_b, ref_b, rtol=1e-2)
    assert np.allclose(tab_k, ref_k, rtol=1e-2)

    # Boussinesq beta is 1.0 in-bank and strictly > 1.0 once rough floodplains are wet.
    assert np.allclose(tab_beta[:2], 1.0, atol=1e-12)
    assert np.all(tab_beta[2:] > 1.05)

    # Roughening the floodplains decreases conveyance and increases velocity contrast (beta).
    k_rough = sec.conveyance(check_h[2:], n_left=0.16, n_right=0.20)
    beta_rough = sec.beta(check_h[2:], n_left=0.16, n_right=0.20)
    assert np.all(k_rough < tab_k[2:])
    assert np.all(beta_rough > tab_beta[2:])


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_trapezoid_table_exact_parity_cpu(scheme: venant.Scheme) -> None:
    n_cells = 24
    dx = 50.0
    bed = np.linspace(2.0, 1.0, n_cells)
    width = 20.0
    side_slope = 2.0
    manning = 0.03
    sec = venant.CrossSection.from_trapezoid(width, side_slope, manning, max_depth=12.0, bins=240)

    def build(tabulated: bool) -> venant.Network:
        net = venant.Network()
        if tabulated:
            net.add_reach("r", dx=dx, bed=bed, section=sec, initial_stage=bed + 2.5, initial_discharge=60.0)
        else:
            net.add_reach(
                "r",
                dx=dx,
                bed=bed,
                width=width,
                side_slope=side_slope,
                manning=manning,
                initial_stage=bed + 2.5,
                initial_discharge=60.0,
            )
        net.add_pulse_boundary("r", "left", "discharge", base=60.0, amplitude=45.0, start=60.0, duration=300.0)
        net.add_pulse_boundary("r", "right", "stage", base=bed[-1] + 2.5)
        net.add_gauge("mid", "r", distance_m=0.5 * n_cells * dx)
        return net

    # Matched fixed dt checks pure spatial/conveyance parity (< 0.1 mm); adaptive dt differs only by
    # trapezoid sqrt(g*h) vs exact table sqrt(g*A/B) CFL step (~1 mm).
    res_trap = build(False).solve(duration=600.0, sample_interval=60.0, max_step=1.0, backend="cpu", scheme=scheme)
    res_tab = build(True).solve(duration=600.0, sample_interval=60.0, max_step=1.0, backend="cpu", scheme=scheme)

    assert res_tab.volume_residual < 1e-11
    assert np.max(np.abs(res_tab.stage - res_trap.stage)) < 1e-4
    assert np.max(np.abs(res_tab.discharge - res_trap.discharge)) < 5e-3
    assert np.allclose(res_tab.area, res_trap.area, rtol=1e-4)
    assert np.allclose(res_tab.top_width, res_trap.top_width, rtol=1e-4)
    assert np.allclose(res_tab.froude, res_trap.froude, rtol=1e-4)


def test_compound_steady_normal_flow_overbank() -> None:
    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=8.0, bins=80)

    slope = 4e-4
    h_target = 4.5  # Well above 3.0 m bankfull so both floodplains carry active conveyance!
    q_target = float(sec.conveyance(h_target)) * float(np.sqrt(slope))
    assert float(sec.beta(h_target)) > 1.1

    n_cells = 30
    dx = 100.0
    bed = (n_cells - 1 - np.arange(n_cells, dtype=np.float64)) * dx * slope

    net = venant.Network()
    net.add_reach("main", dx=dx, bed=bed, section=sec, initial_stage=bed + h_target, initial_discharge=q_target)
    net.add_pulse_boundary("main", "left", "discharge", base=q_target)
    net.add_normal_boundary("main", "right", slope=slope)
    net.add_gauge("mid", "main", distance_m=0.5 * n_cells * dx)

    net.warm_start()
    diags = net.inspect(duration=3600.0)
    assert not [d for d in diags if d.severity == "error"], diags

    res = net.solve(duration=3600.0, sample_interval=600.0, backend="cpu", scheme="second")
    assert res.volume_residual < 1e-11
    final_depth = float(res.depth[-1, 0])
    assert abs(final_depth - h_target) < 5e-3
    assert abs(float(res.discharge[-1, 0]) - q_target) / q_target < 2e-3


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_lake_at_rest_mixed_differing_tables_and_trapezoid(scheme: venant.Scheme) -> None:
    x1, z1, b1 = _compound_transect()
    x2, z2, b2 = _narrow_transect()
    sec_wide = venant.CrossSection.from_transect(x1, z1, manning=(0.08, 0.025, 0.10), banks=b1, max_depth=8.0, bins=40)
    sec_narrow = venant.CrossSection.from_transect(x2, z2, manning=(0.06, 0.03, 0.07), banks=b2, max_depth=8.0, bins=40)

    # Reach 1 alternates wide & narrow tables over uneven bed; serially linked to a parametric trapezoid reach!
    secs_r1 = [sec_wide if i < 6 else sec_narrow for i in range(12)]
    bed_r1 = np.array([1.0, 1.2, 0.8, 1.5, 1.1, 0.9, 1.4, 1.7, 1.2, 1.0, 1.3, 1.1], dtype=np.float64)
    bed_r2 = np.array([1.1, 0.9, 1.4, 1.2, 1.0, 1.3], dtype=np.float64)
    z0 = 6.0  # Overbank on both tables!

    net = venant.Network()
    net.add_reach("tab_reach", dx=40.0, bed=bed_r1, section=secs_r1, initial_stage=z0)
    net.add_reach("trap_reach", dx=40.0, bed=bed_r2, width=25.0, side_slope=1.5, manning=0.03, initial_stage=z0)
    net.add_link("tab_reach", "trap_reach")
    net.add_wall("tab_reach", "left")
    net.add_wall("trap_reach", "right")
    net.add_gauge("g_tab", "tab_reach", distance_m=240.0)
    net.add_gauge("g_trap", "trap_reach", distance_m=120.0)

    res = net.solve(duration=300.0, sample_interval=60.0, backend="cpu", scheme=scheme)
    assert np.max(np.abs(res.stage - z0)) < 1e-11
    assert np.max(np.abs(res.discharge)) < 1e-10
    assert res.volume_residual < 1e-12


def test_wet_dry_dam_break_and_above_max_depth_extrapolation() -> None:
    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=4.0, bins=32)

    n_cells = 40
    bed = np.zeros(n_cells, dtype=np.float64)
    # Left half starts at 5.5 m (> max_depth=4.0 m to exercise extrapolation); right half is dry!
    init_stage = np.where(np.arange(n_cells) < 20, 5.5, 0.0)

    net = venant.Network()
    net.add_reach("dam", dx=25.0, bed=bed, section=sec, initial_stage=init_stage)
    net.add_wall("dam", "left")
    net.add_wall("dam", "right")
    net.add_gauge("dn", "dam", distance_m=625.0)

    res = net.solve(duration=120.0, sample_interval=20.0, backend="cpu", scheme="second")
    assert np.all(np.isfinite(res.stage))
    assert np.all(np.isfinite(res.discharge))
    assert res.depth[-1, 0] > 0.5  # Wave front reached dry downstream gauge
    assert res.volume_residual < 1e-11


def test_tabulated_junction_structure_and_rating_boundary() -> None:
    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=8.0, bins=40)

    net = venant.Network()
    net.add_reach("up1", dx=50.0, bed=np.linspace(1.6, 1.2, 8), section=sec, initial_stage=5.8, initial_discharge=120.0)
    net.add_reach("up2", dx=50.0, bed=np.linspace(1.6, 1.2, 8), section=sec, initial_stage=5.8, initial_discharge=80.0)
    net.add_reach("mid", dx=50.0, bed=np.linspace(1.2, 0.8, 8), section=sec, initial_stage=5.5, initial_discharge=200.0)
    net.add_reach("dn", dx=50.0, bed=np.linspace(0.8, 0.4, 8), section=sec, initial_stage=4.8, initial_discharge=200.0)

    net.add_junction("up1", "right", "up2", "right", "mid", "left")
    net.add_weir("mid", "dn", crest=3.2, width=35.0, discharge_coeff=0.62)
    net.add_pulse_boundary("up1", "left", "discharge", base=120.0, amplitude=40.0, start=60.0, duration=240.0)
    net.add_pulse_boundary("up2", "left", "discharge", base=80.0)
    net.add_rating_boundary(
        "dn", "right", stages=[0.4, 2.0, 4.0, 6.0, 8.0], discharges=[0.0, 40.0, 180.0, 450.0, 900.0]
    )
    net.add_gauge("g_mid", "mid", distance_m=200.0)
    net.add_gauge("g_dn", "dn", distance_m=200.0)

    net.warm_start()
    diags = net.inspect(duration=600.0)
    assert not [d for d in diags if d.severity == "error"], diags

    res = net.solve(duration=600.0, sample_interval=120.0, backend="cpu", scheme="second")
    assert np.all(np.isfinite(res.stage))
    assert res.volume_residual < 1e-11


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_discrete_adjoint_zone_manning_and_bed_cpu(scheme: venant.Scheme) -> None:
    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=8.0, bins=40)

    n_cells = 10
    dx = 50.0
    bed = np.linspace(1.0, 0.5, n_cells)
    q0 = 260.0

    net = venant.Network()
    net.add_reach(
        "main",
        dx=dx,
        bed=bed,
        section=sec,
        n_left=np.linspace(0.06, 0.11, n_cells),
        n_main=np.linspace(0.022, 0.030, n_cells),
        n_right=np.linspace(0.08, 0.13, n_cells),
        initial_stage=bed + np.linspace(4.35, 4.25, n_cells),
        initial_discharge=q0,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=q0, amplitude=80.0, start=20.0, duration=100.0)
    net.add_normal_boundary("main", "right", slope=5e-4)
    net.add_gauge("g1", "main", distance_m=250.0)
    net.add_gauge("g2", "main", distance_m=450.0)

    base_case = net.to_case()
    duration = 120.0
    sample_interval = 40.0

    # Deterministic cotangent weighting final stage and discharge.
    res0 = venant.solve(base_case, duration=duration, sample_interval=sample_interval, backend="cpu", scheme=scheme)
    cot_s = np.zeros_like(res0.stage)
    cot_q = np.zeros_like(res0.discharge)
    cot_s[-1, :] = np.linspace(1.2, -0.7, cot_s.shape[1])
    cot_q[-1, :] = np.linspace(0.003, -0.001, cot_q.shape[1])

    vjp = venant.case_vjp(
        base_case,
        duration=duration,
        sample_interval=sample_interval,
        cotangent_stage=cot_s,
        cotangent_discharge=cot_q,
        backend="cpu",
        scheme=scheme,
    )

    def eval_loss(case: venant.Case) -> float:
        r = venant.solve(case, duration=duration, sample_interval=sample_interval, backend="cpu", scheme=scheme)
        return float(np.sum(r.stage * cot_s) + np.sum(r.discharge * cot_q))

    # Central finite-difference checks on directional derivatives for n_left, n_main, n_right, and bed.
    rng = np.random.default_rng(7)
    for field_name, table_attr, col_name, eps in (
        ("d_n_left", "cell_sections", "n_left", 1e-7),
        ("d_n_main", "cell_sections", "n_main", 1e-7),
        ("d_n_right", "cell_sections", "n_right", 1e-7),
        ("d_bed", "cells", "bed", 1e-7),
    ):
        direction = rng.standard_normal(n_cells)
        grad_vec = getattr(vjp, field_name)
        analytic = float(np.dot(grad_vec, direction))
        assert abs(analytic) > 1e-6, f"expected non-trivial sensitivity for {field_name}, got {analytic}"

        c_plus = venant.Case(
            cells=base_case.cells.copy(),
            initial=base_case.initial.copy(),
            links=base_case.links.copy(),
            ports=base_case.ports.copy(),
            junctions=base_case.junctions.copy(),
            boundaries=base_case.boundaries.copy(),
            gauges=base_case.gauges.copy(),
            gauge_positions=base_case.gauge_positions.copy(),
            boundary_samples=base_case.boundary_samples.copy(),
            sources=base_case.sources.copy(),
            structures=base_case.structures.copy(),
            cell_sections=base_case.cell_sections.copy(),
            section_tables=base_case.section_tables.copy(),
            section_bins=base_case.section_bins.copy(),
        )
        c_minus = venant.Case(
            cells=base_case.cells.copy(),
            initial=base_case.initial.copy(),
            links=base_case.links.copy(),
            ports=base_case.ports.copy(),
            junctions=base_case.junctions.copy(),
            boundaries=base_case.boundaries.copy(),
            gauges=base_case.gauges.copy(),
            gauge_positions=base_case.gauge_positions.copy(),
            boundary_samples=base_case.boundary_samples.copy(),
            sources=base_case.sources.copy(),
            structures=base_case.structures.copy(),
            cell_sections=base_case.cell_sections.copy(),
            section_tables=base_case.section_tables.copy(),
            section_bins=base_case.section_bins.copy(),
        )
        getattr(c_plus, table_attr)[col_name] += eps * direction
        getattr(c_minus, table_attr)[col_name] -= eps * direction
        fd = (eval_loss(c_plus) - eval_loss(c_minus)) / (2.0 * eps)
        rel_err = abs(analytic - fd) / max(abs(fd), 1e-8)
        assert rel_err < 1e-5, f"{scheme} {field_name}: analytic={analytic:.8g}, fd={fd:.8g}, rel_err={rel_err:.3e}"


def test_sweep_ensemble_and_bundle_roundtrip(tmp_path) -> None:
    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=8.0, bins=40)

    net = venant.Network()
    net.add_reach(
        "main", dx=50.0, bed=np.linspace(1.0, 0.5, 10), section=sec, initial_stage=5.0, initial_discharge=200.0
    )
    net.add_pulse_boundary("main", "left", "discharge", base=200.0)
    net.add_normal_boundary("main", "right", slope=5e-4)
    net.add_gauge("mid", "main", distance_m=250.0)

    # Save/load bundle round-trip preserves exact tabulated results.
    bundle_dir = tmp_path / "tab_bundle"
    net.save(bundle_dir)
    loaded = venant.Network.load(bundle_dir)
    r_orig = net.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
    r_load = loaded.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
    assert np.allclose(r_orig.stage, r_load.stage, atol=1e-12)
    assert np.allclose(r_orig.discharge, r_load.discharge, atol=1e-12)

    # sweep_ensemble with zone roughness scales.
    params = {
        "run_id": ["smooth_fp", "base", "rough_fp"],
        "n_left_scale": [0.5, 1.0, 2.0],
        "n_right_scale": [0.5, 1.0, 2.0],
    }
    ens = venant.sweep_ensemble(net, params, duration=300.0, sample_interval=60.0, backend="cpu", scheme="second")
    stages = [r.stage[-1, 0] for r in ens.results]
    # Rougher floodplains must produce higher backwater stage!
    assert stages[0] < stages[1] < stages[2]

    # width_scale on a tabulated reach must fail fast.
    with pytest.raises(ValueError, match="width_scale"):
        venant.sweep_ensemble(
            net,
            {"width_scale": [0.9, 1.1]},
            duration=60.0,
            sample_interval=60.0,
            backend="cpu",
        )


def test_mixed_ensemble_vjp_cpu_fp32_and_validation_edges() -> None:
    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=8.0, bins=40)

    def make_tab_net(q0: float) -> venant.Network:
        n = venant.Network()
        bed = np.linspace(1.0, 0.6, 8)
        n.add_reach("r", dx=50.0, bed=bed, section=sec, initial_stage=bed + 4.2, initial_discharge=q0)
        n.add_pulse_boundary("r", "left", "discharge", base=q0)
        n.add_normal_boundary("r", "right", slope=5e-4)
        n.add_gauge("g", "r", distance_m=200.0)
        return n

    def make_trap_net(q0: float) -> venant.Network:
        n = venant.Network()
        bed = np.linspace(1.0, 0.6, 8)
        n.add_reach(
            "r",
            dx=50.0,
            bed=bed,
            width=25.0,
            side_slope=2.0,
            manning=0.03,
            initial_stage=bed + 3.0,
            initial_discharge=q0,
        )
        n.add_pulse_boundary("r", "left", "discharge", base=q0)
        n.add_normal_boundary("r", "right", slope=5e-4)
        n.add_gauge("g", "r", distance_m=200.0)
        return n

    nets = [make_tab_net(220.0), make_trap_net(120.0)]
    ens = venant.solve_ensemble(nets, duration=120.0, sample_interval=60.0, backend="cpu", scheme="second")
    assert len(ens.results) == 2
    assert all(np.all(np.isfinite(r.stage)) for r in ens.results)

    # CPU FP32 matches CPU FP64 closely on tabulated compound sections.
    r64 = nets[0].solve(duration=120.0, sample_interval=60.0, backend="cpu", scheme="second")
    r32 = nets[0].solve(duration=120.0, sample_interval=60.0, backend="cpu-fp32", scheme="second")
    assert np.max(np.abs(r32.stage - r64.stage)) < 1e-4

    # Batched ensemble_vjp across mixed tabulated + parametric networks.
    cots = [np.array([[0.0], [0.0], [1.0]]), np.array([[0.0], [0.0], [1.0]])]
    vjps = venant.ensemble_vjp(
        nets, duration=120.0, sample_interval=60.0, cotangent_stage=cots, backend="cpu", scheme="second"
    )
    assert len(vjps[0].d_n_main) == 8
    assert np.linalg.norm(vjps[0].d_n_left) > 0.0
    assert len(vjps[1].d_n_main) == 0
    assert np.linalg.norm(vjps[1].d_manning) > 0.0

    # Validation edges: 3-zone manning without banks, mixed zero/nonzero roughness.
    with pytest.raises(ValueError, match="banks"):
        venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10))
    with pytest.raises(ValueError, match="all values > 0"):
        venant.CrossSection.from_transect(x, z, manning=(0.0, 0.025, 0.10), banks=banks)


@pytest.mark.metal
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_tabulated_sections_metal_forward_and_adjoint_match_cpu(scheme: venant.Scheme) -> None:
    if not _metal_available():
        pytest.skip("Metal GPU device not available")

    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=8.0, bins=40)

    n_cells = 12
    bed = np.linspace(1.2, 0.6, n_cells)
    net = venant.Network()
    net.add_reach("main", dx=50.0, bed=bed, section=sec, initial_stage=bed + 4.4, initial_discharge=250.0)
    net.add_pulse_boundary("main", "left", "discharge", base=250.0, amplitude=70.0, start=20.0, duration=120.0)
    net.add_normal_boundary("main", "right", slope=5e-4)
    net.add_gauge("g_mid", "main", distance_m=300.0)

    res_cpu = net.solve(duration=200.0, sample_interval=40.0, backend="cpu", scheme=scheme)
    res_gpu = net.solve(duration=200.0, sample_interval=40.0, backend="metal", scheme=scheme)

    assert res_gpu.volume_residual < 1e-6
    assert np.max(np.abs(res_gpu.stage - res_cpu.stage)) < 1e-4
    assert np.max(np.abs(res_gpu.discharge - res_cpu.discharge)) < 5e-2

    cot_s = np.zeros_like(res_cpu.stage)
    cot_s[-1, 0] = 1.0
    vjp_cpu = net.vjp(duration=200.0, sample_interval=40.0, cotangent_stage=cot_s, backend="cpu", scheme=scheme)
    vjp_gpu = net.vjp(duration=200.0, sample_interval=40.0, cotangent_stage=cot_s, backend="metal", scheme=scheme)

    for attr in ("d_bed", "d_n_left", "d_n_main", "d_n_right"):
        g_cpu = getattr(vjp_cpu, attr)
        g_gpu = getattr(vjp_gpu, attr)
        denom = max(float(np.linalg.norm(g_cpu)), 1e-6)
        rel = float(np.linalg.norm(g_gpu - g_cpu)) / denom
        assert rel < 1e-3, f"Metal vs CPU VJP mismatch on {scheme} {attr}: rel={rel:.3e}"


@pytest.mark.cuda
@pytest.mark.parametrize("backend", ["cuda", "cuda-fp64"])
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_tabulated_sections_cuda_forward_and_adjoint_match_cpu(backend: venant.Backend, scheme: venant.Scheme) -> None:
    if not venant._core._cuda_available():
        pytest.skip("CUDA GPU device not available")

    x, z, banks = _compound_transect()
    sec = venant.CrossSection.from_transect(x, z, manning=(0.08, 0.025, 0.10), banks=banks, max_depth=8.0, bins=40)

    n_cells = 12
    bed = np.linspace(1.2, 0.6, n_cells)
    net = venant.Network()
    net.add_reach("main", dx=50.0, bed=bed, section=sec, initial_stage=bed + 4.4, initial_discharge=250.0)
    net.add_pulse_boundary("main", "left", "discharge", base=250.0, amplitude=70.0, start=20.0, duration=120.0)
    net.add_normal_boundary("main", "right", slope=5e-4)
    net.add_gauge("g_mid", "main", distance_m=300.0)

    res_cpu = net.solve(duration=200.0, sample_interval=40.0, backend="cpu", scheme=scheme)
    res_gpu = net.solve(duration=200.0, sample_interval=40.0, backend=backend, scheme=scheme)

    tol_s = 1e-10 if backend == "cuda-fp64" else 1e-4
    tol_q = 1e-8 if backend == "cuda-fp64" else 5e-2
    tol_v = 1e-10 if backend == "cuda-fp64" else 1e-6
    assert res_gpu.volume_residual < tol_v
    assert np.max(np.abs(res_gpu.stage - res_cpu.stage)) < tol_s
    assert np.max(np.abs(res_gpu.discharge - res_cpu.discharge)) < tol_q

    cot_s = np.zeros_like(res_cpu.stage)
    cot_s[-1, 0] = 1.0
    vjp_cpu = net.vjp(duration=200.0, sample_interval=40.0, cotangent_stage=cot_s, backend="cpu", scheme=scheme)
    vjp_gpu = net.vjp(duration=200.0, sample_interval=40.0, cotangent_stage=cot_s, backend=backend, scheme=scheme)

    tol_g = 1e-9 if backend == "cuda-fp64" else 1e-3
    for attr in ("d_bed", "d_n_left", "d_n_main", "d_n_right"):
        g_cpu = getattr(vjp_cpu, attr)
        g_gpu = getattr(vjp_gpu, attr)
        denom = max(float(np.linalg.norm(g_cpu)), 1e-6)
        rel = float(np.linalg.norm(g_gpu - g_cpu)) / denom
        assert rel < tol_g, f"{backend} vs CPU VJP mismatch on {scheme} {attr}: rel={rel:.3e}"
