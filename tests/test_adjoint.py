"""Discrete adjoints on raw and interpolated observations."""

from typing import Any

import numpy as np
import pytest

import venant


def _net() -> venant.Network:
    n = venant.Network()
    x = np.arange(13)
    n.add_reach(
        "r",
        dx=40.0,
        bed=0.07 * x + 0.001 * x**2,
        width=10 + x * 0.2 + 0.002 * x**2,
        manning=0.027,
        side_slope=0.8 + x * 0.003 + 0.0001 * x**2,
        initial_stage=3.2 + 0.004 * x,
        initial_discharge=-14,
        storage_depth=1.5,
        storage_slope=1.2,
    )
    n.add_series_boundary("r", "left", "stage", times=[0, 100], values=[3.2, 3.1])
    n.add_pulse_boundary("r", "right", "discharge", base=-14)
    n.add_lateral_pulse("r", base=-0.4, distance_m=230)
    n.add_gauge("g", "r", 117.0)
    return n


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_checkpoint_and_transposed_gauges(scheme: venant.Scheme) -> None:
    net = _net()
    ref = net.solve(duration=90, sample_interval=30, backend="cpu", scheme=scheme)
    calls = []

    def objective(out: venant.Result):
        calls.append(out)
        return float(np.sum(out.stage)), np.ones_like(out.stage), None, None, None

    val, result = venant.value_and_grad(net, objective, duration=90, sample_interval=30, backend="cpu", scheme=scheme)
    assert len(calls) == 1 and result.forward is calls[0]
    assert val == pytest.approx(ref.stage.sum(), abs=1e-12)
    other = net.vjp(
        duration=90, sample_interval=30, backend="cpu", scheme=scheme, cotangent_stage=np.ones_like(ref.stage)
    )
    np.testing.assert_allclose(other.d_bed, result.d_bed)
    case = net.to_case()
    for name, table, field in (
        ("bed", case.cells, "bed"),
        ("width", case.cells, "width"),
        ("manning", case.cells, "manning"),
        ("storage_depth", case.cells, "storage_depth"),
        ("side_slope", case.cells, "side_slope"),
        ("storage_slope", case.cells, "storage_slope"),
        ("initial_area", case.initial, "area"),
        ("initial_discharge", case.initial, "discharge"),
        ("boundary_base", case.boundaries, "base"),
        ("boundary_samples", case.boundary_samples, "value"),
        ("source_base", case.sources, "base"),
        ("source_scale", case.sources, "scale"),
    ):
        v = np.random.default_rng(13).normal(size=len(table))
        x = table[field].copy()
        losses = []
        for sign in (1, -1):
            table[field] = x + sign * 1e-6 * v
            y = venant.solve(case, duration=90, sample_interval=30, backend="cpu", scheme=scheme)
            losses.append(float(np.sum(y.stage @ np.array([0.575, 0.425]))))
        table[field] = x
        fd = (losses[0] - losses[1]) / 2e-6
        assert getattr(result, "d_" + name) @ v == pytest.approx(fd, abs=3e-6, rel=2e-4), name


def test_dry_area_projection_and_invalid_inputs() -> None:
    net = venant.Network()
    net.add_reach("r", dx=50, cells=4, width=12, bed=0, initial_area=0)
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    case = net.to_case()
    case.initial["area"][0] = -1e-6
    result = venant.solve(case, duration=10, sample_interval=10, backend="cpu")
    assert result.volume_residual == 0 and np.all(result.final_area == 0)
    assert case.initial["area"][0] < 0
    case.initial["area"][0] = -0.01
    with pytest.raises(ValueError):
        venant.solve(case, duration=10, sample_interval=10, backend="cpu")
    with pytest.raises(ValueError, match="cotangent"):
        _net().vjp(duration=10, sample_interval=10, cotangent_stage=np.ones((3, 2)))


@pytest.mark.parametrize("scheme", ["first", "second"])
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("metal", marks=pytest.mark.metal),
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("cuda-fp64", marks=pytest.mark.cuda),
    ],
)
def test_device_pullback(backend: venant.Backend, scheme: venant.Scheme) -> None:
    net = _net()
    weights = np.array([[1.0], [0.4], [-0.3], [1.1]])
    opts = dict(
        duration=90.0,
        sample_interval=30.0,
        scheme=scheme,
        cotangent_stage=weights,
        cotangent_discharge=0.02 * weights,
        cotangent_final_area=np.linspace(-1, 1, 13),
        cotangent_final_discharge=np.ones(13) * 0.01,
    )
    ref = net.vjp(backend="cpu", **opts)
    try:
        result = net.vjp(backend=backend, **opts)
    except RuntimeError as exc:
        if "unavailable" in str(exc) or "no Metal device" in str(exc) or "no CUDA device" in str(exc):
            pytest.skip(str(exc))
        raise
    for key in ref.__dataclass_fields__:
        if key != "forward":
            expected, actual = getattr(ref, key), getattr(result, key)
            assert np.linalg.norm(expected - actual) < 0.01 * (1 + np.linalg.norm(expected)), key


def test_recording_uses_original_inputs_across_loss_callback() -> None:
    case = _net().to_case()
    weights = np.ones(len(case.cells))
    ref = venant.case_vjp(case, duration=15, sample_interval=5, backend="cpu", cotangent_final_area=weights)

    def loss(f: venant.Result):
        case.initial["area"] = 0
        case.sources = np.concatenate((case.sources, case.sources))
        return f.final_area.sum(), None, None, weights, None

    _, got = venant.case_value_and_grad(case, loss, duration=15, sample_interval=5, backend="cpu")
    np.testing.assert_allclose(got.d_initial_area, ref.d_initial_area)
    np.testing.assert_allclose(got.d_source_scale, ref.d_source_scale)


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param("metal", marks=pytest.mark.metal),
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("cuda-fp64", marks=pytest.mark.cuda),
    ],
)
def test_ensemble_vjp(backend: venant.Backend) -> None:
    short = venant.Network()
    short.add_reach("s", dx=80, cells=4, bed=0, width=9, initial_stage=2)
    short.add_wall("s", "left")
    short.add_wall("s", "right")
    short.add_lateral_series("s", times=[0, 8], values=[0.1, 0.2], distance_m=80)
    short.add_gauge("a", "s", 40)
    short.add_gauge("b", "s", 155)
    nets = [_net(), short, _net(), short, _net()]
    rng = np.random.default_rng(21)
    stage = [rng.normal(size=(3, len(n._gauges))) for n in nets]
    flow = [None, np.ones((3, 2)), None, None, -stage[-1]]
    area = [rng.normal(size=len(n.to_case().cells)) for n in nets]
    end = [None, None, area[2], None, None]
    opts: dict[str, Any] = dict(duration=8, sample_interval=4, backend=backend, max_step=0.25)
    try:
        got = venant.ensemble_vjp(
            nets,
            **opts,
            cotangent_stage=stage,
            cotangent_discharge=flow,
            cotangent_final_area=area,
            cotangent_final_discharge=end,
        )
    except RuntimeError as exc:
        if "unavailable" in str(exc) or "no Metal device" in str(exc) or "no CUDA device" in str(exc):
            pytest.skip(str(exc))
        raise
    assert len(got) == len(nets)
    for k, (net, member) in enumerate(zip(nets, got)):
        ref = net.vjp(
            **opts,
            cotangent_stage=stage[k],
            cotangent_discharge=flow[k],
            cotangent_final_area=area[k],
            cotangent_final_discharge=end[k],
        )
        np.testing.assert_allclose(member.forward.stage, ref.forward.stage, atol=2e-6)
        assert member.forward.stations == ref.forward.stations
        for key in ref.__dataclass_fields__:
            if key != "forward":
                np.testing.assert_allclose(getattr(member, key), getattr(ref, key), rtol=3e-5, atol=2e-5, err_msg=key)
    # Adaptive steps tied across replicas must have independent clock derivatives.
    stacked = np.stack((np.zeros_like(stage[0]), stage[0]))
    b, a = venant.ensemble_vjp(
        [nets[0], nets[0]], backend=backend, duration=60, sample_interval=30, cotangent_stage=stacked
    )
    ref = nets[0].vjp(backend=backend, duration=60, sample_interval=30, cotangent_stage=stacked[1])
    np.testing.assert_allclose(a.d_bed, ref.d_bed, atol=1e-5)
    np.testing.assert_array_equal(b.d_bed, 0)


def test_ensemble_vjp_validation() -> None:
    assert venant.ensemble_vjp([], duration=1, sample_interval=1) == ()
    for bad in (np.ones((1, 2, 1)), np.ones((2, 2, 2)), np.full((2, 2, 1), np.nan)):
        with pytest.raises(ValueError, match="cotangent_stage"):
            venant.ensemble_vjp([_net(), _net()], duration=1, sample_interval=1, cotangent_stage=bad)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("metal", marks=pytest.mark.metal),
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("cuda-fp64", marks=pytest.mark.cuda),
    ],
)
def test_nested_device_recording_retains_multiple_windows(backend: venant.Backend) -> None:
    net = _net()
    weights = np.ones((4, 1))

    def objective(f: venant.Result):
        assert f.steps > 96
        net.vjp(duration=12, sample_interval=4, backend=backend, cotangent_stage=-weights)
        return f.stage.sum(), weights, None, None, None

    try:
        ref = net.vjp(duration=99, sample_interval=33, max_step=1, backend=backend, cotangent_stage=weights)
        _, got = venant.value_and_grad(net, objective, duration=99, sample_interval=33, max_step=1, backend=backend)
    except RuntimeError as exc:
        if "unavailable" in str(exc) or "no Metal device" in str(exc) or "no CUDA device" in str(exc):
            pytest.skip(str(exc))
        raise
    np.testing.assert_array_equal(got.forward.stage, ref.forward.stage)
    np.testing.assert_array_equal(got.d_bed, ref.d_bed)
    np.testing.assert_array_equal(got.d_boundary_samples, ref.d_boundary_samples)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("metal", marks=pytest.mark.metal),
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("cuda-fp64", marks=pytest.mark.cuda),
    ],
)
def test_host_checkpoint_fallback_paging(backend: venant.Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    net = _net()
    weights = np.ones((4, 1))
    try:
        ref = net.vjp(duration=99, sample_interval=33, max_step=1, backend=backend, cotangent_stage=weights)
    except RuntimeError as exc:
        if "unavailable" in str(exc) or "no Metal device" in str(exc) or "no CUDA device" in str(exc):
            pytest.skip(str(exc))
        raise
    # Cap device budget to 1 snapshot (~144 B) so remaining 24-step windows page to host memory.
    monkeypatch.setenv("VENANT_TRACE_BUDGET_BYTES", "160")
    paged = net.vjp(duration=99, sample_interval=33, max_step=1, backend=backend, cotangent_stage=weights)
    np.testing.assert_allclose(paged.forward.stage, ref.forward.stage, atol=1e-6)
    np.testing.assert_allclose(paged.d_bed, ref.d_bed, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(paged.d_manning, ref.d_manning, rtol=1e-5, atol=1e-6)


@pytest.mark.cuda
def test_cuda_cross_device_and_cross_thread_pullback() -> None:
    import ctypes
    import threading

    from venant._adjoint import _Recording
    from venant._core import _check_status, _get_library

    lib = _get_library()
    if lib.venant_cuda_device_count() < 2:
        pytest.skip("requires >= 2 CUDA devices")
    err = ctypes.create_string_buffer(1024)
    net = _net()
    case = net.to_case()
    weights = np.ones((3, 1))

    _check_status(lib.venant_select_cuda_device(1, err, len(err)), err)
    rec = _Recording(case, net, duration=60, sample_interval=30, backend="cuda", scheme="second")
    try:
        # Switch active device on calling thread to 0, then pull back from another thread too.
        _check_status(lib.venant_select_cuda_device(0, err, len(err)), err)
        got_main = rec.backward(weights, None, None, None)
        holder: list[venant.VJPResult] = []
        thread = threading.Thread(target=lambda: holder.append(rec.backward(weights, None, None, None)))
        thread.start()
        thread.join()
    finally:
        rec.close()
    ref = net.vjp(duration=60, sample_interval=30, backend="cuda", scheme="second", cotangent_stage=weights)
    np.testing.assert_allclose(got_main.d_bed, ref.d_bed, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(holder[0].d_bed, ref.d_bed, rtol=1e-6, atol=1e-6)


def test_partition_trace_rejects_cut_across_reach_or_junction() -> None:
    import ctypes

    from venant._adjoint import _Recording
    from venant._core import _check_status, _data_ptr, _get_library

    lib = _get_library()
    err = ctypes.create_string_buffer(1024)
    net = _net()
    case = net.to_case()
    rec = _Recording(case, None, duration=10, sample_interval=10, backend="cpu", scheme="first")
    try:
        bad_ends = np.array([3, len(case.cells)], dtype=np.uint32)
        status = lib.venant_partition_trace(rec.handle, _data_ptr(bad_ends), len(bad_ends), err, len(err))
        with pytest.raises(ValueError, match="cuts across connected cell link"):
            _check_status(status, err)
    finally:
        rec.close()

    jnet = venant.Network()
    for r in ("a", "b", "c"):
        jnet.add_reach(r, cells=4, dx=25, bed=0.0, width=10.0, initial_stage=2.0)
    jnet.add_junction("a", "right", "b", "right", "c", "left")
    jnet.add_wall("a", "left")
    jnet.add_wall("b", "left")
    jnet.add_wall("c", "right")
    jcase = jnet.to_case()
    jrec = _Recording(jcase, None, duration=10, sample_interval=10, backend="cpu", scheme="first")
    try:
        bad_j = np.array([4, 12], dtype=np.uint32)
        status = lib.venant_partition_trace(jrec.handle, _data_ptr(bad_j), len(bad_j), err, len(err))
        with pytest.raises(ValueError, match="cuts across 3-way junction"):
            _check_status(status, err)
    finally:
        jrec.close()


def test_dual_gpu_shard_bucketing_separates_divergent_courant_rates() -> None:
    from venant._adjoint import _partition_dual_gpu_shards

    def make_case(dx: float, depth: float, q: float) -> venant.Case:
        n = venant.Network()
        n.add_reach("r", cells=16, dx=dx, bed=0.0, width=20.0, initial_stage=depth, initial_discharge=q)
        n.add_wall("r", "left")
        n.add_wall("r", "right")
        return n.to_case()

    # Indices 0, 2 are slow-Courant; indices 1, 3 are fast-Courant.
    cases = [
        make_case(80.0, 0.8, 2.0),
        make_case(10.0, 10.0, 400.0),
        make_case(80.0, 0.9, 2.0),
        make_case(10.0, 9.5, 380.0),
    ]
    order, cut = _partition_dual_gpu_shards(cases)
    assert sorted(order) == [0, 1, 2, 3]
    assert set(order[:cut]) == {1, 3}
    assert set(order[cut:]) == {0, 2}


def test_cpu_fp32_adjoint_rejected() -> None:
    net = _net()
    with pytest.raises(ValueError, match="cpu-fp32"):
        net.vjp(duration=10, sample_interval=10, backend="cpu-fp32", cotangent_stage=np.ones((2, 1)))
    with pytest.raises(ValueError, match="cpu-fp32"):
        venant.ensemble_vjp(
            [net, net],
            duration=10,
            sample_interval=10,
            backend="cpu-fp32",
            cotangent_stage=[np.ones((2, 1)), np.ones((2, 1))],
        )


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=pytest.mark.metal)])
def test_pool_junction_ift_gradient_matches_fd(backend: venant.Backend) -> None:
    # Supercritical upstream inflow (Fr > 1) forces pool_junction; verify IFT pullback matches FD on bed and width.
    net = venant.Network()
    net.add_reach("up", cells=4, dx=30.0, bed=0.5, width=10.0, manning=0.02, initial_stage=1.5, initial_discharge=45.0)
    net.add_reach("trib", cells=4, dx=30.0, bed=0.5, width=8.0, manning=0.02, initial_stage=1.7, initial_discharge=10.0)
    net.add_reach("dn", cells=4, dx=30.0, bed=0.0, width=14.0, manning=0.02, initial_stage=2.0, initial_discharge=55.0)
    net.add_junction("up", "right", "trib", "right", "dn", "left")
    net.add_pulse_boundary("up", "left", "discharge", base=45.0)
    net.add_pulse_boundary("trib", "left", "discharge", base=10.0)
    net.add_pulse_boundary("dn", "right", "stage", base=2.0)
    net.add_gauge("g_dn", "dn", 45.0)

    try:
        ref = net.solve(duration=30.0, sample_interval=15.0, backend=backend, scheme="first")
        cot = np.ones_like(ref.stage)
        vjp = net.vjp(duration=30.0, sample_interval=15.0, backend=backend, scheme="first", cotangent_stage=cot)
    except RuntimeError as exc:
        if "unavailable" in str(exc) or "no Metal device" in str(exc):
            pytest.skip(str(exc))
        raise
    case = net.to_case()
    eps = 1e-5
    tol_abs = 1e-4 if backend == "cpu" else 2e-3
    tol_rel = 1e-3 if backend == "cpu" else 5e-3
    for name, col in (("bed", "bed"), ("width", "width")):
        v = np.zeros(len(case.cells))
        v[3] = 1.0  # upstream supercritical junction cell
        v[7] = 0.5  # tributary junction cell
        v[8] = -0.7  # downstream junction cell
        x0 = case.cells[col].copy()
        case.cells[col] = x0 + eps * v
        lp = float(np.sum(venant.solve(case, duration=30.0, sample_interval=15.0, backend="cpu", scheme="first").stage))
        case.cells[col] = x0 - eps * v
        lm = float(np.sum(venant.solve(case, duration=30.0, sample_interval=15.0, backend="cpu", scheme="first").stage))
        case.cells[col] = x0
        fd = (lp - lm) / (2.0 * eps)
        assert getattr(vjp, "d_" + name) @ v == pytest.approx(fd, abs=tol_abs, rel=tol_rel), name

    # All-dry 3-way junction exercises zero/ill-conditioned dR_dz guard without NaN.
    dry = venant.Network()
    dry.add_reach("up", cells=4, dx=30.0, bed=0.5, width=10.0, manning=0.02, initial_stage=0.5, initial_discharge=0.0)
    dry.add_reach("trib", cells=4, dx=30.0, bed=0.5, width=8.0, manning=0.02, initial_stage=0.5, initial_discharge=0.0)
    dry.add_reach("dn", cells=4, dx=30.0, bed=0.0, width=14.0, manning=0.02, initial_stage=0.0, initial_discharge=0.0)
    dry.add_junction("up", "right", "trib", "right", "dn", "left")
    dry.add_wall("up", "left")
    dry.add_wall("trib", "left")
    dry.add_wall("dn", "right")
    dry.add_gauge("g_dn", "dn", 45.0)
    dry_vjp = dry.vjp(
        duration=15.0, sample_interval=15.0, backend=backend, scheme="first", cotangent_stage=np.ones((2, 1))
    )
    assert np.isfinite(dry_vjp.d_bed).all()
    assert np.isfinite(dry_vjp.d_width).all()


def test_right_hand_d_storage_slope_at_zero_and_q0_zero_imex_continuity() -> None:
    net = venant.Network()
    x = np.arange(8, dtype=np.float64)
    net.add_reach(
        "r",
        dx=35.0,
        bed=0.02 * x,
        width=12.0 + 0.3 * x,
        side_slope=0.5,
        manning=0.03,
        storage_depth=1.0,
        storage_slope=0.0,
        initial_stage=2.5 + 0.01 * x + 0.002 * x**2,
        initial_discharge=0.0,
    )
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    net.add_gauge("mid", "r", 122.5)

    ref = net.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="second")
    cot = np.ones_like(ref.stage)
    vjp = net.vjp(duration=60.0, sample_interval=30.0, backend="cpu", scheme="second", cotangent_stage=cot)
    case = net.to_case()

    # Right-hand forward FD for storage_slope at 0+ when h > storage_depth.
    eps = 1e-6
    v_ss = np.ones(len(case.cells))
    base_loss = float(np.sum(ref.stage))
    case.cells["storage_slope"] = eps * v_ss
    plus_loss = float(
        np.sum(venant.solve(case, duration=60.0, sample_interval=30.0, backend="cpu", scheme="second").stage)
    )
    case.cells["storage_slope"] = 0.0
    fd_ss = (plus_loss - base_loss) / eps
    assert vjp.d_storage_slope @ v_ss == pytest.approx(fd_ss, abs=1e-5, rel=2e-3)

    # Central FD for initial_discharge at Q0 = 0 verifies imex_stage1 theta continuity
    # without confounding on the t=0 velocity limiter cone at (l, r) = (0, 0).
    eps_q = 1e-6
    v_q = np.where(np.arange(len(case.cells)) % 2 == 0, 1.0, -1.0)
    case.initial["discharge"] = eps_q * v_q
    lp = float(np.sum(venant.solve(case, duration=60.0, sample_interval=30.0, backend="cpu", scheme="second").stage))
    case.initial["discharge"] = -eps_q * v_q
    lm = float(np.sum(venant.solve(case, duration=60.0, sample_interval=30.0, backend="cpu", scheme="second").stage))
    case.initial["discharge"] = 0.0
    fd_q = (lp - lm) / (2.0 * eps_q)
    assert vjp.d_initial_discharge @ v_q == pytest.approx(fd_q, abs=1e-6, rel=1e-4)


def test_fp32_hydraulic_slope_shallow_long_reach_no_nan() -> None:
    # dx=1e4 and d(stage)=1e-8 yield slopes ~1e-12, where unscaled (l^2 + r^2)^2 ~ 1e-48 underflows FP32 to 0.
    net = venant.Network()
    x = np.arange(16, dtype=np.float64)
    net.add_reach(
        "shallow",
        dx=1.0e4,
        bed=0.0,
        width=20.0,
        manning=0.03,
        initial_stage=1e-3 + 1e-8 * x,
        initial_discharge=0.0,
    )
    net.add_wall("shallow", "left")
    net.add_wall("shallow", "right")
    net.add_gauge("mid", "shallow", 8.0e4)
    res = net.solve(duration=60.0, sample_interval=30.0, backend="cpu-fp32", scheme="second")
    assert np.isfinite(res.stage).all()
    assert np.isfinite(res.final_area).all()
    assert np.isfinite(res.final_discharge).all()
