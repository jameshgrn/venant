"""Discrete adjoints on raw and interpolated observations."""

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
@pytest.mark.parametrize("backend", ["metal", "cuda", "cuda-fp64"])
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
