"""Optional first-order bridges to tensor libraries."""

import numpy as np
import pytest

import venant


def _case() -> venant.Case:
    n = venant.Network()
    n.add_reach("r", dx=25, bed=np.linspace(0.2, 0.0, 7), width=15, manning=0.02, initial_stage=2, initial_discharge=10)
    n.add_pulse_boundary("r", "left", "discharge", base=10)
    n.add_pulse_boundary("r", "right", "stage", base=2)
    n.add_reach_gauges("r")
    return n.to_case()


def test_lazy_import() -> None:
    from venant import autodiff

    assert callable(autodiff.torch_solve)
    assert callable(autodiff.jax_solve)


def test_torch_multifield() -> None:
    torch = pytest.importorskip("torch")
    from venant.autodiff import torch_solve

    c = _case()
    x = torch.tensor(c.cells["bed"].copy(), requires_grad=True)
    y = torch.tensor(c.cells["manning"].copy(), requires_grad=True)
    s, _, _, q = torch_solve(c, {"bed": x, "manning": y}, duration=60, sample_interval=20, backend="cpu")
    (s.sum() + q.sum()).backward()
    ref = venant.case_vjp(
        c,
        duration=60,
        sample_interval=20,
        backend="cpu",
        cotangent_stage=np.ones((4, 7)),
        cotangent_final_discharge=np.ones(7),
    )
    np.testing.assert_allclose(x.grad.numpy(), ref.d_bed)
    np.testing.assert_allclose(y.grad.numpy(), ref.d_manning)


def test_jax_compiled_pullback() -> None:
    jax = pytest.importorskip("jax")
    from venant.autodiff import jax_solve

    c = _case()
    x = np.array(c.initial["discharge"], dtype=np.float32)

    def loss(q):
        stage, _, _, _ = jax_solve(c, {"initial_discharge": q}, duration=60, sample_interval=20, backend="cpu")
        return stage.sum()

    grad = jax.jit(jax.grad(loss))(x)
    ref = venant.case_vjp(c, duration=60, sample_interval=20, backend="cpu", cotangent_stage=np.ones((4, 7)))
    np.testing.assert_allclose(grad, ref.d_initial_discharge, atol=1e-6)


def test_torch_once_differentiable_rejects_second_order_graph() -> None:
    torch = pytest.importorskip("torch")
    from venant.autodiff import torch_solve

    c = _case()
    x = torch.tensor(c.cells["bed"].copy(), requires_grad=True)
    s, _, _, _ = torch_solve(c, {"bed": x}, duration=60, sample_interval=20, backend="cpu")
    with pytest.raises(RuntimeError, match="first-order gradients only"):
        torch.autograd.grad(s.sum() + (x * x).sum(), x, create_graph=True)


def test_jax_snapshots_mutable_case_and_coerces_timedelta() -> None:
    jax = pytest.importorskip("jax")
    from venant.autodiff import jax_solve

    c = _case()
    x = np.array(c.initial["discharge"], dtype=np.float32)

    def f(q):
        s, _, _, _ = jax_solve(
            c,
            {"initial_discharge": q},
            duration=np.timedelta64(60, "s"),
            sample_interval=np.timedelta64(20, "s"),
            backend="cpu",
        )
        return s

    y0, vjp_fn = jax.vjp(f, x)
    ref = venant.case_vjp(c, duration=60, sample_interval=20, backend="cpu", cotangent_stage=np.ones_like(y0))
    # Mutate c in-place before invoking pullback; snapshot must isolate linearization point.
    c.cells["width"] *= 3.5
    (grad,) = vjp_fn(np.ones_like(y0))
    np.testing.assert_allclose(grad, ref.d_initial_discharge, atol=1e-6)


def _storage_case() -> venant.Case:
    n = venant.Network()
    n.add_reach("r", dx=40, bed=np.linspace(0.4, 0.0, 8), width=10, manning=0.025, initial_stage=2.8)
    n.add_pulse_boundary("r", "left", "discharge", base=25.0)
    n.add_pulse_boundary("r", "right", "stage", base=2.5)
    n.add_gauge("mid", "r", distance_m=160.0)
    n.add_storage_cell("p1", elevations=[0.8, 4.0], volumes=[0.0, 16000.0], initial_stage=1.8, rainfall=1.5)
    n.add_storage_cell("p2", elevations=[0.6, 4.0], volumes=[0.0, 12000.0], initial_stage=1.2, rainfall=0.5)
    n.add_levee_link("r", "p1", crest=2.1, length=30.0, distance_m=160.0, discharge_coeff=0.58)
    n.add_storage_link("p1", "p2", crest=1.1, width=5.0, kind="orifice", opening=0.6, discharge_coeff=0.62)
    return n.to_case()


def test_autodiff_fields_cover_vjp_and_storage_helpers() -> None:
    from venant import autodiff
    from venant._adjoint import VJPResult

    vjp_fields = {name.removeprefix("d_") for name in VJPResult.__dataclass_fields__ if name.startswith("d_")}
    assert set(autodiff._FIELDS) == vjp_fields

    c = _storage_case()
    snap = autodiff._snapshot_case(c)
    c.storage_cells["initial_volume"] += 999.0
    c.storage_links["crest"] += 5.0
    assert not np.allclose(snap.storage_cells["initial_volume"], c.storage_cells["initial_volume"])
    assert not np.allclose(snap.storage_links["crest"], c.storage_links["crest"])

    params = {
        "storage_initial": snap.storage_cells["initial_volume"] + 10.0,
        "storage_rainfall": snap.storage_cells["rainfall"] + 0.25,
        "storage_link_crest": snap.storage_links["crest"] + 0.05,
        "storage_link_width": snap.storage_links["width"] + 0.5,
        "storage_link_coeff": snap.storage_links["discharge_coeff"] + 0.02,
    }
    names = autodiff._inputs(snap, params)
    updated = autodiff._apply(snap, names, tuple(params.values()))
    np.testing.assert_allclose(updated.storage_cells["initial_volume"], params["storage_initial"])
    np.testing.assert_allclose(updated.storage_cells["rainfall"], params["storage_rainfall"])
    np.testing.assert_allclose(updated.storage_links["crest"], params["storage_link_crest"])
    np.testing.assert_allclose(updated.storage_links["width"], params["storage_link_width"])
    np.testing.assert_allclose(updated.storage_links["discharge_coeff"], params["storage_link_coeff"])

    with pytest.raises(ValueError, match="must have shape"):
        autodiff._inputs(snap, {"storage_initial": np.zeros(1)})

    res = venant.solve(updated, duration=60, sample_interval=20, backend="cpu")
    assert len(autodiff._outputs(res)) == 4
    out6 = autodiff._outputs(res, include_storage=True)
    assert len(out6) == 6
    np.testing.assert_array_equal(out6[4], res.storage_stage)
    np.testing.assert_array_equal(out6[5], res.storage_volume)


def test_torch_storage_parameters_and_outputs() -> None:
    torch = pytest.importorskip("torch")
    from venant.autodiff import torch_solve

    c = _storage_case()
    v0 = torch.tensor(c.storage_cells["initial_volume"].copy(), requires_grad=True)
    rain = torch.tensor(c.storage_cells["rainfall"].copy(), requires_grad=True)
    crest = torch.tensor(c.storage_links["crest"].copy(), requires_grad=True)
    width = torch.tensor(c.storage_links["width"].copy(), requires_grad=True)
    coeff = torch.tensor(c.storage_links["discharge_coeff"].copy(), requires_grad=True)
    s, _, _, _, ss, sv = torch_solve(
        c,
        {
            "storage_initial": v0,
            "storage_rainfall": rain,
            "storage_link_crest": crest,
            "storage_link_width": width,
            "storage_link_coeff": coeff,
        },
        include_storage=True,
        duration=60,
        sample_interval=20,
        backend="cpu",
    )
    (s.sum() + ss.sum() + 1e-3 * sv.sum()).backward()
    ref = venant.case_vjp(
        c,
        duration=60,
        sample_interval=20,
        backend="cpu",
        cotangent_stage=np.ones((4, len(c.gauges))),
        cotangent_storage_stage=np.ones((4, 2)),
        cotangent_storage_volume=np.full((4, 2), 1e-3),
    )
    np.testing.assert_allclose(v0.grad.numpy(), ref.d_storage_initial)
    np.testing.assert_allclose(rain.grad.numpy(), ref.d_storage_rainfall)
    np.testing.assert_allclose(crest.grad.numpy(), ref.d_storage_link_crest)
    np.testing.assert_allclose(width.grad.numpy(), ref.d_storage_link_width)
    np.testing.assert_allclose(coeff.grad.numpy(), ref.d_storage_link_coeff)


def test_jax_storage_parameters_and_outputs() -> None:
    jax = pytest.importorskip("jax")
    from venant.autodiff import jax_solve

    c = _storage_case()
    rain = np.array(c.storage_cells["rainfall"], dtype=np.float32)
    crest = np.array(c.storage_links["crest"], dtype=np.float32)

    def loss(r, cr):
        s, _, _, _, ss, sv = jax_solve(
            c,
            {"storage_rainfall": r, "storage_link_crest": cr},
            include_storage=True,
            duration=60,
            sample_interval=20,
            backend="cpu",
        )
        return s.sum() + ss.sum() + 1e-3 * sv.sum()

    g_r, g_cr = jax.jit(jax.grad(loss, argnums=(0, 1)))(rain, crest)
    ref = venant.case_vjp(
        c,
        duration=60,
        sample_interval=20,
        backend="cpu",
        cotangent_stage=np.ones((4, len(c.gauges))),
        cotangent_storage_stage=np.ones((4, 2)),
        cotangent_storage_volume=np.full((4, 2), 1e-3),
    )
    np.testing.assert_allclose(g_r, ref.d_storage_rainfall, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(g_cr, ref.d_storage_link_crest, rtol=1e-4, atol=1e-5)
