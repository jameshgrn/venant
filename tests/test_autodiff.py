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
