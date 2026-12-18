"""Invert Manning roughness from gauge stage observations using discrete adjoints.

Generates synthetic downstream stage observations at true roughness n = 0.034,
then recovers n from a misspecified initial guess (n = 0.022) via L-BFGS-B and
exact checkpointed reverse-mode gradients (`venant.value_and_grad`).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
import venant


def build_network(manning: float) -> venant.Network:
    bed = np.linspace(3.0, 0.0, 60)
    net = venant.Network()
    net.add_reach("main", dx=200.0, bed=bed, width=40.0, side_slope=2.0, manning=manning, initial_stage=bed + 2.0)
    net.add_pulse_boundary("main", "left", "discharge", base=120.0, amplitude=300.0, start=600.0, duration=7200.0)
    net.add_normal_boundary("main", "right", slope=2.5e-4)
    net.add_gauge("mid", "main", distance_m=6000.0)
    net.add_gauge("downstream", "main", distance_m=10000.0)
    return net


def main() -> None:
    duration = 10800.0
    sample_interval = 600.0
    true_n = 0.034
    init_n = 0.022

    obs_stage = (
        build_network(true_n)
        .solve(duration=duration, sample_interval=sample_interval, backend="cpu", scheme="second")
        .stage
    )

    def objective_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        n_val = float(x[0])
        net = build_network(n_val)

        def loss_fn(res: venant.Result):
            resid = res.stage[1:] - obs_stage[1:]
            cot_stage = np.zeros_like(res.stage)
            cot_stage[1:] = resid
            return 0.5 * float(np.sum(resid * resid)), cot_stage, None, None, None

        loss_val, vjp = venant.value_and_grad(
            net, loss_fn, duration=duration, sample_interval=sample_interval, backend="auto", scheme="second"
        )
        grad_n = float(np.sum(vjp.d_manning))
        return loss_val, np.array([grad_n], dtype=np.float64)

    opt = minimize(
        objective_and_grad,
        x0=np.array([init_n]),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.010, 0.080)],
        options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 15},
    )

    print(f"True Manning n:      {true_n:.6f}")
    print(f"Initial guess:       {init_n:.6f}")
    print(f"Recovered Manning n: {opt.x[0]:.6f} (error = {abs(opt.x[0] - true_n):.2e})")
    print(f"Iterations: {opt.nit} | final loss: {opt.fun:.2e} | converged: {opt.success}")


if __name__ == "__main__":
    main()
