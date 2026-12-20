"""Run a 64-member parameter ensemble in a single packed GPU/CPU dispatch.

Sweeps Manning roughness and inflow multipliers across a 25 km reach and
reports crest-stage quantiles alongside single-dispatch throughput. Each
member starts from the steady backwater profile of its own roughness and
inflow (`warm_start=True`), so the spread is sensitivity, not spin-up.
"""

from __future__ import annotations

import time
import numpy as np
import venant


def main() -> None:
    n_cells = 125
    bed = np.linspace(5.0, 0.0, n_cells)

    net = venant.Network()
    net.add_reach("main", dx=200.0, bed=bed, width=50.0, side_slope=2.0, manning=0.030, initial_stage=bed + 2.0)
    net.add_pulse_boundary("main", "left", "discharge", base=150.0, amplitude=550.0, start=1800.0, duration=14400.0)
    net.add_normal_boundary("main", "right", slope=2.0e-4)
    net.add_gauge("mid", "main", distance_m=12500.0)
    net.add_gauge("downstream", "main", distance_m=22500.0)

    rng = np.random.default_rng(42)
    members = 64
    params = {
        "run_id": [f"m{i:02d}" for i in range(members)],
        "manning_scale": rng.uniform(0.80, 1.25, size=members),
        "inflow_scale": rng.uniform(0.90, 1.10, size=members),
    }

    t0 = time.perf_counter()
    # warm_start=True solves each member's steady state after its parameters are applied, before the dispatch.
    ens = venant.sweep_ensemble(
        net, params, duration=21600.0, sample_interval=600.0, warm_start=True, backend="auto", scheme="second"
    )
    wall_ms = (time.perf_counter() - t0) * 1e3

    crest_dn = np.array([float(np.max(r.stage[:, 1])) for r in ens.results])
    q10, q50, q90 = np.percentile(crest_dn, [10.0, 50.0, 90.0])
    print(f"Device: {ens.device} | members: {members} | total wall: {wall_ms:.1f} ms")
    print(f"Per-member wall time: {wall_ms / members:.2f} ms")
    print(f"Downstream crest stage quantiles: p10={q10:.3f} m, p50={q50:.3f} m, p90={q90:.3f} m")


if __name__ == "__main__":
    main()
