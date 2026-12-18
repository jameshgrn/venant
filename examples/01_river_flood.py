"""Simulate a flood wave through a two-tributary river confluence.

Demonstrates the standard venant workflow:
1. Build reaches, a 3-way junction, boundaries, and gauges.
2. Compute steady gradually varied backwater initial conditions (`warm_start`).
3. Run pre-flight hydraulic diagnostics (`inspect`).
4. Advance unsteady 2nd-order Saint-Venant flow (`solve`).
"""

from __future__ import annotations

import time
import numpy as np
import venant


def main() -> None:
    net = venant.Network()

    # Mainstem upstream tributary (10 km, bed drops 2.0 m)
    bed_up = np.linspace(12.0, 10.0, 50)
    net.add_reach(
        "upper_main", dx=200.0, bed=bed_up, width=45.0, side_slope=2.0, manning=0.030, initial_stage=bed_up + 2.0
    )

    # Tributary joining at the confluence (6 km, bed drops 1.5 m)
    bed_trib = np.linspace(11.5, 10.0, 30)
    net.add_reach(
        "tributary", dx=200.0, bed=bed_trib, width=25.0, side_slope=2.0, manning=0.032, initial_stage=bed_trib + 1.5
    )

    # Downstream mainstem below confluence (16 km, bed drops 3.2 m)
    bed_dn = np.linspace(10.0, 6.8, 80)
    net.add_reach(
        "lower_main", dx=200.0, bed=bed_dn, width=65.0, side_slope=2.0, manning=0.028, initial_stage=bed_dn + 2.2
    )

    net.add_junction("upper_main", "right", "tributary", "right", "lower_main", "left")

    # Upstream flood hydrographs + downstream normal-depth outflow
    net.add_pulse_boundary(
        "upper_main", "left", "discharge", base=180.0, amplitude=420.0, start=1800.0, duration=14400.0
    )
    net.add_pulse_boundary("tributary", "left", "discharge", base=60.0, amplitude=190.0, start=3600.0, duration=10800.0)
    net.add_normal_boundary("lower_main", "right", slope=2.0e-4)

    net.add_gauge("above_confluence", "upper_main", distance_m=8000.0)
    net.add_gauge("below_confluence", "lower_main", distance_m=4000.0)
    net.add_gauge("outlet", "lower_main", distance_m=14000.0)

    duration = 28800.0  # 8 hours
    net.warm_start()
    diags = net.inspect(duration=duration)
    errors = [d for d in diags if d.severity == "error"]
    if errors:
        raise RuntimeError(f"Network inspection failed: {errors}")

    t0 = time.perf_counter()
    res = net.solve(duration=duration, sample_interval=600.0, backend="auto", scheme="second")
    wall_ms = (time.perf_counter() - t0) * 1e3

    print(f"Device: {res.device} | steps: {res.steps} | wall: {wall_ms:.1f} ms")
    print(f"Volume residual: {res.volume_residual:.2e} m^3")
    for i, name in enumerate(res.gauge_names):
        peak_idx = int(np.argmax(res.stage[:, i]))
        print(
            f"  {name:18s} peak stage = {res.stage[peak_idx, i]:6.2f} m "
            f"(t = {res.times[peak_idx] / 3600.0:4.2f} h), "
            f"peak Q = {np.max(res.discharge[:, i]):6.1f} m^3/s, "
            f"max Fr = {np.max(res.froude[:, i]):4.2f}"
        )


if __name__ == "__main__":
    main()
