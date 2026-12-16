"""Checkpointed discrete reverse mode with cotangents in SI units."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._core import (
    CELL_DTYPE,
    STATE_DTYPE,
    Backend,
    Case,
    Result,
    Scheme,
    _check_status,
    _data_ptr,
    _get_library,
    solve,
)
from ._time import coerce_duration_seconds

if TYPE_CHECKING:
    from . import Network, _GaugeSpec

Loss = Callable[[Result], tuple[float, Any, Any, Any, Any]]


@dataclass(frozen=True, slots=True)
class VJPResult:
    """Case derivatives. Geometry partials hold the initial area fixed."""

    forward: Result
    d_bed: np.ndarray
    d_width: np.ndarray
    d_side_slope: np.ndarray
    d_manning: np.ndarray
    d_storage_depth: np.ndarray
    d_storage_slope: np.ndarray
    d_initial_area: np.ndarray
    d_initial_discharge: np.ndarray
    d_boundary_base: np.ndarray
    d_boundary_samples: np.ndarray
    d_source_base: np.ndarray
    d_source_scale: np.ndarray


def _cotangent(x: Any, shape: tuple[int, ...], label: str) -> np.ndarray | None:
    if x is None:
        return None
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{label} must be finite with shape {shape}, got {a.shape}")
    return np.ascontiguousarray(a)


def _transpose(gauges: tuple[_GaugeSpec, ...], a: np.ndarray | None, count: int) -> np.ndarray | None:
    if a is None or a.shape[1] == count:
        return a
    out = np.empty((a.shape[0], count))
    cursor = 0
    for i, g in enumerate(gauges):
        if g.right_cell is None:
            out[:, cursor] = a[:, i]
            cursor += 1
        else:
            out[:, cursor] = (1 - g.weight) * a[:, i]
            out[:, cursor + 1] = g.weight * a[:, i]
            cursor += 2
    return out


class _Recording:
    def __init__(self, case: Case, network: Network | None, **options: Any) -> None:
        self.handle = ctypes.c_void_p()
        # The caller may reuse or mutate the tables inside a loss callback.
        # Native output capacities must always match the recorded trajectory.
        self.initial_area = case.initial["area"].copy()
        self.gauges = tuple(network._gauges) if network is not None else ()
        self.raw_count = len(case.gauges)
        self.sizes = (len(case.boundaries), len(case.boundary_samples), len(case.sources))
        options.setdefault("scheme", "second")
        for key in ("duration", "sample_interval"):
            if key in options:
                options[key] = coerce_duration_seconds(options[key], name=key)
        raw = solve(case, _trajectory=self.handle, **options)
        self.forward = network._interpolate_result(case, raw) if network is not None else raw
        self.gauge_shape = self.forward.stage.shape

    def close(self) -> None:
        if self.handle.value:
            _get_library().venant_release_trajectory(self.handle)
            self.handle.value = None

    def __del__(self) -> None:
        self.close()

    def backward(self, cs: Any, cq: Any, ca: Any, cf: Any) -> VJPResult:
        if not self.handle.value:
            raise RuntimeError("trajectory has been released")
        f = self.forward
        s = _cotangent(cs, self.gauge_shape, "cotangent_stage")
        q = _cotangent(cq, self.gauge_shape, "cotangent_discharge")
        if self.gauges:
            s = _transpose(self.gauges, s, self.raw_count)
            q = _transpose(self.gauges, q, self.raw_count)
        a = _cotangent(ca, self.initial_area.shape, "cotangent_final_area")
        z = _cotangent(cf, self.initial_area.shape, "cotangent_final_discharge")
        cells = np.empty(len(self.initial_area), dtype=CELL_DTYPE)
        initial = np.empty(len(self.initial_area), dtype=STATE_DTYPE)
        b, values, bases = (np.empty(n) for n in self.sizes)
        scales = np.empty_like(bases)
        err = ctypes.create_string_buffer(1024)
        arrays = (s, q, a, z, cells, initial, b, values, bases, scales)
        status = _get_library().venant_pullback(
            self.handle, *(None if x is None else _data_ptr(x) for x in arrays), err, len(err)
        )
        _check_status(status, err)
        # Transpose the dry-state projection, taking the midpoint at zero.
        initial["area"][self.initial_area == 0] *= 0.5
        initial["area"][self.initial_area < 0] = 0
        return VJPResult(
            f,
            cells["bed"],
            cells["width"],
            cells["side_slope"],
            cells["manning"],
            cells["storage_depth"],
            cells["storage_slope"],
            initial["area"],
            initial["discharge"],
            b,
            values,
            bases,
            scales,
        )


def _value_and_grad(case: Case, network: Network | None, loss_fn: Loss, **options: Any) -> tuple[float, VJPResult]:
    recording = _Recording(case, network, **options)
    try:
        value, cs, cq, ca, cf = loss_fn(recording.forward)
        return float(value), recording.backward(cs, cq, ca, cf)
    finally:
        recording.close()


def case_value_and_grad(
    case: Case, loss_fn: Loss, *, duration: Any, sample_interval: Any, **options: Any
) -> tuple[float, VJPResult]:
    """Call loss_fn once on the retained primal. Return its scalar value and pullback."""
    return _value_and_grad(case, None, loss_fn, duration=duration, sample_interval=sample_interval, **options)


def case_vjp(
    case: Case,
    *,
    duration: Any,
    sample_interval: Any,
    cotangent_stage: Any = None,
    cotangent_discharge: Any = None,
    cotangent_final_area: Any = None,
    cotangent_final_discharge: Any = None,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> VJPResult:
    """Apply the transpose of the discrete solve Jacobian. Omitted cotangents are zero."""
    return case_value_and_grad(
        case,
        lambda _: (0.0, cotangent_stage, cotangent_discharge, cotangent_final_area, cotangent_final_discharge),
        duration=duration,
        sample_interval=sample_interval,
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
        cpu_threads=cpu_threads,
        batch_steps=batch_steps,
        metallib=metallib,
    )[1]


def value_and_grad(
    net: Network, loss_fn: Loss, *, duration: Any, sample_interval: Any, **options: Any
) -> tuple[float, VJPResult]:
    """Differentiate a scalar loss expressed on interpolated network observations."""
    return _value_and_grad(net.to_case(), net, loss_fn, duration=duration, sample_interval=sample_interval, **options)


def network_vjp(
    net: Network,
    *,
    cotangent_stage: Any = None,
    cotangent_discharge: Any = None,
    cotangent_final_area: Any = None,
    cotangent_final_discharge: Any = None,
    **options: Any,
) -> VJPResult:
    return value_and_grad(
        net,
        lambda _: (0.0, cotangent_stage, cotangent_discharge, cotangent_final_area, cotangent_final_discharge),
        **options,
    )[1]
