"""Checkpointed discrete reverse mode with cotangents in SI units."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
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
    resolve_backend,
    sample_times,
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


# One persistent thread per device keeps the native thread-local CUDA workspace
# on its owning GPU and leaves the calling thread's device selection alone.
_cuda_workers = tuple(ThreadPoolExecutor(max_workers=1) for _ in range(2))
Cotangents = Sequence[np.ndarray | None] | np.ndarray | None


def ensemble_vjp(
    networks: Sequence[Network],
    *,
    duration: Any,
    sample_interval: Any,
    cotangent_stage: Cotangents = None,
    cotangent_discharge: Cotangents = None,
    cotangent_final_area: Cotangents = None,
    cotangent_final_discharge: Cotangents = None,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> tuple[VJPResult, ...]:
    """Differentiate disjoint events, returning gradients in input table order.

    GPU events on each device share the most restrictive step, as in
    solve_ensemble. Clock adjoints are local to each event. Timing and
    integrated volume statistics describe the whole device batch.
    """
    from ._ensemble import _pack_cases, _unpack_member_result

    count = len(networks)
    if not count:
        return ()
    duration = coerce_duration_seconds(duration, name="duration")
    sample_interval = coerce_duration_seconds(sample_interval, name="sample_interval")
    frames = len(sample_times(duration, sample_interval))
    # A repeated network is immutable for the duration of a VJP. Assemble
    # its tables once even when many observations have different weights.
    assembled: dict[int, Case] = {}
    for net in networks:
        if id(net) not in assembled:
            assembled[id(net)] = net.to_case()
    cases = [assembled[id(net)] for net in networks]
    resolved = resolve_backend(backend, cell_count=sum(len(c.cells) for c in cases), scheme=scheme, metallib=metallib)
    options: dict[str, Any] = dict(
        duration=duration,
        sample_interval=sample_interval,
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
        cpu_threads=cpu_threads,
        batch_steps=batch_steps,
        metallib=metallib,
    )

    def validate(xs: Cotangents, label: str, gauge: bool) -> list[np.ndarray | None]:
        if xs is None:
            return [None] * count
        if (isinstance(xs, np.ndarray) and not xs.ndim) or len(xs) != count:
            raise ValueError(f"{label} requires {count} entries")
        return [
            _cotangent(x, (frames, len(net._gauges)) if gauge else (len(c.cells),), f"{label}[{i}]")
            for i, (x, net, c) in enumerate(zip(xs, networks, cases))
        ]

    stages = validate(cotangent_stage, "cotangent_stage", True)
    flows = validate(cotangent_discharge, "cotangent_discharge", True)
    areas = validate(cotangent_final_area, "cotangent_final_area", False)
    finals = validate(cotangent_final_discharge, "cotangent_final_discharge", False)
    if resolved in ("cpu", "cpu-fp32") or count == 1:
        return tuple(
            _value_and_grad(c, net, lambda _: (0.0, stages[i], flows[i], areas[i], finals[i]), **options)[1]
            for i, (c, net) in enumerate(zip(cases, networks))
        )

    def shard(start: int, stop: int, device: int | None = None) -> tuple[VJPResult, ...]:
        lib = _get_library()
        err = ctypes.create_string_buffer(1024)
        if device is not None:
            _check_status(lib.venant_select_cuda_device(device, err, len(err)), err)
        packed, cells, gauges = _pack_cases(cases[start:stop])
        recording = _Recording(packed, None, **options)
        try:
            ends = np.asarray(cells[1:], dtype=np.uint32)
            _check_status(lib.venant_partition_trace(recording.handle, _data_ptr(ends), len(ends), err, len(err)), err)

            def stack(xs: list[np.ndarray | None], gauge: bool) -> np.ndarray | None:
                if all(x is None for x in xs[start:stop]):
                    return None
                # Transpose the interpolated observations once in packed
                # order. Each raw gauge belongs to exactly one event.
                if not gauge:
                    return np.concatenate(
                        [
                            x if x is not None else np.zeros(len(c.initial))
                            for x, c in zip(xs[start:stop], cases[start:stop])
                        ]
                    )
                data = np.concatenate(
                    [
                        x if x is not None else np.zeros((frames, len(net._gauges)))
                        for x, net in zip(xs[start:stop], networks[start:stop])
                    ],
                    axis=1,
                )
                specs = tuple(g for net in networks[start:stop] for g in net._gauges)
                return _transpose(specs, data, gauges[-1])

            v = recording.backward(stack(stages, True), stack(flows, True), stack(areas, False), stack(finals, False))
        finally:
            recording.close()
        out = []
        b = t = s = 0
        raw = v.forward
        for j, c in enumerate(cases[start:stop]):
            cc, gg = slice(cells[j], cells[j + 1]), slice(gauges[j], gauges[j + 1])
            bb = slice(b, b + len(c.boundaries))
            tt = slice(t, t + len(c.boundary_samples))
            ss = slice(s, s + len(c.sources))
            forward = _unpack_member_result(
                networks[start + j],
                c.cells,
                raw,
                raw.stage[:, gg],
                raw.discharge[:, gg],
                raw.final_area[cc],
                raw.final_discharge[cc],
            )
            out.append(
                VJPResult(
                    forward,
                    v.d_bed[cc],
                    v.d_width[cc],
                    v.d_side_slope[cc],
                    v.d_manning[cc],
                    v.d_storage_depth[cc],
                    v.d_storage_slope[cc],
                    v.d_initial_area[cc],
                    v.d_initial_discharge[cc],
                    v.d_boundary_base[bb],
                    v.d_boundary_samples[tt],
                    v.d_source_base[ss],
                    v.d_source_scale[ss],
                )
            )
            b, t, s = bb.stop, tt.stop, ss.stop
        return tuple(out)

    if resolved in ("cuda", "cuda-fp64") and count >= 4 and _get_library().venant_cuda_device_count() >= 2:
        options["backend"] = resolved
        # Place the largest events first on the less loaded device.
        # Reorder all four seeds together and restore caller order on return.
        sizes = [len(c.cells) for c in cases]
        groups: tuple[list[int], list[int]] = ([], [])
        load = [0, 0]
        for i in sorted(range(count), key=sizes.__getitem__, reverse=True):
            target = int(load[1] < load[0])
            groups[target].append(i)
            load[target] += sizes[i]
        cut = len(groups[0])
        order = groups[0] + groups[1]
        networks = [networks[i] for i in order]
        cases = [cases[i] for i in order]
        stages = [stages[i] for i in order]
        flows = [flows[i] for i in order]
        areas = [areas[i] for i in order]
        finals = [finals[i] for i in order]
        left = _cuda_workers[0].submit(shard, 0, cut, 0)
        right = _cuda_workers[1].submit(shard, cut, count, 1)
        wait((left, right))
        joined = left.result() + right.result()
        return tuple(joined[i] for i in np.argsort(order))
    return shard(0, count)
