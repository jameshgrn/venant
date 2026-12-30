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
    _ERR_BUF_CAP,
    CELL_DTYPE,
    DRY_DEPTH,
    GRAVITY,
    INVALID_SECTION,
    SECTION_GRAD_DTYPE,
    STATE_DTYPE,
    STORAGE_LINK_GRAD_DTYPE,
    STRUCTURE_GRAD_DTYPE,
    Backend,
    Case,
    Result,
    Scheme,
    _check_status,
    _data_ptr,
    _get_library,
    depth_from_total_area,
    resolve_backend,
    sample_times,
    section_depth_from_area,
    section_hydraulics_from_depth,
    solve,
)
from ._time import coerce_duration_seconds

if TYPE_CHECKING:
    from . import Network, _GaugeSpec

Loss = Callable[[Result], tuple[float, Any, Any, Any, Any] | tuple[float, Any, Any, Any, Any, Any, Any]]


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
    d_structure_crest: np.ndarray
    d_structure_width: np.ndarray
    d_structure_coeff: np.ndarray
    d_structure_base: np.ndarray
    d_n_left: np.ndarray
    d_n_main: np.ndarray
    d_n_right: np.ndarray
    d_storage_initial: np.ndarray
    d_storage_rainfall: np.ndarray
    d_storage_link_crest: np.ndarray
    d_storage_link_width: np.ndarray
    d_storage_link_coeff: np.ndarray


def _cotangent(x: Any, shape: tuple[int, ...], label: str) -> np.ndarray | None:
    if x is None:
        return None
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{label} must be finite with shape {shape}, got {a.shape}")
    return np.ascontiguousarray(a)


def _transpose(gauges: tuple[_GaugeSpec, ...], a: np.ndarray | None, count: int) -> np.ndarray | None:
    """Stage cotangents of gauges onto their raw columns: linear between the bracketing cells."""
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


def _transpose_discharge(gauges: tuple[_GaugeSpec, ...], a: np.ndarray | None, count: int) -> np.ndarray | None:
    """Discharge cotangents of gauges onto their raw columns: all of it on the cell that holds the gauge."""
    if a is None or a.shape[1] == count:
        return a
    out = np.zeros((a.shape[0], count))
    cursor = 0
    for i, g in enumerate(gauges):
        out[:, cursor + (1 if g.in_right else 0)] = a[:, i]
        cursor += 1 if g.right_cell is None else 2
    return out


class _Recording:
    def __init__(self, case: Case, network: Network | None, **options: Any) -> None:
        self.handle = ctypes.c_void_p()
        self._release = _get_library().venant_release_trajectory
        # The caller may reuse or mutate the tables inside a loss callback.
        # Native output capacities must always match the recorded trajectory.
        self.initial_area = case.initial["area"].copy()
        self.gauges = tuple(network._gauges) if network is not None else ()
        self.raw_count = len(case.gauges)
        self.sizes = (
            len(case.boundaries),
            len(case.boundary_samples),
            len(case.sources),
            len(case.structures),
            len(case.cell_sections),
            len(case.storage_cells),
            len(case.storage_links),
        )
        options.setdefault("scheme", "second")
        for key in ("duration", "sample_interval"):
            if key in options:
                options[key] = coerce_duration_seconds(options[key], name=key)
        raw = solve(case, _trajectory=self.handle, **options)
        try:
            self.forward = network._interpolate_result(case, raw) if network is not None else raw
            self.gauge_shape = self.forward.stage.shape
            self.storage_shape = self.forward.storage_stage.shape
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.handle.value:
            self._release(self.handle)
            self.handle.value = None

    def __del__(self) -> None:
        self.close()

    def backward(
        self,
        cs: Any,
        cq: Any,
        ca: Any,
        cf: Any,
        css: Any = None,
        csv: Any = None,
    ) -> VJPResult:
        if not self.handle.value:
            raise RuntimeError("trajectory has been released")
        f = self.forward
        s = _cotangent(cs, self.gauge_shape, "cotangent_stage")
        q = _cotangent(cq, self.gauge_shape, "cotangent_discharge")
        if self.gauges:
            s = _transpose(self.gauges, s, self.raw_count)
            q = _transpose_discharge(self.gauges, q, self.raw_count)
        a = _cotangent(ca, self.initial_area.shape, "cotangent_final_area")
        z = _cotangent(cf, self.initial_area.shape, "cotangent_final_discharge")
        st_s = _cotangent(css, self.storage_shape, "cotangent_storage_stage")
        st_v = _cotangent(csv, self.storage_shape, "cotangent_storage_volume")
        cells = np.empty(len(self.initial_area), dtype=CELL_DTYPE)
        initial = np.empty(len(self.initial_area), dtype=STATE_DTYPE)
        b, values, bases = (np.empty(n) for n in self.sizes[:3])
        scales = np.empty_like(bases)
        structs = np.empty(self.sizes[3], dtype=STRUCTURE_GRAD_DTYPE)
        sec_grads = np.empty(self.sizes[4], dtype=SECTION_GRAD_DTYPE)
        s_init = np.empty(self.sizes[5], dtype=np.float64)
        s_rain = np.empty(self.sizes[5], dtype=np.float64)
        s_links = np.empty(self.sizes[6], dtype=STORAGE_LINK_GRAD_DTYPE)
        err = ctypes.create_string_buffer(_ERR_BUF_CAP)
        arrays = (
            s,
            q,
            a,
            z,
            st_s,
            st_v,
            cells,
            initial,
            b,
            values,
            bases,
            scales,
            structs,
            sec_grads,
            s_init,
            s_rain,
            s_links,
        )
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
            structs["crest"].copy(),
            structs["width"].copy(),
            structs["discharge_coeff"].copy(),
            structs["base"].copy(),
            sec_grads["n_left"].copy(),
            sec_grads["n_main"].copy(),
            sec_grads["n_right"].copy(),
            s_init,
            s_rain,
            s_links["crest"].copy(),
            s_links["width"].copy(),
            s_links["discharge_coeff"].copy(),
        )


def _value_and_grad(case: Case, network: Network | None, loss_fn: Loss, **options: Any) -> tuple[float, VJPResult]:
    recording = _Recording(case, network, **options)
    try:
        res_tuple = loss_fn(recording.forward)
        if len(res_tuple) == 5:
            value, cs, cq, ca, cf = res_tuple
            css = csv = None
        elif len(res_tuple) == 7:
            value, cs, cq, ca, cf, css, csv = res_tuple
        else:
            raise ValueError("loss_fn must return a 5-tuple or 7-tuple (value, cs, cq, ca, cf[, css, csv])")
        return float(value), recording.backward(cs, cq, ca, cf, css, csv)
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
    cotangent_storage_stage: Any = None,
    cotangent_storage_volume: Any = None,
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
        lambda _: (
            0.0,
            cotangent_stage,
            cotangent_discharge,
            cotangent_final_area,
            cotangent_final_discharge,
            cotangent_storage_stage,
            cotangent_storage_volume,
        ),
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
    cotangent_storage_stage: Any = None,
    cotangent_storage_volume: Any = None,
    **options: Any,
) -> VJPResult:
    return value_and_grad(
        net,
        lambda _: (
            0.0,
            cotangent_stage,
            cotangent_discharge,
            cotangent_final_area,
            cotangent_final_discharge,
            cotangent_storage_stage,
            cotangent_storage_volume,
        ),
        **options,
    )[1]


# One persistent thread per device keeps the native thread-local CUDA workspace
# on its owning GPU and leaves the calling thread's device selection alone.
_cuda_workers = tuple(ThreadPoolExecutor(max_workers=1) for _ in range(2))
Cotangents = Sequence[np.ndarray | None] | np.ndarray | None


def _estimate_peak_cfl_rate(case: Case) -> float:
    c = case.cells
    a0 = np.maximum(0.0, case.initial["area"])
    h = depth_from_total_area(a0, c["width"], c["side_slope"], c["storage_depth"], c["storage_slope"])
    a_conv = h * (c["width"] + c["side_slope"] * h)
    u = np.where((h > DRY_DEPTH) & (a_conv > 0.0), np.abs(case.initial["discharge"]) / np.maximum(a_conv, 1e-12), 0.0)
    c_bound = np.sqrt(GRAVITY * h)
    rate_speed = u + np.where(c["storage_slope"] > 0.0, np.maximum(c_bound, u), c_bound)
    if len(case.cell_sections) == len(c) and len(case.section_tables) > 0:
        for i in range(len(c)):
            tid = int(case.cell_sections["table_id"][i])
            if tid == INVALID_SECTION or tid >= len(case.section_tables):
                continue
            hdr = case.section_tables[tid]
            bins = case.section_bins[int(hdr["bin_offset"]) : int(hdr["bin_offset"]) + int(hdr["bin_count"])]
            hi = float(section_depth_from_area(np.array([a0[i]]), float(hdr["dh"]), bins)[0])
            h[i] = hi
            if hi <= DRY_DEPTH:
                rate_speed[i] = 0.0
                continue
            ai, bi, _, betai = section_hydraulics_from_depth(
                np.array([hi]),
                float(hdr["dh"]),
                bins,
                float(case.cell_sections["n_left"][i]),
                float(case.cell_sections["n_main"][i]),
                float(case.cell_sections["n_right"][i]),
            )
            a_val = float(ai[0])
            b_val = float(bi[0])
            beta_val = float(betai[0])
            u_val = abs(float(case.initial["discharge"][i])) / a_val if a_val > 0.0 else 0.0
            c2 = (GRAVITY * a_val / b_val if b_val > 0.0 else 0.0) + beta_val * (beta_val - 1.0) * u_val * u_val
            rate_speed[i] = beta_val * u_val + float(np.sqrt(max(0.0, c2)))
    wet = h > DRY_DEPTH
    if not np.any(wet):
        return 0.0
    rate = rate_speed / np.maximum(c["cfl_dx"], 1e-6)
    return float(np.max(rate[wet]))


def _partition_dual_gpu_shards(cases: Sequence[Case]) -> tuple[list[int], int]:
    """Partition cases into 2 shards, clustering divergent Courant rates or balancing cell counts."""
    count = len(cases)
    sizes = [len(c.cells) for c in cases]
    rates = [_estimate_peak_cfl_rate(c) for c in cases]
    pos_rates = [r for r in rates if r > 0.0]
    if pos_rates and max(pos_rates) > 1.5 * min(pos_rates):
        # Cluster fast-wave and slow-wave networks into separate shards so slow
        # events are not forced onto the fastest event's adaptive step size.
        ranked = sorted(range(count), key=lambda i: (rates[i], sizes[i]), reverse=True)
        total_cells = sum(sizes)
        acc = 0
        cut = 1
        for k, idx in enumerate(ranked[:-1], start=1):
            acc += sizes[idx]
            cut = k
            if acc >= total_cells // 2:
                break
        return ranked, cut

    groups: tuple[list[int], list[int]] = ([], [])
    load = [0, 0]
    for i in sorted(range(count), key=sizes.__getitem__, reverse=True):
        target = int(load[1] < load[0])
        groups[target].append(i)
        load[target] += sizes[i]
    return groups[0] + groups[1], len(groups[0])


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

    GPU events packed onto the same device shard advance under a shared
    adaptive Courant step (`min_e dt_e`), while clock adjoints remain local to
    each event (`backend="cpu"` runs exact independent per-event clocks).
    Timing and integrated volume statistics on each member's `forward` Result
    describe its executing device shard.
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
        backend=resolved,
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
    if resolved == "cpu-fp32":
        raise ValueError(
            "adjoint recording is not supported for backend 'cpu-fp32'; use 'cpu', 'metal', 'cuda', or 'cuda-fp64'"
        )
    if resolved == "cpu" or count == 1:
        solo_opts = dict(options, backend=backend)
        return tuple(
            _value_and_grad(c, net, lambda _: (0.0, stages[i], flows[i], areas[i], finals[i]), **solo_opts)[1]
            for i, (c, net) in enumerate(zip(cases, networks))
        )

    def shard(
        s_nets: Sequence[Network],
        s_cases: Sequence[Case],
        s_stages: Sequence[np.ndarray | None],
        s_flows: Sequence[np.ndarray | None],
        s_areas: Sequence[np.ndarray | None],
        s_finals: Sequence[np.ndarray | None],
        device: int | None = None,
    ) -> tuple[VJPResult, ...]:
        lib = _get_library()
        err = ctypes.create_string_buffer(_ERR_BUF_CAP)
        if device is not None:
            _check_status(lib.venant_select_cuda_device(device, err, len(err)), err)
        packed, cells, gauges = _pack_cases(s_cases)
        recording = _Recording(packed, None, **options)
        try:
            ends = np.asarray(cells[1:], dtype=np.uint32)
            _check_status(lib.venant_partition_trace(recording.handle, _data_ptr(ends), len(ends), err, len(err)), err)

            def stack(xs: Sequence[np.ndarray | None], transpose: Any = None) -> np.ndarray | None:
                if all(x is None for x in xs):
                    return None
                if transpose is None:
                    return np.concatenate(
                        [x if x is not None else np.zeros(len(c.initial)) for x, c in zip(xs, s_cases)]
                    )
                data = np.concatenate(
                    [x if x is not None else np.zeros((frames, len(net._gauges))) for x, net in zip(xs, s_nets)],
                    axis=1,
                )
                specs = tuple(g for net in s_nets for g in net._gauges)
                return transpose(specs, data, gauges[-1])

            v = recording.backward(
                stack(s_stages, _transpose), stack(s_flows, _transpose_discharge), stack(s_areas), stack(s_finals)
            )
        finally:
            recording.close()
        out = []
        b = t = s = u = sc_i = sl_i = 0
        raw = v.forward
        for j, c in enumerate(s_cases):
            cc, gg = slice(cells[j], cells[j + 1]), slice(gauges[j], gauges[j + 1])
            bb = slice(b, b + len(c.boundaries))
            tt = slice(t, t + len(c.boundary_samples))
            ss = slice(s, s + len(c.sources))
            uu = slice(u, u + len(c.structures))
            scs = slice(sc_i, sc_i + len(c.storage_cells))
            sls = slice(sl_i, sl_i + len(c.storage_links))
            forward = _unpack_member_result(
                s_nets[j],
                c.cells,
                raw,
                raw.stage[:, gg],
                raw.discharge[:, gg],
                raw.final_area[cc],
                raw.final_discharge[cc],
                raw.final_flux[cc],
                raw.storage_stage[:, scs] if len(c.storage_cells) else None,
                raw.storage_volume[:, scs] if len(c.storage_cells) else None,
                raw.storage_final_volume[scs] if len(c.storage_cells) else None,
            )
            has_sec = len(c.cell_sections) == len(c.cells) and len(v.d_n_main) > 0
            empty_sec = np.empty(0, dtype=np.float64)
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
                    v.d_structure_crest[uu],
                    v.d_structure_width[uu],
                    v.d_structure_coeff[uu],
                    v.d_structure_base[uu],
                    v.d_n_left[cc] if has_sec else empty_sec,
                    v.d_n_main[cc] if has_sec else empty_sec,
                    v.d_n_right[cc] if has_sec else empty_sec,
                    v.d_storage_initial[scs],
                    v.d_storage_rainfall[scs],
                    v.d_storage_link_crest[sls],
                    v.d_storage_link_width[sls],
                    v.d_storage_link_coeff[sls],
                )
            )
            b, t, s, u, sc_i, sl_i = bb.stop, tt.stop, ss.stop, uu.stop, scs.stop, sls.stop
        return tuple(out)

    if resolved in ("cuda", "cuda-fp64") and count >= 4 and _get_library().venant_cuda_device_count() >= 2:
        order, cut = _partition_dual_gpu_shards(cases)
        ord_nets = [networks[i] for i in order]
        ord_cases = [cases[i] for i in order]
        ord_stages = [stages[i] for i in order]
        ord_flows = [flows[i] for i in order]
        ord_areas = [areas[i] for i in order]
        ord_finals = [finals[i] for i in order]
        left = _cuda_workers[0].submit(
            shard,
            ord_nets[:cut],
            ord_cases[:cut],
            ord_stages[:cut],
            ord_flows[:cut],
            ord_areas[:cut],
            ord_finals[:cut],
            0,
        )
        right = _cuda_workers[1].submit(
            shard,
            ord_nets[cut:],
            ord_cases[cut:],
            ord_stages[cut:],
            ord_flows[cut:],
            ord_areas[cut:],
            ord_finals[cut:],
            1,
        )
        wait((left, right))
        joined = left.result() + right.result()
        return tuple(joined[i] for i in np.argsort(order))
    return shard(networks, cases, stages, flows, areas, finals)
