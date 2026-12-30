"""Lazy first-order bridges. Return stage, discharge, final area and final discharge
(plus storage stage and storage volume when `include_storage=True`).

Pass a Case and a mapping from VJP field names without the d_ prefix to
floating tensors, e.g. torch_solve(case, {"bed": z}, duration=60, sample_interval=10).
The input case provides fixed tables and all parameters omitted from the mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np

from ._adjoint import _Recording, case_vjp
from ._core import Case, Result, sample_times, solve
from ._time import coerce_duration_seconds

_FIELDS = {
    **{k: ("cells", k) for k in ("bed", "width", "side_slope", "manning", "storage_depth", "storage_slope")},
    "initial_area": ("initial", "area"),
    "initial_discharge": ("initial", "discharge"),
    "boundary_base": ("boundaries", "base"),
    "boundary_samples": ("boundary_samples", "value"),
    "source_base": ("sources", "base"),
    "source_scale": ("sources", "scale"),
    "structure_crest": ("structures", "crest"),
    "structure_width": ("structures", "width"),
    "structure_coeff": ("structures", "discharge_coeff"),
    "structure_base": ("structures", "base"),
    "n_left": ("cell_sections", "n_left"),
    "n_main": ("cell_sections", "n_main"),
    "n_right": ("cell_sections", "n_right"),
    "storage_initial": ("storage_cells", "initial_volume"),
    "storage_rainfall": ("storage_cells", "rainfall"),
    "storage_link_crest": ("storage_links", "crest"),
    "storage_link_width": ("storage_links", "width"),
    "storage_link_coeff": ("storage_links", "discharge_coeff"),
}


def _inputs(case: Case, parameters: Mapping[str, Any]) -> tuple[str, ...]:
    if not parameters:
        raise ValueError("provide at least one differentiable parameter")
    for key, value in parameters.items():
        if key not in _FIELDS:
            raise ValueError(f"unknown parameter {key!r}")
        expected = (len(getattr(case, _FIELDS[key][0])),)
        if tuple(value.shape) != expected:
            raise ValueError(f"{key} must have shape {expected}")
    return tuple(parameters)


def _apply(case: Case, names: tuple[str, ...], values: tuple[Any, ...]) -> Case:
    copies = {table: getattr(case, table).copy() for table in {_FIELDS[k][0] for k in names}}
    for k, x in zip(names, values):
        table, column = _FIELDS[k]
        copies[table][column] = np.asarray(x)
    return replace(case, **copies)


def _snapshot_case(case: Case) -> Case:
    return Case(
        cells=case.cells.copy(),
        initial=case.initial.copy(),
        links=case.links.copy(),
        ports=case.ports.copy(),
        junctions=case.junctions.copy(),
        boundaries=case.boundaries.copy(),
        gauges=case.gauges.copy(),
        gauge_positions=case.gauge_positions.copy(),
        boundary_samples=case.boundary_samples.copy(),
        sources=case.sources.copy(),
        structures=case.structures.copy(),
        cell_sections=case.cell_sections.copy(),
        section_tables=case.section_tables.copy(),
        section_bins=case.section_bins.copy(),
        storage_cells=case.storage_cells.copy(),
        storage_links=case.storage_links.copy(),
    )


def _outputs(f: Result, *, include_storage: bool = False) -> tuple[np.ndarray, ...]:
    if include_storage:
        return f.stage, f.discharge, f.final_area, f.final_discharge, f.storage_stage, f.storage_volume
    return f.stage, f.discharge, f.final_area, f.final_discharge


def torch_solve(
    case: Case, parameters: Mapping[str, Any], *, include_storage: bool = False, **options: Any
) -> tuple[Any, ...]:
    """Use the native trajectory for torch.autograd, including repeated pullbacks."""
    torch = import_module("torch")
    names = _inputs(case, parameters)
    values = tuple(parameters.values())
    if not all(t.is_floating_point() and t.device == values[0].device and t.dtype == values[0].dtype for t in values):
        raise ValueError("provide floating tensors with a common dtype on the same device")

    class Solve(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            ctx.set_materialize_grads(False)
            ctx.types = [(x.dtype, x.device) for x in args]
            data = tuple(x.detach().cpu().double().numpy() for x in args)
            ctx.record = _Recording(_apply(case, names, data), None, **options)
            return tuple(
                torch.as_tensor(x, device=args[0].device, dtype=args[0].dtype)
                for x in _outputs(ctx.record.forward, include_storage=include_storage)
            )

        @staticmethod
        def backward(ctx, *cots):
            if torch.is_grad_enabled():
                raise RuntimeError(
                    "torch_solve supports first-order gradients only (create_graph=True is not supported)"
                )
            g = ctx.record.backward(*(x.detach().cpu().double().numpy() if x is not None else None for x in cots))
            return tuple(
                torch.as_tensor(getattr(g, "d_" + k), device=device, dtype=dtype)
                for k, (dtype, device) in zip(names, ctx.types)
            )

    return Solve.apply(*values)


def jax_solve(
    case: Case, parameters: Mapping[str, Any], *, include_storage: bool = False, **options: Any
) -> tuple[Any, ...]:
    """JIT-compatible custom VJP. Pure callbacks recompute the primal in backward."""
    jax = import_module("jax")
    base_case = _snapshot_case(case)
    names = _inputs(base_case, parameters)
    values = tuple(parameters.values())
    options = dict(options)
    options.setdefault("scheme", "second")
    for key in ("duration", "sample_interval"):
        if key not in options:
            raise ValueError(f"missing required option {key!r}")
        options[key] = coerce_duration_seconds(options[key], name=key)
    dtype = values[0].dtype
    if not all(np.issubdtype(x.dtype, np.floating) and x.dtype == dtype for x in values):
        raise ValueError("provide JAX arrays of a common floating dtype")
    time_count = len(sample_times(options["duration"], options["sample_interval"]))
    shape = (time_count, len(base_case.gauges))
    out_shapes: tuple[tuple[int, ...], ...] = (shape, shape, base_case.initial.shape, base_case.initial.shape)
    if include_storage:
        storage_shape = (time_count, len(base_case.storage_cells))
        out_shapes = (*out_shapes, storage_shape, storage_shape)
    outputs = tuple(jax.ShapeDtypeStruct(s, dtype) for s in out_shapes)
    gradients = tuple(jax.ShapeDtypeStruct(x.shape, dtype) for x in values)

    def primal(*xs):
        result = solve(_apply(base_case, names, xs), **options)
        return tuple(x.astype(dtype, copy=False) for x in _outputs(result, include_storage=include_storage))

    def transpose(xs, cots):
        g = case_vjp(
            _apply(base_case, names, xs),
            cotangent_stage=cots[0],
            cotangent_discharge=cots[1],
            cotangent_final_area=cots[2],
            cotangent_final_discharge=cots[3],
            cotangent_storage_stage=cots[4] if include_storage else None,
            cotangent_storage_volume=cots[5] if include_storage else None,
            **options,
        )
        return tuple(getattr(g, "d_" + k).astype(dtype, copy=False) for k in names)

    @jax.custom_vjp
    def wrapped(*xs):
        return jax.pure_callback(primal, outputs, *xs, vmap_method="sequential")

    def forward(*xs):
        return wrapped(*xs), xs

    def backward(xs, cots):
        return jax.pure_callback(transpose, gradients, xs, cots, vmap_method="sequential")

    wrapped.defvjp(forward, backward)
    return wrapped(*values)
