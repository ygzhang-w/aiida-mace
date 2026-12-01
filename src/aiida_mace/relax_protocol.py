"""Relax protocol schema, filter/optimizer helpers, and run-summary contract.

This module has zero AiiDA imports. It is staged to the remote compute
node and imported by the runner helper.
"""

from __future__ import annotations

import json
import math
from typing import Any

PROTOCOL_SCHEMA_VERSION: int = 1
SUMMARY_SCHEMA_VERSION: int = 1

ALLOWED_CELL_FILTERS = frozenset({"frechet"})
ALLOWED_OPTIMIZERS = frozenset({"lbfgs"})
FORBIDDEN_OPTIMIZER_KWARGS = frozenset(
    {"atoms", "restart", "logfile", "trajectory", "append_trajectory"}
)

DEFAULT_CELL_FILTER = "frechet"
DEFAULT_OPTIMIZER = "lbfgs"
DEFAULT_FMAX = 0.01
DEFAULT_MAX_STEPS = 500
DEFAULT_HYDROSTATIC_STRAIN = False
DEFAULT_CONSTANT_VOLUME = False
DEFAULT_SCALAR_PRESSURE = 0.0
DEFAULT_POSITIONS = True
DEFAULT_CELL_LENGTHS = True
DEFAULT_CELL_SHAPE = True
DEFAULT_OPTIMIZER_KWARGS: dict[str, Any] = {
    "maxstep": 0.04,
    "memory": 100,
    "damping": 1.0,
    "alpha": 70.0,
    "use_line_search": False,
}

_VALID_STATUSES = frozenset({"completed", "failed"})
_VALID_FAILURE_KINDS = frozenset(
    {
        "ERROR_MODEL_LOAD_FAILED",
        "ERROR_RELAX_SETUP_FAILED",
        "ERROR_RELAX_FAILED",
        "ERROR_RELAX_NOT_CONVERGED",
        "ERROR_INVALID_PROTOCOL",
    }
)

_SUMMARY_COMMON_KEYS = frozenset(
    {
        "schema_version",
        "status",
        "failure_kind",
        "message",
        "converged",
        "n_steps",
        "steps_requested",
        "energy",
        "max_force",
        "stress",
        "cell_filter",
        "optimizer",
        "selected_head",
        "r_max",
    }
)
_SUMMARY_OPTIONAL_KEYS = frozenset(
    {
        "software_versions",
        "model_uuid",
        "model_hash",
        "protocol",
        "trajectory_frames",
    }
)
_SUMMARY_VALID_KEYS = _SUMMARY_COMMON_KEYS | _SUMMARY_OPTIONAL_KEYS


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value >= 1


def _is_non_negative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_positive_finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def clean_optimizer_kwargs(kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Return optimizer kwargs after rejecting daemon-unsafe keys."""
    cleaned = dict(kwargs or {})
    bad = sorted(set(cleaned) & FORBIDDEN_OPTIMIZER_KWARGS)
    if bad:
        raise ValueError(f"optimizer_kwargs cannot contain {bad}")
    try:
        json.dumps(cleaned)
    except TypeError as exc:
        raise ValueError("optimizer_kwargs must be JSON serializable") from exc
    return cleaned


def get_optimizer_class(name: str) -> type:
    """Return the ASE optimizer class for a public optimizer key."""
    if name not in ALLOWED_OPTIMIZERS:
        raise ValueError(f"unsupported optimizer {name!r}")
    from ase.optimize import LBFGS

    return LBFGS


def get_cell_filter_class(name: str) -> type:
    """Return the ASE cell-filter class for a public filter key."""
    if name not in ALLOWED_CELL_FILTERS:
        raise ValueError(f"unsupported cell filter {name!r}")
    from ase.filters import FrechetCellFilter

    return FrechetCellFilter


def cell_dof_mask(cell_lengths: bool, cell_shape: bool) -> list[bool] | None:
    """Return a Voigt mask for cell DOF, or None when all six are free."""
    if cell_lengths and cell_shape:
        return None
    if cell_lengths and not cell_shape:
        return [True, True, True, False, False, False]
    if not cell_lengths and cell_shape:
        return [False, False, False, True, True, True]
    return None


def uses_cell_filter(protocol: dict[str, Any]) -> bool:
    """Return whether the protocol relaxes any cell degree of freedom."""
    return bool(protocol.get("cell_lengths") or protocol.get("cell_shape"))


def build_cell_filter_kwargs(protocol: dict[str, Any]) -> dict[str, Any] | None:
    """Return FrechetCellFilter kwargs, or None when the cell is frozen."""
    if not uses_cell_filter(protocol):
        return None
    kwargs: dict[str, Any] = {
        "hydrostatic_strain": bool(protocol["hydrostatic_strain"]),
        "constant_volume": bool(protocol["constant_volume"]),
        "scalar_pressure": float(protocol["scalar_pressure"]),
    }
    mask = cell_dof_mask(bool(protocol["cell_lengths"]), bool(protocol["cell_shape"]))
    if mask is not None:
        kwargs["mask"] = mask
    return kwargs


def validate_protocol(protocol: dict[str, Any]) -> str | None:
    """Validate a complete relax protocol dict. Return error message or None."""
    if not isinstance(protocol, dict):
        return "protocol must be a mapping"
    schema_version = protocol.get("schema_version")
    if schema_version != PROTOCOL_SCHEMA_VERSION:
        return (
            f"schema_version must be {PROTOCOL_SCHEMA_VERSION}, "
            f"got {schema_version}"
        )

    cell_filter = protocol.get("cell_filter")
    if cell_filter not in ALLOWED_CELL_FILTERS:
        return f"cell_filter must be one of {sorted(ALLOWED_CELL_FILTERS)}"

    optimizer = protocol.get("optimizer")
    if optimizer not in ALLOWED_OPTIMIZERS:
        return f"optimizer must be one of {sorted(ALLOWED_OPTIMIZERS)}"

    if not _is_positive_finite(protocol.get("fmax")):
        return "fmax must be a positive finite number"
    if not _is_positive_int(protocol.get("max_steps")):
        return "max_steps must be a positive integer"

    for key in ("positions", "cell_lengths", "cell_shape"):
        if not isinstance(protocol.get(key), bool):
            return f"{key} must be a boolean"
    if not (
        protocol["positions"] or protocol["cell_lengths"] or protocol["cell_shape"]
    ):
        return "at least one of positions, cell_lengths, cell_shape must be true"

    if not isinstance(protocol.get("hydrostatic_strain"), bool):
        return "hydrostatic_strain must be a boolean"
    if not isinstance(protocol.get("constant_volume"), bool):
        return "constant_volume must be a boolean"
    if not _is_finite_number(protocol.get("scalar_pressure")):
        return "scalar_pressure must be a finite number"

    cell_on = protocol["cell_lengths"] or protocol["cell_shape"]
    if not cell_on:
        if protocol["hydrostatic_strain"]:
            return "hydrostatic_strain requires cell relaxation"
        if protocol["constant_volume"]:
            return "constant_volume requires cell relaxation"
        if float(protocol["scalar_pressure"]) != 0.0:
            return "scalar_pressure requires cell relaxation"

    kwargs = protocol.get("optimizer_kwargs", {})
    if not isinstance(kwargs, dict):
        return "optimizer_kwargs must be a dict"
    bad = sorted(set(kwargs) & FORBIDDEN_OPTIMIZER_KWARGS)
    if bad:
        return f"optimizer_kwargs cannot contain {bad}"
    try:
        json.dumps(kwargs)
    except TypeError:
        return "optimizer_kwargs must be JSON serializable"

    calculator = protocol.get("calculator", {})
    if not isinstance(calculator, dict):
        return "calculator must be a dict"
    device = calculator.get("device", "cpu")
    if not isinstance(device, str) or not device:
        return "calculator.device must be a non-empty string"
    dtype = calculator.get("default_dtype", "float64")
    if dtype not in {"float32", "float64"}:
        return "calculator.default_dtype must be 'float32' or 'float64'"
    head = calculator.get("head")
    if head is not None and (not isinstance(head, str) or not head):
        return "calculator.head must be a non-empty string or null"

    output = protocol.get("output", {})
    if not isinstance(output, dict):
        return "output must be a dict"
    interval = output.get("trajectory_interval", 0)
    if not _is_non_negative_int(interval):
        return "output.trajectory_interval must be a non-negative integer"

    model_uuid = protocol.get("model_uuid")
    if model_uuid is not None and (
        not isinstance(model_uuid, str) or not model_uuid
    ):
        return "model_uuid must be a non-empty string when provided"
    return None


def build_protocol(
    *,
    cell_filter: str = DEFAULT_CELL_FILTER,
    optimizer: str = DEFAULT_OPTIMIZER,
    optimizer_kwargs: dict[str, Any] | None = None,
    fmax: float = DEFAULT_FMAX,
    max_steps: int = DEFAULT_MAX_STEPS,
    positions: bool = DEFAULT_POSITIONS,
    cell_lengths: bool = DEFAULT_CELL_LENGTHS,
    cell_shape: bool = DEFAULT_CELL_SHAPE,
    hydrostatic_strain: bool = DEFAULT_HYDROSTATIC_STRAIN,
    constant_volume: bool = DEFAULT_CONSTANT_VOLUME,
    scalar_pressure: float = DEFAULT_SCALAR_PRESSURE,
    calculator: dict[str, Any] | None = None,
    output: dict[str, Any] | None = None,
    model_uuid: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable relax protocol dict from typed inputs."""
    if optimizer_kwargs is None:
        optimizer_kwargs = dict(DEFAULT_OPTIMIZER_KWARGS)
    if calculator is None:
        calculator = {"device": "cpu", "default_dtype": "float64", "head": None}
    if output is None:
        output = {"trajectory_interval": 0}
    protocol: dict[str, Any] = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "cell_filter": str(cell_filter),
        "optimizer": str(optimizer),
        "optimizer_kwargs": dict(optimizer_kwargs),
        "fmax": float(fmax),
        "max_steps": int(max_steps),
        "positions": bool(positions),
        "cell_lengths": bool(cell_lengths),
        "cell_shape": bool(cell_shape),
        "hydrostatic_strain": bool(hydrostatic_strain),
        "constant_volume": bool(constant_volume),
        "scalar_pressure": float(scalar_pressure),
        "calculator": dict(calculator),
        "output": dict(output),
    }
    if model_uuid is not None:
        protocol["model_uuid"] = model_uuid
    return protocol


def validate_summary(summary: Any) -> str | None:
    """Validate a run-summary dict against the v1 schema."""
    if not isinstance(summary, dict):
        return "summary is not a mapping"
    missing = _SUMMARY_COMMON_KEYS - set(summary.keys())
    if missing:
        return f"missing summary keys: {sorted(missing)}"
    extra = set(summary.keys()) - _SUMMARY_VALID_KEYS
    if extra:
        return f"unknown summary keys: {extra}"

    schema_version = summary["schema_version"]
    if type(schema_version) is not int or schema_version != SUMMARY_SCHEMA_VERSION:
        return "schema_version must be exactly integer 1"

    status = summary["status"]
    if not isinstance(status, str) or status not in _VALID_STATUSES:
        return f"unknown status: {status!r}"

    failure_kind = summary["failure_kind"]
    message = summary["message"]
    if status == "failed":
        if not isinstance(failure_kind, str):
            return "failure_kind must be a string for failed status"
        if failure_kind not in _VALID_FAILURE_KINDS:
            return f"unknown failure_kind: {failure_kind!r}"
        if not isinstance(message, str):
            return "message must be a string for failed status"
    else:
        if failure_kind is not None:
            return "completed status must have failure_kind=None"
        if message is not None:
            return "completed status must have message=None"

    converged = summary["converged"]
    if not isinstance(converged, bool):
        return "converged must be a boolean"
    if status == "completed" and not converged:
        return "completed status must have converged=True"
    if status == "failed" and converged:
        return "failed status must have converged=False"

    if not _is_non_negative_int(summary["n_steps"]):
        return "n_steps must be a non-negative integer"
    if not _is_non_negative_int(summary["steps_requested"]):
        return "steps_requested must be a non-negative integer"
    if summary["n_steps"] > summary["steps_requested"]:
        return "n_steps > steps_requested"

    needs_metrics = status == "completed" or failure_kind == "ERROR_RELAX_NOT_CONVERGED"
    energy = summary["energy"]
    max_force = summary["max_force"]
    if needs_metrics:
        if not _is_finite_number(energy):
            return "energy must be a finite number"
        if not _is_finite_number(max_force):
            return "max_force must be a finite number"
    else:
        if energy is not None and not _is_finite_number(energy):
            return "energy must be a finite number or null"
        if max_force is not None and not _is_finite_number(max_force):
            return "max_force must be a finite number or null"

    stress = summary["stress"]
    if stress is not None:
        if not isinstance(stress, list) or len(stress) != 6:
            return "stress must be a list of 6 numbers or null"
        for index, value in enumerate(stress):
            if not _is_finite_number(value):
                return f"stress[{index}] must be a finite number"

    if not isinstance(summary["cell_filter"], str):
        return "cell_filter must be a string"
    if not isinstance(summary["optimizer"], str):
        return "optimizer must be a string"

    selected_head = summary["selected_head"]
    if selected_head is not None and (
        not isinstance(selected_head, str) or not selected_head
    ):
        return "selected_head must be a non-empty string or null"
    r_max = summary["r_max"]
    if r_max is not None and not _is_positive_finite(r_max):
        return "r_max must be a positive finite number or null"

    if "software_versions" in summary:
        versions = summary["software_versions"]
        if not isinstance(versions, dict):
            return "software_versions must be a mapping"
        for key, value in versions.items():
            if not isinstance(key, str) or not isinstance(value, str):
                return "software_versions values must be strings"
    if "model_hash" in summary and not isinstance(summary["model_hash"], str):
        return "model_hash must be a string"
    if "model_uuid" in summary:
        model_uuid = summary["model_uuid"]
        if model_uuid is not None and not isinstance(model_uuid, str):
            return "model_uuid must be a string or None"
    if "protocol" in summary and not isinstance(summary["protocol"], dict):
        return "protocol must be a dict"
    if "trajectory_frames" in summary and not _is_non_negative_int(
        summary["trajectory_frames"]
    ):
        return "trajectory_frames must be a non-negative integer"
    return None


def build_summary(
    *,
    status: str,
    failure_kind: str | None = None,
    message: str | None = None,
    converged: bool = False,
    n_steps: int = 0,
    steps_requested: int = 0,
    energy: float | None = None,
    max_force: float | None = None,
    stress: list[float] | None = None,
    cell_filter: str = DEFAULT_CELL_FILTER,
    optimizer: str = DEFAULT_OPTIMIZER,
    selected_head: str | None = None,
    r_max: float | None = None,
    software_versions: dict[str, str] | None = None,
    model_uuid: str | None = None,
    model_hash: str | None = None,
    protocol: dict[str, Any] | None = None,
    trajectory_frames: int | None = None,
) -> dict[str, Any]:
    """Build a valid v1 run-summary dict."""
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "status": status,
        "failure_kind": failure_kind,
        "message": message,
        "converged": bool(converged),
        "n_steps": int(n_steps),
        "steps_requested": int(steps_requested),
        "energy": None if energy is None else float(energy),
        "max_force": None if max_force is None else float(max_force),
        "stress": None if stress is None else [float(value) for value in stress],
        "cell_filter": str(cell_filter),
        "optimizer": str(optimizer),
        "selected_head": selected_head,
        "r_max": None if r_max is None else float(r_max),
    }
    if software_versions is not None:
        summary["software_versions"] = software_versions
    if model_uuid is not None:
        summary["model_uuid"] = model_uuid
    if model_hash is not None:
        summary["model_hash"] = model_hash
    if protocol is not None:
        summary["protocol"] = protocol
    if trajectory_frames is not None:
        summary["trajectory_frames"] = int(trajectory_frames)
    error = validate_summary(summary)
    if error is not None:
        raise ValueError(f"build_summary produced invalid summary: {error}")
    return summary
