"""NEB protocol schema, path helpers, and run-summary contract.

This module has zero AiiDA imports. It is staged to the remote compute
node and imported by the runner helper.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.mep.neb import NEB

PROTOCOL_SCHEMA_VERSION: int = 1
SUMMARY_SCHEMA_VERSION: int = 1

CELL_ATOL = 1.0e-8
IMAGE_LABEL_RE = re.compile(r"^(?:image_)?(\d+)$")

ALLOWED_METHODS = frozenset({"aseneb", "improvedtangent"})
ALLOWED_OPTIMIZERS = frozenset({"fire", "bfgs", "mdmin"})
ALLOWED_INTERPOLATE = frozenset({"linear", "idpp", "none"})
FORBIDDEN_OPTIMIZER_KWARGS = frozenset(
    {"atoms", "restart", "logfile", "trajectory", "append_trajectory"}
)

DEFAULT_FMAX = 0.05
DEFAULT_MAX_STEPS = 200
DEFAULT_K = 0.1
DEFAULT_METHOD = "improvedtangent"
DEFAULT_OPTIMIZER = "fire"
DEFAULT_INTERPOLATE = "linear"

_VALID_STATUSES = frozenset({"completed", "failed"})
_VALID_FAILURE_KINDS = frozenset(
    {
        "ERROR_MODEL_LOAD_FAILED",
        "ERROR_NEB_SETUP_FAILED",
        "ERROR_NEB_FAILED",
        "ERROR_NEB_NOT_CONVERGED",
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
        "n_images",
        "n_path",
        "history_records",
        "fmax",
        "barrier_eV",
        "barrier_image",
        "climb",
        "method",
        "optimizer",
    }
)
_SUMMARY_OPTIONAL_KEYS = frozenset(
    {
        "software_versions",
        "model_uuid",
        "model_hash",
        "protocol",
    }
)
_SUMMARY_VALID_KEYS = _SUMMARY_COMMON_KEYS | _SUMMARY_OPTIONAL_KEYS


def canonical_image_label(index: int) -> str:
    """Return the canonical ``image_XX`` label for a zero-based path index."""
    if int(index) < 0:
        raise ValueError(f"image index must be >= 0, got {index}")
    return f"image_{int(index):02d}"


def parse_intermediate_labels(labels: Sequence[str]) -> list[tuple[int, str]]:
    """Parse and sort intermediate image labels.

    Accepts ``image_01`` or bare ``1``. Duplicate numeric indices are rejected.
    """
    parsed: list[tuple[int, str]] = []
    seen: set[int] = set()
    for label in labels:
        match = IMAGE_LABEL_RE.fullmatch(str(label))
        if match is None:
            raise ValueError(
                f"intermediate label {label!r} must match {IMAGE_LABEL_RE.pattern}"
            )
        index = int(match.group(1))
        if index in seen:
            raise ValueError(f"duplicate intermediate index {index}")
        seen.add(index)
        parsed.append((index, str(label)))
    parsed.sort(key=lambda item: item[0])
    return parsed


def cells_match(left: np.ndarray, right: np.ndarray) -> bool:
    """Return whether two 3x3 cells match within :data:`CELL_ATOL`."""
    left_cell = np.asarray(left, dtype=float)
    right_cell = np.asarray(right, dtype=float)
    return (
        left_cell.shape == (3, 3)
        and right_cell.shape == (3, 3)
        and np.allclose(left_cell, right_cell, rtol=0.0, atol=CELL_ATOL)
    )


def species_match(left: Sequence[int], right: Sequence[int]) -> bool:
    """Return whether two atomic-number sequences are identical."""
    return [int(value) for value in left] == [int(value) for value in right]


def pbc_match(
    left: Sequence[bool],
    right: Sequence[bool],
) -> bool:
    """Return whether two PBC triples are identical."""
    return tuple(bool(value) for value in left) == tuple(bool(value) for value in right)


def validate_image_geometry(
    reference: Atoms,
    image: Atoms,
    label: str,
) -> str | None:
    """Return an error if ``image`` does not share topology/cell with ``reference``."""
    if len(image) != len(reference):
        return f"{label}: atom count {len(image)} != {len(reference)}"
    if not species_match(reference.get_atomic_numbers(), image.get_atomic_numbers()):
        return f"{label}: species mismatch"
    if not pbc_match(reference.pbc, image.pbc):
        return f"{label}: PBC mismatch"
    if not cells_match(reference.cell.array, image.cell.array):
        return f"{label}: cell mismatch"
    return None


def validate_path_images(images: Sequence[Atoms]) -> str | None:
    """Return an error if the band is topologically inconsistent."""
    if len(images) < 2:
        return "path must contain at least initial and final images"
    reference = images[0]
    for index, image in enumerate(images[1:], start=1):
        error = validate_image_geometry(
            reference, image, canonical_image_label(index)
        )
        if error is not None:
            return error
    return None


def build_interpolated_images(
    initial: Atoms,
    final: Atoms,
    n_images: int,
    method: str = DEFAULT_INTERPOLATE,
) -> list[Atoms]:
    """Return a full band (endpoints + ``n_images`` intermediates).

    Cell, species, and PBC are locked to ``initial``. Only Cartesian
    positions of the intermediates are interpolated.
    """
    if int(n_images) < 1:
        raise ValueError("n_images must be >= 1")
    if method not in ALLOWED_INTERPOLATE or method == "none":
        raise ValueError(f"unsupported interpolate method {method!r}")
    error = validate_image_geometry(initial, final, "final")
    if error is not None:
        raise ValueError(error)

    images = [initial.copy()]
    for _ in range(int(n_images)):
        images.append(initial.copy())
    images.append(final.copy())
    neb = NEB(images, method="improvedtangent")
    neb.interpolate(method=method)
    return list(neb.images)


def interpolate_neb_path(
    cell: np.ndarray,
    numbers: Sequence[int],
    initial_positions: np.ndarray,
    final_positions: np.ndarray,
    n_images: int,
    *,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    method: str = DEFAULT_INTERPOLATE,
) -> list[np.ndarray]:
    """Return intermediate Cartesian positions for a linear or IDPP guess."""
    cell_array = np.asarray(cell, dtype=float)
    initial = Atoms(
        numbers=list(numbers),
        positions=np.asarray(initial_positions, dtype=float),
        cell=cell_array,
        pbc=pbc,
    )
    final = Atoms(
        numbers=list(numbers),
        positions=np.asarray(final_positions, dtype=float),
        cell=cell_array,
        pbc=pbc,
    )
    images = build_interpolated_images(initial, final, n_images, method=method)
    return [
        np.asarray(image.get_positions(), dtype=float) for image in images[1:-1]
    ]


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
    from ase.optimize import BFGS, FIRE, MDMin

    mapping = {"fire": FIRE, "bfgs": BFGS, "mdmin": MDMin}
    return mapping[name]


def band_residual(neb: NEB) -> float:
    """Return the band residual in eV/Å.

    Prefers ``neb.get_residual()``. Climbing bands with a single intermediate
    can leave ASE's residual list empty; fall back to the max per-image NEB
    force norm over intermediate images only.
    """
    forces = np.asarray(neb.get_forces(), dtype=float)
    try:
        residual = float(neb.get_residual())
        if math.isfinite(residual):
            return residual
    except (ValueError, IndexError, TypeError):
        pass
    n_intermediates = len(neb.images) - 2
    n_atoms = len(neb.images[0])
    forces = forces.reshape(n_intermediates, n_atoms, 3)
    per_image = np.sqrt((forces**2).sum(axis=(1, 2)))
    return float(per_image.max())


def barrier_from_energies(
    energies: Sequence[float],
) -> tuple[float | None, int | None]:
    """Return ``(barrier_eV, barrier_image)`` relative to the initial image.

    Ties take the smallest index.
    """
    values = [float(value) for value in energies]
    if not values:
        return None, None
    maximum = max(values)
    return float(maximum - values[0]), int(values.index(maximum))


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


def validate_protocol(protocol: dict[str, Any]) -> str | None:
    """Validate a complete NEB protocol dict. Return error message or None."""
    if not isinstance(protocol, dict):
        return "protocol must be a mapping"
    schema_version = protocol.get("schema_version")
    if schema_version != PROTOCOL_SCHEMA_VERSION:
        return (
            f"schema_version must be {PROTOCOL_SCHEMA_VERSION}, "
            f"got {schema_version}"
        )

    n_images = protocol.get("n_images")
    if not _is_positive_int(n_images):
        return "n_images must be a positive integer"

    interpolate = protocol.get("interpolate")
    if interpolate not in ALLOWED_INTERPOLATE:
        return f"interpolate must be one of {sorted(ALLOWED_INTERPOLATE)}"

    climb = protocol.get("climb")
    if not isinstance(climb, bool):
        return "climb must be a boolean"

    method = protocol.get("method")
    if method not in ALLOWED_METHODS:
        return f"method must be one of {sorted(ALLOWED_METHODS)}"

    optimizer = protocol.get("optimizer")
    if optimizer not in ALLOWED_OPTIMIZERS:
        return f"optimizer must be one of {sorted(ALLOWED_OPTIMIZERS)}"

    if not _is_positive_finite(protocol.get("fmax")):
        return "fmax must be a positive finite number"
    if not _is_positive_int(protocol.get("max_steps")):
        return "max_steps must be a positive integer"
    if not _is_positive_finite(protocol.get("k")):
        return "k must be a positive finite number"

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
    interval = output.get("history_interval")
    if not _is_positive_int(interval):
        return "output.history_interval must be a positive integer"

    model_uuid = protocol.get("model_uuid")
    if model_uuid is not None and (
        not isinstance(model_uuid, str) or not model_uuid
    ):
        return "model_uuid must be a non-empty string when provided"
    return None


def build_protocol(
    *,
    n_images: int,
    interpolate: str = DEFAULT_INTERPOLATE,
    climb: bool = True,
    method: str = DEFAULT_METHOD,
    optimizer: str = DEFAULT_OPTIMIZER,
    optimizer_kwargs: dict[str, Any] | None = None,
    fmax: float = DEFAULT_FMAX,
    max_steps: int = DEFAULT_MAX_STEPS,
    k: float = DEFAULT_K,
    calculator: dict[str, Any] | None = None,
    output: dict[str, Any] | None = None,
    model_uuid: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable NEB protocol dict from typed inputs."""
    if calculator is None:
        calculator = {"device": "cpu", "default_dtype": "float64", "head": None}
    if output is None:
        output = {"history_interval": 1}
    protocol: dict[str, Any] = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "n_images": int(n_images),
        "interpolate": str(interpolate),
        "climb": bool(climb),
        "method": str(method),
        "optimizer": str(optimizer),
        "optimizer_kwargs": dict(optimizer_kwargs or {}),
        "fmax": float(fmax),
        "max_steps": int(max_steps),
        "k": float(k),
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

    for key in (
        "n_steps",
        "steps_requested",
        "n_images",
        "n_path",
        "history_records",
    ):
        if not _is_non_negative_int(summary[key]):
            return f"{key} must be a non-negative integer"
    if summary["n_steps"] > summary["steps_requested"]:
        return "n_steps > steps_requested"

    fmax = summary["fmax"]
    if fmax is not None and not _is_finite_number(fmax):
        return "fmax must be a finite number or null"
    barrier = summary["barrier_eV"]
    if barrier is not None and not _is_finite_number(barrier):
        return "barrier_eV must be a finite number or null"
    barrier_image = summary["barrier_image"]
    if barrier_image is not None and not _is_non_negative_int(barrier_image):
        return "barrier_image must be a non-negative integer or null"

    if not isinstance(summary["climb"], bool):
        return "climb must be a boolean"
    if not isinstance(summary["method"], str):
        return "method must be a string"
    if not isinstance(summary["optimizer"], str):
        return "optimizer must be a string"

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
    return None


def build_summary(
    *,
    status: str,
    failure_kind: str | None = None,
    message: str | None = None,
    converged: bool = False,
    n_steps: int = 0,
    steps_requested: int = 0,
    n_images: int = 0,
    n_path: int = 0,
    history_records: int = 0,
    fmax: float | None = None,
    barrier_eV: float | None = None,
    barrier_image: int | None = None,
    climb: bool = True,
    method: str = DEFAULT_METHOD,
    optimizer: str = DEFAULT_OPTIMIZER,
    software_versions: dict[str, str] | None = None,
    model_uuid: str | None = None,
    model_hash: str | None = None,
    protocol: dict[str, Any] | None = None,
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
        "n_images": int(n_images),
        "n_path": int(n_path),
        "history_records": int(history_records),
        "fmax": None if fmax is None else float(fmax),
        "barrier_eV": None if barrier_eV is None else float(barrier_eV),
        "barrier_image": None if barrier_image is None else int(barrier_image),
        "climb": bool(climb),
        "method": str(method),
        "optimizer": str(optimizer),
    }
    if software_versions is not None:
        summary["software_versions"] = software_versions
    if model_uuid is not None:
        summary["model_uuid"] = model_uuid
    if model_hash is not None:
        summary["model_hash"] = model_hash
    if protocol is not None:
        summary["protocol"] = protocol
    error = validate_summary(summary)
    if error is not None:
        raise ValueError(f"build_summary produced invalid summary: {error}")
    return summary
