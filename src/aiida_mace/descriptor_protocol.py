"""Versioned descriptor protocol shared by CalcJob and remote runner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


PROTOCOL_SCHEMA_VERSION = 1
DESCRIPTORS_FILE = "descriptors.npy"
ATOMIC_NUMBERS_FILE = "atomic_numbers.npy"
FRAME_INDICES_FILE = "frame_indices.npy"
SOURCE_STEPIDS_FILE = "source_stepids.npy"
SUMMARY_FILE = "run_summary.json"
OUTPUT_FILES = {
    "descriptors": DESCRIPTORS_FILE,
    "atomic_numbers": ATOMIC_NUMBERS_FILE,
    "frame_indices": FRAME_INDICES_FILE,
    "source_stepids": SOURCE_STEPIDS_FILE,
    "summary": SUMMARY_FILE,
}


def build_descriptor_protocol(
    *,
    source_uuid: str,
    source_type: str,
    source_stepids: Sequence[int],
    atomic_numbers: Sequence[int],
    model_uuid: str,
    model_hash: str,
    invariants_only: bool,
    num_layers: int,
    device: str,
    default_dtype: str,
    head: str | None,
) -> dict[str, Any]:
    protocol = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "source": {
            "source_uuid": source_uuid,
            "source_type": source_type,
            "n_frames": len(source_stepids),
            "source_stepids": [int(value) for value in source_stepids],
            "atomic_numbers": [int(value) for value in atomic_numbers],
        },
        "model": {
            "model_uuid": model_uuid,
            "model_hash": model_hash,
            "model_type": "MACE",
        },
        "calculator": {
            "invariants_only": bool(invariants_only),
            "num_layers": int(num_layers),
            "device": device,
            "default_dtype": default_dtype,
            "head": head,
        },
        "output": dict(OUTPUT_FILES),
    }
    error = validate_descriptor_protocol(protocol)
    if error is not None:
        raise ValueError(error)
    return protocol


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_descriptor_protocol(protocol: Mapping[str, Any]) -> str | None:
    schema_version = protocol.get("schema_version")
    if (
        not _is_int(schema_version)
        or schema_version != PROTOCOL_SCHEMA_VERSION
    ):
        return "unsupported schema_version"
    for section in ("source", "model", "calculator", "output"):
        if not isinstance(protocol.get(section), Mapping):
            return f"{section} must be a mapping"

    source = protocol["source"]
    if source.get("source_type") not in {"structure", "trajectory"}:
        return "source_type must be structure or trajectory"
    n_frames = source.get("n_frames")
    if not _is_int(n_frames) or n_frames <= 0:
        return "n_frames must be a positive integer"
    if source["source_type"] == "structure" and n_frames != 1:
        return "structure source must contain exactly one frame"
    stepids = source.get("source_stepids")
    if not isinstance(stepids, list) or len(stepids) != n_frames:
        return "source_stepids length must equal n_frames"
    if any(not _is_int(value) for value in stepids):
        return "source_stepids must contain integers"
    if source["source_type"] == "structure" and stepids != [0]:
        return "structure source_stepids must equal [0]"
    atomic_numbers = source.get("atomic_numbers")
    if not isinstance(atomic_numbers, list) or not atomic_numbers:
        return "atomic_numbers must be a non-empty list"
    if any(not _is_int(value) or value <= 0 for value in atomic_numbers):
        return "atomic_numbers must contain positive integers"
    if not isinstance(source.get("source_uuid"), str) or not source["source_uuid"]:
        return "source_uuid must be non-empty"

    model = protocol["model"]
    if model.get("model_type") != "MACE":
        return "model_type must be MACE"
    if not isinstance(model.get("model_uuid"), str) or not model["model_uuid"]:
        return "model_uuid must be non-empty"
    model_hash = model.get("model_hash")
    if (
        not isinstance(model_hash, str)
        or len(model_hash) != 64
        or any(
            character not in "0123456789abcdef"
            for character in model_hash
        )
    ):
        return "model_hash must be a SHA-256 hex digest"

    calculator = protocol["calculator"]
    if not isinstance(calculator.get("invariants_only"), bool):
        return "invariants_only must be boolean"
    num_layers = calculator.get("num_layers")
    if not _is_int(num_layers) or (num_layers != -1 and num_layers <= 0):
        return "num_layers must be -1 or positive"
    if calculator.get("default_dtype") not in {"float32", "float64"}:
        return "default_dtype must be float32 or float64"
    if not isinstance(calculator.get("device"), str) or not calculator["device"]:
        return "device must be non-empty"
    head = calculator.get("head")
    if head is not None and (not isinstance(head, str) or not head):
        return "head must be null or a non-empty string"

    if dict(protocol["output"]) != OUTPUT_FILES:
        return "output filenames do not match the versioned contract"
    return None
