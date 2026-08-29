"""Remote per-frame descriptor extraction helper."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ase.io import read
import numpy as np

# Prefer the staged sibling module remotely; fall back to the installed package
# when this helper is imported by local tests.
try:
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    from descriptor_protocol import (
        ATOMIC_NUMBERS_FILE,
        DESCRIPTORS_FILE,
        FRAME_INDICES_FILE,
        PROTOCOL_SCHEMA_VERSION,
        SOURCE_STEPIDS_FILE,
        SUMMARY_FILE,
        validate_descriptor_protocol,
    )
except ImportError:
    from aiida_mace.descriptor_protocol import (
        ATOMIC_NUMBERS_FILE,
        DESCRIPTORS_FILE,
        FRAME_INDICES_FILE,
        PROTOCOL_SCHEMA_VERSION,
        SOURCE_STEPIDS_FILE,
        SUMMARY_FILE,
        validate_descriptor_protocol,
    )


@dataclass(frozen=True)
class DescriptorPaths:
    descriptors: Path
    atomic_numbers: Path
    frame_indices: Path
    source_stepids: Path
    summary: Path

    @classmethod
    def from_directory(cls, directory: str | Path) -> "DescriptorPaths":
        root = Path(directory)
        return cls(
            descriptors=root / DESCRIPTORS_FILE,
            atomic_numbers=root / ATOMIC_NUMBERS_FILE,
            frame_indices=root / FRAME_INDICES_FILE,
            source_stepids=root / SOURCE_STEPIDS_FILE,
            summary=root / SUMMARY_FILE,
        )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _failure(
    *, kind: str, message: str, completed: int, frame_index: int | None
) -> dict[str, Any]:
    return {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "status": "failed",
        "failure_kind": kind,
        "message": message,
        "completed_frames": completed,
        "failing_frame_index": frame_index,
    }


def _validate_frame_topology(frames: Sequence, protocol: dict[str, Any]) -> None:
    source = protocol["source"]
    if len(frames) != source["n_frames"]:
        raise ValueError("frame count differs from protocol")
    expected = source["atomic_numbers"]
    for index, atoms in enumerate(frames):
        if atoms.get_atomic_numbers().tolist() != expected:
            raise ValueError(f"frame {index} atomic numbers differ from protocol")


def run_descriptor_frames(
    frames: Sequence,
    calculator: Any,
    protocol: dict[str, Any],
    paths: DescriptorPaths,
    *,
    mace_version: str = "unknown",
) -> dict[str, Any]:
    started = time.perf_counter()
    error = validate_descriptor_protocol(protocol)
    if error is not None:
        summary = _failure(
            kind="ERROR_INPUT_READ_FAILED",
            message=error,
            completed=0,
            frame_index=None,
        )
        _write_json_atomic(paths.summary, summary)
        return summary
    try:
        _validate_frame_topology(frames, protocol)
    except Exception as exc:
        summary = _failure(
            kind="ERROR_INPUT_READ_FAILED",
            message=str(exc),
            completed=0,
            frame_index=None,
        )
        _write_json_atomic(paths.summary, summary)
        return summary

    requested_head = protocol["calculator"]["head"]
    if getattr(calculator, "model_type", None) != "MACE":
        summary = _failure(
            kind="ERROR_MODEL_LOAD_FAILED",
            message="effective calculator model_type is not MACE",
            completed=0,
            frame_index=None,
        )
        _write_json_atomic(paths.summary, summary)
        return summary
    effective_dtype = getattr(calculator, "default_dtype", None)
    effective_device = str(getattr(calculator, "device", ""))
    if (
        effective_dtype != protocol["calculator"]["default_dtype"]
        or effective_device != protocol["calculator"]["device"]
    ):
        summary = _failure(
            kind="ERROR_MODEL_LOAD_FAILED",
            message="effective calculator device or dtype differs from protocol",
            completed=0,
            frame_index=None,
        )
        _write_json_atomic(paths.summary, summary)
        return summary
    effective_head = getattr(calculator, "head", None)
    if not effective_head or (
        requested_head is not None and effective_head != requested_head
    ):
        summary = _failure(
            kind="ERROR_MODEL_LOAD_FAILED",
            message="requested and effective calculator heads differ",
            completed=0,
            frame_index=None,
        )
        _write_json_atomic(paths.summary, summary)
        return summary

    completed = 0
    output = None
    try:
        for index, atoms in enumerate(frames):
            values = np.asarray(
                calculator.get_descriptors(
                    atoms,
                    invariants_only=protocol["calculator"]["invariants_only"],
                    num_layers=protocol["calculator"]["num_layers"],
                )
            )
            if (
                values.ndim != 2
                or values.shape[0] != len(atoms)
                or values.shape[1] == 0
            ):
                raise ValueError(
                    f"descriptor frame {index} must have shape (A,F), got {values.shape}"
                )
            if not np.issubdtype(values.dtype, np.floating):
                raise ValueError(f"descriptor frame {index} is not floating-point")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"descriptor frame {index} contains non-finite values")
            if output is None:
                output = np.lib.format.open_memmap(
                    paths.descriptors,
                    mode="w+",
                    dtype=values.dtype,
                    shape=(len(frames), values.shape[0], values.shape[1]),
                )
            if values.shape != output.shape[1:]:
                raise ValueError(
                    f"descriptor frame {index} shape {values.shape} differs from {output.shape[1:]}"
                )
            output[index] = values
            completed = index + 1
    except Exception as exc:
        summary = _failure(
            kind="ERROR_DESCRIPTOR_FAILED",
            message=str(exc),
            completed=completed,
            frame_index=completed,
        )
        _write_json_atomic(paths.summary, summary)
        return summary

    assert output is not None
    try:
        output.flush()
        np.save(
            paths.atomic_numbers,
            np.asarray(protocol["source"]["atomic_numbers"], dtype=np.int64),
        )
        np.save(paths.frame_indices, np.arange(len(frames), dtype=np.int64))
        np.save(
            paths.source_stepids,
            np.asarray(protocol["source"]["source_stepids"], dtype=np.int64),
        )
        requested_layers = protocol["calculator"]["num_layers"]
        available_layers = int(calculator.models[0].num_interactions)
        effective_layers = (
            available_layers
            if requested_layers == -1
            else min(requested_layers, available_layers)
        )
        summary = {
            "schema_version": PROTOCOL_SCHEMA_VERSION,
            "status": "completed",
            "failure_kind": None,
            "message": None,
            "completed_frames": len(frames),
            "failing_frame_index": None,
            "n_frames": len(frames),
            "n_atoms": output.shape[1],
            "n_features": output.shape[2],
            "descriptor_dtype": str(output.dtype),
            "num_layers_requested": requested_layers,
            "num_layers_effective": effective_layers,
            "invariants_only": protocol["calculator"]["invariants_only"],
            "protocol_version": PROTOCOL_SCHEMA_VERSION,
            "numpy_version": np.__version__,
            "mace_version": mace_version,
            "elapsed_time_seconds": time.perf_counter() - started,
            "source_uuid": protocol["source"]["source_uuid"],
            "source_type": protocol["source"]["source_type"],
            "model_uuid": protocol["model"]["model_uuid"],
            "model_hash": protocol["model"]["model_hash"],
            "model_type": calculator.model_type,
            "head_requested": requested_head,
            "head_effective": effective_head,
            "device": effective_device,
            "default_dtype": effective_dtype,
        }
        _write_json_atomic(paths.summary, summary)
    except Exception as exc:
        summary = _failure(
            kind="ERROR_INCOMPLETE_RUN",
            message=str(exc),
            completed=completed,
            frame_index=None,
        )
        _write_json_atomic(paths.summary, summary)
    return summary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--configurations", required=True)
    args = parser.parse_args(argv)
    paths = DescriptorPaths.from_directory(Path.cwd())
    try:
        protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
        error = validate_descriptor_protocol(protocol)
        if error is not None:
            raise ValueError(error)
    except Exception as exc:
        _write_json_atomic(
            paths.summary,
            _failure(
                kind="ERROR_INPUT_READ_FAILED",
                message=str(exc),
                completed=0,
                frame_index=None,
            ),
        )
        return 1
    try:
        model_hash = _sha256(Path(args.model))
    except Exception as exc:
        _write_json_atomic(
            paths.summary,
            _failure(
                kind="ERROR_MODEL_LOAD_FAILED",
                message=str(exc),
                completed=0,
                frame_index=None,
            ),
        )
        return 1
    if model_hash != protocol["model"]["model_hash"]:
        _write_json_atomic(
            paths.summary,
            _failure(
                kind="ERROR_MODEL_LOAD_FAILED",
                message="staged model hash differs from protocol",
                completed=0,
                frame_index=None,
            ),
        )
        return 1
    try:
        loaded_frames = read(args.configurations, index=":")
        frames = loaded_frames if isinstance(loaded_frames, list) else [loaded_frames]
        _validate_frame_topology(frames, protocol)
    except Exception as exc:
        _write_json_atomic(
            paths.summary,
            _failure(
                kind="ERROR_INPUT_READ_FAILED",
                message=str(exc),
                completed=0,
                frame_index=None,
            ),
        )
        return 1
    try:
        from mace.calculators import MACECalculator

        calculator_kwargs = {
            "model_paths": args.model,
            "device": protocol["calculator"]["device"],
            "default_dtype": protocol["calculator"]["default_dtype"],
            "model_type": "MACE",
        }
        if protocol["calculator"]["head"] is not None:
            calculator_kwargs["head"] = protocol["calculator"]["head"]
        calculator = MACECalculator(**calculator_kwargs)
        try:
            installed_mace_version = version("mace-torch")
        except PackageNotFoundError:
            installed_mace_version = "unknown"
    except Exception as exc:
        _write_json_atomic(
            paths.summary,
            _failure(
                kind="ERROR_MODEL_LOAD_FAILED",
                message=str(exc),
                completed=0,
                frame_index=None,
            ),
        )
        return 1
    try:
        summary = run_descriptor_frames(
            frames,
            calculator,
            protocol,
            paths,
            mace_version=installed_mace_version,
        )
    except Exception as exc:
        summary = _failure(
            kind="ERROR_DESCRIPTOR_FAILED",
            message=str(exc),
            completed=0,
            frame_index=None,
        )
        _write_json_atomic(paths.summary, summary)
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
