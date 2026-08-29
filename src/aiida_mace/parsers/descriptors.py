"""Parser for MaceDescriptorsCalculation."""

from __future__ import annotations

import json
from pathlib import Path

from aiida.engine import ExitCode
from aiida.orm import Dict, StructureData
from aiida.parsers.parser import Parser
import numpy as np

from aiida_mace.data.descriptor import MaceDescriptorData
from aiida_mace.descriptor_protocol import (
    ATOMIC_NUMBERS_FILE,
    DESCRIPTORS_FILE,
    FRAME_INDICES_FILE,
    PROTOCOL_SCHEMA_VERSION,
    SOURCE_STEPIDS_FILE,
    SUMMARY_FILE,
)


_FAILURE_LABELS = {
    "ERROR_INPUT_READ_FAILED": "ERROR_INPUT_READ_FAILED",
    "ERROR_MODEL_LOAD_FAILED": "ERROR_MODEL_LOAD_FAILED",
    "ERROR_DESCRIPTOR_FAILED": "ERROR_DESCRIPTOR_FAILED",
    "ERROR_INCOMPLETE_RUN": "ERROR_INCOMPLETE_RUN",
}

# Plan base keys that every summary object must present explicitly.
# Missing keys are malformed; explicit JSON null remains valid for
# nullable completed-run fields.
_SUMMARY_BASE_KEYS = (
    "schema_version",
    "status",
    "failure_kind",
    "message",
    "completed_frames",
    "failing_frame_index",
)


def _is_nonbool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonbool_int_or_float(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class MaceDescriptorsParser(Parser):
    """Validate temporary dense arrays and emit MaceDescriptorData."""

    # --- summary retrieval -------------------------------------------------

    def _summary_bytes(self) -> bytes | None:
        try:
            with self.retrieved.open(SUMMARY_FILE, "rb") as handle:
                return handle.read()
        except Exception:
            return None

    def _summary(self) -> dict | None:
        """Return the parsed summary dict.

        - ``None`` if the summary file is missing (caller maps to 350).
        - ``{}`` if the file is present but not valid UTF-8 / JSON / object
          (caller maps to 360).
        """
        raw = self._summary_bytes()
        if raw is None:
            return None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return {}
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}

    # --- validation helpers ----------------------------------------------

    @staticmethod
    def _has_required_base_keys(summary: dict) -> bool:
        """True iff every plan base key is present (value may be null)."""
        return all(key in summary for key in _SUMMARY_BASE_KEYS)

    @staticmethod
    def _validate_completed_count(summary: dict) -> int | None:
        """Return the validated completed_frames count, or None on malformed input.

        ``True`` (a bool) is rejected because ``bool`` is a subclass of ``int``
        in Python and would silently pass ``isinstance(x, int)``.
        """
        completed = summary.get("completed_frames")
        if not _is_nonbool_int(completed) or completed < 0:
            return None
        return completed

    @staticmethod
    def _validate_failing_frame_index(summary: dict) -> bool:
        failing = summary.get("failing_frame_index")
        if failing is None:
            return True
        if not _is_nonbool_int(failing) or failing < 0:
            return False
        return True

    # --- main parse -------------------------------------------------------

    def parse(self, **kwargs) -> ExitCode:
        summary = self._summary()
        if summary is None:
            return self.exit_codes.ERROR_MISSING_OUTPUT
        if not summary:
            return self.exit_codes.ERROR_PARSING_OUTPUT

        if not self._has_required_base_keys(summary):
            return self.exit_codes.ERROR_PARSING_OUTPUT

        status = summary.get("status")
        if status != "completed":
            # Remote-failure mapping (310/320/330/340/360).
            completed = self._validate_completed_count(summary)
            if (
                status != "failed"
                or not _is_nonbool_int(summary.get("schema_version"))
                or summary["schema_version"] != PROTOCOL_SCHEMA_VERSION
                or completed is None
                or not self._validate_failing_frame_index(summary)
                or not isinstance(summary.get("message"), str)
            ):
                return self.exit_codes.ERROR_PARSING_OUTPUT
            failure_kind = summary.get("failure_kind")
            if not isinstance(failure_kind, str) or not failure_kind:
                return self.exit_codes.ERROR_PARSING_OUTPUT
            label = _FAILURE_LABELS.get(failure_kind)
            if label is None:
                return self.exit_codes.ERROR_PARSING_OUTPUT
            return getattr(self.exit_codes, label)

        # Valid completed run: validate counts first, then arrays.
        completed = self._validate_completed_count(summary)
        if (
            completed is None
            or not _is_nonbool_int(summary.get("n_frames"))
            or summary["n_frames"] < 0
        ):
            return self.exit_codes.ERROR_PARSING_OUTPUT
        if completed != summary["n_frames"]:
            return self.exit_codes.ERROR_INCOMPLETE_RUN

        temporary = kwargs.get("retrieved_temporary_folder")
        if temporary is None:
            return self.exit_codes.ERROR_MISSING_OUTPUT
        root = Path(temporary)
        required = {
            DESCRIPTORS_FILE,
            ATOMIC_NUMBERS_FILE,
            FRAME_INDICES_FILE,
            SOURCE_STEPIDS_FILE,
        }
        if any(not (root / name).is_file() for name in required):
            return self.exit_codes.ERROR_MISSING_OUTPUT

        try:
            descriptors = np.load(
                root / DESCRIPTORS_FILE, mmap_mode="r", allow_pickle=False
            )
            atomic_numbers = np.load(
                root / ATOMIC_NUMBERS_FILE, allow_pickle=False
            )
            frame_indices = np.load(
                root / FRAME_INDICES_FILE, allow_pickle=False
            )
            source_stepids = np.load(
                root / SOURCE_STEPIDS_FILE, allow_pickle=False
            )
            source = self.node.inputs.configurations
            model = self.node.inputs.model
            source_type = (
                "structure" if isinstance(source, StructureData) else "trajectory"
            )
            expected_stepids = (
                np.array([0], dtype=np.int64)
                if isinstance(source, StructureData)
                else np.asarray(source.get_stepids(), dtype=np.int64)
            )
            expected_atomic_numbers = (
                source.get_ase().get_atomic_numbers()
                if isinstance(source, StructureData)
                else source.get_step_structure(0).get_ase().get_atomic_numbers()
            )
            if completed != len(expected_stepids):
                return self.exit_codes.ERROR_INCOMPLETE_RUN
            expected_head = (
                self.node.inputs.head.value
                if "head" in self.node.inputs
                else None
            )
            expected_summary = {
                "status": "completed",
                "failure_kind": None,
                "message": None,
                "failing_frame_index": None,
                "schema_version": PROTOCOL_SCHEMA_VERSION,
                "protocol_version": PROTOCOL_SCHEMA_VERSION,
                "source_uuid": str(source.uuid),
                "source_type": source_type,
                "model_uuid": str(model.uuid),
                "model_hash": model.model_hash,
                "model_type": "MACE",
                "head_requested": expected_head,
                "device": self.node.inputs.device.value,
                "default_dtype": self.node.inputs.default_dtype.value,
                "invariants_only": self.node.inputs.invariants_only.value,
                "num_layers_requested": self.node.inputs.num_layers.value,
                "n_frames": len(expected_stepids),
                "completed_frames": len(expected_stepids),
                "n_atoms": len(expected_atomic_numbers),
            }
            for key, expected in expected_summary.items():
                # Presence already enforced for base keys; still reject other
                # expected keys that are absent rather than collapsing via .get.
                if key not in summary:
                    raise ValueError(f"missing summary key: {key}")
                actual = summary[key]
                if type(actual) is not type(expected) or actual != expected:
                    raise ValueError(
                        f"{key} mismatch: {actual!r} != {expected!r}"
                    )
            for key in ("mace_version", "numpy_version", "head_effective"):
                value = summary.get(key)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key} must be non-empty")
            num_layers_effective = summary.get("num_layers_effective")
            if (
                not _is_nonbool_int(num_layers_effective)
                or num_layers_effective <= 0
            ):
                raise ValueError("invalid effective layer count")
            elapsed = summary.get("elapsed_time_seconds")
            if (
                not _is_nonbool_int_or_float(elapsed)
                or not np.isfinite(elapsed)
                or elapsed < 0
            ):
                raise ValueError("invalid elapsed time")
            if not np.array_equal(atomic_numbers, expected_atomic_numbers):
                raise ValueError("atomic-number mismatch")
            if not np.array_equal(source_stepids, expected_stepids):
                raise ValueError("source-step mismatch")
            if not np.array_equal(
                frame_indices, np.arange(len(expected_stepids))
            ):
                raise ValueError("frame-index mismatch")
            metadata = {
                "schema_version": PROTOCOL_SCHEMA_VERSION,
                "source_uuid": str(source.uuid),
                "source_type": source_type,
                "model_uuid": str(model.uuid),
                "model_hash": model.model_hash,
                "model_type": summary["model_type"],
                "head_requested": summary["head_requested"],
                "head_effective": summary["head_effective"],
                "device": summary["device"],
                "default_dtype": summary["default_dtype"],
                "invariants_only": summary["invariants_only"],
                "num_layers_requested": summary["num_layers_requested"],
                "num_layers_effective": summary["num_layers_effective"],
                "n_frames": summary["n_frames"],
                "n_atoms": summary["n_atoms"],
                "n_features": summary["n_features"],
                "descriptor_dtype": summary["descriptor_dtype"],
                "mace_version": summary["mace_version"],
            }
            # Build BOTH outputs before registering either, so a failure in
            # Dict construction cannot leave descriptors_raw partially
            # registered.
            raw = MaceDescriptorData.from_arrays(
                descriptors=np.asarray(descriptors),
                atomic_numbers=atomic_numbers,
                frame_indices=frame_indices,
                source_stepids=source_stepids,
                metadata=metadata,
            )
            results_node = Dict(dict=summary)
        except Exception as exc:
            self.logger.error("invalid descriptor output: %s", exc)
            return self.exit_codes.ERROR_PARSING_OUTPUT
        self.out("descriptors_raw", raw)
        self.out("results", results_node)
        return ExitCode(0)
