"""Dense per-atom MACE descriptor data."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aiida.common.exceptions import ValidationError
from aiida.orm import ArrayData
import numpy as np


DESCRIPTOR_SCHEMA_VERSION = 1
_ARRAY_NAMES = {
    "descriptors",
    "atomic_numbers",
    "frame_indices",
    "source_stepids",
}
_REQUIRED_ATTRIBUTES = {
    "schema_version",
    "source_uuid",
    "source_type",
    "model_uuid",
    "model_hash",
    "model_type",
    "head_requested",
    "head_effective",
    "device",
    "default_dtype",
    "invariants_only",
    "num_layers_requested",
    "num_layers_effective",
    "n_frames",
    "n_atoms",
    "n_features",
    "descriptor_dtype",
    "mace_version",
}


class MaceDescriptorData(ArrayData):
    """Fixed-topology per-atom descriptors with source and model identity."""

    @classmethod
    def from_arrays(
        cls,
        *,
        descriptors: np.ndarray,
        atomic_numbers: np.ndarray,
        frame_indices: np.ndarray,
        source_stepids: np.ndarray,
        metadata: Mapping[str, Any],
    ) -> "MaceDescriptorData":
        node = cls()
        node.set_array("descriptors", np.asarray(descriptors))
        node.set_array("atomic_numbers", np.asarray(atomic_numbers))
        node.set_array("frame_indices", np.asarray(frame_indices))
        node.set_array("source_stepids", np.asarray(source_stepids))
        for key, value in dict(metadata).items():
            node.base.attributes.set(key, value)
        node._validate()
        return node

    @property
    def source_uuid(self) -> str:
        return self.base.attributes.get("source_uuid")

    @property
    def source_type(self) -> str:
        return self.base.attributes.get("source_type")

    @property
    def model_uuid(self) -> str:
        return self.base.attributes.get("model_uuid")

    @property
    def model_hash(self) -> str:
        return self.base.attributes.get("model_hash")

    @property
    def model_type(self) -> str:
        return self.base.attributes.get("model_type")

    @property
    def head_requested(self) -> str | None:
        return self.base.attributes.get("head_requested")

    @property
    def head_effective(self) -> str:
        return self.base.attributes.get("head_effective")

    @property
    def invariants_only(self) -> bool:
        return self.base.attributes.get("invariants_only")

    @property
    def num_layers_requested(self) -> int:
        return self.base.attributes.get("num_layers_requested")

    @property
    def num_layers_effective(self) -> int:
        return self.base.attributes.get("num_layers_effective")

    def _validate(self) -> bool:
        super()._validate()
        names = set(self.get_arraynames())
        if names != _ARRAY_NAMES:
            raise ValidationError(
                f"descriptor arrays must be {_ARRAY_NAMES}, found {names}"
            )
        attributes = self.base.attributes.all
        missing = sorted(_REQUIRED_ATTRIBUTES - set(attributes))
        if missing:
            raise ValidationError(
                f"missing descriptor attributes: {', '.join(missing)}"
            )

        descriptors = self.get_array("descriptors")
        atomic_numbers = self.get_array("atomic_numbers")
        frame_indices = self.get_array("frame_indices")
        source_stepids = self.get_array("source_stepids")
        if descriptors.ndim != 3 or any(size <= 0 for size in descriptors.shape):
            raise ValidationError("descriptors must have non-empty shape (N,A,F)")
        if not np.issubdtype(descriptors.dtype, np.floating):
            raise ValidationError("descriptors must have floating dtype")
        if not np.all(np.isfinite(descriptors)):
            raise ValidationError("descriptors must be finite")

        n_frames, n_atoms, n_features = descriptors.shape
        if atomic_numbers.shape != (n_atoms,):
            raise ValidationError("atomic_numbers must have shape (A,)")
        if atomic_numbers.dtype == np.bool_ or not np.issubdtype(
            atomic_numbers.dtype, np.integer
        ):
            raise ValidationError("atomic_numbers must contain integers")
        if np.any(atomic_numbers <= 0):
            raise ValidationError("atomic_numbers must be positive")
        for name, array in (
            ("frame_indices", frame_indices),
            ("source_stepids", source_stepids),
        ):
            if array.shape != (n_frames,):
                raise ValidationError(f"{name} must have shape (N,)")
            if array.dtype == np.bool_ or not np.issubdtype(
                array.dtype, np.integer
            ):
                raise ValidationError(f"{name} must contain integers")
        if not np.array_equal(frame_indices, np.arange(n_frames)):
            raise ValidationError("frame_indices must equal 0..N-1")

        expected_shapes = {
            "n_frames": n_frames,
            "n_atoms": n_atoms,
            "n_features": n_features,
        }
        for key, expected in expected_shapes.items():
            if (
                isinstance(attributes[key], bool)
                or not isinstance(attributes[key], int)
                or attributes[key] != expected
            ):
                raise ValidationError(f"{key} must equal {expected}")
        if (
            isinstance(attributes["schema_version"], bool)
            or not isinstance(attributes["schema_version"], int)
            or attributes["schema_version"] != DESCRIPTOR_SCHEMA_VERSION
        ):
            raise ValidationError("unsupported descriptor schema_version")
        if attributes["descriptor_dtype"] != str(descriptors.dtype):
            raise ValidationError("descriptor_dtype does not match descriptors")
        if attributes["source_type"] not in {"structure", "trajectory"}:
            raise ValidationError("source_type must be structure or trajectory")
        if attributes["source_type"] == "structure":
            if n_frames != 1:
                raise ValidationError("structure source must contain one frame")
            if source_stepids.tolist() != [0]:
                raise ValidationError("structure source_stepids must equal [0]")
        if attributes["model_type"] != "MACE":
            raise ValidationError("model_type must be MACE")
        if not isinstance(attributes["head_effective"], str) or not attributes[
            "head_effective"
        ]:
            raise ValidationError("head_effective must be non-empty")
        requested_head = attributes["head_requested"]
        if requested_head is not None and requested_head != attributes["head_effective"]:
            raise ValidationError("requested and effective heads differ")
        if attributes["default_dtype"] not in {"float32", "float64"}:
            raise ValidationError("default_dtype must be float32 or float64")
        if not isinstance(attributes["device"], str) or not attributes["device"]:
            raise ValidationError("device must be non-empty")
        if not isinstance(attributes["invariants_only"], bool):
            raise ValidationError("invariants_only must be boolean")
        requested_layers = attributes["num_layers_requested"]
        effective_layers = attributes["num_layers_effective"]
        if (
            isinstance(requested_layers, bool)
            or not isinstance(requested_layers, int)
            or (requested_layers != -1 and requested_layers <= 0)
        ):
            raise ValidationError("num_layers_requested must be -1 or positive")
        if (
            isinstance(effective_layers, bool)
            or not isinstance(effective_layers, int)
            or effective_layers <= 0
        ):
            raise ValidationError("num_layers_effective must be positive")
        for key in ("source_uuid", "model_uuid", "model_hash", "mace_version"):
            if not isinstance(attributes[key], str) or not attributes[key]:
                raise ValidationError(f"{key} must be non-empty")
        model_hash = attributes["model_hash"]
        if len(model_hash) != 64 or any(
            character not in "0123456789abcdef"
            for character in model_hash
        ):
            raise ValidationError("model_hash must be a SHA-256 hex digest")
        return True
