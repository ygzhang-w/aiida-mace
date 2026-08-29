"""MACE model data type."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from aiida.orm import SinglefileData


class MaceModelData(SinglefileData):
    """Single-file MACE model with provenance metadata."""

    @staticmethod
    def calculate_hash(path: str | Path) -> str:
        """Return the SHA-256 digest of a model file."""
        sha256 = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def __init__(self, file: str | Path | None = None, filename: str | None = None, **metadata: Any) -> None:
        super().__init__(file=file, filename=filename)
        if file is not None:
            self.base.attributes.set("model_hash", self.calculate_hash(file))
        if metadata:
            self.base.attributes.set("mace_metadata", dict(metadata))

    @classmethod
    def from_local(cls, path: str | Path, filename: str | None = None, **metadata: Any) -> "MaceModelData":
        """Create a MaceModelData node from a local model path."""
        return cls(file=Path(path), filename=filename or Path(path).name, **metadata)

    @property
    def model_hash(self) -> str | None:
        """Return the stored model hash."""
        return self.base.attributes.get("model_hash", None)

    @property
    def mace_metadata(self) -> dict[str, Any]:
        """Return MACE-specific metadata stored on the node."""
        return dict(self.base.attributes.get("mace_metadata", {}))

    @property
    def model_type(self) -> str | None:
        """Return the model type, e.g. 'MACE'."""
        return self.base.attributes.get("model_type", None)

    @property
    def heads(self) -> list[str] | None:
        """Return the model heads."""
        return self.base.attributes.get("heads", None)

    @property
    def atomic_numbers(self) -> list[int] | None:
        """Return the atomic numbers the model was trained on."""
        return self.base.attributes.get("atomic_numbers", None)

    @property
    def species(self) -> list[str] | None:
        """Return the chemical species the model covers."""
        return self.base.attributes.get("species", None)

    @property
    def r_max(self) -> float | None:
        """Return the cutoff radius."""
        return self.base.attributes.get("r_max", None)

    @property
    def foundation_family(self) -> str | None:
        """Return the foundation model family identifier."""
        return self.base.attributes.get("foundation_family", None)

    @property
    def foundation_key(self) -> str | None:
        """Return the foundation model key within its family."""
        return self.base.attributes.get("foundation_key", None)

    @property
    def foundation_url(self) -> str | None:
        """Return the foundation model download URL."""
        return self.base.attributes.get("foundation_url", None)

    @property
    def foundation_license(self) -> str | None:
        """Return the foundation model license identifier."""
        return self.base.attributes.get("foundation_license", None)

    @property
    def foundation_source(self) -> str | None:
        """Return how the foundation model was resolved (e.g. 'foundation_registry')."""
        return self.base.attributes.get("foundation_source", None)

    @property
    def parent_model_uuid(self) -> str | None:
        """Return the UUID of the parent model used for fine-tuning."""
        return self.base.attributes.get("parent_model_uuid", None)

    @property
    def training_node_uuid(self) -> str | None:
        """Return the UUID of the AiiDA training process node."""
        return self.base.attributes.get("training_node_uuid", None)

    @property
    def parent_model_hash(self) -> str | None:
        """Return the hash of the parent model used for conversion."""
        return self.base.attributes.get("parent_model_hash", None)

    @property
    def conversion_node_uuid(self) -> str | None:
        """Return the UUID of the conversion process node."""
        return self.base.attributes.get("conversion_node_uuid", None)

    @property
    def conversion_operation(self) -> str | None:
        """Return the conversion operation performed (e.g. 'e3nn_to_cueq')."""
        return self.base.attributes.get("conversion_operation", None)

    @property
    def source_backend(self) -> str | None:
        """Return the source backend before conversion."""
        return self.base.attributes.get("source_backend", None)

    @property
    def target_backend(self) -> str | None:
        """Return the target backend after conversion."""
        return self.base.attributes.get("target_backend", None)

    @property
    def target_device(self) -> str | None:
        """Return the target device for the converted model."""
        return self.base.attributes.get("target_device", None)

    @property
    def selected_head(self) -> str | None:
        """Return the selected head name."""
        return self.base.attributes.get("selected_head", None)

    @property
    def dtype(self) -> str | None:
        """Return the model dtype (e.g. 'float32')."""
        return self.base.attributes.get("dtype", None)

    def update_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Store the full metadata dict and set each typed attribute."""
        self.base.attributes.set("mace_metadata", dict(metadata))
        _typed_keys = (
            "model_type",
            "heads",
            "atomic_numbers",
            "species",
            "r_max",
            "foundation_family",
            "foundation_key",
            "foundation_url",
            "foundation_license",
            "foundation_source",
            "parent_model_uuid",
            "training_node_uuid",
            "parent_model_hash",
            "conversion_node_uuid",
            "conversion_operation",
            "source_backend",
            "target_backend",
            "target_device",
            "selected_head",
            "dtype",
        )
        for key in _typed_keys:
            if key in metadata:
                self.base.attributes.set(key, metadata[key])
