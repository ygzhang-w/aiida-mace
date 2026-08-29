"""Labeled MACE extxyz dataset data type."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from aiida.common.exceptions import ValidationError
from aiida.orm import SinglefileData
from ase.data import chemical_symbols
from ase.io import iread
import numpy as np

SCHEMA_VERSION = 1
LABEL_KEYS = ("energy", "forces", "stress")
_HASH_HEX_LENGTH = 64


@dataclass(frozen=True)
class DatasetInspection:
    """Streaming inspection result for one extxyz file."""

    frame_count: int
    atom_counts: list[int]
    atomic_numbers: list[int]
    species: list[str]
    available_labels: list[str]
    file_hash: str
    structure_hash: str
    property_hash: str


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it whole."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_label(atoms: Any, name: str) -> Any:
    """Return energy, forces, or stress from calc.results, then info, then arrays."""
    calculator = getattr(atoms, "calc", None)
    results = getattr(calculator, "results", None)
    if isinstance(results, dict) and name in results:
        return results[name]
    if name in atoms.info:
        return atoms.info[name]
    if name in atoms.arrays:
        return atoms.arrays[name]
    return None


def _u64(value: int) -> bytes:
    return int(value).to_bytes(8, "little", signed=False)


def _i64(values: Any) -> bytes:
    return np.ascontiguousarray(np.asarray(values, dtype="<i8")).tobytes()


def _f64(values: Any) -> bytes:
    return np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()


def _voigt6(stress: Any) -> np.ndarray:
    array = np.asarray(stress, dtype=np.float64)
    if array.shape == (6,):
        return array
    if array.shape == (9,):
        array = array.reshape(3, 3)
    if array.shape != (3, 3):
        raise ValidationError("stress must have shape (6,), (9,), or (3, 3)")
    return np.array(
        [array[0, 0], array[1, 1], array[2, 2], array[1, 2], array[0, 2], array[0, 1]],
        dtype=np.float64,
    )


def structure_frame_bytes(atoms: Any) -> bytes:
    """Encode one frame of geometry as little-endian payload bytes."""
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    positions = np.asarray(atoms.positions, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    return b"".join(
        (
            _u64(len(atoms)),
            _i64(numbers),
            _f64(cell),
            np.asarray(pbc, dtype=np.uint8).tobytes(),
            _f64(positions),
        )
    )


def property_frame_bytes(atoms: Any) -> bytes:
    """Encode one frame of energy, forces, and optional stress."""
    energy = resolve_label(atoms, "energy")
    forces = resolve_label(atoms, "forces")
    stress = resolve_label(atoms, "stress")
    parts = [_u64(len(atoms)), _f64(energy), _f64(forces)]
    if stress is None:
        parts.append(b"\x00")
    else:
        parts.append(b"\x01")
        parts.append(_f64(_voigt6(stress)))
    return b"".join(parts)


def _require_finite(array: np.ndarray, message: str) -> None:
    if not np.all(np.isfinite(array)):
        raise ValidationError(message)


def _validate_geometry(atoms: Any) -> None:
    n_atoms = len(atoms)
    positions = np.asarray(atoms.positions, dtype=np.float64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    if positions.shape != (n_atoms, 3):
        raise ValidationError("positions must have shape (n_atoms, 3)")
    _require_finite(positions, "positions must be finite")
    if cell.shape != (3, 3):
        raise ValidationError("cell must have shape (3, 3)")
    _require_finite(cell, "cell must be finite")
    if numbers.shape != (n_atoms,) or np.any(numbers <= 0):
        raise ValidationError("atomic numbers must be positive")


def _validate_energy(energy: Any) -> None:
    if energy is None:
        raise ValidationError("energy is required on every frame")
    array = np.asarray(energy, dtype=np.float64)
    if array.size != 1:
        raise ValidationError("energy must be a scalar")
    _require_finite(array, "energy must be finite")


def _validate_forces(forces: Any, n_atoms: int) -> None:
    if forces is None:
        raise ValidationError("forces are required on every frame")
    array = np.asarray(forces, dtype=np.float64)
    if array.shape != (n_atoms, 3):
        raise ValidationError("forces must have shape (n_atoms, 3)")
    _require_finite(array, "forces must be finite")


def _validate_stress(stress: Any) -> None:
    array = np.asarray(stress, dtype=np.float64)
    if array.shape not in {(6,), (9,), (3, 3)}:
        raise ValidationError("stress must have shape (6,), (9,), or (3, 3)")
    _require_finite(array, "stress must be finite")


def inspect_extxyz(path: str | Path) -> DatasetInspection:
    """Stream one extxyz file, validate frames, and compute hashes."""
    source = Path(path)
    if not source.is_file() or source.stat().st_size == 0:
        raise ValidationError("extxyz file is empty or unreadable")
    digest_structure = sha256()
    digest_property = sha256()
    atom_counts: set[int] = set()
    atomic_numbers: set[int] = set()
    stress_on_every_frame = True
    frame_count = 0
    try:
        for atoms in iread(str(source), index=":"):
            frame_count += 1
            _validate_geometry(atoms)
            energy = resolve_label(atoms, "energy")
            forces = resolve_label(atoms, "forces")
            stress = resolve_label(atoms, "stress")
            _validate_energy(energy)
            _validate_forces(forces, len(atoms))
            if stress is None:
                stress_on_every_frame = False
            else:
                _validate_stress(stress)
            atom_counts.add(len(atoms))
            atomic_numbers.update(int(number) for number in atoms.numbers)
            digest_structure.update(structure_frame_bytes(atoms))
            digest_property.update(property_frame_bytes(atoms))
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"extxyz is truncated or unreadable: {exc}") from exc
    if frame_count == 0:
        raise ValidationError("extxyz contains no frames")
    ordered_numbers = sorted(atomic_numbers)
    available = ["energy", "forces"]
    if stress_on_every_frame:
        available.append("stress")
    return DatasetInspection(
        frame_count=frame_count,
        atom_counts=sorted(atom_counts),
        atomic_numbers=ordered_numbers,
        species=[chemical_symbols[number] for number in ordered_numbers],
        available_labels=available,
        file_hash=file_sha256(source),
        structure_hash=digest_structure.hexdigest(),
        property_hash=digest_property.hexdigest(),
    )


_TYPED_METADATA = (
    "dataset_role",
    "source_type",
    "material",
    "budget",
    "temperature",
)


class MaceDatasetData(SinglefileData):
    """Single-file labeled MACE extxyz with structure and property hashes."""

    @classmethod
    def from_local(
        cls,
        path: str | Path,
        filename: str | None = None,
        **metadata: Any,
    ) -> "MaceDatasetData":
        """Validate a local extxyz file and store it with typed attributes."""
        source = Path(path)
        inspection = inspect_extxyz(source)
        node = cls(file=source, filename=filename or source.name)
        node.base.attributes.set("schema_version", SCHEMA_VERSION)
        node.base.attributes.set("frame_count", inspection.frame_count)
        node.base.attributes.set("atom_counts", inspection.atom_counts)
        node.base.attributes.set("atomic_numbers", inspection.atomic_numbers)
        node.base.attributes.set("species", inspection.species)
        node.base.attributes.set("available_labels", inspection.available_labels)
        node.base.attributes.set("label_keys", list(LABEL_KEYS))
        node.base.attributes.set("file_hash", inspection.file_hash)
        node.base.attributes.set("structure_hash", inspection.structure_hash)
        node.base.attributes.set("property_hash", inspection.property_hash)
        if metadata:
            node.update_metadata(metadata)
        return node

    def update_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Store caller metadata. Do not recompute hashes."""
        if not isinstance(metadata, Mapping):
            raise ValidationError("metadata must be a mapping")
        payload = dict(metadata)
        if "budget" in payload and payload["budget"] is not None:
            payload["budget"] = int(payload["budget"])
        if "temperature" in payload and payload["temperature"] is not None:
            payload["temperature"] = float(payload["temperature"])
        self.base.attributes.set("dataset_metadata", payload)
        for key in _TYPED_METADATA:
            if key in payload:
                self.base.attributes.set(key, payload[key])

    @property
    def schema_version(self) -> int:
        return self.base.attributes.get("schema_version")

    @property
    def frame_count(self) -> int:
        return self.base.attributes.get("frame_count")

    @property
    def atom_counts(self) -> list[int]:
        return list(self.base.attributes.get("atom_counts"))

    @property
    def atomic_numbers(self) -> list[int]:
        return list(self.base.attributes.get("atomic_numbers"))

    @property
    def species(self) -> list[str]:
        return list(self.base.attributes.get("species"))

    @property
    def available_labels(self) -> list[str]:
        return list(self.base.attributes.get("available_labels"))

    @property
    def label_keys(self) -> list[str]:
        return list(self.base.attributes.get("label_keys"))

    @property
    def file_hash(self) -> str:
        return self.base.attributes.get("file_hash")

    @property
    def structure_hash(self) -> str:
        return self.base.attributes.get("structure_hash")

    @property
    def property_hash(self) -> str:
        return self.base.attributes.get("property_hash")

    @property
    def dataset_role(self) -> str | None:
        return self.base.attributes.get("dataset_role", None)

    @property
    def source_type(self) -> str | None:
        return self.base.attributes.get("source_type", None)

    @property
    def material(self) -> str | None:
        return self.base.attributes.get("material", None)

    @property
    def budget(self) -> int | None:
        return self.base.attributes.get("budget", None)

    @property
    def temperature(self) -> float | None:
        return self.base.attributes.get("temperature", None)

    @property
    def dataset_metadata(self) -> dict[str, Any]:
        return dict(self.base.attributes.get("dataset_metadata", {}))

    def _validate(self) -> bool:
        super()._validate()
        required = (
            "schema_version",
            "frame_count",
            "atom_counts",
            "atomic_numbers",
            "species",
            "available_labels",
            "label_keys",
            "file_hash",
            "structure_hash",
            "property_hash",
        )
        for key in required:
            if key not in self.base.attributes:
                raise ValidationError(f"missing required attribute {key}")
        for key in ("file_hash", "structure_hash", "property_hash"):
            value = self.base.attributes.get(key)
            if not isinstance(value, str) or len(value) != _HASH_HEX_LENGTH:
                raise ValidationError(f"{key} must be a SHA-256 hex digest")
        return True
