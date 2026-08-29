from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from aiida.common.exceptions import ValidationError
from ase import Atoms
from ase.io import write

from aiida_mace.data.dataset import (
    LABEL_KEYS,
    DatasetInspection,
    file_sha256,
    inspect_extxyz,
    property_frame_bytes,
    resolve_label,
    structure_frame_bytes,
)


def _water(*, energy: float = -10.0, shift: float = 0.0, stress=None) -> Atoms:
    atoms = Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.96 + shift, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
        ],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.info["energy"] = energy
    atoms.arrays["forces"] = np.zeros((3, 3), dtype=np.float64)
    if stress is not None:
        atoms.info["stress"] = np.asarray(stress)
    return atoms


def _write(path: Path, atoms: Atoms | list[Atoms]) -> Path:
    write(path, atoms, format="extxyz")
    return path


def test_resolve_label_prefers_calculator_results() -> None:
    atoms = _water()
    atoms.info["energy"] = 1.0
    atoms.calc = type("Calc", (), {"results": {"energy": 2.5}})()
    assert resolve_label(atoms, "energy") == 2.5


def test_resolve_label_falls_back_to_info_then_arrays() -> None:
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    atoms.info["energy"] = -3.0
    assert resolve_label(atoms, "energy") == -3.0
    atoms.arrays["forces"] = np.ones((1, 3))
    assert np.allclose(resolve_label(atoms, "forces"), np.ones((1, 3)))
    assert resolve_label(atoms, "stress") is None


def test_structure_frame_bytes_little_endian_layout() -> None:
    atoms = Atoms(
        "H",
        positions=[[1.0, 2.0, 3.0]],
        cell=np.eye(3) * 4.0,
        pbc=[True, True, False],
    )
    payload = structure_frame_bytes(atoms)
    n_atoms = int.from_bytes(payload[:8], "little", signed=False)
    assert n_atoms == 1
    numbers = np.frombuffer(payload[8:16], dtype="<i8")
    assert numbers.tolist() == [1]
    cell = np.frombuffer(payload[16:88], dtype="<f8").reshape(3, 3)
    assert np.allclose(cell, np.eye(3) * 4.0)
    pbc = list(payload[88:91])
    assert pbc == [1, 1, 0]
    positions = np.frombuffer(payload[91:115], dtype="<f8").reshape(1, 3)
    assert np.allclose(positions, [[1.0, 2.0, 3.0]])


def test_property_frame_bytes_omits_missing_stress() -> None:
    atoms = _water()
    payload = property_frame_bytes(atoms)
    n_atoms = int.from_bytes(payload[:8], "little", signed=False)
    assert n_atoms == 3
    energy = np.frombuffer(payload[8:16], dtype="<f8")[0]
    assert energy == -10.0
    forces = np.frombuffer(payload[16:88], dtype="<f8").reshape(3, 3)
    assert forces.shape == (3, 3)
    assert payload[88] == 0
    assert len(payload) == 89


def test_property_frame_bytes_encodes_voigt_stress() -> None:
    stress = np.arange(9, dtype=np.float64).reshape(3, 3)
    atoms = _water(stress=stress)
    payload = property_frame_bytes(atoms)
    assert payload[88] == 1
    voigt = np.frombuffer(payload[89:137], dtype="<f8")
    assert voigt.tolist() == [0.0, 4.0, 8.0, 5.0, 2.0, 1.0]


def test_inspect_same_science_different_text(tmp_path: Path) -> None:
    atoms = _water()
    first = _write(tmp_path / "a.xyz", atoms)
    second = tmp_path / "b.xyz"
    second.write_text(
        '3\nLattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0" '
        'Properties=species:S:1:pos:R:3:forces:R:3 energy=-10.0000 pbc="T T T"\n'
        "O 0.0 0.0 0.0 0.0 0.0 0.0\n"
        "H 0.96 0.0 0.0 0.0 0.0 0.0\n"
        "H -0.24 0.93 0.0 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    left = inspect_extxyz(first)
    right = inspect_extxyz(second)
    assert left.structure_hash == right.structure_hash
    assert left.property_hash == right.property_hash
    assert left.file_hash != right.file_hash
    assert left.available_labels == ["energy", "forces"]
    assert left.atomic_numbers == [1, 8]
    assert left.species == ["H", "O"]
    assert LABEL_KEYS == ("energy", "forces", "stress")


def test_inspect_energy_change_keeps_structure_hash(tmp_path: Path) -> None:
    first = inspect_extxyz(_write(tmp_path / "a.xyz", _water(energy=-10.0)))
    second = inspect_extxyz(_write(tmp_path / "b.xyz", _water(energy=-9.0)))
    assert first.structure_hash == second.structure_hash
    assert first.property_hash != second.property_hash


def test_inspect_position_or_order_changes_structure_hash(tmp_path: Path) -> None:
    first = inspect_extxyz(_write(tmp_path / "a.xyz", _water()))
    moved = inspect_extxyz(_write(tmp_path / "b.xyz", _water(shift=0.1)))
    swapped = inspect_extxyz(
        _write(tmp_path / "c.xyz", [_water(energy=-9.0, shift=0.1), _water()])
    )
    ordered = inspect_extxyz(
        _write(tmp_path / "d.xyz", [_water(), _water(energy=-9.0, shift=0.1)])
    )
    assert first.structure_hash != moved.structure_hash
    assert swapped.structure_hash != ordered.structure_hash
    assert swapped.property_hash != ordered.property_hash


def test_inspect_stress_changes_only_property_hash(tmp_path: Path) -> None:
    bare = inspect_extxyz(_write(tmp_path / "a.xyz", _water()))
    stressed = inspect_extxyz(
        _write(tmp_path / "b.xyz", _water(stress=np.ones((3, 3))))
    )
    assert bare.structure_hash == stressed.structure_hash
    assert bare.property_hash != stressed.property_hash
    assert stressed.available_labels == ["energy", "forces", "stress"]


@pytest.mark.parametrize(
    "mutate",
    [
        "empty",
        "truncated",
        "missing_energy",
        "nan_energy",
        "missing_forces",
        "bad_force_shape",
        "bad_stress_shape",
    ],
)
def test_inspect_rejects_invalid_files(tmp_path: Path, mutate: str) -> None:
    path = tmp_path / "bad.xyz"
    if mutate == "empty":
        path.write_text("", encoding="utf-8")
    elif mutate == "truncated":
        path.write_text("3\n", encoding="utf-8")
    else:
        atoms = _water()
        if mutate == "missing_energy":
            del atoms.info["energy"]
        elif mutate == "nan_energy":
            atoms.info["energy"] = float("nan")
        elif mutate == "missing_forces":
            del atoms.arrays["forces"]
        elif mutate == "bad_force_shape":
            atoms.arrays["forces"] = np.zeros(3)
        elif mutate == "bad_stress_shape":
            atoms.info["stress"] = np.zeros(5)
        write(path, atoms, format="extxyz")
    with pytest.raises(ValidationError):
        inspect_extxyz(path)


def test_inspect_does_not_call_ase_read(tmp_path: Path) -> None:
    path = _write(tmp_path / "ok.xyz", _water())
    with patch("aiida_mace.data.dataset.read", create=True) as read:
        result = inspect_extxyz(path)
    read.assert_not_called()
    assert isinstance(result, DatasetInspection)
    assert result.file_hash == file_sha256(path)
    assert len(result.file_hash) == 64
    assert result.file_hash == hashlib.sha256(path.read_bytes()).hexdigest()


from aiida.plugins import DataFactory

from aiida_mace.data import MaceDatasetData
from aiida_mace.data.dataset import MaceDatasetData as DatasetClass


def test_dataset_factory_and_export() -> None:
    assert DataFactory("mace.dataset") is DatasetClass
    assert MaceDatasetData is DatasetClass


def test_from_local_sets_typed_attributes(aiida_profile_clean, tmp_path: Path) -> None:
    path = _write(tmp_path / "train.xyz", _water())
    node = MaceDatasetData.from_local(
        path,
        filename="stored.xyz",
        dataset_role="train",
        source_type="vasp-md",
        material="LATP",
        budget=10,
        temperature=1050,
        extra="kept",
    )
    assert node.filename == "stored.xyz"
    assert node.get_content(mode="rb") == path.read_bytes()
    assert node.schema_version == 1
    assert node.frame_count == 1
    assert node.atom_counts == [3]
    assert node.atomic_numbers == [1, 8]
    assert node.species == ["H", "O"]
    assert node.available_labels == ["energy", "forces"]
    assert node.label_keys == ["energy", "forces", "stress"]
    assert node.file_hash == file_sha256(path)
    assert node.structure_hash == inspect_extxyz(path).structure_hash
    assert node.property_hash == inspect_extxyz(path).property_hash
    assert node.dataset_role == "train"
    assert node.source_type == "vasp-md"
    assert node.material == "LATP"
    assert node.budget == 10
    assert node.temperature == 1050.0
    assert node.dataset_metadata["extra"] == "kept"
    node.store()
    loaded = DatasetClass.collection.get(uuid=node.uuid)
    assert loaded.structure_hash == node.structure_hash
    assert loaded.material == "LATP"


def test_metadata_does_not_change_hashes(aiida_profile_clean, tmp_path: Path) -> None:
    path = _write(tmp_path / "train.xyz", _water())
    bare = MaceDatasetData.from_local(path)
    tagged = MaceDatasetData.from_local(path, material="LYC")
    assert bare.structure_hash == tagged.structure_hash
    assert bare.property_hash == tagged.property_hash
    assert bare.file_hash == tagged.file_hash


def test_from_local_rejects_invalid_file(aiida_profile_clean, tmp_path: Path) -> None:
    path = tmp_path / "bad.xyz"
    path.write_text("3\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        MaceDatasetData.from_local(path)


def test_from_local_does_not_call_ase_read(aiida_profile_clean, tmp_path: Path) -> None:
    path = _write(tmp_path / "ok.xyz", _water())
    with patch("aiida_mace.data.dataset.read", create=True) as read:
        MaceDatasetData.from_local(path)
    read.assert_not_called()
