"""Tests for MaceDescriptorsCalculation staging contract."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from aiida.orm import Bool, Dict, Int, Str, StructureData, TrajectoryData
from ase.build import molecule
import numpy as np
import pytest

from aiida_mace.calculations.descriptors import (
    MaceDescriptorsCalculation,
    validate_descriptor_inputs,
)
from aiida_mace.data.model import MaceModelData


def test_descriptor_spec_contract() -> None:
    spec = MaceDescriptorsCalculation.spec()
    for name in (
        "code",
        "configurations",
        "model",
        "invariants_only",
        "num_layers",
        "device",
        "default_dtype",
        "head",
    ):
        assert name in spec.inputs
    assert spec.outputs["descriptors_raw"].valid_type.__name__ == "MaceDescriptorData"
    assert spec.exit_codes.ERROR_INPUT_READ_FAILED.status == 310
    assert spec.exit_codes.ERROR_PARSING_OUTPUT.status == 360
    # The CalcJob declares the future parser as its default; registration is
    # deferred to the parser task, so the default must be the bare entry point
    # string even though no parser is registered yet.
    assert (
        spec.inputs["metadata"]["options"]["parser_name"].default
        == "mace.descriptors_parser"
    )


def test_descriptor_parser_entry_point_resolves_to_real_parser() -> None:
    """Task 5 registers ``mace.descriptors_parser`` pointing at ``MaceDescriptorsParser``."""
    from aiida.plugins.entry_point import load_entry_point

    parser_cls = load_entry_point("aiida.parsers", "mace.descriptors_parser")
    assert parser_cls is not None
    assert parser_cls.__module__ == "aiida_mace.parsers.descriptors"
    assert parser_cls.__name__ == "MaceDescriptorsParser"


def _int_zero():
    return Int(0)


def _str_float16():
    return Str("float16")


def _str_empty():
    return Str("")


def _bad_model():
    return MagicMock(model_hash="bad", model_type="MACE")


def _empty_trajectory():
    return TrajectoryData()


@pytest.mark.parametrize(
    ("inputs_factory", "message"),
    [
        (lambda: {"num_layers": _int_zero()}, "num_layers"),
        (lambda: {"default_dtype": _str_float16()}, "default_dtype"),
        (lambda: {"device": _str_empty()}, "device"),
        (lambda: {"head": _str_empty()}, "head"),
        (lambda: {"model": _bad_model()}, "model_hash"),
        (lambda: {"configurations": _empty_trajectory()}, "at least one frame"),
        (lambda: {"metadata": {"options": {"withmpi": True}}}, "withmpi"),
    ],
)
def test_descriptor_input_validation(inputs_factory, message) -> None:
    inputs = inputs_factory()
    error = validate_descriptor_inputs(inputs)
    assert error is not None
    assert message in error


def test_descriptor_validator_rejects_metadata_only_dipole_mace(tiny_model_file) -> None:
    """``from_local(..., model_type=...)`` must be honored before submission."""
    model = MaceModelData.from_local(tiny_model_file, model_type="DipoleMACE")
    assert model.model_type is None
    assert model.mace_metadata.get("model_type") == "DipoleMACE"
    error = validate_descriptor_inputs({"model": model})
    assert error is not None
    assert "model_type must be MACE" in error


def test_descriptor_validator_rejects_conflicting_declared_model_type(
    tiny_model_file,
) -> None:
    model = MaceModelData.from_local(tiny_model_file, model_type="MACE")
    model.base.attributes.set("model_type", "DipoleMACE")
    error = validate_descriptor_inputs({"model": model})
    assert error is not None
    assert "model_type must be MACE" in error


def test_descriptor_validator_accepts_metadata_only_mace(tiny_model_file) -> None:
    model = MaceModelData.from_local(tiny_model_file, model_type="MACE")
    assert model.model_type is None
    assert model.mace_metadata.get("model_type") == "MACE"
    assert validate_descriptor_inputs({"model": model}) is None


def test_descriptor_validator_accepts_package_scaleshift_metadata(
    tiny_model_file,
) -> None:
    """Package-trained energy MACE nodes carry ScaleShiftMACE class metadata."""
    model = MaceModelData.from_local(tiny_model_file)
    model.update_metadata({"model_type": "ScaleShiftMACE"})
    assert model.model_type == "ScaleShiftMACE"
    assert model.mace_metadata.get("model_type") == "ScaleShiftMACE"
    assert validate_descriptor_inputs({"model": model}) is None


def test_descriptor_validator_accepts_undeclared_model_type(tiny_model_file) -> None:
    model = MaceModelData.from_local(tiny_model_file)
    assert model.model_type is None
    assert "model_type" not in model.mace_metadata
    assert validate_descriptor_inputs({"model": model}) is None


def test_descriptor_structure_dry_run(
    aiida_profile_clean,
    fixture_sandbox,
    generate_calc_job,
    descriptor_python_code,
    tiny_model_file,
) -> None:
    structure = StructureData(ase=molecule("H2O"))
    model = MaceModelData.from_local(tiny_model_file, model_type="MACE")
    inputs = {
        "code": descriptor_python_code,
        "configurations": structure,
        "model": model,
        "metadata": {
            "options": {
                "parser_name": "mace.eval_parser",
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            }
        },
    }
    calcinfo = generate_calc_job(fixture_sandbox, "mace.descriptors", inputs)
    assert set(fixture_sandbox.get_content_list()) >= {
        "model.model",
        "configurations.extxyz",
        "descriptor_protocol.json",
        "descriptor_protocol.py",
        "run_mace_descriptors.py",
    }
    assert calcinfo.retrieve_list == ["run_summary.json", "mace-stdout.txt"]
    assert set(calcinfo.retrieve_temporary_list) == {
        "descriptors.npy",
        "atomic_numbers.npy",
        "frame_indices.npy",
        "source_stepids.npy",
    }
    assert calcinfo.codes_info[0].withmpi is False
    assert calcinfo.codes_info[0].cmdline_params == [
        "run_mace_descriptors.py",
        "--protocol",
        "descriptor_protocol.json",
        "--model",
        "model.model",
        "--configurations",
        "configurations.extxyz",
    ]
    with fixture_sandbox.open("descriptor_protocol.json", "r") as handle:
        protocol = json.load(handle)
    assert protocol["source"]["source_type"] == "structure"
    assert protocol["source"]["source_stepids"] == [0]
    assert protocol["calculator"] == {
        "invariants_only": True,
        "num_layers": -1,
        "device": "cpu",
        "default_dtype": "float64",
        "head": None,
    }


def test_descriptor_trajectory_preserves_stepids(
    aiida_profile_clean,
    fixture_sandbox,
    generate_calc_job,
    descriptor_python_code,
    tiny_model_file,
) -> None:
    atoms = molecule("H2O")
    trajectory = TrajectoryData()
    trajectory.set_trajectory(
        symbols=atoms.get_chemical_symbols(),
        positions=np.stack([atoms.positions, atoms.positions + 0.1]),
        stepids=np.array([5, 15], dtype=int),
        cells=np.stack([atoms.cell.array, atoms.cell.array]).astype(float),
        pbc=(False, False, False),
    )
    inputs = {
        "code": descriptor_python_code,
        "configurations": trajectory,
        "model": MaceModelData.from_local(tiny_model_file, model_type="MACE"),
        "metadata": {
            "options": {
                "parser_name": "mace.eval_parser",
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            }
        },
    }
    generate_calc_job(fixture_sandbox, "mace.descriptors", inputs)
    with fixture_sandbox.open("descriptor_protocol.json", "r") as handle:
        protocol = json.load(handle)
    assert protocol["source"]["source_type"] == "trajectory"
    assert protocol["source"]["source_stepids"] == [5, 15]