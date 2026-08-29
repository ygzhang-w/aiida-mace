"""Tests for LammpsExportCalculation — dry-run, head resolution, and guards."""

from __future__ import annotations

import pytest
from aiida.orm import Str

from aiida_mace.data.model import MaceModelData


def _model(path, **metadata):
    node = MaceModelData.from_local(path)
    node.update_metadata(metadata)
    return node


def test_libtorch_dry_run_infers_single_head(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    code = phase_e_code_factory("mace_create_lammps_model", "mace.lammps_export")
    inputs = {
        "code": code,
        "model": _model(tiny_model_file, heads=["Default"]),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.lammps_export", inputs)
    assert calc_info.codes_info[0].cmdline_params == [
        "model.model",
        "--head",
        "Default",
        "--dtype",
        "float64",
        "--format",
        "libtorch",
    ]
    assert "model.model-lammps.pt" in calc_info.retrieve_list


def test_multihead_model_requires_explicit_head(tiny_model_file) -> None:
    from aiida_mace.calculations.lammps_export import resolve_export_head

    model = _model(tiny_model_file, heads=["pretraining", "Default"])
    with pytest.raises(ValueError, match="explicit head"):
        resolve_export_head(model, None)


def test_explicit_head_must_exist_when_metadata_is_known(tiny_model_file) -> None:
    from aiida_mace.calculations.lammps_export import resolve_export_head

    model = _model(tiny_model_file, heads=["Default"])
    with pytest.raises(ValueError, match="available heads"):
        resolve_export_head(model, "missing")


def test_mliap_rejects_known_cueq_model(tiny_model_file) -> None:
    from aiida_mace.calculations.lammps_export import validate_export_backend

    model = _model(tiny_model_file, heads=["Default"], target_backend="cueq")
    with pytest.raises(ValueError, match="already targets the cueq backend"):
        validate_export_backend(model, "mliap")


def test_mliap_dry_run_uses_exact_artifact(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    code = phase_e_code_factory("mace_create_lammps_model", "mace.lammps_export")
    calc_info = generate_calc_job(
        fixture_sandbox,
        "mace.lammps_export",
        {
            "code": code,
            "model": _model(tiny_model_file, heads=["Default"]),
            "head": Str("Default"),
            "dtype": Str("float32"),
            "format": Str("mliap"),
            "metadata": {
                "options": {
                    "resources": {
                        "num_machines": 1,
                        "num_mpiprocs_per_machine": 1,
                    },
                },
            },
        },
    )
    assert calc_info.codes_info[0].cmdline_params == [
        "model.model",
        "--head",
        "Default",
        "--dtype",
        "float32",
        "--format",
        "mliap",
    ]
    assert "model.model-mliap_lammps.pt" in calc_info.retrieve_list
    assert "model.model-lammps.pt" not in calc_info.retrieve_list


def test_unknown_head_metadata_requires_explicit_head(tiny_model_file) -> None:
    from aiida_mace.calculations.lammps_export import resolve_export_head

    with pytest.raises(ValueError, match="explicit head"):
        resolve_export_head(_model(tiny_model_file), None)


@pytest.mark.parametrize("key", ["model_path", "head", "dtype", "format"])
def test_export_parameters_cannot_override_typed_contract(key: str) -> None:
    from aiida_mace.calculations.lammps_export import validate_export_parameters

    with pytest.raises(ValueError, match=key):
        validate_export_parameters({key: "override"})



def test_unknown_export_parameter_is_rejected_by_build_command(
    aiida_profile_clean, phase_e_code_factory, tiny_model_file
) -> None:
    """Regression: non-reserved parameters pass through to build_command for strict validation."""
    from aiida.common.folders import SandboxFolder
    from aiida.orm import Dict

    from aiida_mace.calculations.lammps_export import LammpsExportCalculation

    code = phase_e_code_factory("mace_create_lammps_model", "mace.lammps_export")
    model = _model(tiny_model_file, heads=["Default"])
    model.store()
    params = Dict({"bogus_flag": True})
    params.store()
    inputs = {
        "code": code,
        "model": model,
        "parameters": params,
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with SandboxFolder() as folder:
        with pytest.raises(ValueError, match="bogus_flag"):
            LammpsExportCalculation(inputs=inputs).prepare_for_submission(folder)
