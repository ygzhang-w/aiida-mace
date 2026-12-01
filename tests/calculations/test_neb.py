"""Dry-run tests for MaceNebCalculation."""

from __future__ import annotations

import json

import pytest
from aiida.orm import Bool, Dict, Float, Int, Str, StructureData
from ase.build import bulk

from aiida_mace.data.model import MaceModelData


def _cu_structures():
    initial = bulk("Cu", "fcc", a=3.6, cubic=True)
    final = initial.copy()
    final.positions[0] += [0.2, 0.0, 0.0]
    return StructureData(ase=initial), StructureData(ase=final)


def _base_inputs(neb_python_code, tiny_model_file, **extra):
    initial, final = _cu_structures()
    inputs = {
        "code": neb_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "initial": initial,
        "final": final,
        "n_images": Int(3),
        "fmax": Float(0.05),
        "max_steps": Int(20),
        "climb": Bool(True),
        "method": Str("improvedtangent"),
        "optimizer": Str("fire"),
        "optimizer_kwargs": Dict({}),
        "k": Float(0.1),
        "interpolate": Str("linear"),
        "device": Str("cpu"),
        "default_dtype": Str("float64"),
        "history_interval": Int(1),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    inputs.update(extra)
    return inputs


def test_neb_dry_run_stages_helpers(
    fixture_sandbox,
    generate_calc_job,
    neb_python_code,
    tiny_model_file,
) -> None:
    inputs = _base_inputs(neb_python_code, tiny_model_file)
    model = inputs["model"]
    calc_info = generate_calc_job(fixture_sandbox, "mace.neb", inputs)

    staged = fixture_sandbox.get_content_list()
    assert "model.model" in staged
    assert "path.extxyz" in staged
    assert "neb_protocol.json" in staged
    assert "neb_protocol.py" in staged
    assert "run_mace_neb.py" in staged
    assert "final_path.extxyz" in calc_info.retrieve_list
    assert "history.jsonl" in calc_info.retrieve_list
    assert "run_summary.json" in calc_info.retrieve_list
    assert "initial_path.extxyz" in calc_info.retrieve_list
    assert calc_info.codes_info[0].withmpi is False
    assert calc_info.codes_info[0].cmdline_params[:2] == [
        "run_mace_neb.py",
        "--protocol",
    ]

    with fixture_sandbox.open("neb_protocol.json", "r") as handle:
        protocol = json.load(handle)
    assert protocol["model_uuid"] == str(model.uuid)
    assert protocol["n_images"] == 3
    assert protocol["interpolate"] == "linear"


def test_neb_dry_run_with_intermediates_sets_interpolate_none(
    fixture_sandbox,
    generate_calc_job,
    neb_python_code,
    tiny_model_file,
) -> None:
    initial_atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    mid = initial_atoms.copy()
    mid.positions[0] += [0.1, 0.0, 0.0]
    final = initial_atoms.copy()
    final.positions[0] += [0.2, 0.0, 0.0]
    inputs = _base_inputs(neb_python_code, tiny_model_file)
    inputs.pop("n_images")
    inputs["initial"] = StructureData(ase=initial_atoms)
    inputs["final"] = StructureData(ase=final)
    inputs["intermediates"] = {"image_01": StructureData(ase=mid)}
    calc_info = generate_calc_job(fixture_sandbox, "mace.neb", inputs)
    assert calc_info is not None
    with fixture_sandbox.open("neb_protocol.json", "r") as handle:
        protocol = json.load(handle)
    assert protocol["interpolate"] == "none"
    assert protocol["n_images"] == 1


def test_neb_rejects_withmpi(
    fixture_sandbox,
    generate_calc_job,
    neb_python_code,
    tiny_model_file,
) -> None:
    inputs = _base_inputs(neb_python_code, tiny_model_file)
    inputs["metadata"]["options"]["withmpi"] = True
    with pytest.raises(Exception, match="withmpi"):
        generate_calc_job(fixture_sandbox, "mace.neb", inputs)


def test_neb_requires_path_spec(
    fixture_sandbox,
    generate_calc_job,
    neb_python_code,
    tiny_model_file,
) -> None:
    inputs = _base_inputs(neb_python_code, tiny_model_file)
    inputs.pop("n_images")
    with pytest.raises(Exception, match="intermediates or n_images"):
        generate_calc_job(fixture_sandbox, "mace.neb", inputs)


def test_neb_rejects_forbidden_optimizer_kwargs(
    fixture_sandbox,
    generate_calc_job,
    neb_python_code,
    tiny_model_file,
) -> None:
    inputs = _base_inputs(
        neb_python_code,
        tiny_model_file,
        optimizer_kwargs=Dict({"logfile": "neb.log"}),
    )
    with pytest.raises(Exception, match="optimizer_kwargs"):
        generate_calc_job(fixture_sandbox, "mace.neb", inputs)
