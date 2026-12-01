"""Dry-run tests for MaceRelaxCalculation."""

from __future__ import annotations

import json

import pytest
from aiida.orm import Bool, Dict, Float, Int, Str, StructureData
from aiida.plugins import CalculationFactory
from ase.build import bulk

from aiida_mace.calculations.relax import MaceRelaxCalculation
from aiida_mace.data.model import MaceModelData
from aiida_mace.relax_protocol import DEFAULT_OPTIMIZER_KWARGS


def _base_inputs(relax_python_code, tiny_model_file, **extra):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    inputs = {
        "code": relax_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "structure": StructureData(ase=atoms),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    inputs.update(extra)
    return inputs


def test_relax_dry_run_stages_helpers(
    fixture_sandbox,
    generate_calc_job,
    relax_python_code,
    tiny_model_file,
) -> None:
    inputs = _base_inputs(relax_python_code, tiny_model_file)
    model = inputs["model"]
    calc_info = generate_calc_job(fixture_sandbox, "mace.relax", inputs)

    staged = fixture_sandbox.get_content_list()
    assert "model.model" in staged
    assert "structure.extxyz" in staged
    assert "relax_protocol.json" in staged
    assert "relax_protocol.py" in staged
    assert "run_mace_relax.py" in staged
    assert "final_structure.extxyz" in calc_info.retrieve_list
    assert "run_summary.json" in calc_info.retrieve_list
    assert "trajectory.extxyz" not in calc_info.retrieve_list
    assert calc_info.codes_info[0].withmpi is False
    assert calc_info.codes_info[0].cmdline_params[:2] == [
        "run_mace_relax.py",
        "--protocol",
    ]

    with fixture_sandbox.open("relax_protocol.json", "r") as handle:
        protocol = json.load(handle)
    assert protocol["model_uuid"] == str(model.uuid)
    assert protocol["cell_filter"] == "frechet"
    assert protocol["optimizer"] == "lbfgs"
    assert protocol["fmax"] == 0.01
    assert protocol["max_steps"] == 500
    assert protocol["optimizer_kwargs"] == DEFAULT_OPTIMIZER_KWARGS
    assert protocol["calculator"]["default_dtype"] == "float64"
    assert protocol["hydrostatic_strain"] is False
    assert protocol["constant_volume"] is False
    assert protocol["scalar_pressure"] == 0.0


def test_builder_reproduces_default_protocol(
    fixture_sandbox,
    generate_calc_job,
    relax_python_code,
    tiny_model_file,
) -> None:
    builder = CalculationFactory("mace.relax").get_builder()
    builder.cell_filter = Str("frechet")
    builder.optimizer = Str("lbfgs")
    builder.optimizer_kwargs = Dict(dict(DEFAULT_OPTIMIZER_KWARGS))
    builder.fmax = Float(0.01)
    builder.max_steps = Int(500)
    builder.hydrostatic_strain = Bool(False)
    builder.constant_volume = Bool(False)
    builder.scalar_pressure = Float(0.0)
    builder.device = Str("cuda")
    builder.default_dtype = Str("float64")
    assert builder.cell_filter.value == "frechet"
    assert builder.optimizer.value == "lbfgs"
    assert builder.fmax.value == 0.01
    assert builder.max_steps.value == 500
    assert builder.default_dtype.value == "float64"
    assert builder.device.value == "cuda"
    assert builder.optimizer_kwargs.get_dict() == DEFAULT_OPTIMIZER_KWARGS
    assert builder.hydrostatic_strain.value is False
    assert builder.constant_volume.value is False
    assert builder.scalar_pressure.value == 0.0

    inputs = _base_inputs(
        relax_python_code,
        tiny_model_file,
        cell_filter=Str("frechet"),
        optimizer=Str("lbfgs"),
        optimizer_kwargs=Dict(dict(DEFAULT_OPTIMIZER_KWARGS)),
        fmax=Float(0.01),
        max_steps=Int(500),
        hydrostatic_strain=Bool(False),
        constant_volume=Bool(False),
        scalar_pressure=Float(0.0),
        device=Str("cuda"),
        default_dtype=Str("float64"),
    )
    generate_calc_job(fixture_sandbox, "mace.relax", inputs)
    with fixture_sandbox.open("relax_protocol.json", "r") as handle:
        protocol = json.load(handle)
    assert protocol["cell_filter"] == "frechet"
    assert protocol["optimizer"] == "lbfgs"
    assert protocol["optimizer_kwargs"] == DEFAULT_OPTIMIZER_KWARGS
    assert protocol["fmax"] == 0.01
    assert protocol["max_steps"] == 500
    assert protocol["calculator"]["device"] == "cuda"
    assert protocol["calculator"]["default_dtype"] == "float64"
    assert MaceRelaxCalculation.__name__ == "MaceRelaxCalculation"


def test_relax_rejects_withmpi(
    fixture_sandbox,
    generate_calc_job,
    relax_python_code,
    tiny_model_file,
) -> None:
    inputs = _base_inputs(relax_python_code, tiny_model_file)
    inputs["metadata"]["options"]["withmpi"] = True
    with pytest.raises(Exception, match="withmpi"):
        generate_calc_job(fixture_sandbox, "mace.relax", inputs)


def test_relax_rejects_forbidden_optimizer_kwargs(
    fixture_sandbox,
    generate_calc_job,
    relax_python_code,
    tiny_model_file,
) -> None:
    inputs = _base_inputs(
        relax_python_code,
        tiny_model_file,
        optimizer_kwargs=Dict({"logfile": "relax.log"}),
    )
    with pytest.raises(Exception, match="optimizer_kwargs"):
        generate_calc_job(fixture_sandbox, "mace.relax", inputs)
