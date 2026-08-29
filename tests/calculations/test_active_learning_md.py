"""Tests for ActiveLearningMDCalculation."""

from __future__ import annotations

from pathlib import Path

import pytest
from aiida.orm import SinglefileData

from aiida_mace.data.model import MaceModelData


@pytest.fixture
def configurations(tmp_path: Path) -> Path:
    """Create a minimal extxyz configurations fixture."""
    xyz = tmp_path / "configs.extxyz"
    xyz.write_text(
        '1\nProperties=species:S:1:pos:R:3 pbc="F F F"\nH 0.0 0.0 0.0\n',
        encoding="utf-8",
    )
    return xyz


@pytest.fixture
def model_b(tmp_path: Path) -> Path:
    """Create a second tiny model file."""
    model = tmp_path / "model_b.model"
    model.write_bytes(b"fake-model-b-weights")
    return model


@pytest.fixture
def valid_active_md_inputs(
    phase_e_code_factory,
    tiny_model_file,
    configurations,
) -> dict:
    """Return a minimal valid input dict for ActiveLearningMDCalculation."""
    return {
        "code": phase_e_code_factory(
            "mace_active_learning_md", "mace.active_learning_md"
        ),
        "configurations": SinglefileData(file=configurations),
        "models": {"only": MaceModelData(file=tiny_model_file)},
        "metadata": {
            "options": {
                "resources": {
                    "num_machines": 1,
                    "num_mpiprocs_per_machine": 1,
                },
            },
        },
    }


def test_active_md_spec_preserves_dynamic_model_links() -> None:
    from aiida_mace.calculations.active_learning_md import (
        ActiveLearningMDCalculation,
    )

    models = ActiveLearningMDCalculation.spec().inputs["models"]
    assert models.dynamic is True
    assert models.valid_type is MaceModelData
    assert models.required is True


def test_single_model_uses_concrete_path(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
    configurations,
) -> None:
    code = phase_e_code_factory("mace_active_learning_md", "mace.active_learning_md")
    calc_info = generate_calc_job(
        fixture_sandbox,
        "mace.active_learning_md",
        {
            "code": code,
            "configurations": SinglefileData(file=configurations),
            "models": {"only": MaceModelData(file=tiny_model_file)},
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
        "--config",
        "configurations.extxyz",
        "--model",
        "model_000.model",
        "--output",
        "trajectory.extxyz",
        "--config_index",
        "-1",
        "--error_threshold",
        "0.1",
        "--temperature_K",
        "300.0",
        "--friction",
        "0.01",
        "--timestep",
        "1.0",
        "--nsteps",
        "1000",
        "--nprint",
        "10",
        "--nsave",
        "10",
        "--ncheckerror",
        "10",
        "--device",
        "cpu",
        "--default_dtype",
        "float64",
        "--info_prefix",
        "MACE_",
    ]


def test_committee_dry_run(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
    model_b,
    configurations,
) -> None:
    """Committee dry-run: sorted staging and wildcard model argument."""
    from aiida.orm import Int

    models = {
        "committee_b": MaceModelData(file=model_b),
        "committee_a": MaceModelData(file=tiny_model_file),
    }
    inputs = {
        "code": phase_e_code_factory(
            "mace_active_learning_md", "mace.active_learning_md"
        ),
        "configurations": SinglefileData(file=configurations),
        "models": models,
        "nsteps": Int(20),
        "nsave": Int(5),
        "ncheckerror": Int(5),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.active_learning_md", inputs)
    assert {"configurations.extxyz", "model_000.model", "model_001.model"} <= set(
        fixture_sandbox.get_content_list()
    )
    cmdline = calc_info.codes_info[0].cmdline_params
    model_index = cmdline.index("--model")
    assert cmdline[model_index + 1] == "model_*.model"
    assert "trajectory.extxyz" in calc_info.retrieve_list


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"models": {}}, "at least one committee model"),
        ({"nsteps": "NEGATIVE"}, "nsteps must be non-negative"),
        ({"nsave": "ZERO"}, "nsave must be positive"),
        ({"ncheckerror": "ZERO"}, "ncheckerror must be positive"),
        ({"device": "MPS"}, "device must be cpu or cuda"),
        ({"parameters": "DICT_CONFIG"}, "config"),
        ({"parameters": "DICT_MODEL"}, "model"),
        ({"parameters": "DICT_OUTPUT"}, "output"),
    ],
)
def test_active_md_validation(
    valid_active_md_inputs,
    overrides,
    message,
) -> None:
    from aiida.orm import Dict, Int, Str

    from aiida_mace.calculations.active_learning_md import (
        validate_active_md_inputs,
    )

    # Convert sentinel overrides to AiiDA nodes
    resolved: dict = {}
    for key, val in overrides.items():
        if val == "NEGATIVE":
            resolved[key] = Int(-1)
        elif val == "ZERO":
            resolved[key] = Int(0)
        elif val == "MPS":
            resolved[key] = Str("mps")
        elif val == "DICT_CONFIG":
            resolved[key] = Dict({"config": "x"})
        elif val == "DICT_MODEL":
            resolved[key] = Dict({"model": "x"})
        elif val == "DICT_OUTPUT":
            resolved[key] = Dict({"output": "x"})
        else:
            resolved[key] = val

    inputs = {**valid_active_md_inputs, **resolved}
    assert message in validate_active_md_inputs(inputs)


def test_active_md_rejects_invalid_resources_at_construction(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    configurations,
    tiny_model_file,
) -> None:
    """Regression: composed validators pass through CalcJob's scheduler resource check."""
    from aiida.orm import SinglefileData

    model = MaceModelData.from_local(tiny_model_file, filename="m.model")
    model.store()
    code = phase_e_code_factory("mace_active_learning_md", "mace.active_learning_md")
    inputs = {
        "code": code,
        "configurations": SinglefileData(file=configurations),
        "models": {"m": model},
        "metadata": {
            "options": {
                "resources": {"num_machines": 0, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with pytest.raises(Exception, match="resources"):
        generate_calc_job(fixture_sandbox, "mace.active_learning_md", inputs)
