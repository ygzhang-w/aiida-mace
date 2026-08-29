"""Dry-run tests for PlotTrainCalculation."""

from __future__ import annotations

import pytest
from aiida.orm import Bool, Dict, Int, SinglefileData, Str


@pytest.fixture
def result_1(tmp_path):
    """First training result file."""
    p = tmp_path / "alpha_run-001_train.txt"
    p.write_text("{}\n", encoding="utf-8")
    return p


@pytest.fixture
def result_2(tmp_path):
    """Second training result file."""
    p = tmp_path / "alpha_run-002_train.txt"
    p.write_text("{}\n", encoding="utf-8")
    return p


@pytest.fixture
def valid_plot_inputs(phase_e_code_factory, result_1, result_2):
    """Return a minimal valid input dict for PlotTrainCalculation."""
    return {
        "code": phase_e_code_factory("mace_plot_train", "mace.plot_train"),
        "training_results": {
            "seed_2": SinglefileData(file=result_2),
            "seed_1": SinglefileData(file=result_1),
        },
        "start_swa": Int(10),
        "output_format": Str("png"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }


def test_plot_train_dry_run(
    fixture_sandbox,
    generate_calc_job,
    valid_plot_inputs,
) -> None:
    """PlotTrainCalculation: staged files, argv, retrieve list."""
    calc_info = generate_calc_job(
        fixture_sandbox,
        "mace.plot_train",
        valid_plot_inputs,
    )
    assert {
        "alpha_run-001_train.txt",
        "alpha_run-002_train.txt",
    } == set(fixture_sandbox.get_subfolder("training_results").get_content_list())
    cmdline = calc_info.codes_info[0].cmdline_params
    assert cmdline[cmdline.index("--path") + 1] == "training_results"
    assert "--start_swa" in cmdline
    assert "--start_stage_two" not in cmdline
    assert "*.png" in calc_info.retrieve_list


def test_empty_training_results_namespace_is_rejected() -> None:
    from aiida_mace.calculations.plot_train import validate_plot_inputs

    assert validate_plot_inputs({"training_results": {}}) == (
        "at least one training result is required"
    )


def test_duplicate_training_result_filenames_are_rejected(result_1) -> None:
    from aiida_mace.calculations.plot_train import validate_plot_inputs

    duplicate = SinglefileData(file=result_1)
    message = validate_plot_inputs(
        {"training_results": {"first": duplicate, "second": duplicate}}
    )
    assert message == f"duplicate training result filename: {duplicate.filename}"


def test_training_result_filename_must_fully_match(tmp_path) -> None:
    from aiida_mace.calculations.plot_train import validate_plot_inputs

    invalid = tmp_path / "alpha_train.txt"
    invalid.write_text("{}\n", encoding="utf-8")
    message = validate_plot_inputs(
        {"training_results": {"invalid": SinglefileData(file=invalid)}}
    )
    assert "does not match upstream convention" in message


@pytest.mark.parametrize(
    "key",
    [
        "path",
        "min_epoch",
        "start_stage_two",
        "start_swa",
        "linear",
        "error_bars",
        "keys",
        "output_format",
        "heads",
    ],
)
def test_plot_parameters_cannot_override_typed_controls(
    valid_plot_inputs,
    key,
) -> None:
    from aiida_mace.calculations.plot_train import validate_plot_inputs

    inputs = {**valid_plot_inputs, "parameters": Dict({key: "override"})}
    assert key in validate_plot_inputs(inputs)


def test_unknown_plot_parameter_raises(
    fixture_sandbox,
    generate_calc_job,
    valid_plot_inputs,
) -> None:
    inputs = {**valid_plot_inputs, "parameters": Dict({"bogus": True})}
    with pytest.raises(ValueError, match="bogus"):
        generate_calc_job(fixture_sandbox, "mace.plot_train", inputs)


def test_plot_train_rejects_invalid_resources_at_construction(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    result_1,
) -> None:
    """Regression: composed validators pass through CalcJob's scheduler resource check."""
    result_node = SinglefileData(file=result_1)
    result_node.store()
    code = phase_e_code_factory("mace_plot_train", "mace.plot_train")
    inputs = {
        "code": code,
        "training_results": {"r": result_node},
        "metadata": {
            "options": {
                "resources": {"num_machines": 0, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with pytest.raises(Exception, match="resources"):
        generate_calc_job(fixture_sandbox, "mace.plot_train", inputs)
