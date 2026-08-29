from __future__ import annotations

import pytest
from aiida.orm import SinglefileData

from aiida_mace.data.model import MaceModelData

def test_evaluate_dry_run(
    fixture_sandbox,
    generate_calc_job,
    mace_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """EvaluateCalculation dry-run: staged files, argv, retrieve list, prepend."""
    configs_file = tmp_path / "configs.xyz"
    configs_file.write_text("1\nH 0.0 0.0 0.0 0.0 0.0 0.0\n", encoding="utf-8")

    inputs = {
        "code": mace_code,
        "model": MaceModelData(file=tiny_model_file),
        "configs": SinglefileData(file=configs_file),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.evaluate", inputs)

    # Staged files
    staged = fixture_sandbox.get_content_list()
    assert "model.model" in staged
    assert "configs.xyz" in staged
    assert "extract_metadata.py" in staged

    # Retrieve list
    assert "output.extxyz" in calc_info.retrieve_list
    assert "model_metadata.json" in calc_info.retrieve_list

    # Command line
    cmdline = calc_info.codes_info[0].cmdline_params
    assert "--configs" in cmdline  # executable name stripped; flags start here
    assert "configs.xyz" in cmdline
    assert "--model" in cmdline
    assert "model.model" in cmdline
    assert "--output" in cmdline
    assert "output.extxyz" in cmdline
    assert "--device" in cmdline
    assert "cpu" in cmdline

    # Prepend text for metadata extraction
    assert calc_info.prepend_text
    assert "extract_metadata.py" in calc_info.prepend_text
    assert "model_metadata.json" in calc_info.prepend_text


def test_evaluate_unknown_parameter_raises(
    fixture_sandbox,
    generate_calc_job,
    mace_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Unknown parameter in parameters Dict raises during command building."""
    from aiida.orm import Dict

    configs_file = tmp_path / "configs.xyz"
    configs_file.write_text("1\nH 0.0 0.0 0.0\n", encoding="utf-8")

    inputs = {
        "code": mace_code,
        "model": MaceModelData(file=tiny_model_file),
        "configs": SinglefileData(file=configs_file),
        "parameters": Dict({"nonexistent_flag": True}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    with pytest.raises(ValueError, match="nonexistent_flag"):
        generate_calc_job(fixture_sandbox, "mace.evaluate", inputs)


def test_evaluate_accepts_mace_dataset_data(
    fixture_sandbox,
    generate_calc_job,
    mace_code,
    tiny_model_file,
    labeled_extxyz_file,
) -> None:
    from aiida_mace.data.dataset import MaceDatasetData
    from aiida_mace.data.model import MaceModelData

    dataset = MaceDatasetData.from_local(labeled_extxyz_file)
    inputs = {
        "code": mace_code,
        "model": MaceModelData(file=tiny_model_file),
        "configs": dataset,
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.evaluate", inputs)
    assert "configs.xyz" in fixture_sandbox.get_content_list()
    assert "configs.xyz" in calc_info.codes_info[0].cmdline_params
