"""Dry-run tests for PrepareDataCalculation."""

from __future__ import annotations

from aiida.orm import SinglefileData


def test_prepare_data_dry_run(
    fixture_sandbox,
    generate_calc_job,
    mace_prepare_code,
    train_xyz_file,
) -> None:
    """PrepareDataCalculation dry-run: staged files, argv, retrieve list."""
    inputs = {
        "code": mace_prepare_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.prepare_data", inputs)

    # Staged files
    staged = fixture_sandbox.get_content_list()
    assert "train.xyz" in staged

    # Retrieve list — h5/ directory as tuple
    assert ("h5/", "h5", 0) in calc_info.retrieve_list

    # Command line
    cmdline = calc_info.codes_info[0].cmdline_params
    assert "--train_file" in cmdline  # executable name stripped; flags start here
    assert "train.xyz" in cmdline


def test_prepare_data_accepts_mace_dataset_data(
    fixture_sandbox,
    generate_calc_job,
    mace_prepare_code,
    labeled_extxyz_file,
) -> None:
    from aiida_mace.data.dataset import MaceDatasetData

    dataset = MaceDatasetData.from_local(labeled_extxyz_file)
    inputs = {
        "code": mace_prepare_code,
        "train_file": dataset,
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.prepare_data", inputs)
    assert "train.xyz" in fixture_sandbox.get_content_list()
    assert "train.xyz" in calc_info.codes_info[0].cmdline_params
