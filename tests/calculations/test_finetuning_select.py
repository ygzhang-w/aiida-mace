"""Dry-run tests for FineTuningSelectCalculation.

Every test in this file targets a concrete, externally observable contract:
staged filenames, exact command-line arguments, validation errors, and
retrieve-list contents.  A real bug — wrong filename, missing flag, silently
dropped validation — would redden at least one of these.
"""

from __future__ import annotations

import pytest
from aiida.orm import Bool, Int, List, SinglefileData, Str

from aiida_mace.data.model import MaceModelData


# ---------------------------------------------------------------------------
# Full happy-path: staged files, cmdline pairs, retrieve list
# ---------------------------------------------------------------------------


def test_finetuning_select_dry_run(
    fixture_sandbox,
    generate_calc_job,
    mace_select_code,
    tiny_model_file,
    pretrain_xyz_file,
    train_xyz_file,
) -> None:
    """FPS selection stages pretrain, finetune, and model files with correct CLI."""
    inputs = {
        "code": mace_select_code,
        "configs_pt": SinglefileData(file=pretrain_xyz_file),
        "configs_ft": SinglefileData(file=train_xyz_file),
        "num_samples": Int(1),
        "subselect": Str("fps"),
        "model_file": MaceModelData(file=tiny_model_file),
        "filter_atomic_numbers_pt": List(list=[1, 8]),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.finetuning_select", inputs)

    # Staged files
    staged = set(fixture_sandbox.get_content_list())
    assert {"pretrain.xyz", "finetune.xyz", "selection.model"} <= staged

    # Command-line pairs
    cmdline = calc_info.codes_info[0].cmdline_params
    assert cmdline[cmdline.index("--configs_pt") + 1] == "pretrain.xyz"
    assert cmdline[cmdline.index("--configs_ft") + 1] == "finetune.xyz"
    assert cmdline[cmdline.index("--model") + 1] == "selection.model"
    assert cmdline[cmdline.index("--filter_atomic_numbers_pt") + 1] == "[1, 8]"
    assert cmdline[cmdline.index("--output") + 1] == "selected.extxyz"

    # Retrieve list
    retrieve_names = set(calc_info.retrieve_list)
    assert {"selected.extxyz", "selected_combined.extxyz"} <= retrieve_names


# ---------------------------------------------------------------------------
# FPS without model or descriptors → must refuse
# ---------------------------------------------------------------------------


def test_fps_without_model_raises(
    fixture_sandbox,
    generate_calc_job,
    mace_select_code,
    pretrain_xyz_file,
    train_xyz_file,
) -> None:
    """FPS subselect without a model or descriptors raises ValueError."""
    inputs = {
        "code": mace_select_code,
        "configs_pt": SinglefileData(file=pretrain_xyz_file),
        "configs_ft": SinglefileData(file=train_xyz_file),
        "num_samples": Int(1),
        "subselect": Str("fps"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    with pytest.raises(ValueError, match="(?i)model|descriptors"):
        generate_calc_job(fixture_sandbox, "mace.finetuning_select", inputs)


# ---------------------------------------------------------------------------
# Random without model → succeeds, no --model in cmdline
# ---------------------------------------------------------------------------


def test_random_without_model_ok(
    fixture_sandbox,
    generate_calc_job,
    mace_select_code,
    pretrain_xyz_file,
    train_xyz_file,
) -> None:
    """Random subselect works without a model and does not emit --model."""
    inputs = {
        "code": mace_select_code,
        "configs_pt": SinglefileData(file=pretrain_xyz_file),
        "configs_ft": SinglefileData(file=train_xyz_file),
        "num_samples": Int(1),
        "subselect": Str("random"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.finetuning_select", inputs)

    cmdline = calc_info.codes_info[0].cmdline_params
    assert "--model" not in cmdline


# ---------------------------------------------------------------------------
# model_file + model_name mutual exclusion
# ---------------------------------------------------------------------------


def test_model_file_and_model_name_raises(
    fixture_sandbox,
    generate_calc_job,
    mace_select_code,
    tiny_model_file,
    pretrain_xyz_file,
    train_xyz_file,
) -> None:
    """Supplying both model_file and model_name raises ValueError."""
    inputs = {
        "code": mace_select_code,
        "configs_pt": SinglefileData(file=pretrain_xyz_file),
        "configs_ft": SinglefileData(file=train_xyz_file),
        "num_samples": Int(1),
        "subselect": Str("fps"),
        "model_file": MaceModelData(file=tiny_model_file),
        "model_name": Str("mace_mp"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    with pytest.raises(ValueError, match="(?i)mutual|exclusive|both"):
        generate_calc_job(fixture_sandbox, "mace.finetuning_select", inputs)


# ---------------------------------------------------------------------------
# descriptors stages as descriptors.npy and satisfies FPS validation
# ---------------------------------------------------------------------------


def test_descriptors_staged_and_satisfies_fps(
    fixture_sandbox,
    generate_calc_job,
    mace_select_code,
    pretrain_xyz_file,
    train_xyz_file,
    tmp_path,
) -> None:
    """Descriptors input stages as descriptors.npy and allows FPS without a model."""
    desc_file = tmp_path / "my_descriptors.npy"
    desc_file.write_bytes(b"\x93NUMPY\x01\x00fake-descriptors")

    inputs = {
        "code": mace_select_code,
        "configs_pt": SinglefileData(file=pretrain_xyz_file),
        "configs_ft": SinglefileData(file=train_xyz_file),
        "num_samples": Int(1),
        "subselect": Str("fps"),
        "descriptors": SinglefileData(file=desc_file),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.finetuning_select", inputs)

    # Staged filename
    staged = set(fixture_sandbox.get_content_list())
    assert "descriptors.npy" in staged

    # CLI includes --descriptors
    cmdline = calc_info.codes_info[0].cmdline_params
    assert cmdline[cmdline.index("--descriptors") + 1] == "descriptors.npy"


# ---------------------------------------------------------------------------
# disallow_random_padding emits flag without a value
# ---------------------------------------------------------------------------


def test_disallow_random_padding_flag(
    fixture_sandbox,
    generate_calc_job,
    mace_select_code,
    tiny_model_file,
    pretrain_xyz_file,
    train_xyz_file,
) -> None:
    """disallow_random_padding=True emits the flag without a value."""
    inputs = {
        "code": mace_select_code,
        "configs_pt": SinglefileData(file=pretrain_xyz_file),
        "configs_ft": SinglefileData(file=train_xyz_file),
        "num_samples": Int(1),
        "subselect": Str("fps"),
        "model_file": MaceModelData(file=tiny_model_file),
        "disallow_random_padding": Bool(True),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.finetuning_select", inputs)

    cmdline = calc_info.codes_info[0].cmdline_params
    flag_idx = cmdline.index("--disallow_random_padding")
    # The flag must not be followed by another flag or value token
    # In the MACE CLI, disallow_random_padding is a boolean flag (no value)
    next_token = cmdline[flag_idx + 1] if flag_idx + 1 < len(cmdline) else None
    assert next_token is None or next_token.startswith("--")
