from __future__ import annotations

import pytest

from aiida_mace.commands import build_command, normalize_flag
from aiida_mace.enums import Device, SubselectType
from aiida_mace.registry import get_command_spec


def test_normalize_flag_replaces_underscores() -> None:
    assert normalize_flag("default_dtype") == "--default_dtype"


def test_eval_command_serializes_required_and_bool_flags() -> None:
    spec = get_command_spec("mace_eval_configs")
    command = build_command(
        spec,
        parameters={
            "configs": "input.xyz",
            "model": "model.model",
            "output": "out.xyz",
            "device": Device.CPU,
            "compute_stress": True,
            "return_descriptors": False,
        },
    )
    assert command == [
        "mace_eval_configs",
        "--configs",
        "input.xyz",
        "--model",
        "model.model",
        "--output",
        "out.xyz",
        "--device",
        "cpu",
        "--compute_stress",
    ]


def test_positional_args_are_serialized_before_flags() -> None:
    spec = get_command_spec("mace_convert_device")
    command = build_command(
        spec,
        positional={"model_file": "model.model"},
        parameters={"target_device": "cpu", "output_file": "model.cpu"},
    )
    assert command == [
        "mace_convert_device",
        "model.model",
        "--target_device",
        "cpu",
        "--output_file",
        "model.cpu",
    ]


def test_choice_strings_are_validated() -> None:
    """String 'fps' is coerced via SubselectType enum and appears as an exact --subselect fps pair."""
    spec = get_command_spec("mace_finetuning_select")
    command = build_command(
        spec,
        parameters={
            "configs_pt": "pretrain.xyz",
            "output": "selected.xyz",
            "subselect": "fps",
        },
    )
    idx = command.index("--subselect")
    assert command[idx + 1] == SubselectType.FPS.value == "fps"


def test_unknown_parameter_fails() -> None:
    spec = get_command_spec("mace_eval_configs")
    with pytest.raises(ValueError, match="Unknown parameter"):
        build_command(
            spec,
            parameters={
                "configs": "input.xyz",
                "model": "model.model",
                "output": "out.xyz",
                "bogus": 1,
            },
        )


def test_missing_required_flag_fails() -> None:
    spec = get_command_spec("mace_eval_configs")
    with pytest.raises(ValueError, match="Missing required flags: output"):
        build_command(spec, parameters={"configs": "input.xyz", "model": "model.model"})

def test_missing_positional_argument_fails() -> None:
    """build_command raises when the spec declares positional args but they are absent."""
    spec = get_command_spec("mace_convert_device")
    with pytest.raises(ValueError, match="Missing positional arguments: model_file"):
        build_command(
            spec,
            parameters={"target_device": "cpu", "output_file": "model.cpu"},
        )


def test_unknown_positional_argument_fails() -> None:
    """build_command rejects positional keys not declared in the spec."""
    spec = get_command_spec("mace_convert_device")
    with pytest.raises(ValueError, match="Unknown positional arguments.*bogus_arg"):
        build_command(
            spec,
            positional={"model_file": "m.model", "bogus_arg": "x"},
            parameters={"target_device": "cpu", "output_file": "model.cpu"},
        )


def test_none_parameter_is_omitted() -> None:
    """A flag set to None must not appear in the output argv."""
    spec = get_command_spec("mace_convert_device")
    command = build_command(
        spec,
        positional={"model_file": "m.model"},
        parameters={"target_device": "cpu", "output_file": None},
    )
    assert "--output_file" not in command
    assert command == ["mace_convert_device", "m.model", "--target_device", "cpu"]


def test_sequence_parameter_expands_to_multi_value() -> None:
    """A list value expands: flag followed by each stringified element."""
    spec = get_command_spec("mace_convert_device")
    command = build_command(
        spec,
        positional={"model_file": "m.model"},
        parameters={"target_device": "cpu", "output_file": ["a.pt", "b.pt"]},
    )
    idx = command.index("--output_file")
    assert command[idx : idx + 3] == ["--output_file", "a.pt", "b.pt"]


def test_empty_sequence_emits_flag_with_no_values() -> None:
    """An empty list emits just the bare flag with no following values."""
    spec = get_command_spec("mace_convert_device")
    command = build_command(
        spec,
        positional={"model_file": "m.model"},
        parameters={"target_device": "cpu", "output_file": []},
    )
    assert "--output_file" in command
    idx = command.index("--output_file")
    # The flag is the last element or followed by another flag (not a value).
    assert idx == len(command) - 1 or command[idx + 1].startswith("-")

@pytest.mark.parametrize(
    ("command_name", "positional", "parameters", "expected"),
    [
        (
            "mace_select_head",
            {"model_file": "input.model"},
            {
                "head_name": "Default",
                "target_device": "cpu",
                "output_file": "converted.model",
            },
            [
                "mace_select_head",
                "input.model",
                "--head_name",
                "Default",
                "--target_device",
                "cpu",
                "--output_file",
                "converted.model",
            ],
        ),
        (
            "mace_e3nn_cueq",
            {"input_model": "input.model"},
            {"output_model": "converted.model", "device": "cpu", "return_model": True},
            [
                "mace_e3nn_cueq",
                "input.model",
                "--output_model",
                "converted.model",
                "--device",
                "cpu",
                "--return_model",
            ],
        ),
        (
            "mace_cueq_to_e3nn",
            {"input_model": "input.model"},
            {"output_model": "converted.model", "device": "cpu", "return_model": True},
            [
                "mace_cueq_to_e3nn",
                "input.model",
                "--output_model",
                "converted.model",
                "--device",
                "cpu",
                "--return_model",
            ],
        ),
        (
            "mace_create_lammps_model",
            {"model_path": "model.model"},
            {"head": "Default", "dtype": "float64", "format": "libtorch"},
            [
                "mace_create_lammps_model",
                "model.model",
                "--head",
                "Default",
                "--dtype",
                "float64",
                "--format",
                "libtorch",
            ],
        ),
        (
            "mace_active_learning_md",
            {},
            {
                "config": "configurations.extxyz",
                "model": "model_*.model",
                "output": "trajectory.extxyz",
                "device": "cpu",
                "compute_stress": True,
            },
            [
                "mace_active_learning_md",
                "--config",
                "configurations.extxyz",
                "--model",
                "model_*.model",
                "--output",
                "trajectory.extxyz",
                "--device",
                "cpu",
                "--compute_stress",
            ],
        ),
        (
            "mace_plot_train",
            {},
            {"path": "training_results", "min_epoch": 2, "start_swa": 10, "linear": True},
            [
                "mace_plot_train",
                "--path",
                "training_results",
                "--min_epoch",
                "2",
                "--start_swa",
                "10",
                "--linear",
            ],
        ),
    ],
)
def test_phase_e_commands_build_exact_argv(
    command_name: str,
    positional: dict[str, str],
    parameters: dict[str, object],
    expected: list[str],
) -> None:
    spec = get_command_spec(command_name)
    assert build_command(spec, positional=positional, parameters=parameters) == expected


def test_plot_train_requires_path_and_declares_plot_family() -> None:
    spec = get_command_spec("mace_plot_train")
    assert spec.required_flags == ("path",)
    assert "path" not in spec.optional_flags
    assert spec.expected_outputs == ("plots",)
    with pytest.raises(ValueError, match="Missing required flags: path"):
        build_command(spec, parameters={"output_format": "png"})
