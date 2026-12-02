"""Check the Code executable modes through the command-based CalcJobs."""

from aiida.common.folders import SandboxFolder
from aiida.orm import List, SinglefileData, Str
import pytest

from aiida_mace.data.model import MaceModelData


@pytest.mark.parametrize(
    ("entry_point", "console_script", "module", "controls"),
    [
        ("mace.train", "mace_run_train", "run_train", {}),
        ("mace.evaluate", "mace_eval_configs", "eval_configs", {}),
        ("mace.prepare_data", "mace_prepare_data", "preprocess_data", {}),
        ("mace.finetuning_select", "mace_finetuning_select", "fine_tuning_select", {}),
        ("mace.active_learning_md", "mace_active_learning_md", "active_learning_md", {}),
        ("mace.lammps_export", "mace_create_lammps_model", "create_lammps_model", {}),
        ("mace.plot_train", "mace_plot_train", "plot_train", {}),
        (
            "mace.model_convert", "mace_convert_device", "convert_device",
            {"operation": "device", "target_device": "cpu"},
        ),
        (
            "mace.model_convert", "mace_select_head", "select_head",
            {"operation": "head", "head_name": "Default"},
        ),
        (
            "mace.model_convert", "mace_e3nn_cueq", "convert_e3nn_cueq",
            {"operation": "e3nn_to_cueq"},
        ),
        (
            "mace.model_convert", "mace_cueq_to_e3nn", "convert_cueq_e3nn",
            {"operation": "cueq_to_e3nn"},
        ),
    ],
)
def test_calcjob_resolves_command_for_code(
    entry_point,
    console_script,
    module,
    controls,
    generate_calc_job,
    aiida_code_installed,
    train_xyz_file,
    tiny_model_file,
):
    xyz = SinglefileData(file=train_xyz_file)
    model = MaceModelData(file=tiny_model_file)
    inputs = {
        "mace.train": {"train_file": xyz, "name": Str("tiny")},
        "mace.evaluate": {"configs": xyz, "model": model},
        "mace.prepare_data": {"train_file": xyz},
        "mace.finetuning_select": {
            "configs_pt": xyz,
            "subselect": Str("random"),
            "filter_atomic_numbers_pt": List(list=[1, 8]),
        },
        "mace.active_learning_md": {"configurations": xyz, "models": {"one": model}},
        "mace.lammps_export": {"model": model, "head": Str("Default")},
        "mace.model_convert": {"model": model},
        "mace.plot_train": {
            "training_results": {
                "run": SinglefileData(file=train_xyz_file, filename="tiny_run-001_train.txt"),
            },
        },
    }[entry_point]
    inputs.update({name: Str(value) for name, value in controls.items()})
    inputs["metadata"] = {
        "options": {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}},
    }

    def arguments_for(executable):
        code = aiida_code_installed(filepath_executable=f"/opt/mace/bin/{executable}")
        with SandboxFolder() as folder:
            calc_info = generate_calc_job(folder, entry_point, {**inputs, "code": code})
        return calc_info.codes_info[0].cmdline_params

    console_args = arguments_for(console_script)
    if console_script == "mace_finetuning_select":
        assert console_args[0] == console_script
        console_args = console_args[1:]
    else:
        assert console_args[0] != console_script

    for python in ("python", "python3", "python3.12"):
        assert arguments_for(python) == ["-m", f"mace.cli.{module}", *console_args]

    wrong_executable = (
        "mace_convert_device" if console_script == "mace_select_head" else "python3-wrapper"
    )
    with pytest.raises(ValueError, match=rf"{wrong_executable}.*must be Python.*{console_script}"):
        arguments_for(wrong_executable)
