"""Dry-run tests for TrainCalculation."""

from __future__ import annotations

import shlex

import pytest
from aiida.engine.utils import instantiate_process
from aiida.manage import get_manager
from aiida.orm import Bool, Dict, Int, SinglefileData, Str
from aiida.plugins import CalculationFactory

from aiida_mace.data.model import MaceModelData


def test_train_dry_run(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    tiny_model_file,
    train_xyz_file,
) -> None:
    """TrainCalculation dry-run: staged files, argv, retrieve list, prepend."""
    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "seed": Int(42),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)

    # Staged files
    staged = fixture_sandbox.get_content_list()
    assert "train.xyz" in staged
    assert "extract_metadata.py" in staged

    # Retrieve list — glob patterns flatten files to root
    retrieve = calc_info.retrieve_list
    assert "model_metadata.json" in retrieve
    assert any("model" in str(r) and ".model" in str(r) for r in retrieve)
    assert any("results" in str(r) and "train.txt" in str(r) for r in retrieve)
    assert any("logs" in str(r) and ".log" in str(r) for r in retrieve)

    # Command line
    cmdline = calc_info.codes_info[0].cmdline_params
    assert "--name" in cmdline  # executable name stripped; flags start here
    assert "test_model" in cmdline
    assert "--train_file" in cmdline
    assert "train.xyz" in cmdline
    assert "--seed" in cmdline
    assert "42" in cmdline
    assert "--device" in cmdline
    assert "cpu" in cmdline

    # Append text for metadata extraction (runs AFTER training)
    assert calc_info.append_text
    assert "extract_metadata.py" in calc_info.append_text
    assert "model/test_model.model" in calc_info.append_text
    assert "model_metadata.json" in calc_info.append_text


def test_train_dry_run_unknown_parameter_raises(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    train_xyz_file,
) -> None:
    """Unknown parameter in parameters Dict raises during command building."""
    from aiida.orm import Dict

    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "parameters": Dict({"nonexistent_flag": True}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    import pytest

    with pytest.raises(ValueError, match="nonexistent_flag"):
        generate_calc_job(fixture_sandbox, "mace.train", inputs)


def _value_after(cmdline: list[str], flag: str) -> str | None:
    """Return the token immediately after ``flag`` in cmdline, or None."""
    if flag not in cmdline:
        return None
    idx = cmdline.index(flag)
    return cmdline[idx + 1] if idx + 1 < len(cmdline) else None


def test_train_finetuning_dry_run(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    tiny_model_file,
    train_xyz_file,
    tmp_path,
) -> None:
    """Fine-tuning inputs stage files and serialize str2bool flags correctly."""
    from aiida.orm import Bool, Float, SinglefileData, Str

    pt_train = tmp_path / "pt_train.xyz"
    pt_train.write_text("1\nH 0.0 0.0 0.0\n", encoding="utf-8")
    pt_valid = tmp_path / "pt_valid.xyz"
    pt_valid.write_text("1\nH 1.0 0.0 0.0\n", encoding="utf-8")

    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("finetune_model"),
        "foundation_model": MaceModelData(file=tiny_model_file),
        "pt_train_file": SinglefileData(file=pt_train),
        "pt_valid_file": SinglefileData(file=pt_valid),
        "pseudolabel_replay": Bool(True),
        "pseudolabel_replay_compute_stress": Bool(False),
        "multiheads_finetuning": Bool(True),
        "lora": Bool(True),
        "lora_rank": Int(8),
        "lora_alpha": Float(2.0),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    staged = set(fixture_sandbox.get_content_list())
    assert {"foundation.model", "pt_train.xyz", "pt_valid.xyz"} <= staged

    cmdline = calc_info.codes_info[0].cmdline_params
    assert _value_after(cmdline, "--foundation_model") == "foundation.model"
    assert _value_after(cmdline, "--pt_train_file") == "pt_train.xyz"
    assert _value_after(cmdline, "--pt_valid_file") == "pt_valid.xyz"
    assert _value_after(cmdline, "--pseudolabel_replay") == "true"
    assert _value_after(cmdline, "--pseudolabel_replay_compute_stress") == "false"
    assert _value_after(cmdline, "--multiheads_finetuning") == "true"
    assert _value_after(cmdline, "--lora") == "true"
    assert _value_after(cmdline, "--lora_rank") == "8"
    assert _value_after(cmdline, "--lora_alpha") == "2.0"


def test_train_foundation_model_readout_false(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    tiny_model_file,
    train_xyz_file,
) -> None:
    """foundation_model_readout=False emits the store-false flag."""
    from aiida.orm import Bool, SinglefileData, Str

    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "foundation_model": MaceModelData(file=tiny_model_file),
        "foundation_model_readout": Bool(False),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    cmdline = calc_info.codes_info[0].cmdline_params
    assert "--foundation_model_readout" in cmdline


def test_train_foundation_model_readout_true_omits_flag(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    tiny_model_file,
    train_xyz_file,
) -> None:
    """foundation_model_readout=True (default) does not emit the flag."""
    from aiida.orm import Bool, SinglefileData, Str

    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "foundation_model": MaceModelData(file=tiny_model_file),
        "foundation_model_readout": Bool(True),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    cmdline = calc_info.codes_info[0].cmdline_params
    assert "--foundation_model_readout" not in cmdline


def test_train_spec_exposes_raw_training_results() -> None:
    from aiida.orm import SinglefileData
    from aiida_mace.calculations.train import TrainCalculation

    port = TrainCalculation.spec().outputs["training_results"]
    assert port.valid_type is SinglefileData
    assert port.required is True


def _distributed_inputs(
    *,
    launcher: str = "slurm",
    device: str = "cuda",
    distributed: bool = True,
    withmpi: bool = True,
    resources: dict | None = None,
    parameters: dict | None = None,
    mace_train_code=None,
    train_xyz_file=None,
) -> dict:
    """Build inputs dict for distributed-training dry-run tests."""
    if resources is None:
        resources = {"num_machines": 1, "num_mpiprocs_per_machine": 2}
    inputs: dict = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "device": Str(device),
        "distributed": Bool(distributed),
        "launcher": Str(launcher),
        "metadata": {
            "options": {
                "withmpi": withmpi,
                "resources": resources,
            },
        },
    }
    if parameters is not None:
        inputs["parameters"] = Dict(parameters)
    return inputs


@pytest.mark.parametrize("launcher", ["slurm", "mpi"])
def test_train_distributed_dry_run(
    launcher,
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    train_xyz_file,
) -> None:
    """Valid distributed inputs produce --distributed and --launcher in argv."""
    inputs = _distributed_inputs(
        launcher=launcher,
        mace_train_code=mace_train_code,
        train_xyz_file=train_xyz_file,
    )
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    argv = calc_info.codes_info[0].cmdline_params
    assert "--distributed" in argv
    assert _value_after(argv, "--launcher") == launcher
    assert _value_after(argv, "--device") == "cuda"
    assert calc_info.codes_info[0].withmpi is True


@pytest.mark.parametrize(
    ("launcher", "mpi_command", "count_flag"),
    [("slurm", "srun", "-n"), ("mpi", "mpirun", "-np")],
)
def test_train_python_code_distributed_submit_script(
    launcher,
    mpi_command,
    count_flag,
    aiida_profile_clean,
    aiida_computer,
    aiida_code_installed,
    fixture_sandbox,
    train_xyz_file,
) -> None:
    """AiiDA places the Computer's MPI command before Python and the MACE module."""
    computer = aiida_computer(scheduler_type="core.slurm")
    computer.set_mpirun_command([mpi_command, count_flag, "{tot_num_mpiprocs}"])
    python = "/opt/mace/bin/python"
    code = aiida_code_installed(computer=computer, filepath_executable=python)
    inputs = _distributed_inputs(
        launcher=launcher,
        mace_train_code=code,
        train_xyz_file=train_xyz_file,
    )
    inputs["metadata"]["dry_run"] = True
    process = instantiate_process(
        get_manager().get_runner(), CalculationFactory("mace.train"), **inputs,
    )
    process.presubmit(fixture_sandbox)

    with fixture_sandbox.open(process.node.get_option("submit_script_filename")) as handle:
        (line,) = [line for line in handle if "mace.cli.run_train" in line]
    argv = shlex.split(line)
    prefix = [mpi_command, count_flag, "2", python, "-m", "mace.cli.run_train"]
    assert argv[:len(prefix)] == prefix
    assert "--distributed" in argv
    assert _value_after(argv, "--launcher") == launcher


@pytest.mark.parametrize(
    "device,launcher,withmpi,resources,match",
    [
        ("cuda", "none", True, {"num_machines": 1, "num_mpiprocs_per_machine": 2}, "launcher.*slurm.*mpi"),
        ("cuda", "torchrun", True, {"num_machines": 1, "num_mpiprocs_per_machine": 2}, "torchrun"),
        ("cuda", "slurm", False, {"num_machines": 1, "num_mpiprocs_per_machine": 2}, "withmpi"),
        ("cuda", "mpi", True, {"num_machines": 1, "num_mpiprocs_per_machine": 1}, "at least 2"),
        ("cpu", "slurm", True, {"num_machines": 1, "num_mpiprocs_per_machine": 2}, "device.*cuda.*xpu"),
    ],
    ids=["no-launcher", "torchrun-launcher", "no-withmpi", "single-rank", "cpu-device"],
)
def test_train_distributed_invalid_raises(
    device,
    launcher,
    withmpi,
    resources,
    match,
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    train_xyz_file,
) -> None:
    """Invalid distributed inputs raise ValueError identifying the violation."""
    inputs = _distributed_inputs(
        device=device,
        launcher=launcher,
        withmpi=withmpi,
        resources=resources,
        mace_train_code=mace_train_code,
        train_xyz_file=train_xyz_file,
    )
    with pytest.raises(ValueError, match=match):
        generate_calc_job(fixture_sandbox, "mace.train", inputs)


def test_train_non_distributed_with_withmpi_raises(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    train_xyz_file,
) -> None:
    """Non-distributed training with withmpi=True is rejected."""
    inputs = _distributed_inputs(
        distributed=False,
        launcher="none",
        device="cpu",
        withmpi=True,
        mace_train_code=mace_train_code,
        train_xyz_file=train_xyz_file,
    )
    with pytest.raises(ValueError, match="withmpi"):
        generate_calc_job(fixture_sandbox, "mace.train", inputs)


def test_train_distributed_effective_precedence(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    train_xyz_file,
) -> None:
    """Typed distributed=False/launcher='none' overridden by parameters Dict."""
    inputs = _distributed_inputs(
        distributed=False,
        launcher="none",
        device="cuda",
        withmpi=True,
        parameters={"distributed": True, "launcher": "mpi"},
        mace_train_code=mace_train_code,
        train_xyz_file=train_xyz_file,
    )
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    argv = calc_info.codes_info[0].cmdline_params
    assert "--distributed" in argv
    assert _value_after(argv, "--launcher") == "mpi"
    assert calc_info.codes_info[0].withmpi is True


def _basic_inputs(mace_train_code, train_xyz_file, retrieve_policy=None):
    """Standard train inputs dict with optional retrieve_policy override."""
    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "seed": Int(42),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    if retrieve_policy is not None:
        inputs["retrieve_policy"] = Str(retrieve_policy)
    return inputs


def test_train_retrieve_policy_standard(fixture_sandbox, generate_calc_job, mace_train_code, train_xyz_file):
    """Default standard policy retrieves model, metadata, results, and logs."""
    inputs = _basic_inputs(mace_train_code, train_xyz_file)
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    retrieve = calc_info.retrieve_list
    assert any("model" in str(r) and ".model" in str(r) for r in retrieve)
    assert "model_metadata.json" in retrieve
    assert any("results" in str(r) and "train.txt" in str(r) for r in retrieve)
    assert any("logs" in str(r) and ".log" in str(r) for r in retrieve)


def test_train_retrieve_policy_minimal(fixture_sandbox, generate_calc_job, mace_train_code, train_xyz_file):
    """Minimal policy retrieves model, metadata, results but NOT logs."""
    inputs = _basic_inputs(mace_train_code, train_xyz_file, retrieve_policy="minimal")
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    retrieve = calc_info.retrieve_list
    assert any("model" in str(r) and ".model" in str(r) for r in retrieve)
    assert "model_metadata.json" in retrieve
    assert any("results" in str(r) and "train.txt" in str(r) for r in retrieve)
    assert not any("logs" in str(r) and ".log" in str(r) for r in retrieve)


def test_train_retrieve_policy_full(fixture_sandbox, generate_calc_job, mace_train_code, train_xyz_file):
    """Full policy retrieves everything including checkpoints."""
    inputs = _basic_inputs(mace_train_code, train_xyz_file, retrieve_policy="full")
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    retrieve = calc_info.retrieve_list
    assert any("model" in str(r) and ".model" in str(r) for r in retrieve)
    assert "model_metadata.json" in retrieve
    assert any("results" in str(r) and "train.txt" in str(r) for r in retrieve)
    assert any("logs" in str(r) and ".log" in str(r) for r in retrieve)
    assert any("checkpoints" in str(r) for r in retrieve)


def test_train_retrieve_policy_invalid_raises(fixture_sandbox, generate_calc_job, mace_train_code, train_xyz_file):
    """Invalid policy name raises ValueError."""
    inputs = _basic_inputs(mace_train_code, train_xyz_file, retrieve_policy="bogus")
    with pytest.raises(ValueError, match="RetrievePolicy"):
        generate_calc_job(fixture_sandbox, "mace.train", inputs)


def test_train_remote_foundation_model_stages_symlink(
    fixture_sandbox, generate_calc_job, mace_train_code, train_xyz_file, aiida_profile_clean
):
    """RemoteData foundation model produces remote_symlink_list, no local copy."""
    import os
    from aiida.orm import RemoteData, Str
    from aiida_mace.data.model import MaceModelData

    # Create a RemoteData on the same computer as the code
    computer = mace_train_code.computer
    remote = RemoteData(computer=computer, remote_path="/scratch/models/foundation.model")
    remote.store()

    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "foundation_model_remote": remote,
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    assert calc_info.remote_symlink_list
    assert len(calc_info.remote_symlink_list) == 1
    computer_uuid, remote_path, dest = calc_info.remote_symlink_list[0]
    assert computer_uuid == computer.uuid
    assert remote_path == "/scratch/models/foundation.model"
    assert dest == "foundation.model"
    # Foundation model not in local sandbox
    staged = fixture_sandbox.get_content_list()
    assert "foundation.model" not in staged


def test_train_both_foundation_model_inputs_rejected(
    fixture_sandbox, generate_calc_job, mace_train_code, train_xyz_file, tiny_model_file
):
    """Providing both foundation_model and foundation_model_remote raises."""
    from aiida.orm import RemoteData, Str
    computer = mace_train_code.computer
    remote = RemoteData(computer=computer, remote_path="/scratch/models/foundation.model")
    remote.store()

    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "foundation_model": MaceModelData(file=tiny_model_file),
        "foundation_model_remote": remote,
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_calc_job(fixture_sandbox, "mace.train", inputs)


def test_train_remote_foundation_model_wrong_computer_rejected(
    fixture_sandbox, generate_calc_job, mace_train_code, train_xyz_file, aiida_profile_clean
):
    """RemoteData on a different computer than the code is rejected."""
    from aiida.orm import Computer, RemoteData, Str

    other_computer = Computer(
        label="other-cluster", hostname="other.example.com", transport_type="core.ssh", scheduler_type="core.slurm"
    ).store()

    remote = RemoteData(computer=other_computer, remote_path="/scratch/models/foundation.model")
    remote.store()

    inputs = {
        "code": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("test_model"),
        "foundation_model_remote": remote,
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with pytest.raises(ValueError, match="same computer"):
        generate_calc_job(fixture_sandbox, "mace.train", inputs)


def test_train_accepts_mace_dataset_data(
    fixture_sandbox,
    generate_calc_job,
    mace_train_code,
    labeled_extxyz_file,
) -> None:
    from aiida.orm import Int, Str
    from aiida_mace.data.dataset import MaceDatasetData

    dataset = MaceDatasetData.from_local(labeled_extxyz_file)
    inputs = {
        "code": mace_train_code,
        "train_file": dataset,
        "name": Str("dataset_node"),
        "seed": Int(42),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.train", inputs)
    assert "train.xyz" in fixture_sandbox.get_content_list()
    assert "train.xyz" in calc_info.codes_info[0].cmdline_params
