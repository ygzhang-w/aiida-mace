"""TrainCalculation: wrap ``mace_run_train`` as an AiiDA CalcJob."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Bool, Dict, Float, Int, RemoteData, SinglefileData, Str

from aiida_mace.calculations.base import MaceCalcJob, compose_validators
from aiida_mace.commands import build_command
from aiida_mace.data.model import MaceModelData
from aiida_mace.enums import Launcher, coerce_enum
from aiida_mace.registry import get_command_spec


def _mace_bool(value: bool) -> str:
    """Convert a Python bool to MACE's str2bool string format."""
    return "true" if value else "false"


def validate_distributed_training(
    effective: Mapping[str, Any], options: Mapping[str, Any]
) -> None:
    """Validate distributed training contract before CalcInfo is returned."""
    distributed = effective.get("distributed", False)
    if not isinstance(distributed, bool):
        raise ValueError("distributed must be a boolean")
    launcher_value = effective.get("launcher", Launcher.NONE.value)
    try:
        launcher = coerce_enum(Launcher, launcher_value)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    withmpi = options.get("withmpi", False)
    if not isinstance(withmpi, bool):
        raise ValueError("metadata.options.withmpi must be a boolean")
    if not distributed:
        if launcher is not Launcher.NONE:
            raise ValueError("non-distributed training requires launcher 'none'")
        if withmpi:
            raise ValueError(
                "non-distributed training requires metadata.options.withmpi=False"
            )
        return
    if launcher is Launcher.TORCHRUN:
        raise ValueError(
            "launcher 'torchrun' requires a dedicated torchrun adapter and is not supported"
        )
    if launcher not in {Launcher.SLURM, Launcher.MPI}:
        raise ValueError("distributed training requires launcher 'slurm' or 'mpi'")
    if effective.get("device") not in {"cuda", "xpu"}:
        raise ValueError("distributed training requires device 'cuda' or 'xpu'")
    if not withmpi:
        raise ValueError(
            "distributed training requires metadata.options.withmpi=True"
        )
    resources = options.get("resources")
    if not isinstance(resources, Mapping):
        raise ValueError(
            "distributed training requires metadata.options.resources"
        )
    machines = resources.get("num_machines")
    processes = resources.get("num_mpiprocs_per_machine")
    if not isinstance(machines, int) or not isinstance(processes, int):
        raise ValueError(
            "distributed training requires integer resources.num_machines"
            " and resources.num_mpiprocs_per_machine"
        )
    if machines * processes < 2:
        raise ValueError("distributed training requires at least 2 MPI ranks")


def validate_foundation_model_source(inputs, _ctx=None):
    """Ensure foundation_model and foundation_model_remote are mutually exclusive."""
    has_local = "foundation_model" in inputs
    has_remote = "foundation_model_remote" in inputs
    if has_local and has_remote:
        return "foundation_model and foundation_model_remote are mutually exclusive"
    return None


class TrainCalculation(MaceCalcJob):
    """CalcJob to train a MACE model.

    Wraps the upstream ``mace_run_train`` CLI. Stages a metadata extraction
    script that runs after training on the saved model file.
    """

    command_name = "mace_run_train"

    METADATA_FILE = "model_metadata.json"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        spec.input(
            "train_file",
            valid_type=SinglefileData,
            help="Training XYZ file.",
        )
        spec.input(
            "name",
            valid_type=Str,
            help="Name prefix for the trained model.",
        )
        spec.input(
            "seed",
            valid_type=Int,
            required=False,
            default=lambda: Int(123),
            help="Random seed for reproducibility.",
        )
        spec.input(
            "valid_file",
            valid_type=SinglefileData,
            required=False,
            help="Validation XYZ file.",
        )
        spec.input(
            "test_file",
            valid_type=SinglefileData,
            required=False,
            help="Test XYZ file.",
        )
        spec.input(
            "device",
            valid_type=Str,
            required=False,
            default=lambda: Str("cpu"),
            help="Device: cpu, cuda, mps, or xpu.",
        )
        spec.input(
            "default_dtype",
            valid_type=Str,
            required=False,
            default=lambda: Str("float64"),
            help="Default dtype: float32 or float64.",
        )
        spec.input(
            "distributed",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(False),
        )
        spec.input(
            "launcher",
            valid_type=Str,
            required=False,
            default=lambda: Str(Launcher.NONE.value),
        )
        spec.input(
            "r_max",
            valid_type=Float,
            required=False,
            help="Cutoff radius.",
        )
        spec.input(
            "max_num_epochs",
            valid_type=Int,
            required=False,
            help="Maximum number of training epochs.",
        )
        spec.input(
            "batch_size",
            valid_type=Int,
            required=False,
            help="Training batch size.",
        )
        spec.input(
            "energy_weight",
            valid_type=Float,
            required=False,
            help="Weight for energy loss.",
        )
        spec.input(
            "forces_weight",
            valid_type=Float,
            required=False,
            help="Weight for forces loss.",
        )
        spec.input(
            "foundation_model",
            valid_type=MaceModelData,
            required=False,
            help="Foundation model for fine-tuning.",
        )
        spec.input(
            "foundation_model_remote",
            valid_type=RemoteData,
            required=False,
            help="Remote foundation model on the same computer; staged via symlink.",
        )
        spec.input(
            "foundation_head",
            valid_type=Str,
            required=False,
            help="Foundation model head name.",
        )
        spec.input(
            "foundation_model_readout",
            valid_type=Bool,
            required=False,
            help="Use readout of foundation model (upstream store_false).",
        )
        spec.input(
            "foundation_model_elements",
            valid_type=Bool,
            required=False,
            help="Keep all elements of the foundation model during fine-tuning.",
        )
        spec.input(
            "heads",
            valid_type=Str,
            required=False,
            help="Heads specification for multihead models.",
        )
        spec.input(
            "multiheads_finetuning",
            valid_type=Bool,
            required=False,
            help="Enable multiheaded fine-tuning.",
        )
        spec.input(
            "pt_train_file",
            valid_type=SinglefileData,
            required=False,
            help="Pretraining head training file.",
        )
        spec.input(
            "pt_valid_file",
            valid_type=SinglefileData,
            required=False,
            help="Pretraining head validation file.",
        )
        spec.input(
            "pseudolabel_replay",
            valid_type=Bool,
            required=False,
            help="Use pseudolabels from foundation model for replay data.",
        )
        spec.input(
            "pseudolabel_replay_compute_stress",
            valid_type=Bool,
            required=False,
            help="Generate stress labels for replay pseudolabels.",
        )
        spec.input(
            "subselect_pt",
            valid_type=Str,
            required=False,
            help="Method to subselect pretraining configurations.",
        )
        spec.input(
            "num_samples_pt",
            valid_type=Int,
            required=False,
            help="Number of samples in the pretrained head.",
        )
        spec.input(
            "filter_type_pt",
            valid_type=Str,
            required=False,
            help="Filtering method for collecting the pretraining set.",
        )
        spec.input(
            "lora",
            valid_type=Bool,
            required=False,
            help="Use Low-Rank Adaptation for fine-tuning.",
        )
        spec.input(
            "lora_rank",
            valid_type=Int,
            required=False,
            help="Rank of the LoRA matrices.",
        )
        spec.input(
            "lora_alpha",
            valid_type=Float,
            required=False,
            help="Scaling factor for LoRA.",
        )

        spec.output(
            "model",
            valid_type=MaceModelData,
            help="Trained MACE model file.",
        )
        spec.output(
            "metrics",
            valid_type=Dict,
            help="Training metrics parsed from JSONL output.",
        )
        spec.output(
            "training_results",
            valid_type=SinglefileData,
            help="Raw MACE *_train.txt result used by plotting.",
        )
        spec.output(
            "log_output",
            valid_type=SinglefileData,
            required=False,
            help="Training log file.",
        )
        spec.output(
            "model_metadata",
            valid_type=Dict,
            required=False,
            help="Model metadata extracted on the compute node.",
        )

        spec.exit_code(
            310,
            "ERROR_MISSING_MODEL",
            message="The trained model file is missing from retrieved files.",
        )
        spec.exit_code(
            320,
            "ERROR_MISSING_METRICS",
            message="The training metrics file is missing from retrieved files.",
        )
        spec.exit_code(
            330,
            "ERROR_PARSING_METRICS",
            message="Failed to parse the training metrics file.",
        )

        inherited_validator = spec.inputs.validator
        spec.inputs.validator = compose_validators(
            inherited_validator, validate_foundation_model_source
        )

        spec.inputs["metadata"]["options"]["parser_name"].default = "mace.train_parser"

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build command, and return CalcInfo."""
        # Stage training file
        with self.inputs.train_file.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, "train.xyz")

        # Stage optional validation file
        if "valid_file" in self.inputs:
            with self.inputs.valid_file.open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, "valid.xyz")

        # Stage optional test file
        if "test_file" in self.inputs:
            with self.inputs.test_file.open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, "test.xyz")

        # Stage extract_metadata.py
        script_path = (
            Path(__file__).resolve().parent.parent / "utils" / "extract_metadata.py"
        )
        with open(script_path, "rb") as handle:
            folder.create_file_from_filelike(handle, "extract_metadata.py")

        name = self.inputs.name.value

        # Build typed parameters
        typed: dict[str, Any] = {
            "name": name,
            "train_file": "train.xyz",
            "seed": self.inputs.seed.value,
            "device": self.inputs.device.value,
            "default_dtype": self.inputs.default_dtype.value,
            "work_dir": ".",
            "results_dir": "results",
            "model_dir": "model",
            "checkpoints_dir": "checkpoints",
            "log_dir": "logs",
        }
        if "valid_file" in self.inputs:
            typed["valid_file"] = "valid.xyz"
        if "test_file" in self.inputs:
            typed["test_file"] = "test.xyz"
        if "r_max" in self.inputs:
            typed["r_max"] = self.inputs.r_max.value
        if "max_num_epochs" in self.inputs:
            typed["max_num_epochs"] = self.inputs.max_num_epochs.value
        if "batch_size" in self.inputs:
            typed["batch_size"] = self.inputs.batch_size.value
        if "energy_weight" in self.inputs:
            typed["energy_weight"] = self.inputs.energy_weight.value
        if "forces_weight" in self.inputs:
            typed["forces_weight"] = self.inputs.forces_weight.value

        # --- Fine-tuning inputs ---
        remote_symlink_list = []
        if "foundation_model_remote" in self.inputs:
            remote = self.inputs.foundation_model_remote
            code_computer = self.inputs.code.computer
            if remote.computer.uuid != code_computer.uuid:
                raise ValueError(
                    "foundation_model_remote must be on the same computer as the code"
                )
            remote_path = remote.get_remote_path()
            remote_symlink_list.append(
                (code_computer.uuid, remote_path, "foundation.model")
            )
            typed["foundation_model"] = "foundation.model"
        elif "foundation_model" in self.inputs:
            with self.inputs.foundation_model.open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, "foundation.model")
            typed["foundation_model"] = "foundation.model"
        if "foundation_head" in self.inputs:
            typed["foundation_head"] = self.inputs.foundation_head.value
        if "foundation_model_readout" in self.inputs:
            # Upstream uses action="store_false", default=True.
            # Emit the flag only when the user wants False.
            if not self.inputs.foundation_model_readout.value:
                typed["foundation_model_readout"] = True
        if "foundation_model_elements" in self.inputs:
            typed["foundation_model_elements"] = _mace_bool(
                self.inputs.foundation_model_elements.value
            )
        if "heads" in self.inputs:
            typed["heads"] = self.inputs.heads.value
        if "multiheads_finetuning" in self.inputs:
            typed["multiheads_finetuning"] = _mace_bool(
                self.inputs.multiheads_finetuning.value
            )
        if "pt_train_file" in self.inputs:
            with self.inputs.pt_train_file.open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, "pt_train.xyz")
            typed["pt_train_file"] = "pt_train.xyz"
        if "pt_valid_file" in self.inputs:
            with self.inputs.pt_valid_file.open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, "pt_valid.xyz")
            typed["pt_valid_file"] = "pt_valid.xyz"
        if "pseudolabel_replay" in self.inputs:
            typed["pseudolabel_replay"] = _mace_bool(
                self.inputs.pseudolabel_replay.value
            )
        if "pseudolabel_replay_compute_stress" in self.inputs:
            typed["pseudolabel_replay_compute_stress"] = _mace_bool(
                self.inputs.pseudolabel_replay_compute_stress.value
            )
        if "subselect_pt" in self.inputs:
            typed["subselect_pt"] = self.inputs.subselect_pt.value
        if "num_samples_pt" in self.inputs:
            typed["num_samples_pt"] = self.inputs.num_samples_pt.value
        if "filter_type_pt" in self.inputs:
            typed["filter_type_pt"] = self.inputs.filter_type_pt.value
        if "lora" in self.inputs:
            typed["lora"] = _mace_bool(self.inputs.lora.value)
        if "lora_rank" in self.inputs:
            typed["lora_rank"] = self.inputs.lora_rank.value
        if "lora_alpha" in self.inputs:
            typed["lora_alpha"] = self.inputs.lora_alpha.value
        typed["distributed"] = self.inputs.distributed.value
        typed["launcher"] = self.inputs.launcher.value

        effective = self._merge_parameters(typed)
        validate_distributed_training(effective, self.inputs.metadata.options)
        cmdline = build_command(
            get_command_spec(self.command_name), parameters=effective
        )[1:]

        append_text = (
            f"python extract_metadata.py"
            f" --model model/{name}.model"
            f" --output {self.METADATA_FILE}\n"
        )

        essential = [
            ("model/*.model", ".", 0),
            self.METADATA_FILE,
            ("results/*_train.txt", ".", 0),
        ]
        standard = [
            ("logs/*.log", ".", 0),
        ]
        full = [
            ("checkpoints/*", ".", 0),
        ]
        retrieve_list = self._apply_retrieve_policy(essential, standard, full)

        return self._make_calcinfo(
            cmdline, retrieve_list, append_text=append_text,
            remote_symlink_list=remote_symlink_list,
        )
