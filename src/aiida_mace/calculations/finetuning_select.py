"""FineTuningSelectCalculation: wrap ``mace_finetuning_select`` as an AiiDA CalcJob."""

from __future__ import annotations

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Bool, Dict, FolderData, Int, List, SinglefileData, Str

from aiida_mace.calculations.base import MaceCalcJob
from aiida_mace.data.model import MaceModelData

OUTPUT_FILE = "selected.extxyz"
COMBINED_FILE = "selected_combined.extxyz"


class FineTuningSelectCalculation(MaceCalcJob):
    """CalcJob for the upstream ``mace_finetuning_select`` command.

    Stages pretraining and fine-tuning configuration files together with an
    optional model or descriptors, builds the CLI, and retrieves the output
    extxyz files.
    """

    command_name = "mace_finetuning_select"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        spec.input(
            "configs_pt",
            valid_type=SinglefileData,
            help="Pretraining configurations (XYZ/extxyz).",
        )
        spec.input(
            "configs_ft",
            valid_type=SinglefileData,
            required=False,
            help="Fine-tuning configurations (XYZ/extxyz).",
        )
        spec.input(
            "num_samples",
            valid_type=Int,
            required=False,
            help="Number of samples to select.",
        )
        spec.input(
            "subselect",
            valid_type=Str,
            required=False,
            default=lambda: Str("fps"),
            help="Subselection strategy: 'fps' or 'random'.",
        )
        spec.input(
            "model_file",
            valid_type=MaceModelData,
            required=False,
            help="Local model file for FPS scoring.",
        )
        spec.input(
            "model_name",
            valid_type=Str,
            required=False,
            help="Foundation model name (mutually exclusive with model_file).",
        )
        spec.input(
            "descriptors",
            valid_type=SinglefileData,
            required=False,
            help="Pre-computed descriptors (.npy) for FPS.",
        )
        spec.input(
            "filter_atomic_numbers_pt",
            valid_type=List,
            required=False,
            help="Atomic numbers to filter in pretraining set.",
        )
        spec.input(
            "disallow_random_padding",
            valid_type=Bool,
            required=False,
            help="If true, emit --disallow_random_padding flag.",
        )

        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.finetuning_select_parser"
        )

        spec.output(
            "selected_configs",
            valid_type=SinglefileData,
            help="Selected pretraining configurations.",
        )
        spec.output(
            "combined_configs",
            valid_type=SinglefileData,
            help="Combined selected pretraining plus fine-tuning configurations.",
        )
        spec.output(
            "selection_summary",
            valid_type=Dict,
            help="Summary of the selection run.",
        )
        spec.output(
            "descriptors",
            valid_type=FolderData,
            required=False,
            help="Descriptor .npy files if present.",
        )

        spec.exit_code(
            310,
            "ERROR_MISSING_SELECTED_CONFIGS",
            message="The selected.extxyz file is missing from retrieved files.",
        )
        spec.exit_code(
            320,
            "ERROR_MISSING_COMBINED_CONFIGS",
            message="The selected_combined.extxyz file is missing from retrieved files.",
        )
        spec.exit_code(
            330,
            "ERROR_PARSING_SELECTION_OUTPUT",
            message="Failed to parse the selection output files.",
        )

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build command, and return CalcInfo."""
        subselect = "fps"
        if "subselect" in self.inputs:
            subselect = self.inputs.subselect.value

        has_model = "model_file" in self.inputs
        has_model_name = "model_name" in self.inputs
        has_descriptors = "descriptors" in self.inputs

        # Mutual exclusion
        if has_model and has_model_name:
            raise ValueError(
                "model_file and model_name are mutually exclusive; "
                "supply exactly one."
            )

        # FPS requires a model or descriptors
        if subselect == "fps" and not has_model and not has_descriptors:
            raise ValueError(
                "FPS subselection requires either model_file or descriptors."
            )

        # Stage files
        with self.inputs.configs_pt.open(mode="rb") as src:
            folder.create_file_from_filelike(src, "pretrain.xyz")
        if "configs_ft" in self.inputs:
            with self.inputs.configs_ft.open(mode="rb") as src:
                folder.create_file_from_filelike(src, "finetune.xyz")

        cmdline: list[str] = [
            self.command_name,
            "--configs_pt", "pretrain.xyz",
            "--output", OUTPUT_FILE,
        ]
        if "configs_ft" in self.inputs:
            cmdline.extend(["--configs_ft", "finetune.xyz"])

        if has_model:
            with self.inputs.model_file.open(mode="rb") as src:
                folder.create_file_from_filelike(src, "selection.model")
            cmdline.extend(["--model", "selection.model"])

        if has_model_name:
            cmdline.extend(["--model", self.inputs.model_name.value])

        if has_descriptors:
            with self.inputs.descriptors.open(mode="rb") as src:
                folder.create_file_from_filelike(src, "descriptors.npy")
            cmdline.extend(["--descriptors", "descriptors.npy"])

        if "num_samples" in self.inputs:
            cmdline.extend(["--num_samples", str(self.inputs.num_samples.value)])

        cmdline.extend(["--subselect", subselect])

        if "filter_atomic_numbers_pt" in self.inputs:
            value = self.inputs.filter_atomic_numbers_pt
            cmdline.extend([
                "--filter_atomic_numbers_pt",
                repr(value.get_list()),
            ])

        if "disallow_random_padding" in self.inputs:
            if self.inputs.disallow_random_padding.value:
                cmdline.append("--disallow_random_padding")

        retrieve_list = [OUTPUT_FILE, COMBINED_FILE]

        # Preserve the leading command argument for existing console-script Codes.
        return self._make_calcinfo(cmdline, retrieve_list, keep_legacy_command_arg=True)
