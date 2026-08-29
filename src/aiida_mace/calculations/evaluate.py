"""EvaluateCalculation: wrap ``mace_eval_configs`` as an AiiDA CalcJob."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Bool, Dict, SinglefileData, Str

from aiida_mace.calculations.base import MaceCalcJob
from aiida_mace.data.model import MaceModelData


class EvaluateCalculation(MaceCalcJob):
    """CalcJob to evaluate a MACE model on configurations.

    Wraps the upstream ``mace_eval_configs`` CLI. Stages a metadata extraction
    script that runs before the main command on the compute node.
    """

    command_name = "mace_eval_configs"

    OUTPUT_FILE = "output.extxyz"
    METADATA_FILE = "model_metadata.json"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        spec.input("model", valid_type=MaceModelData, help="Trained MACE model.")
        spec.input("configs", valid_type=SinglefileData, help="XYZ configurations.")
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
            "compute_stress",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(False),
            help="Compute stress tensor.",
        )
        spec.input(
            "compute_bec",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(False),
            help="Compute BEC (MACELES only).",
        )
        spec.input(
            "return_descriptors",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(False),
            help="Output MACE descriptors.",
        )
        spec.input(
            "return_contributions",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(False),
            help="Output body-order energy contributions.",
        )
        spec.input(
            "return_node_energies",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(False),
            help="Output per-node energies.",
        )
        spec.input("head", valid_type=Str, required=False, help="Model head name.")
        spec.input(
            "info_prefix",
            valid_type=Str,
            required=False,
            default=lambda: Str("MACE_"),
            help="Prefix for energy, forces, stress info keys.",
        )

        spec.inputs["metadata"]["options"]["parser_name"].default = "mace.eval_parser"

        spec.output(
            "extxyz_output",
            valid_type=SinglefileData,
            help="Extended XYZ file with evaluation results.",
        )
        spec.output(
            "results_dict",
            valid_type=Dict,
            help="Scalar results extracted from the extxyz output.",
        )
        spec.output(
            "model_metadata",
            valid_type=Dict,
            required=False,
            help="Model metadata extracted on the compute node.",
        )

        spec.exit_code(
            310,
            "ERROR_MISSING_OUTPUT",
            message="The output extxyz file is missing from retrieved files.",
        )
        spec.exit_code(
            320,
            "ERROR_PARSING_OUTPUT",
            message="Failed to parse the extxyz output file with ASE.",
        )

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build command, and return CalcInfo."""
        # Stage model file
        with self.inputs.model.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, "model.model")

        # Stage configs file
        with self.inputs.configs.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, "configs.xyz")

        # Stage extract_metadata.py
        script_path = (
            Path(__file__).resolve().parent.parent / "utils" / "extract_metadata.py"
        )
        with open(script_path, "rb") as handle:
            folder.create_file_from_filelike(handle, "extract_metadata.py")

        # Build typed parameters
        typed: dict[str, Any] = {
            "configs": "configs.xyz",
            "model": "model.model",
            "output": self.OUTPUT_FILE,
            "device": self.inputs.device.value,
            "default_dtype": self.inputs.default_dtype.value,
            "compute_stress": self.inputs.compute_stress.value,
            "compute_bec": self.inputs.compute_bec.value,
            "return_descriptors": self.inputs.return_descriptors.value,
            "return_contributions": self.inputs.return_contributions.value,
            "return_node_energies": self.inputs.return_node_energies.value,
            "info_prefix": self.inputs.info_prefix.value,
        }
        if "head" in self.inputs:
            typed["head"] = self.inputs.head.value

        cmdline = self._build_command(typed)

        prepend_text = (
            f"python extract_metadata.py"
            f" --model model.model"
            f" --output {self.METADATA_FILE}\n"
        )

        retrieve_list = [self.OUTPUT_FILE, self.METADATA_FILE]

        return self._make_calcinfo(cmdline, retrieve_list, prepend_text)
