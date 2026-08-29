"""PlotTrainCalculation: wrap ``mace_plot_train`` as an AiiDA CalcJob."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Bool, Dict, Int, SinglefileData, Str

from aiida_mace.calculations.base import MaceCalcJob, compose_validators

TRAINING_RESULT_RE = re.compile(
    r"(?P<name>.+)_run-(?P<seed>\d+)_train\.txt"
)

PLOT_RESERVED_PARAMETERS = frozenset(
    {
        "path",
        "min_epoch",
        "start_stage_two",
        "start_swa",
        "linear",
        "error_bars",
        "keys",
        "output_format",
        "heads",
    }
)


def validate_training_result_filename(filename: str) -> None:
    """Validate that a training result filename matches the upstream convention."""
    if TRAINING_RESULT_RE.fullmatch(filename) is None:
        raise ValueError(
            f"training result filename does not match upstream convention: {filename}"
        )


def validate_plot_inputs(inputs: dict[str, Any], _ctx=None) -> str | None:
    """Cross-input validator for PlotTrainCalculation."""
    training_results = inputs.get("training_results")
    if not training_results:
        return "at least one training result is required"

    # Check for duplicate filenames
    seen: dict[str, str] = {}
    for label, node in training_results.items():
        filename = node.filename
        if filename in seen:
            return f"duplicate training result filename: {filename}"
        seen[filename] = label
        try:
            validate_training_result_filename(filename)
        except ValueError as exc:
            return str(exc)

    # Check reserved parameters
    parameters = inputs.get("parameters")
    if parameters is not None:
        raw = parameters.get_dict()
        reserved = sorted(set(raw) & PLOT_RESERVED_PARAMETERS)
        if reserved:
            return f"reserved parameters cannot be overridden: {', '.join(reserved)}"

    return None


class PlotTrainCalculation(MaceCalcJob):
    """CalcJob wrapping ``mace_plot_train`` for training plot generation."""

    command_name = "mace_plot_train"
    RESULTS_DIR = "training_results"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)
        inherited_validator = spec.inputs.validator
        spec.inputs.pop("config")
        spec.input_namespace(
            "training_results",
            dynamic=True,
            valid_type=SinglefileData,
            required=True,
        )
        spec.input("min_epoch", valid_type=Int, default=lambda: Int(0))
        spec.input("start_swa", valid_type=Int, required=False)
        spec.input("linear", valid_type=Bool, default=lambda: Bool(False))
        spec.input("error_bars", valid_type=Bool, default=lambda: Bool(False))
        spec.input(
            "keys",
            valid_type=Str,
            default=lambda: Str("rmse_e,rmse_f"),
        )
        spec.input(
            "output_format",
            valid_type=Str,
            default=lambda: Str("png"),
        )
        spec.input("heads", valid_type=Str, required=False)
        spec.inputs.validator = compose_validators(inherited_validator, validate_plot_inputs)
        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.plot_train_parser"
        )
        spec.output_namespace(
            "plots",
            dynamic=True,
            valid_type=SinglefileData,
            required=True,
        )
        spec.exit_code(310, "ERROR_MISSING_PLOTS", message="No plot files found in retrieved output.")
        spec.exit_code(320, "ERROR_PLOT_LINK_COLLISION", message="Plot output link labels collide or are invalid.")

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build command, and return CalcInfo."""
        # Stage training result files by sorted namespace link label
        sub = folder.get_subfolder(self.RESULTS_DIR, create=True)
        for label in sorted(self.inputs.training_results):
            node = self.inputs.training_results[label]
            with node.open(mode="rb") as handle:
                sub.create_file_from_filelike(handle, node.filename)

        # Build typed parameters
        typed: dict[str, Any] = {
            "path": self.RESULTS_DIR,
            "min_epoch": self.inputs.min_epoch.value,
            "linear": self.inputs.linear.value,
            "error_bars": self.inputs.error_bars.value,
            "keys": self.inputs["keys"].value,
            "output_format": self.inputs["output_format"].value,
        }
        if "start_swa" in self.inputs:
            typed["start_swa"] = self.inputs.start_swa.value
        if "heads" in self.inputs:
            typed["heads"] = self.inputs.heads.value
        cmdline = self._build_command(typed)
        retrieve = [f"*.{self.inputs['output_format'].value}"]
        return self._make_calcinfo(cmdline, retrieve)
