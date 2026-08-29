"""ActiveLearningMDCalculation: committee Langevin MD with uncertainty stopping."""

from __future__ import annotations

from typing import Any

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Bool, Float, Int, SinglefileData, Str

from aiida_mace.calculations.base import MaceCalcJob, compose_validators
from aiida_mace.commands import build_command
from aiida_mace.data.model import MaceModelData
from aiida_mace.registry import get_command_spec


def validate_active_md_inputs(inputs, _ctx=None) -> str | None:
    """Cross-input validator for ActiveLearningMDCalculation."""
    if not inputs.get("models"):
        return "at least one committee model is required"
    nsteps = inputs.get("nsteps")
    if nsteps is not None and nsteps.value < 0:
        return "nsteps must be non-negative"
    for key in ("nprint", "nsave", "ncheckerror"):
        node = inputs.get(key)
        if node is not None and node.value <= 0:
            return f"{key} must be positive"
    device = inputs.get("device")
    if device is not None and device.value not in {"cpu", "cuda"}:
        return "active-learning MD device must be cpu or cuda"
    parameters = inputs.get("parameters")
    raw = parameters.get_dict() if parameters is not None else {}
    reserved = sorted(set(raw) & {"config", "model", "output"})
    if reserved:
        return f"reserved parameters cannot be overridden: {', '.join(reserved)}"
    return None


class ActiveLearningMDCalculation(MaceCalcJob):
    """CalcJob wrapping ``mace_active_learning_md`` for committee MD."""

    command_name = "mace_active_learning_md"
    CONFIG_FILE = "configurations.extxyz"
    TRAJECTORY_FILE = "trajectory.extxyz"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)
        inherited_validator = spec.inputs.validator
        spec.inputs.pop("config")
        spec.input("configurations", valid_type=SinglefileData)
        spec.input_namespace(
            "models",
            dynamic=True,
            valid_type=MaceModelData,
            required=True,
        )
        spec.input("config_index", valid_type=Int, default=lambda: Int(-1))
        spec.input("error_threshold", valid_type=Float, default=lambda: Float(0.1))
        spec.input("temperature_K", valid_type=Float, default=lambda: Float(300.0))
        spec.input("friction", valid_type=Float, default=lambda: Float(0.01))
        spec.input("timestep", valid_type=Float, default=lambda: Float(1.0))
        spec.input("nsteps", valid_type=Int, default=lambda: Int(1000))
        spec.input("nprint", valid_type=Int, default=lambda: Int(10))
        spec.input("nsave", valid_type=Int, default=lambda: Int(10))
        spec.input("ncheckerror", valid_type=Int, default=lambda: Int(10))
        spec.input("device", valid_type=Str, default=lambda: Str("cpu"))
        spec.input(
            "default_dtype",
            valid_type=Str,
            default=lambda: Str("float64"),
        )
        spec.input("compute_stress", valid_type=Bool, default=lambda: Bool(False))
        spec.input("info_prefix", valid_type=Str, default=lambda: Str("MACE_"))
        spec.inputs.validator = compose_validators(inherited_validator, validate_active_md_inputs)
        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.active_learning_md_parser"
        )
        spec.output("trajectory", valid_type=SinglefileData)
        spec.exit_code(310, "ERROR_MISSING_TRAJECTORY", message="trajectory.extxyz not found in retrieved files.")
        spec.exit_code(320, "ERROR_EMPTY_TRAJECTORY", message="trajectory.extxyz is empty or has no frames.")
        spec.exit_code(330, "ERROR_INVALID_TRAJECTORY", message="trajectory.extxyz contains invalid extxyz frames.")

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build command, and return CalcInfo."""
        # Stage configurations file
        with self.inputs.configurations.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, self.CONFIG_FILE)

        # Stage models by sorted namespace link label
        for index, label in enumerate(sorted(self.inputs.models)):
            filename = f"model_{index:03d}.model"
            with self.inputs.models[label].open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, filename)

        # Build model argument: concrete for single, wildcard for committee
        model_argument = (
            "model_000.model"
            if len(self.inputs.models) == 1
            else "model_*.model"
        )

        # Build typed parameters
        typed: dict[str, Any] = {
            "config": self.CONFIG_FILE,
            "model": model_argument,
            "output": self.TRAJECTORY_FILE,
            "config_index": self.inputs.config_index.value,
            "error_threshold": self.inputs.error_threshold.value,
            "temperature_K": self.inputs.temperature_K.value,
            "friction": self.inputs.friction.value,
            "timestep": self.inputs.timestep.value,
            "nsteps": self.inputs.nsteps.value,
            "nprint": self.inputs.nprint.value,
            "nsave": self.inputs.nsave.value,
            "ncheckerror": self.inputs.ncheckerror.value,
            "device": self.inputs.device.value,
            "default_dtype": self.inputs.default_dtype.value,
            "compute_stress": self.inputs.compute_stress.value,
            "info_prefix": self.inputs.info_prefix.value,
        }
        effective = self._merge_parameters(typed)

        # Effective-value validation after merge
        if effective["nsteps"] < 0:
            raise ValueError("nsteps must be non-negative")
        for key in ("nprint", "nsave", "ncheckerror"):
            if effective[key] <= 0:
                raise ValueError(f"{key} must be positive")
        if effective["device"] not in {"cpu", "cuda"}:
            raise ValueError("active-learning MD device must be cpu or cuda")

        cmdline = build_command(
            get_command_spec(self.command_name),
            parameters=effective,
        )[1:]
        return self._make_calcinfo(cmdline, [self.TRAJECTORY_FILE])
