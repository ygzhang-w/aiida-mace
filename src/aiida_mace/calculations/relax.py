"""MaceRelaxCalculation: ASE ion+cell relax as a single AiiDA CalcJob."""

from __future__ import annotations

import io
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJob, CalcJobProcessSpec
from aiida.orm import Bool, Dict, Float, Int, SinglefileData, Str, StructureData, TrajectoryData
from ase.io import write

from aiida_mace.calculations.base import compose_validators
from aiida_mace.data.model import MaceModelData
from aiida_mace.relax_protocol import (
    ALLOWED_CELL_FILTERS,
    ALLOWED_OPTIMIZERS,
    DEFAULT_CELL_FILTER,
    DEFAULT_CELL_LENGTHS,
    DEFAULT_CELL_SHAPE,
    DEFAULT_CONSTANT_VOLUME,
    DEFAULT_FMAX,
    DEFAULT_HYDROSTATIC_STRAIN,
    DEFAULT_MAX_STEPS,
    DEFAULT_OPTIMIZER,
    DEFAULT_OPTIMIZER_KWARGS,
    DEFAULT_POSITIONS,
    DEFAULT_SCALAR_PRESSURE,
    FORBIDDEN_OPTIMIZER_KWARGS,
    build_protocol,
    validate_protocol,
)


def validate_relax_inputs(inputs: dict[str, Any], _ctx: Any = None) -> str | None:
    """Cross-input validator for MaceRelaxCalculation."""
    options = inputs.get("metadata", {}).get("options", {})
    if options.get("withmpi", False):
        return "withmpi=True is not supported: the runner is a single Python process"

    cell_filter = inputs.get("cell_filter")
    if cell_filter is not None and cell_filter.value not in ALLOWED_CELL_FILTERS:
        return f"cell_filter must be one of {sorted(ALLOWED_CELL_FILTERS)}"

    optimizer = inputs.get("optimizer")
    if optimizer is not None and optimizer.value not in ALLOWED_OPTIMIZERS:
        return f"optimizer must be one of {sorted(ALLOWED_OPTIMIZERS)}"

    fmax = inputs.get("fmax")
    if fmax is not None:
        value = fmax.value
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            return "fmax must be a positive finite number"

    max_steps = inputs.get("max_steps")
    if max_steps is not None:
        value = max_steps.value
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return "max_steps must be a positive integer"

    dtype = inputs.get("default_dtype")
    if dtype is not None and dtype.value not in {"float32", "float64"}:
        return "default_dtype must be 'float32' or 'float64'"

    flags = {}
    for key in ("positions", "cell_lengths", "cell_shape"):
        node = inputs.get(key)
        flags[key] = bool(node.value) if node is not None else True
    if not any(flags.values()):
        return "at least one of positions, cell_lengths, cell_shape must be true"

    pressure = inputs.get("scalar_pressure")
    if pressure is not None:
        value = pressure.value
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return "scalar_pressure must be a finite number"

    interval = inputs.get("trajectory_interval")
    if interval is not None:
        value = interval.value
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return "trajectory_interval must be a non-negative integer"

    kwargs_node = inputs.get("optimizer_kwargs")
    if kwargs_node is not None:
        kwargs = kwargs_node.get_dict()
        bad = sorted(set(kwargs) & FORBIDDEN_OPTIMIZER_KWARGS)
        if bad:
            return f"optimizer_kwargs cannot contain {bad}"
        try:
            json.dumps(kwargs)
        except TypeError:
            return "optimizer_kwargs must be JSON serializable"

    return None


class MaceRelaxCalculation(CalcJob):
    """CalcJob for a complete ASE ion+cell relax with a MACE calculator.

    Stages a versioned protocol, the MACE model, one structure, and a runner
    that combines ``MACECalculator`` with a cell filter and optimizer.
    """

    MODEL_FILE = "model.model"
    STRUCTURE_FILE = "structure.extxyz"
    PROTOCOL_FILE = "relax_protocol.json"
    PROTOCOL_MODULE = "relax_protocol.py"
    RUNNER_SCRIPT = "run_mace_relax.py"

    FINAL_STRUCTURE_FILE = "final_structure.extxyz"
    TRAJECTORY_FILE = "trajectory.extxyz"
    SUMMARY_FILE = "run_summary.json"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        spec.input("model", valid_type=MaceModelData, help="MACE model for relax.")
        spec.input("structure", valid_type=StructureData, help="Initial structure.")
        spec.input(
            "cell_filter",
            valid_type=Str,
            required=False,
            default=lambda: Str(DEFAULT_CELL_FILTER),
            help="Cell filter name (frechet).",
        )
        spec.input(
            "optimizer",
            valid_type=Str,
            required=False,
            default=lambda: Str(DEFAULT_OPTIMIZER),
            help="ASE optimizer name (lbfgs).",
        )
        spec.input(
            "optimizer_kwargs",
            valid_type=Dict,
            required=False,
            default=lambda: Dict(dict(DEFAULT_OPTIMIZER_KWARGS)),
            help="ASE optimizer constructor kwargs.",
        )
        spec.input(
            "fmax",
            valid_type=Float,
            required=False,
            default=lambda: Float(DEFAULT_FMAX),
            help="Force/residual threshold (eV/Angstrom).",
        )
        spec.input(
            "max_steps",
            valid_type=Int,
            required=False,
            default=lambda: Int(DEFAULT_MAX_STEPS),
            help="Maximum number of optimizer steps.",
        )
        spec.input(
            "positions",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(DEFAULT_POSITIONS),
            help="Relax ionic positions.",
        )
        spec.input(
            "cell_lengths",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(DEFAULT_CELL_LENGTHS),
            help="Relax cell lengths.",
        )
        spec.input(
            "cell_shape",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(DEFAULT_CELL_SHAPE),
            help="Relax cell shape.",
        )
        spec.input(
            "hydrostatic_strain",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(DEFAULT_HYDROSTATIC_STRAIN),
            help="Restrict the cell filter to hydrostatic strain.",
        )
        spec.input(
            "constant_volume",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(DEFAULT_CONSTANT_VOLUME),
            help="Keep the cell volume fixed.",
        )
        spec.input(
            "scalar_pressure",
            valid_type=Float,
            required=False,
            default=lambda: Float(DEFAULT_SCALAR_PRESSURE),
            help="Target scalar pressure for the cell filter (eV/Angstrom^3).",
        )
        spec.input("device", valid_type=Str, required=False, default=lambda: Str("cpu"))
        spec.input(
            "default_dtype",
            valid_type=Str,
            required=False,
            default=lambda: Str("float64"),
        )
        spec.input("head", valid_type=Str, required=False, help="Model head name.")
        spec.input(
            "trajectory_interval",
            valid_type=Int,
            required=False,
            default=lambda: Int(0),
            help="Write a trajectory frame every N steps; 0 disables it.",
        )

        spec.inputs["metadata"]["options"]["parser_name"].default = "mace.relax_parser"
        spec.inputs["metadata"]["options"]["output_filename"].default = "mace-stdout.txt"
        spec.inputs.validator = compose_validators(
            spec.inputs.validator, validate_relax_inputs
        )

        spec.output("final_structure", valid_type=StructureData)
        spec.output("results", valid_type=Dict)
        spec.output("trajectory", valid_type=TrajectoryData, required=False)
        spec.output("final_structure_file", valid_type=SinglefileData)
        spec.output("summary_file", valid_type=SinglefileData)
        spec.output("trajectory_file", valid_type=SinglefileData, required=False)

        spec.exit_code(
            310,
            "ERROR_MODEL_LOAD_FAILED",
            message="Failed to load the MACE model on the compute node.",
        )
        spec.exit_code(
            320,
            "ERROR_RELAX_SETUP_FAILED",
            message="Failed to construct the ASE filter or optimizer.",
        )
        spec.exit_code(
            330,
            "ERROR_RELAX_FAILED",
            message="Relax failed during optimization.",
        )
        spec.exit_code(
            340,
            "ERROR_RELAX_NOT_CONVERGED",
            message="The relax did not converge within max_steps.",
        )
        spec.exit_code(
            350,
            "ERROR_MISSING_OUTPUT",
            message="A required output file is missing.",
        )
        spec.exit_code(
            360,
            "ERROR_PARSING_OUTPUT",
            message="Failed to parse output files.",
        )

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build protocol, and return CalcInfo."""
        with self.inputs.model.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, self.MODEL_FILE)

        atoms = self.inputs.structure.get_ase()
        with tempfile.NamedTemporaryFile(suffix=".extxyz", mode="w") as handle:
            write(handle.name, atoms, format="extxyz")
            with open(handle.name, "rb") as raw:
                folder.create_file_from_filelike(raw, self.STRUCTURE_FILE)

        calculator: dict[str, Any] = {
            "device": self.inputs.device.value,
            "default_dtype": self.inputs.default_dtype.value,
            "head": self.inputs.head.value if "head" in self.inputs else None,
        }
        interval = int(self.inputs.trajectory_interval.value)
        protocol = build_protocol(
            cell_filter=str(self.inputs.cell_filter.value),
            optimizer=str(self.inputs.optimizer.value),
            optimizer_kwargs=self.inputs.optimizer_kwargs.get_dict(),
            fmax=float(self.inputs.fmax.value),
            max_steps=int(self.inputs.max_steps.value),
            positions=bool(self.inputs.positions.value),
            cell_lengths=bool(self.inputs.cell_lengths.value),
            cell_shape=bool(self.inputs.cell_shape.value),
            hydrostatic_strain=bool(self.inputs.hydrostatic_strain.value),
            constant_volume=bool(self.inputs.constant_volume.value),
            scalar_pressure=float(self.inputs.scalar_pressure.value),
            calculator=calculator,
            output={"trajectory_interval": interval},
            model_uuid=str(self.inputs.model.uuid),
        )
        error = validate_protocol(protocol)
        if error is not None:
            raise ValueError(f"Invalid protocol: {error}")

        folder.create_file_from_filelike(
            io.BytesIO(json.dumps(protocol, sort_keys=True).encode("utf-8")),
            self.PROTOCOL_FILE,
        )

        protocol_src = Path(__file__).resolve().parent.parent / "relax_protocol.py"
        with open(protocol_src, "rb") as handle:
            folder.create_file_from_filelike(handle, self.PROTOCOL_MODULE)

        runner_src = Path(__file__).resolve().parent.parent / "utils" / "run_relax.py"
        with open(runner_src, "rb") as handle:
            folder.create_file_from_filelike(handle, self.RUNNER_SCRIPT)

        cmdline = [
            self.RUNNER_SCRIPT,
            "--protocol",
            self.PROTOCOL_FILE,
            "--model",
            self.MODEL_FILE,
            "--structure",
            self.STRUCTURE_FILE,
        ]
        retrieve_list = [self.FINAL_STRUCTURE_FILE, self.SUMMARY_FILE]
        if interval > 0:
            retrieve_list.append(self.TRAJECTORY_FILE)

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.cmdline_params = cmdline
        codeinfo.stdout_name = self.inputs.metadata.options.output_filename
        codeinfo.withmpi = self.inputs.metadata.options.get("withmpi", False)

        calcinfo = datastructures.CalcInfo()
        calcinfo.codes_info = [codeinfo]
        calcinfo.retrieve_list = list(retrieve_list)
        calcinfo.retrieve_list.append(self.inputs.metadata.options.output_filename)
        return calcinfo
