"""MaceMdCalculation: general MACE molecular dynamics as an AiiDA CalcJob."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJob, CalcJobProcessSpec
from aiida.orm import ArrayData, Bool, Dict, Float, Int, SinglefileData, Str, StructureData, TrajectoryData

from aiida_mace.calculations.base import compose_validators
from aiida_mace.data.model import MaceModelData
from aiida_mace.md_protocol import (
    INTEGRATORS,
    build_protocol,
    validate_protocol,
)


def validate_md_inputs(inputs: dict[str, Any], _ctx: Any = None) -> str | None:
    """Cross-input validator for MaceMdCalculation."""
    has_structure = "structure" in inputs
    has_initial_state = "initial_state" in inputs
    if not has_structure and not has_initial_state:
        return "exactly one of 'structure' or 'initial_state' is required"
    if has_structure and has_initial_state:
        return "provide 'structure' or 'initial_state', not both"

    integrator = inputs.get("integrator")
    if integrator is not None and integrator.value not in INTEGRATORS:
        return f"unknown integrator: {integrator.value}"

    if integrator is not None:
        entry = INTEGRATORS[integrator.value]

        temp = inputs.get("temperature_K")
        if entry.requires_temperature and (temp is None or temp.value <= 0):
            return "temperature_K is required and must be positive for this integrator"
        if not entry.requires_temperature and temp is not None:
            return "temperature_K is forbidden for NVE integrators"

        pressure = inputs.get("pressure_GPa")
        if entry.requires_pressure:
            if pressure is None:
                return "pressure_GPa is required for NPT integrators"
            # NPT requires fully periodic structure
            if has_structure:
                struct = inputs["structure"]
                if not all(struct.pbc):
                    return "NPT requires a fully periodic structure"
        if not entry.requires_pressure and pressure is not None:
            return "pressure_GPa is forbidden for non-NPT integrators"

    # MPI rejection
    options = inputs.get("metadata", {}).get("options", {})
    if options.get("withmpi", False):
        return "withmpi=True is not supported: the runner is a single Python process"

    return None


class MaceMdCalculation(CalcJob):
    """CalcJob for general MACE molecular dynamics.

    Stages a versioned protocol, the MACE model, initial atomic state,
    and a runner helper that combines ``MACECalculator`` with ASE dynamics.
    """

    MODEL_FILE = "model.model"
    INITIAL_FILE = "initial.extxyz"
    PROTOCOL_FILE = "md_protocol.json"
    PROTOCOL_MODULE = "md_protocol.py"
    RUNNER_SCRIPT = "run_mace_md.py"

    TRAJECTORY_FILE = "trajectory.extxyz"
    STATISTICS_FILE = "statistics.jsonl"
    FINAL_STATE_FILE = "final_state.extxyz"
    SUMMARY_FILE = "run_summary.json"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        # Required — code port is inherited from CalcJob
        spec.input("model", valid_type=MaceModelData, help="MACE model for MD.")
        spec.input("integrator", valid_type=Str, help="Registry integrator key.")
        spec.input("steps", valid_type=Int, help="Number of integration steps.")
        spec.input("timestep_fs", valid_type=Float, help="Timestep in femtoseconds.")
        spec.input("integrator_parameters", valid_type=Dict, help="Integrator-specific parameters.")

        # Exactly one of structure or initial_state
        spec.input("structure", valid_type=StructureData, required=False, help="Initial structure for a fresh run.")
        spec.input("initial_state", valid_type=TrajectoryData, required=False, help="Warm-start trajectory state.")

        # Thermodynamic
        spec.input("temperature_K", valid_type=Float, required=False, help="Target temperature in Kelvin.")
        spec.input("pressure_GPa", valid_type=Float, required=False, help="Target pressure in GPa.")

        # Initial-state controls
        spec.input("initial_state_index", valid_type=Int, required=False, default=lambda: Int(-1))
        spec.input("initial_temperature_K", valid_type=Float, required=False, help="Initial Maxwell-Boltzmann temperature.")
        spec.input("seed", valid_type=Int, required=False, default=lambda: Int(0))
        spec.input("remove_translation", valid_type=Bool, required=False, default=lambda: Bool(True))
        spec.input("remove_rotation", valid_type=Bool, required=False, default=lambda: Bool(False))

        # Calculator
        spec.input("device", valid_type=Str, required=False, default=lambda: Str("cpu"))
        spec.input("default_dtype", valid_type=Str, required=False, default=lambda: Str("float64"))
        spec.input("head", valid_type=Str, required=False, help="Model head name.")

        # Output control
        spec.input("trajectory_interval", valid_type=Int, required=False, default=lambda: Int(100))
        spec.input("statistics_interval", valid_type=Int, required=False, default=lambda: Int(100))

        spec.inputs["metadata"]["options"]["parser_name"].default = "mace.md_parser"
        spec.inputs["metadata"]["options"]["output_filename"].default = "mace-stdout.txt"
        spec.inputs.validator = compose_validators(spec.inputs.validator, validate_md_inputs)

        # Outputs
        spec.output("trajectory", valid_type=TrajectoryData)
        spec.output("statistics", valid_type=ArrayData)
        spec.output("final_structure", valid_type=StructureData)
        spec.output("final_state", valid_type=TrajectoryData)
        spec.output("results", valid_type=Dict)
        spec.output("trajectory_file", valid_type=SinglefileData)
        spec.output("statistics_file", valid_type=SinglefileData)
        spec.output("final_state_file", valid_type=SinglefileData)
        spec.output("summary_file", valid_type=SinglefileData)

        # Exit codes
        spec.exit_code(310, "ERROR_MODEL_LOAD_FAILED", message="Failed to load the MACE model on the compute node.")
        spec.exit_code(320, "ERROR_INTEGRATOR_SETUP_FAILED", message="Failed to construct the ASE dynamics object.")
        spec.exit_code(330, "ERROR_DYNAMICS_FAILED", message="Dynamics failed during integration.")
        spec.exit_code(340, "ERROR_INCOMPLETE_RUN", message="Run completed fewer steps than requested.")
        spec.exit_code(350, "ERROR_MISSING_OUTPUT", message="A required output file is missing.")
        spec.exit_code(360, "ERROR_PARSING_OUTPUT", message="Failed to parse output files.")

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build protocol, and return CalcInfo."""
        # --- Stage model ---
        with self.inputs.model.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, self.MODEL_FILE)

        # --- Stage initial state ---
        if "structure" in self.inputs:
            atoms = self.inputs.structure.get_ase()
            from ase.io import write

            with tempfile.NamedTemporaryFile(suffix=".extxyz", mode="w") as f:
                write(f.name, atoms, format="extxyz")
                with open(f.name, "rb") as fh:
                    folder.create_file_from_filelike(fh, self.INITIAL_FILE)
            mode = "fresh"
        else:
            # Warm start: extract frame from TrajectoryData
            idx = self.inputs.initial_state_index.value
            traj = self.inputs.initial_state
            n_atoms = len(traj.get_step_structure(idx).get_ase())

            # Validate velocities: must have shape (1, N, 3) and all finite
            try:
                all_velocities = traj.get_array("velocities")
            except (KeyError, AttributeError):
                raise ValueError(
                    "initial_state TrajectoryData must have a 'velocities' array for warm-start"
                )
            if all_velocities.ndim != 3 or all_velocities.shape[1:] != (n_atoms, 3):
                raise ValueError(
                    f"initial_state velocities must have shape (frames, {n_atoms}, 3), "
                    f"got {all_velocities.shape}"
                )
            velocities = all_velocities[idx]
            import ase.units
            velocities = velocities / ase.units.fs
            if not np.all(np.isfinite(velocities)):
                raise ValueError(
                    "initial_state velocities must be all finite (no NaN or Inf)"
                )
            if np.all(velocities == 0):
                raise ValueError(
                    "initial_state velocities are all zeros — warm-start requires real velocities"
                )

            # Use ASE to write the selected frame
            atoms = traj.get_step_structure(idx).get_ase()
            atoms.set_velocities(velocities)
            from ase.io import write

            with tempfile.NamedTemporaryFile(suffix=".extxyz", mode="w") as f:
                write(f.name, atoms, format="extxyz")
                with open(f.name, "rb") as fh:
                    folder.create_file_from_filelike(fh, self.INITIAL_FILE)
            mode = "warm_start"

        # --- Build protocol ---
        integrator = self.inputs.integrator.value
        entry = INTEGRATORS[integrator]

        temp = self.inputs.temperature_K.value if "temperature_K" in self.inputs else None
        pressure = self.inputs.pressure_GPa.value if "pressure_GPa" in self.inputs else None

        # Initial temperature
        if "initial_temperature_K" in self.inputs:
            init_temp = self.inputs.initial_temperature_K.value
        elif mode == "fresh":
            if not entry.requires_temperature:
                raise ValueError(
                    "initial_temperature_K is required for fresh NVE runs"
                )
            init_temp = temp
        else:
            init_temp = 0.0  # not used for warm start

        initialization = {
            "mode": mode,
            "initial_temperature_K": init_temp,
            "seed": self.inputs.seed.value,
            "remove_translation": self.inputs.remove_translation.value,
            "remove_rotation": self.inputs.remove_rotation.value,
        }

        if mode == "warm_start":
            initialization["continuation"] = {
                "source": str(self.inputs.initial_state.uuid),
                "index": idx,
            }

        calc_config: dict[str, Any] = {
            "device": self.inputs.device.value,
            "default_dtype": self.inputs.default_dtype.value,
        }
        if "head" in self.inputs:
            calc_config["head"] = self.inputs.head.value
        else:
            calc_config["head"] = None

        output_config = {
            "trajectory_interval": self.inputs.trajectory_interval.value,
            "statistics_interval": self.inputs.statistics_interval.value,
        }

        protocol = build_protocol(
            integrator=integrator,
            steps=self.inputs.steps.value,
            timestep_fs=self.inputs.timestep_fs.value,
            integrator_parameters=self.inputs.integrator_parameters.get_dict(),
            temperature_K=temp,
            pressure_GPa=pressure,
            initialization=initialization,
            calculator=calc_config,
            output=output_config,
            model_uuid=str(self.inputs.model.uuid),
        )

        # Validate before staging
        error = validate_protocol(protocol)
        if error is not None:
            raise ValueError(f"Invalid protocol: {error}")

        # --- Stage protocol JSON ---
        folder.create_file_from_filelike(
            io.BytesIO(json.dumps(protocol, sort_keys=True).encode("utf-8")),
            self.PROTOCOL_FILE,
        )

        # --- Stage helper scripts ---
        # md_protocol.py from package root
        protocol_src = (
            Path(__file__).resolve().parent.parent / "md_protocol.py"
        )
        with open(protocol_src, "rb") as handle:
            folder.create_file_from_filelike(handle, self.PROTOCOL_MODULE)

        # run_md.py staged as run_mace_md.py
        runner_src = (
            Path(__file__).resolve().parent.parent / "utils" / "run_md.py"
        )
        with open(runner_src, "rb") as handle:
            folder.create_file_from_filelike(handle, self.RUNNER_SCRIPT)

        # --- Build CalcInfo ---
        cmdline = [
            self.RUNNER_SCRIPT,
            "--protocol", self.PROTOCOL_FILE,
            "--model", self.MODEL_FILE,
            "--initial", self.INITIAL_FILE,
        ]
        retrieve_list = [
            self.TRAJECTORY_FILE,
            self.STATISTICS_FILE,
            self.FINAL_STATE_FILE,
            self.SUMMARY_FILE,
        ]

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
