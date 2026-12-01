"""MaceNebCalculation: ASE CI-NEB as a single AiiDA CalcJob."""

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
from aiida.orm import Bool, Dict, Float, Int, List, SinglefileData, Str, StructureData, TrajectoryData
from ase.io import write

from aiida_mace.calculations.base import compose_validators
from aiida_mace.data.model import MaceModelData
from aiida_mace.neb_protocol import (
    ALLOWED_INTERPOLATE,
    ALLOWED_METHODS,
    ALLOWED_OPTIMIZERS,
    DEFAULT_FMAX,
    DEFAULT_INTERPOLATE,
    DEFAULT_K,
    DEFAULT_MAX_STEPS,
    DEFAULT_METHOD,
    DEFAULT_OPTIMIZER,
    FORBIDDEN_OPTIMIZER_KWARGS,
    build_protocol,
    parse_intermediate_labels,
    validate_image_geometry,
    validate_protocol,
)


def _ase_from_structure(structure: StructureData):
    return structure.get_ase()


def validate_neb_inputs(inputs: dict[str, Any], _ctx: Any = None) -> str | None:
    """Cross-input validator for MaceNebCalculation and MaceNebWorkChain."""
    options = inputs.get("metadata", {}).get("options", {})
    if options.get("withmpi", False):
        return "withmpi=True is not supported: the runner is a single Python process"

    intermediates = inputs.get("intermediates") or {}
    has_intermediates = bool(intermediates)
    has_n_images = "n_images" in inputs
    if not has_intermediates and not has_n_images:
        return "either intermediates or n_images is required"
    if not has_intermediates:
        n_images = inputs["n_images"].value
        if isinstance(n_images, bool) or not isinstance(n_images, int) or n_images < 1:
            return "n_images must be a positive integer"

    initial = inputs.get("initial")
    final = inputs.get("final")
    if initial is None or final is None:
        return None

    initial_atoms = _ase_from_structure(initial)
    error = validate_image_geometry(initial_atoms, _ase_from_structure(final), "final")
    if error is not None:
        return error

    if has_intermediates:
        try:
            parsed = parse_intermediate_labels(list(intermediates))
        except ValueError as exc:
            return str(exc)
        if not parsed:
            return "intermediates must contain at least one image"
        for _, label in parsed:
            error = validate_image_geometry(
                initial_atoms,
                _ase_from_structure(intermediates[label]),
                label,
            )
            if error is not None:
                return error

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

    spring = inputs.get("k")
    if spring is not None:
        value = spring.value
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            return "k must be a positive finite number"

    method = inputs.get("method")
    if method is not None and method.value not in ALLOWED_METHODS:
        return f"method must be one of {sorted(ALLOWED_METHODS)}"

    optimizer = inputs.get("optimizer")
    if optimizer is not None and optimizer.value not in ALLOWED_OPTIMIZERS:
        return f"optimizer must be one of {sorted(ALLOWED_OPTIMIZERS)}"

    interpolate = inputs.get("interpolate")
    if interpolate is not None and interpolate.value not in ALLOWED_INTERPOLATE:
        return f"interpolate must be one of {sorted(ALLOWED_INTERPOLATE)}"

    history_interval = inputs.get("history_interval")
    if history_interval is not None:
        value = history_interval.value
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return "history_interval must be a positive integer"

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


class MaceNebCalculation(CalcJob):
    """CalcJob for a complete ASE CI-NEB run with a MACE calculator.

    Stages a versioned protocol, the MACE model, the full or endpoint-only
    path, and a runner that combines ``MACECalculator`` with ASE ``NEB``.
    """

    MODEL_FILE = "model.model"
    PATH_FILE = "path.extxyz"
    PROTOCOL_FILE = "neb_protocol.json"
    PROTOCOL_MODULE = "neb_protocol.py"
    RUNNER_SCRIPT = "run_mace_neb.py"

    INITIAL_PATH_FILE = "initial_path.extxyz"
    FINAL_PATH_FILE = "final_path.extxyz"
    HISTORY_FILE = "history.jsonl"
    SUMMARY_FILE = "run_summary.json"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        spec.input("model", valid_type=MaceModelData, help="MACE model for NEB.")
        spec.input("initial", valid_type=StructureData, help="Fixed initial endpoint.")
        spec.input("final", valid_type=StructureData, help="Fixed final endpoint.")
        spec.input_namespace(
            "intermediates",
            valid_type=StructureData,
            dynamic=True,
            required=False,
            help="Optional pre-built intermediate images, sorted by numeric label.",
        )
        spec.input(
            "n_images",
            valid_type=Int,
            required=False,
            help="Number of intermediate images when intermediates are absent.",
        )
        spec.input(
            "fmax",
            valid_type=Float,
            required=False,
            default=lambda: Float(DEFAULT_FMAX),
            help="NEB residual threshold (eV/Angstrom).",
        )
        spec.input(
            "max_steps",
            valid_type=Int,
            required=False,
            default=lambda: Int(DEFAULT_MAX_STEPS),
            help="Maximum number of optimizer steps.",
        )
        spec.input(
            "climb",
            valid_type=Bool,
            required=False,
            default=lambda: Bool(True),
            help="Enable the climbing image.",
        )
        spec.input(
            "method",
            valid_type=Str,
            required=False,
            default=lambda: Str(DEFAULT_METHOD),
            help="NEB tangent method (aseneb or improvedtangent).",
        )
        spec.input(
            "optimizer",
            valid_type=Str,
            required=False,
            default=lambda: Str(DEFAULT_OPTIMIZER),
            help="ASE optimizer name (fire, bfgs or mdmin).",
        )
        spec.input(
            "optimizer_kwargs",
            valid_type=Dict,
            required=False,
            default=lambda: Dict({}),
            help="ASE optimizer constructor kwargs.",
        )
        spec.input(
            "k",
            valid_type=Float,
            required=False,
            default=lambda: Float(DEFAULT_K),
            help="NEB spring constant.",
        )
        spec.input(
            "interpolate",
            valid_type=Str,
            required=False,
            default=lambda: Str(DEFAULT_INTERPOLATE),
            help="Interpolation method when intermediates are absent (linear or idpp).",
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
            "history_interval",
            valid_type=Int,
            required=False,
            default=lambda: Int(1),
            help="Record a history row every N optimizer steps.",
        )

        spec.inputs["metadata"]["options"]["parser_name"].default = "mace.neb_parser"
        spec.inputs["metadata"]["options"]["output_filename"].default = "mace-stdout.txt"
        spec.inputs.validator = compose_validators(spec.inputs.validator, validate_neb_inputs)

        spec.output("trajectory", valid_type=TrajectoryData)
        spec.output_namespace(
            "output_images",
            valid_type=StructureData,
            dynamic=True,
            help="Final path images under canonical labels.",
        )
        spec.output("output_energies", valid_type=List)
        spec.output("output_parameters", valid_type=Dict)
        spec.output("output_history", valid_type=List)
        spec.output("path_file", valid_type=SinglefileData)
        spec.output("history_file", valid_type=SinglefileData)
        spec.output("summary_file", valid_type=SinglefileData)
        spec.output("initial_path_file", valid_type=SinglefileData, required=False)

        spec.exit_code(
            310,
            "ERROR_MODEL_LOAD_FAILED",
            message="Failed to load the MACE model on the compute node.",
        )
        spec.exit_code(
            320,
            "ERROR_NEB_SETUP_FAILED",
            message="Failed to construct the ASE NEB or optimizer.",
        )
        spec.exit_code(
            330,
            "ERROR_NEB_FAILED",
            message="NEB failed during optimization.",
        )
        spec.exit_code(
            340,
            "ERROR_NEB_NOT_CONVERGED",
            message="The NEB did not converge within max_steps.",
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

    def _path_images(self) -> tuple[list, int, str]:
        """Return staged ASE images, intermediate count, and interpolate mode."""
        intermediates = dict(self.inputs.get("intermediates", {}) or {})
        images = [_ase_from_structure(self.inputs.initial)]
        if intermediates:
            parsed = parse_intermediate_labels(list(intermediates))
            for _, label in parsed:
                images.append(_ase_from_structure(intermediates[label]))
            images.append(_ase_from_structure(self.inputs.final))
            return images, len(parsed), "none"
        images.append(_ase_from_structure(self.inputs.final))
        interpolate = (
            self.inputs.interpolate.value
            if "interpolate" in self.inputs
            else DEFAULT_INTERPOLATE
        )
        if interpolate == "none":
            interpolate = DEFAULT_INTERPOLATE
        return images, int(self.inputs.n_images.value), interpolate

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build protocol, and return CalcInfo."""
        with self.inputs.model.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, self.MODEL_FILE)

        images, n_images, interpolate = self._path_images()
        with tempfile.NamedTemporaryFile(suffix=".extxyz", mode="w") as handle:
            write(handle.name, images, format="extxyz")
            with open(handle.name, "rb") as raw:
                folder.create_file_from_filelike(raw, self.PATH_FILE)

        calculator: dict[str, Any] = {
            "device": self.inputs.device.value,
            "default_dtype": self.inputs.default_dtype.value,
            "head": self.inputs.head.value if "head" in self.inputs else None,
        }
        protocol = build_protocol(
            n_images=n_images,
            interpolate=interpolate,
            climb=bool(self.inputs.climb.value),
            method=str(self.inputs.method.value),
            optimizer=str(self.inputs.optimizer.value),
            optimizer_kwargs=self.inputs.optimizer_kwargs.get_dict(),
            fmax=float(self.inputs.fmax.value),
            max_steps=int(self.inputs.max_steps.value),
            k=float(self.inputs.k.value),
            calculator=calculator,
            output={"history_interval": int(self.inputs.history_interval.value)},
            model_uuid=str(self.inputs.model.uuid),
        )
        error = validate_protocol(protocol)
        if error is not None:
            raise ValueError(f"Invalid protocol: {error}")

        folder.create_file_from_filelike(
            io.BytesIO(json.dumps(protocol, sort_keys=True).encode("utf-8")),
            self.PROTOCOL_FILE,
        )

        protocol_src = Path(__file__).resolve().parent.parent / "neb_protocol.py"
        with open(protocol_src, "rb") as handle:
            folder.create_file_from_filelike(handle, self.PROTOCOL_MODULE)

        runner_src = Path(__file__).resolve().parent.parent / "utils" / "run_neb.py"
        with open(runner_src, "rb") as handle:
            folder.create_file_from_filelike(handle, self.RUNNER_SCRIPT)

        cmdline = [
            self.RUNNER_SCRIPT,
            "--protocol",
            self.PROTOCOL_FILE,
            "--model",
            self.MODEL_FILE,
            "--path",
            self.PATH_FILE,
        ]
        retrieve_list = [
            self.INITIAL_PATH_FILE,
            self.FINAL_PATH_FILE,
            self.HISTORY_FILE,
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
