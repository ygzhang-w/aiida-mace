"""CalcJob for dense per-atom MACE descriptors."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from aiida.common import datastructures
from aiida.engine import CalcJob, CalcJobProcessSpec
from aiida.orm import Bool, Dict, Int, Str, StructureData, TrajectoryData
from ase.io import write
import numpy as np

from aiida_mace.calculations.base import compose_validators
from aiida_mace.data.descriptor import MaceDescriptorData
from aiida_mace.data.model import MaceModelData
from aiida_mace.descriptor_protocol import (
    ATOMIC_NUMBERS_FILE,
    DESCRIPTORS_FILE,
    FRAME_INDICES_FILE,
    SOURCE_STEPIDS_FILE,
    SUMMARY_FILE,
    build_descriptor_protocol,
)
from aiida_mace.utils.model_metadata import validate_declared_mace_model_type


def validate_descriptor_inputs(inputs: dict[str, Any], _ctx: Any = None) -> str | None:
    """Cross-input validator for MaceDescriptorsCalculation."""
    num_layers = inputs.get("num_layers")
    if num_layers is not None and num_layers.value != -1 and num_layers.value <= 0:
        return "num_layers must be -1 or positive"
    dtype = inputs.get("default_dtype")
    if dtype is not None and dtype.value not in {"float32", "float64"}:
        return "default_dtype must be float32 or float64"
    device = inputs.get("device")
    if device is not None and not device.value:
        return "device must be non-empty"
    head = inputs.get("head")
    if head is not None and not head.value:
        return "head must be non-empty"
    configurations = inputs.get("configurations")
    if isinstance(configurations, StructureData) and len(configurations.sites) == 0:
        return "configurations must contain at least one atom"
    if isinstance(configurations, TrajectoryData) and (
        configurations.numsteps == 0 or configurations.numsites == 0
    ):
        return "trajectory must contain at least one frame and one atom"
    model = inputs.get("model")
    if model is not None:
        model_hash = getattr(model, "model_hash", None)
        if (
            not isinstance(model_hash, str)
            or len(model_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in model_hash
            )
        ):
            return "model must carry a SHA-256 model_hash"
        type_error = validate_declared_mace_model_type(
            model, present_message="model.model_type must be MACE when present"
        )
        if type_error is not None:
            return type_error
    options = inputs.get("metadata", {}).get("options", {})
    if options.get("withmpi", False):
        return "withmpi=True is not supported: the runner is one Python process"
    return None


class MaceDescriptorsCalculation(CalcJob):
    """Evaluate ``MACECalculator.get_descriptors`` for fixed-topology frames."""

    MODEL_FILE = "model.model"
    CONFIGURATIONS_FILE = "configurations.extxyz"
    PROTOCOL_FILE = "descriptor_protocol.json"
    PROTOCOL_MODULE = "descriptor_protocol.py"
    RUNNER_SCRIPT = "run_mace_descriptors.py"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)
        spec.input("configurations", valid_type=(StructureData, TrajectoryData))
        spec.input("model", valid_type=MaceModelData)
        spec.input("invariants_only", valid_type=Bool, default=lambda: Bool(True))
        spec.input("num_layers", valid_type=Int, default=lambda: Int(-1))
        spec.input("device", valid_type=Str, default=lambda: Str("cpu"))
        spec.input("default_dtype", valid_type=Str, default=lambda: Str("float64"))
        spec.input("head", valid_type=Str, required=False)
        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.descriptors_parser"
        )
        spec.inputs["metadata"]["options"]["output_filename"].default = (
            "mace-stdout.txt"
        )
        spec.inputs.validator = compose_validators(
            spec.inputs.validator, validate_descriptor_inputs
        )
        spec.output("descriptors_raw", valid_type=MaceDescriptorData)
        spec.output("results", valid_type=Dict)
        spec.exit_code(310, "ERROR_INPUT_READ_FAILED", message="Failed to read or stage the input data on the compute node.")
        spec.exit_code(320, "ERROR_MODEL_LOAD_FAILED", message="Failed to load the MACE model on the compute node.")
        spec.exit_code(330, "ERROR_DESCRIPTOR_FAILED", message="Descriptor evaluation failed on the compute node.")
        spec.exit_code(340, "ERROR_INCOMPLETE_RUN", message="Descriptor run finished but produced incomplete output.")
        spec.exit_code(350, "ERROR_MISSING_OUTPUT", message="A required output file is missing from the retrieved folder.")
        spec.exit_code(360, "ERROR_PARSING_OUTPUT", message="Failed to parse the descriptor output files.")

    def _frames_and_stepids(self):
        source = self.inputs.configurations
        if isinstance(source, StructureData):
            return [source.get_ase()], np.array([0], dtype=np.int64), "structure"
        stepids = np.asarray(source.get_stepids(), dtype=np.int64)
        frames = [source.get_step_structure(index).get_ase() for index in range(len(stepids))]
        return frames, stepids, "trajectory"

    def prepare_for_submission(self, folder) -> datastructures.CalcInfo:
        frames, stepids, source_type = self._frames_and_stepids()
        atomic_numbers = frames[0].get_atomic_numbers()
        with self.inputs.model.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, self.MODEL_FILE)
        payload = io.StringIO()
        write(payload, frames, format="extxyz")
        folder.create_file_from_filelike(
            io.BytesIO(payload.getvalue().encode("utf-8")),
            self.CONFIGURATIONS_FILE,
        )
        protocol = build_descriptor_protocol(
            source_uuid=str(self.inputs.configurations.uuid),
            source_type=source_type,
            source_stepids=stepids.tolist(),
            atomic_numbers=atomic_numbers.tolist(),
            model_uuid=str(self.inputs.model.uuid),
            model_hash=self.inputs.model.model_hash,
            invariants_only=self.inputs.invariants_only.value,
            num_layers=self.inputs.num_layers.value,
            device=self.inputs.device.value,
            default_dtype=self.inputs.default_dtype.value,
            head=self.inputs.head.value if "head" in self.inputs else None,
        )
        folder.create_file_from_filelike(
            io.BytesIO(json.dumps(protocol, sort_keys=True).encode("utf-8")),
            self.PROTOCOL_FILE,
        )
        package_root = Path(__file__).resolve().parent.parent
        for source, target in (
            (package_root / "descriptor_protocol.py", self.PROTOCOL_MODULE),
            (package_root / "utils" / "run_descriptors.py", self.RUNNER_SCRIPT),
        ):
            with source.open("rb") as handle:
                folder.create_file_from_filelike(handle, target)

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.cmdline_params = [
            self.RUNNER_SCRIPT,
            "--protocol",
            self.PROTOCOL_FILE,
            "--model",
            self.MODEL_FILE,
            "--configurations",
            self.CONFIGURATIONS_FILE,
        ]
        codeinfo.stdout_name = self.inputs.metadata.options.output_filename
        codeinfo.withmpi = False
        calcinfo = datastructures.CalcInfo()
        calcinfo.codes_info = [codeinfo]
        calcinfo.retrieve_list = [
            SUMMARY_FILE,
            self.inputs.metadata.options.output_filename,
        ]
        calcinfo.retrieve_temporary_list = [
            DESCRIPTORS_FILE,
            ATOMIC_NUMBERS_FILE,
            FRAME_INDICES_FILE,
            SOURCE_STEPIDS_FILE,
        ]
        return calcinfo
