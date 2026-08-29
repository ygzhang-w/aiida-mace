"""ModelConvertCalculation: wrap MACE conversion commands as an AiiDA CalcJob."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Bool, Dict, List, Str

from aiida_mace.calculations.base import MaceCalcJob, compose_validators
from aiida_mace.commands import build_command
from aiida_mace.data.model import MaceModelData
from aiida_mace.registry import get_command_spec


OPERATION_COMMANDS = {
    "device": "mace_convert_device",
    "head": "mace_select_head",
    "e3nn_to_cueq": "mace_e3nn_cueq",
    "cueq_to_e3nn": "mace_cueq_to_e3nn",
}
RESERVED_PARAMETERS = frozenset(
    {
        "model_file",
        "input_model",
        "output_file",
        "output_model",
        "return_model",
        "target_device",
        "head_name",
        "list_heads",
        "device",
    }
)


def _node_value(inputs: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if key not in inputs:
        return default
    return getattr(inputs[key], "value", inputs[key])


def validate_model_convert_inputs(
    inputs: Mapping[str, Any], _ctx: Any = None
) -> str | None:
    operation = _node_value(inputs, "operation")
    if operation not in OPERATION_COMMANDS:
        return f"unsupported conversion operation: {operation}"

    list_heads = bool(_node_value(inputs, "list_heads", False))
    has_head = "head_name" in inputs
    if has_head and list_heads:
        return "head_name and list_heads=True are mutually exclusive"
    if operation == "head" and not has_head and not list_heads:
        return "operation=head requires head_name or list_heads=True"
    if operation == "device" and "target_device" not in inputs:
        return "operation=device requires target_device"

    allowed_controls = {
        "device": {"target_device"},
        "head": {"head_name", "list_heads", "target_device"},
        "e3nn_to_cueq": {"device"},
        "cueq_to_e3nn": {"device"},
    }[operation]
    supplied_controls = {
        key
        for key in ("target_device", "head_name", "device")
        if key in inputs
    }
    if list_heads:
        supplied_controls.add("list_heads")
    unexpected = sorted(supplied_controls - allowed_controls)
    if unexpected:
        return f"inputs not valid for operation={operation}: {', '.join(unexpected)}"

    parameters = inputs.get("parameters")
    raw_parameters = parameters.get_dict() if parameters is not None else {}
    reserved = sorted(set(raw_parameters) & RESERVED_PARAMETERS)
    if reserved:
        return f"reserved parameters cannot be overridden: {', '.join(reserved)}"
    return None


class ModelConvertCalculation(MaceCalcJob):
    """CalcJob wrapping MACE model conversion commands."""

    INPUT_MODEL = "input.model"
    DIRECT_OUTPUT = "converted.model"
    BACKEND_OUTPUT = "input.converted.model"
    METADATA_FILE = "model_metadata.json"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)
        inherited_validator = spec.inputs.validator
        spec.inputs.pop("config")
        spec.input("model", valid_type=MaceModelData)
        spec.input("operation", valid_type=Str)
        spec.input("target_device", valid_type=Str, required=False)
        spec.input("head_name", valid_type=Str, required=False)
        spec.input("list_heads", valid_type=Bool, required=False)
        spec.input("device", valid_type=Str, required=False)
        spec.inputs.validator = compose_validators(inherited_validator, validate_model_convert_inputs)
        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.model_convert_parser"
        )
        spec.output("converted_model", valid_type=MaceModelData, required=False)
        spec.output("model_metadata", valid_type=Dict, required=False)
        spec.output("heads", valid_type=List, required=False)
        spec.exit_code(310, "ERROR_MISSING_CONVERTED_MODEL", message="Converted model is missing.")
        spec.exit_code(320, "ERROR_MISSING_MODEL_METADATA", message="Model metadata is missing.")
        spec.exit_code(330, "ERROR_INVALID_MODEL_METADATA", message="Model metadata is invalid.")
        spec.exit_code(340, "ERROR_MISSING_HEAD_LISTING", message="Head-list stdout is missing.")
        spec.exit_code(350, "ERROR_PARSING_HEAD_LISTING", message="Head-list stdout is invalid.")

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        with self.inputs.model.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, self.INPUT_MODEL)

        operation = self.inputs.operation.value
        command_name = OPERATION_COMMANDS[operation]
        positional_name = (
            "input_model"
            if operation in {"e3nn_to_cueq", "cueq_to_e3nn"}
            else "model_file"
        )
        parameters = (
            dict(self.inputs.parameters.get_dict())
            if "parameters" in self.inputs
            else {}
        )

        if operation == "device":
            parameters.update(
                target_device=self.inputs.target_device.value,
                output_file=self.DIRECT_OUTPUT,
            )
            output_file = self.DIRECT_OUTPUT
        elif operation == "head":
            if "list_heads" in self.inputs and self.inputs.list_heads.value:
                parameters["list_heads"] = True
                output_file = None
            else:
                parameters.update(
                    head_name=self.inputs.head_name.value,
                    output_file=self.DIRECT_OUTPUT,
                )
                if "target_device" in self.inputs:
                    parameters["target_device"] = self.inputs.target_device.value
                output_file = self.DIRECT_OUTPUT
        else:
            parameters.update(
                output_model=self.DIRECT_OUTPUT,
                device=self.inputs.device.value if "device" in self.inputs else "cpu",
                return_model=True,
            )
            output_file = self.BACKEND_OUTPUT

        command = build_command(
            get_command_spec(command_name),
            positional={positional_name: self.INPUT_MODEL},
            parameters=parameters,
        )[1:]
        if output_file is None:
            return self._make_calcinfo(command, [])

        script_path = Path(__file__).resolve().parent.parent / "utils" / "extract_metadata.py"
        with script_path.open("rb") as handle:
            folder.create_file_from_filelike(handle, "extract_metadata.py")
        append_text = (
            f"python extract_metadata.py --model {output_file} "
            f"--output {self.METADATA_FILE}\n"
        )
        return self._make_calcinfo(
            command,
            [output_file, self.METADATA_FILE],
            append_text=append_text,
        )
