"""LammpsExportCalculation: wrap ``mace_create_lammps_model`` as an AiiDA CalcJob."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Dict, SinglefileData, Str

from aiida_mace.calculations.base import MaceCalcJob
from aiida_mace.commands import build_command
from aiida_mace.data.model import MaceModelData
from aiida_mace.registry import get_command_spec


RESERVED_EXPORT_PARAMETERS = frozenset({"model_path", "head", "dtype", "format"})


def resolve_export_head(model: MaceModelData, requested: str | None) -> str:
    """Resolve the export head from model metadata and an optional request.

    * If *requested* is given, return it (validated against known heads).
    * If exactly one head is known, infer it.
    * Otherwise require an explicit head.
    """
    heads = model.heads
    if requested is not None:
        if heads is not None and requested not in heads:
            raise ValueError(
                f"head {requested!r} is not in available heads: {', '.join(heads)}"
            )
        return requested
    if heads is not None and len(heads) == 1:
        return heads[0]
    raise ValueError(
        "LAMMPS export requires an explicit head for multihead or unknown models"
    )


def validate_export_backend(model: MaceModelData, output_format: str) -> None:
    """Reject MLIAP export when the model already targets cueq."""
    if output_format == "mliap" and model.target_backend == "cueq":
        raise ValueError(
            "MLIAP export cannot convert a model that already targets the cueq backend"
        )


def validate_export_parameters(parameters: Mapping[str, Any]) -> None:
    """Reject reserved parameters that collide with typed ports."""
    reserved = sorted(set(parameters) & RESERVED_EXPORT_PARAMETERS)
    if reserved:
        raise ValueError(
            f"reserved export parameters cannot be overridden: {', '.join(reserved)}"
        )


class LammpsExportCalculation(MaceCalcJob):
    """CalcJob wrapping ``mace_create_lammps_model`` for LAMMPS export."""

    command_name = "mace_create_lammps_model"
    MODEL_FILE = "model.model"
    LIBTORCH_FILE = "model.model-lammps.pt"
    MLIAP_FILE = "model.model-mliap_lammps.pt"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)
        spec.inputs.pop("config")
        spec.input("model", valid_type=MaceModelData)
        spec.input("format", valid_type=Str, default=lambda: Str("libtorch"))
        spec.input("dtype", valid_type=Str, default=lambda: Str("float64"))
        spec.input("head", valid_type=Str, required=False)
        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.lammps_export_parser"
        )
        spec.output("lammps_model", valid_type=SinglefileData)
        spec.output("export_metadata", valid_type=Dict)
        spec.exit_code(
            310,
            "ERROR_MISSING_LAMMPS_MODEL",
            message="The expected LAMMPS model artifact is missing.",
        )

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        # Stage the input model.
        with self.inputs.model.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, self.MODEL_FILE)

        # Resolve the head.
        requested_head = (
            self.inputs.head.value if "head" in self.inputs else None
        )
        resolved_head = resolve_export_head(self.inputs.model, requested_head)

        # Validate backend guard.
        output_format = self.inputs.format.value
        validate_export_backend(self.inputs.model, output_format)

        # Reject reserved parameters and merge the rest into the command.
        raw_parameters = (
            self.inputs.parameters.get_dict()
            if "parameters" in self.inputs
            else {}
        )
        validate_export_parameters(raw_parameters)

        # Build the command — merge typed controls with validated long-tail parameters
        # so build_command rejects any unknown key.
        parameters = {
            "head": resolved_head,
            "dtype": self.inputs.dtype.value,
            "format": output_format,
        }
        for key, value in raw_parameters.items():
            if key not in RESERVED_EXPORT_PARAMETERS:
                parameters[key] = value
        command = build_command(
            get_command_spec(self.command_name),
            positional={"model_path": self.MODEL_FILE},
            parameters=parameters,
        )[1:]

        # Determine the exact expected artifact.
        expected = (
            self.MLIAP_FILE
            if output_format == "mliap"
            else self.LIBTORCH_FILE
        )

        return self._make_calcinfo(command, [expected])
