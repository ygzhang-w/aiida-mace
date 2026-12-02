"""Base CalcJob for MACE commands."""

from __future__ import annotations

import re
from typing import Any

from aiida.common import datastructures
import aiida.common.folders
from aiida.engine import CalcJob, CalcJobProcessSpec
from aiida.orm import Dict, Str

from aiida_mace.commands import build_command
from aiida_mace.data.config import MaceConfigData
from aiida_mace.enums import RetrievePolicy, coerce_enum
from aiida_mace.registry import get_command_spec



def compose_validators(*validators):
    """Chain multiple input validators, returning the first error or None."""
    def _composed(inputs, ctx=None):
        for validator in validators:
            if validator is None:
                continue
            result = validator(inputs, ctx)
            if result is not None:
                return result
        return None
    return _composed


class MaceCalcJob(CalcJob):
    """Base class for MACE CalcJobs.

    Subclasses pass the full upstream command to ``_make_calcinfo``.
    """

    command_name: str = ""
    DEFAULT_OUTPUT_FILE = "mace-stdout.txt"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)
        spec.input(
            "parameters",
            valid_type=Dict,
            required=False,
            help="Long-tail MACE CLI flags passed directly to the command.",
        )
        spec.input(
            "config",
            valid_type=MaceConfigData,
            required=False,
            help="YAML or JSON MACE config file; values override typed ports.",
        )
        spec.input(
            "retrieve_policy",
            valid_type=Str,
            required=False,
            default=lambda: Str("standard"),
            help="Retrieve policy: minimal, standard, or full.",
        )
        spec.inputs["metadata"]["options"]["output_filename"].default = (
            cls.DEFAULT_OUTPUT_FILE
        )

    def _merge_parameters(self, typed: dict[str, Any]) -> dict[str, Any]:
        """Merge config, typed ports, and parameters Dict into one dict.

        Precedence (highest wins): parameters Dict > typed ports > config.
        """
        merged: dict[str, Any] = {}
        if "config" in self.inputs:
            merged.update(self.inputs.config.normalized_dict)
        merged.update(typed)
        if "parameters" in self.inputs:
            merged.update(self.inputs.parameters.get_dict())
        return merged

    def _build_command(self, typed: dict[str, Any]) -> list[str]:
        """Build the full upstream command argv from merged parameters."""
        spec = get_command_spec(self.command_name)
        return build_command(spec, parameters=self._merge_parameters(typed))

    def _apply_retrieve_policy(
        self,
        essential: list,
        standard: list,
        full: list,
    ) -> list:
        """Filter retrieve entries by the ``retrieve_policy`` input.

        Returns the union of the requested tiers:
        - minimal → essential only
        - standard → essential + standard  (default, reproduces prior behaviour)
        - full → essential + standard + full
        """
        policy = coerce_enum(RetrievePolicy, self.inputs.retrieve_policy.value)
        if policy is RetrievePolicy.MINIMAL:
            return list(essential)
        if policy is RetrievePolicy.STANDARD:
            return list(essential) + list(standard)
        # FULL
        return list(essential) + list(standard) + list(full)


    def _make_calcinfo(
        self,
        command: list[str],
        retrieve_list: list[str],
        prepend_text: str = "",
        append_text: str = "",
        remote_symlink_list: list | None = None,
        *,
        keep_legacy_command_arg: bool = False,
    ) -> datastructures.CalcInfo:
        """Resolve arguments for the supplied Code and construct a CalcInfo."""
        code = self.inputs.code
        executable = code.get_executable()
        command_name, *arguments = command
        if executable.name == command_name:
            cmdline = command if keep_legacy_command_arg else arguments
        elif re.fullmatch(r"python(?:3(?:\.[0-9]+)?)?", executable.name):
            module = get_command_spec(command_name).source_module
            if module is None:
                raise ValueError(f"No Python module is registered for {command_name!r}")
            cmdline = ["-m", module, *arguments]
        else:
            raise ValueError(
                f"Code executable {str(executable)!r} must be Python "
                f"(python, python3, or python3.N) or {command_name!r}."
            )

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = code.uuid
        codeinfo.cmdline_params = cmdline
        codeinfo.stdout_name = self.inputs.metadata.options.output_filename
        codeinfo.withmpi = self.inputs.metadata.options.get("withmpi", False)

        calcinfo = datastructures.CalcInfo()
        calcinfo.codes_info = [codeinfo]
        calcinfo.retrieve_list = list(retrieve_list)
        calcinfo.retrieve_list.append(self.inputs.metadata.options.output_filename)
        if prepend_text:
            calcinfo.prepend_text = prepend_text
        if append_text:
            calcinfo.append_text = append_text
        if remote_symlink_list:
            calcinfo.remote_symlink_list = list(remote_symlink_list)
        return calcinfo
