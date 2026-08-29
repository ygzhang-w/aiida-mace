"""Base CalcJob for MACE commands."""

from __future__ import annotations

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

    Subclasses set ``command_name`` to a registry key and implement
    ``prepare_for_submission`` using the helper methods provided here.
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
        """Build the upstream command argv from merged parameters.

        Returns only the arguments, not the executable name, since AiiDA's
        ``InstalledCode`` passes ``filepath_executable`` separately.
        """
        spec = get_command_spec(self.command_name)
        argv = build_command(spec, parameters=self._merge_parameters(typed))
        return argv[1:]  # strip executable name — filepath_executable handles it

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
        cmdline: list[str],
        retrieve_list: list[str],
        prepend_text: str = "",
        append_text: str = "",
        remote_symlink_list: list | None = None,
    ) -> datastructures.CalcInfo:
        """Construct a CalcInfo with a single CodeInfo entry."""
        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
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
