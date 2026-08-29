"""LammpsExportParser: retrieve the exact LAMMPS model artifact and export metadata."""

from __future__ import annotations

from aiida.engine import ExitCode
from aiida.orm import Dict, SinglefileData

from aiida_mace.calculations.lammps_export import resolve_export_head
from aiida_mace.parsers.base import MaceParser


class LammpsExportParser(MaceParser):
    """Parser for ``LammpsExportCalculation``.

    Publishes ``lammps_model`` (SinglefileData) and ``export_metadata`` (Dict).
    Only the exact format-specific artifact is accepted.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        retrieved_files = self._get_retrieved_files()

        # Determine the expected artifact based on requested format.
        output_format = self.node.inputs.format.value
        if output_format == "mliap":
            expected = "model.model-mliap_lammps.pt"
        else:
            expected = "model.model-lammps.pt"

        if expected not in retrieved_files:
            return self.exit_codes.ERROR_MISSING_LAMMPS_MODEL

        # Publish the LAMMPS model artifact.
        model_node = self._store_singlefile(expected, "lammps_model")

        # Build export metadata.
        requested_head = (
            self.node.inputs.head.value
            if "head" in self.node.inputs
            else None
        )
        resolved_head = resolve_export_head(self.node.inputs.model, requested_head)

        metadata = {
            "source_model_uuid": self.node.inputs.model.uuid,
            "source_model_hash": self.node.inputs.model.model_hash,
            "export_node_uuid": self.node.uuid,
            "format": output_format,
            "dtype": self.node.inputs.dtype.value,
            "head": resolved_head,
        }
        if metadata["format"] == "mliap":
            metadata["internal_conversion"] = "e3nn_to_cueq"

        self.out("export_metadata", Dict(metadata))
        return ExitCode(0)
