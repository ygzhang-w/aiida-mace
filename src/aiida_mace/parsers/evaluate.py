"""Parser for EvaluateCalculation."""

from __future__ import annotations

import json
import tempfile

from aiida.engine import ExitCode
from aiida.orm import Dict
import numpy as np
from ase.io import read

from aiida_mace.parsers.base import MaceParser

INFO_PREFIX = "MACE_"


class EvalParser(MaceParser):
    """Parser for ``EvaluateCalculation``.

    Structures the extxyz output into ``SinglefileData`` and a scalar
    ``results_dict: Dict``. Reads ``model_metadata.json`` if present.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        retrieved_files = self._get_retrieved_files()

        if "output.extxyz" not in retrieved_files:
            self.logger.error("output.extxyz not found in retrieved files")
            return self.exit_codes.ERROR_MISSING_OUTPUT

        # Store extxyz output
        self._store_singlefile("output.extxyz", "extxyz_output")

        # Parse extxyz with ASE (requires file path due to ASE format detection)
        try:
            content = self.retrieved.get_object_content("output.extxyz", mode="rb")
            with tempfile.NamedTemporaryFile(
                suffix=".extxyz", delete=True
            ) as tmp:
                tmp.write(content)
                tmp.flush()
                atoms_list = read(tmp.name, index=":")
        except Exception as exc:
            self.logger.error("Failed to parse extxyz: %s", exc)
            return self.exit_codes.ERROR_PARSING_OUTPUT

        # Extract scalar results
        results: dict[str, object] = {
            "num_configs": len(atoms_list),
            "energies": [
                float(atoms.info.get(INFO_PREFIX + "energy", 0.0))
                for atoms in atoms_list
            ],
            "has_descriptors": any(
                (INFO_PREFIX + "descriptors") in atoms.info
                or (INFO_PREFIX + "descriptors") in atoms.arrays
                for atoms in atoms_list
            ),
            "has_bec": any(
                (INFO_PREFIX + "BEC") in atoms.arrays for atoms in atoms_list
            ),
            "has_node_energies": any(
                (INFO_PREFIX + "node_energies") in atoms.arrays
                for atoms in atoms_list
            ),
            "has_contributions": any(
                (INFO_PREFIX + "BO_contributions") in atoms.info
                for atoms in atoms_list
            ),
            "info_prefix": INFO_PREFIX,
        }

        has_stress = any(
            (INFO_PREFIX + "stress") in atoms.info for atoms in atoms_list
        )
        if has_stress:
            results["stress"] = [
                _to_list(atoms.info[INFO_PREFIX + "stress"])
                for atoms in atoms_list
            ]

        self.out("results_dict", Dict(results))

        # Read model metadata if present
        if "model_metadata.json" in retrieved_files:
            metadata_content = self.retrieved.get_object_content(
                "model_metadata.json"
            )
            if metadata_content:
                try:
                    self.out("model_metadata", Dict(json.loads(metadata_content)))
                except json.JSONDecodeError as exc:
                    self.logger.warning(
                        "Failed to parse model_metadata.json: %s", exc
                    )
            else:
                self.logger.warning("model_metadata.json is empty")
        else:
            self.logger.warning(
                "model_metadata.json not found in retrieved files"
            )

        return ExitCode(0)


def _to_list(value: object) -> list:
    """Convert a numpy array or scalar to a JSON-serializable list."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [v.tolist() if isinstance(v, np.ndarray) else v for v in value]
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [float(value)]
    return list(value)  # type: ignore[arg-type]
