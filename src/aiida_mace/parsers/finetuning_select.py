"""Parser for FineTuningSelectCalculation."""

from __future__ import annotations

import tempfile

from aiida.engine import ExitCode
from aiida.orm import Dict, FolderData
from ase.io import read

from aiida_mace.parsers.base import MaceParser

SELECTED_FILE = "selected.extxyz"
COMBINED_FILE = "selected_combined.extxyz"


class FineTuningSelectParser(MaceParser):
    """Parser for ``FineTuningSelectCalculation``.

    Stores selected and combined extxyz outputs, counts configurations via
    ASE, collects descriptor ``.npy`` files into a ``FolderData``, and emits
    a ``selection_summary`` dict.
    """

    def parse(self, **kwargs) -> ExitCode:
        """Parse retrieved files into structured outputs."""
        retrieved_files = self._get_retrieved_files()

        # Missing selected.extxyz → 310
        if SELECTED_FILE not in retrieved_files:
            self.logger.error("%s not found in retrieved files", SELECTED_FILE)
            return self.exit_codes.ERROR_MISSING_SELECTED_CONFIGS

        # Missing selected_combined.extxyz → 320
        if COMBINED_FILE not in retrieved_files:
            self.logger.error("%s not found in retrieved files", COMBINED_FILE)
            return self.exit_codes.ERROR_MISSING_COMBINED_CONFIGS

        # Count configurations via ASE (needs a temp file path)
        try:
            n_selected = self._count_extxyz(SELECTED_FILE)
            n_combined = self._count_extxyz(COMBINED_FILE)
        except Exception as exc:
            self.logger.error("Failed to parse extxyz: %s", exc)
            return self.exit_codes.ERROR_PARSING_SELECTION_OUTPUT

        # Store extxyz as SinglefileData
        self._store_singlefile(SELECTED_FILE, "selected_configs")
        self._store_singlefile(COMBINED_FILE, "combined_configs")

        # Collect .npy descriptor files into a FolderData
        npy_files = sorted(
            name for name in retrieved_files if name.endswith(".npy")
        )
        has_descriptors = bool(npy_files)

        descriptors_folder = FolderData()
        for name in npy_files:
            with self.retrieved.open(name, "rb") as handle:
                descriptors_folder.base.repository.put_object_from_filelike(
                    handle, name
                )
        self.out("descriptors", descriptors_folder)

        # Emit summary
        summary = {
            "num_selected": n_selected,
            "num_combined": n_combined,
            "selected_filename": SELECTED_FILE,
            "combined_filename": COMBINED_FILE,
            "has_descriptors": has_descriptors,
        }
        self.out("selection_summary", Dict(summary))

        return ExitCode(0)

    def _count_extxyz(self, filename: str) -> int:
        """Count configurations in an extxyz file from the retrieved folder."""
        content = self.retrieved.get_object_content(filename, mode="rb")
        with tempfile.NamedTemporaryFile(suffix=".extxyz") as tmp:
            tmp.write(content)
            tmp.flush()
            atoms_list = read(tmp.name, index=":")
        return len(atoms_list)
