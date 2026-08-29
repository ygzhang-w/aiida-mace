"""Parser for ActiveLearningMDCalculation."""

from __future__ import annotations

import tempfile
from pathlib import Path

from aiida.engine import ExitCode
from ase.io import iread

from aiida_mace.parsers.base import MaceParser


class ActiveLearningMDParser(MaceParser):
    """Parser for ``ActiveLearningMDCalculation``.

    Validates the trajectory extxyz file frame-by-frame using ASE ``iread``
    and stores it as a ``SinglefileData`` output.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        retrieved_files = self._get_retrieved_files()

        if "trajectory.extxyz" not in retrieved_files:
            self.logger.error("trajectory.extxyz not found in retrieved files")
            return self.exit_codes.ERROR_MISSING_TRAJECTORY

        # Check for zero-byte file before parsing
        content = self.retrieved.get_object_content("trajectory.extxyz", mode="rb")
        if len(content) == 0:
            self.logger.error("trajectory.extxyz is empty")
            return self.exit_codes.ERROR_EMPTY_TRAJECTORY

        # Validate all frames via iread on a temporary extxyz file
        tmp_path = Path(tempfile.mktemp(suffix=".extxyz"))
        tmp_path.write_bytes(content)
        try:
            frame_count = 0
            for _atoms in iread(str(tmp_path), index=":"):
                frame_count += 1
        except Exception:
            self.logger.error("trajectory.extxyz contains invalid frames")
            return self.exit_codes.ERROR_INVALID_TRAJECTORY
        finally:
            tmp_path.unlink(missing_ok=True)

        if frame_count == 0:
            self.logger.error("trajectory.extxyz has no valid frames")
            return self.exit_codes.ERROR_EMPTY_TRAJECTORY

        # Store validated trajectory
        self._store_singlefile("trajectory.extxyz", "trajectory")
        return ExitCode(0)
