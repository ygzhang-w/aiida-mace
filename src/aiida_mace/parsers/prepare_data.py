"""Parser for PrepareDataCalculation."""

from __future__ import annotations

from aiida.engine import ExitCode
from aiida.orm import Dict, FolderData

from aiida_mace.parsers.base import MaceParser


class PrepareDataParser(MaceParser):
    """Parser for ``PrepareDataCalculation``.

    Reads ``h5/statistics.json`` from the retrieved folder and stores it
    as a ``Dict`` output.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        import json

        # h5/ is retrieved as a directory; list_object_names returns ["h5"]
        # at top level.  We look for statistics.json inside that directory.
        retrieved_files = self._get_retrieved_files()

        stats_path: str | None = None
        if "h5" in retrieved_files:
            h5_contents = set(self.retrieved.list_object_names("h5"))
            if "statistics.json" in h5_contents:
                stats_path = "h5/statistics.json"
        elif "statistics.json" in retrieved_files:
            stats_path = "statistics.json"

        if stats_path is None:
            self.logger.error(
                "h5/statistics.json not found in retrieved files: %s",
                retrieved_files,
            )
            return self.exit_codes.ERROR_MISSING_STATISTICS

        content = self.retrieved.get_object_content(stats_path)
        stats = json.loads(content)
        self.out("statistics", Dict(stats))

        # Collect .h5 files into a FolderData if present.
        h5_files: list[str] = []
        if "h5" in retrieved_files:
            h5_contents = set(self.retrieved.list_object_names("h5"))
            h5_files = [f for f in h5_contents if f.endswith(".h5")]

        if h5_files:
            folder = FolderData()
            for name in h5_files:
                with self.retrieved.open(f"h5/{name}", mode="rb") as handle:
                    folder.put_object_from_filelike(handle, name)
            self.out("hdf5_output", folder)

        return ExitCode(0)
