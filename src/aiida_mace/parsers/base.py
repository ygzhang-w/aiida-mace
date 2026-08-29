"""Base parser for MACE CalcJobs."""

from __future__ import annotations

from aiida.orm import SinglefileData
from aiida.parsers.parser import Parser


class MaceParser(Parser):
    """Base parser providing retrieved-file helpers for MACE CalcJobs."""

    DEFAULT_OUTPUT_FILE = "mace-stdout.txt"

    def _get_retrieved_files(self) -> set[str]:
        """Return the set of filenames in the retrieved folder."""
        return set(self.retrieved.list_object_names())

    def _store_singlefile(self, filename: str, output_key: str) -> SinglefileData:
        """Store a retrieved file as a ``SinglefileData`` output.

        :param filename: name of the file in the retrieved folder.
        :param output_key: output link label.
        :returns: the created ``SinglefileData`` node.
        """
        with self.retrieved.open(filename, "rb") as handle:
            node = SinglefileData(file=handle, filename=filename)
        self.out(output_key, node)
        return node
