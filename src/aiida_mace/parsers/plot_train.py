"""Parser for PlotTrainCalculation."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from aiida.common.links import validate_link_label
from aiida.engine import ExitCode

from aiida_mace.parsers.base import MaceParser


def plot_link_label(filename: str) -> str:
    """Derive a deterministic AiiDA link label from a plot filename.

    Normalizes the stem to alphanumeric/underscore, prefixes with ``plot_``,
    and falls back to ``plot_unnamed`` if the stem contains no valid characters.
    """
    stem = Path(filename).stem
    normalized = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
    label = f"plot_{normalized or 'unnamed'}"
    if len(label) > 255:
        raise ValueError("plot output link label exceeds 255 characters")
    if "__" in label:
        raise ValueError(
            f"plot output link label contains consecutive underscores (reserved by AiiDA): {label}"
        )
    validate_link_label(label)
    return label


class PlotTrainParser(MaceParser):
    """Parser for ``PlotTrainCalculation``.

    Filters retrieved files by the exact requested output extension,
    normalizes filenames to deterministic link labels, validates
    for collisions, and stores each plot as a ``SinglefileData`` output.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        all_files = self._get_retrieved_files()

        # Determine the expected extension from the node's output_format
        output_format = (
            self.node.inputs.output_format.value
            if "output_format" in self.node.inputs
            else "png"
        )
        ext = f".{output_format}"

        # Filter to exact extension matches only
        plot_files = sorted(f for f in all_files if f.endswith(ext) and len(f) > len(ext))

        if not plot_files:
            return self.exit_codes.ERROR_MISSING_PLOTS

        # Compute all labels before emitting any output
        labelled_files: list[tuple[str, str]] = []
        for filename in plot_files:
            try:
                label = plot_link_label(filename)
            except (ValueError, Exception):
                return self.exit_codes.ERROR_PLOT_LINK_COLLISION
            labelled_files.append((filename, label))

        # Check for normalization collisions
        labels = [label for _, label in labelled_files]
        if len(set(labels)) != len(labels):
            return self.exit_codes.ERROR_PLOT_LINK_COLLISION

        # Only after validation succeeds: emit outputs
        for filename, label in labelled_files:
            self._store_singlefile(filename, f"plots.{label}")

        return ExitCode(0)
