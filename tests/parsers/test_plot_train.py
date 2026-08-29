"""Tests for PlotTrainParser."""

from __future__ import annotations

import pytest
from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import CalcJobNode, FolderData, Str

from aiida_mace.parsers.plot_train import PlotTrainParser


def _run_plot_parser(files: dict[str, bytes], output_format: str = "png"):
    """Run the parser on a mock retrieved folder containing *files*.

    Returns ``(parser, exit_code)`` so callers can assert on either.
    """
    retrieved = FolderData()
    for name, data in files.items():
        retrieved.put_object_from_bytes(data, name)

    node = CalcJobNode(
        computer=None,
        process_type="aiida.calculations:mace.plot_train",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    fmt = Str(output_format)
    fmt.store()
    node.base.links.add_incoming(fmt, link_type=LinkType.INPUT_CALC, link_label="output_format")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )

    parser = PlotTrainParser(node)
    exit_code = parser.parse()
    return parser, exit_code


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("alpha-Default.png", "plot_alpha_Default"),
        ("9 run.png", "plot_9_run"),
        ("---.png", "plot_unnamed"),
    ],
)
def test_plot_link_label(filename: str, expected: str) -> None:
    from aiida_mace.parsers.plot_train import plot_link_label

    assert plot_link_label(filename) == expected


def test_plot_link_label_rejects_consecutive_underscores() -> None:
    """Regression: AiiDA port-name validator forbids consecutive underscores."""
    from aiida_mace.parsers.plot_train import plot_link_label

    with pytest.raises(ValueError, match="consecutive underscores"):
        plot_link_label("alpha__beta.png")


def test_plot_parser_rejects_consecutive_underscore_filename(aiida_profile_clean) -> None:
    """Regression: filenames yielding consecutive underscores produce ERROR_PLOT_LINK_COLLISION."""
    parser, exit_code = _run_plot_parser(
        {"alpha__beta_Default.png": b"fake-plot-data"},
    )
    assert exit_code == parser.exit_codes.ERROR_PLOT_LINK_COLLISION
    assert not parser._outputs


def test_plot_parser_emits_every_named_plot(aiida_profile_clean) -> None:
    parser, exit_code = _run_plot_parser(
        {
            "alpha-Default.png": b"default-image",
            "alpha-pretraining.png": b"pretraining-image",
        }
    )
    assert exit_code == ExitCode(0)
    assert parser._outputs["plots.plot_alpha_Default"].filename == (
        "alpha-Default.png"
    )
    assert parser._outputs["plots.plot_alpha_pretraining"].filename == (
        "alpha-pretraining.png"
    )


def test_plot_parser_requires_at_least_one_plot(aiida_profile_clean) -> None:
    parser, exit_code = _run_plot_parser({"mace-stdout.txt": b"done\n"})
    assert exit_code == parser.exit_codes.ERROR_MISSING_PLOTS
    assert not parser._outputs


def test_plot_parser_rejects_normalized_label_collision(aiida_profile_clean) -> None:
    parser, exit_code = _run_plot_parser(
        {"alpha-beta.png": b"a", "alpha_beta.png": b"b"}
    )
    assert exit_code == parser.exit_codes.ERROR_PLOT_LINK_COLLISION
    assert not parser._outputs


def test_plot_parser_rejects_overlength_label(aiida_profile_clean) -> None:
    filename = f"{'a' * 251}.png"
    parser, exit_code = _run_plot_parser({filename: b"image"})
    assert exit_code == parser.exit_codes.ERROR_PLOT_LINK_COLLISION
    assert not parser._outputs


def test_plot_parser_respects_non_default_format(aiida_profile_clean) -> None:
    """Regression: parser must read output_format from CalcJob input, not attributes."""
    parser, exit_code = _run_plot_parser(
        {"alpha-Default.pdf": b"pdf-content"},
        output_format="pdf",
    )
    assert exit_code == ExitCode(0)
    assert "plots.plot_alpha_Default" in parser._outputs
