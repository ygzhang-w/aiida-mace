"""Tests for ActiveLearningMDParser."""

from __future__ import annotations

import pytest
from aiida.common import LinkType
from aiida.orm import CalcJobNode, FolderData
from ase import Atoms
from ase.io import write

from aiida_mace.parsers.active_learning_md import ActiveLearningMDParser


def _run_active_md_parser(files: dict[str, bytes]):
    """Run the parser on a mock retrieved folder containing *files*.

    Returns ``(parser, exit_code)`` so callers can assert on either.
    """
    retrieved = FolderData()
    for name, data in files.items():
        retrieved.put_object_from_bytes(data, name)

    node = CalcJobNode(
        computer=None,
        process_type="aiida.calculations:mace.active_learning_md",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )

    parser = ActiveLearningMDParser(node)
    exit_code = parser.parse()
    return parser, exit_code


@pytest.mark.parametrize(
    ("files", "exit_name"),
    [
        ({}, "ERROR_MISSING_TRAJECTORY"),
        ({"trajectory.extxyz": b""}, "ERROR_EMPTY_TRAJECTORY"),
        (
            {
                "trajectory.extxyz": (
                    b"1\nProperties=species:S:1\nH\n"
                    b"1\nProperties=species:S:1:pos:R:3\nbroken\n"
                ),
            },
            "ERROR_INVALID_TRAJECTORY",
        ),
    ],
)
def test_active_md_parser_errors(aiida_profile_clean, files, exit_name) -> None:
    parser, exit_code = _run_active_md_parser(files)
    assert exit_code == getattr(parser.exit_codes, exit_name)
    assert "trajectory" not in parser._outputs


def test_active_md_parser_success(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Parser validates two frames and stores trajectory unchanged."""
    # Write two valid extxyz frames
    atoms1 = Atoms("H", positions=[[0, 0, 0]])
    atoms2 = Atoms("He", positions=[[1, 1, 1]])
    path = tmp_path / "trajectory.extxyz"
    write(str(path), atoms1, format="extxyz")
    write(str(path), atoms2, format="extxyz", append=True)
    source_bytes = path.read_bytes()

    retrieved = FolderData()
    retrieved.put_object_from_bytes(source_bytes, "trajectory.extxyz")

    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.active_learning_md",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )

    parser = ActiveLearningMDParser(node)
    exit_code = parser.parse()
    assert exit_code.status == 0
    assert "trajectory" in parser._outputs
    # The stored SinglefileData bytes should match the source
    stored = parser._outputs["trajectory"]
    assert stored.get_content() == source_bytes.decode()
