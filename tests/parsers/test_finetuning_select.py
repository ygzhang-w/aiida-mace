"""Tests for FineTuningSelectParser.

Every test targets a concrete, externally observable contract:
- Success: selection_summary dict, extxyz SinglefileData outputs, descriptor FolderData.
- Error paths: missing selected (310), missing combined (320), invalid extxyz (330).
"""

from __future__ import annotations

import io

from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import CalcJobNode, FolderData
from ase.build import bulk
from ase.io import write

from aiida_mace.parsers.finetuning_select import FineTuningSelectParser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_select_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    """Create a stored CalcJobNode with the given retrieved folder."""
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.finetuning_select",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )
    return node


def _make_multi_extxyz(path, n_configs: int) -> None:
    """Write an extxyz file with *n_configs* ASE bulk-H configurations."""
    atoms_list = [bulk("H", "fcc", 2.0 + i * 0.1) for i in range(n_configs)]
    write(str(path), atoms_list, format="extxyz")


def _make_retrieved_with_outputs(
    tmp_path,
    n_selected: int = 2,
    n_combined: int = 3,
    has_descriptors: bool = True,
) -> FolderData:
    """Build a FolderData containing selected, combined, and optional .npy files."""
    selected_path = tmp_path / "selected.extxyz"
    combined_path = tmp_path / "selected_combined.extxyz"
    _make_multi_extxyz(selected_path, n_selected)
    _make_multi_extxyz(combined_path, n_combined)

    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        open(selected_path, "rb"), "selected.extxyz"
    )
    folder.base.repository.put_object_from_filelike(
        open(combined_path, "rb"), "selected_combined.extxyz"
    )

    if has_descriptors:
        for name in ("pretrain_descriptors.npy", "selected_descriptors.npy"):
            folder.base.repository.put_object_from_filelike(
                io.BytesIO(b"\x93NUMPY\x01\x00"), name
            )

    return folder


# ---------------------------------------------------------------------------
# Success
# ---------------------------------------------------------------------------


def test_finetuning_select_parser_success(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Parser produces selection_summary, extxyz outputs, and descriptor FolderData."""
    retrieved = _make_retrieved_with_outputs(tmp_path, n_selected=2, n_combined=3)
    node = _make_select_node(aiida_localhost, retrieved)
    parser = FineTuningSelectParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)

    # Summary dict
    summary = parser._outputs["selection_summary"].get_dict()
    assert summary == {
        "num_selected": 2,
        "num_combined": 3,
        "selected_filename": "selected.extxyz",
        "combined_filename": "selected_combined.extxyz",
        "has_descriptors": True,
    }

    # Extxyz stored as SinglefileData
    assert "selected_configs" in parser._outputs
    assert "combined_configs" in parser._outputs

    # Descriptors FolderData
    assert set(parser._outputs["descriptors"].list_object_names()) == {
        "pretrain_descriptors.npy",
        "selected_descriptors.npy",
    }


# ---------------------------------------------------------------------------
# Error: missing selected.extxyz → 310
# ---------------------------------------------------------------------------


def test_finetuning_select_parser_missing_selected(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Missing selected.extxyz returns exit status 310."""
    retrieved = FolderData()
    node = _make_select_node(aiida_localhost, retrieved)
    parser = FineTuningSelectParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 310


# ---------------------------------------------------------------------------
# Error: missing selected_combined.extxyz → 320
# ---------------------------------------------------------------------------


def test_finetuning_select_parser_missing_combined(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Missing selected_combined.extxyz returns exit status 320."""
    selected_path = tmp_path / "selected.extxyz"
    _make_multi_extxyz(selected_path, 2)

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        open(selected_path, "rb"), "selected.extxyz"
    )
    node = _make_select_node(aiida_localhost, retrieved)
    parser = FineTuningSelectParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 320


# ---------------------------------------------------------------------------
# Error: invalid extxyz content → 330
# ---------------------------------------------------------------------------


def test_finetuning_select_parser_invalid_extxyz(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Corrupted extxyz content returns exit status 330."""
    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(b"not-valid-extxyz-content"), "selected.extxyz"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(b"not-valid-extxyz-content"), "selected_combined.extxyz"
    )
    node = _make_select_node(aiida_localhost, retrieved)
    parser = FineTuningSelectParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 330


# ---------------------------------------------------------------------------
# Success: no descriptors in retrieved
# ---------------------------------------------------------------------------


def test_finetuning_select_parser_no_descriptors(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Parser succeeds with no .npy files; has_descriptors is False."""
    retrieved = _make_retrieved_with_outputs(
        tmp_path, n_selected=1, n_combined=2, has_descriptors=False
    )
    node = _make_select_node(aiida_localhost, retrieved)
    parser = FineTuningSelectParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)
    summary = parser._outputs["selection_summary"].get_dict()
    assert summary["has_descriptors"] is False
    assert summary["num_selected"] == 1
    assert summary["num_combined"] == 2
