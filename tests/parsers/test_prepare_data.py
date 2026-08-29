"""Unit tests for PrepareDataParser."""

from __future__ import annotations

import io
import json

from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import CalcJobNode, FolderData


def _make_prepare_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    """Create a stored CalcJobNode with the given retrieved folder."""
    node = CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:mace.prepare_data")
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )
    return node


def test_prepare_data_parser_success(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """PrepareDataParser produces statistics output from h5/statistics.json."""
    from aiida_mace.parsers.prepare_data import PrepareDataParser
    stats = {"num_train": 100, "num_valid": 20}

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(json.dumps(stats)), "h5/statistics.json"
    )

    node = _make_prepare_node(aiida_localhost, retrieved)

    parser = PrepareDataParser(node)
    exit_code = parser.parse(retrieved_folder=retrieved)

    assert exit_code == ExitCode(0)
    assert "statistics" in parser._outputs


def test_prepare_data_parser_hdf5_output(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """PrepareDataParser produces hdf5_output FolderData when .h5 files are present."""
    from aiida_mace.parsers.prepare_data import PrepareDataParser
    stats = {"num_train": 100, "num_valid": 20}

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(json.dumps(stats)), "h5/statistics.json"
    )
    # Add a dummy .h5 file
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(b"\x89HDF\r\n\x1a\n"), "h5/train_shard_0.h5"
    )

    node = _make_prepare_node(aiida_localhost, retrieved)

    parser = PrepareDataParser(node)
    exit_code = parser.parse(retrieved_folder=retrieved)

    assert exit_code == ExitCode(0)
    assert "statistics" in parser._outputs
    assert "hdf5_output" in parser._outputs
    hdf5_folder = parser._outputs["hdf5_output"]
    assert isinstance(hdf5_folder, FolderData)
    assert "train_shard_0.h5" in hdf5_folder.list_object_names()


def test_prepare_data_parser_missing_statistics(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Missing h5/statistics.json returns ERROR_MISSING_STATISTICS."""
    from aiida_mace.parsers.prepare_data import PrepareDataParser

    retrieved = FolderData()
    node = _make_prepare_node(aiida_localhost, retrieved)

    parser = PrepareDataParser(node)
    exit_code = parser.parse(retrieved_folder=retrieved)

    assert exit_code == parser.exit_codes.ERROR_MISSING_STATISTICS
