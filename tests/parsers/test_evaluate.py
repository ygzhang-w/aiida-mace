from __future__ import annotations

import io
import json
from pathlib import Path

from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import CalcJobNode, FolderData
from ase.build import bulk
from ase.io import write
import numpy as np

from aiida_mace.parsers.evaluate import EvalParser


def _make_eval_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    """Create a stored CalcJobNode with the given retrieved folder."""
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.evaluate",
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


def _make_extxyz(path: Path) -> None:
    """Write a minimal extxyz file with MACE_ info keys."""
    atoms = bulk("H", "fcc", 2.0)
    atoms.info["MACE_energy"] = -1.23
    atoms.arrays["MACE_forces"] = np.zeros((len(atoms), 3))
    write(str(path), atoms, format="extxyz")


def test_eval_parser_success(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """EvalParser produces extxyz_output, results_dict, and model_metadata."""
    extxyz_path = tmp_path / "output.extxyz"
    _make_extxyz(extxyz_path)

    metadata = {
        "model_type": "MACE",
        "heads": ["Default"],
        "atomic_numbers": [1],
        "species": ["H"],
        "r_max": 5.0,
        "num_interactions": 2,
    }

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        open(extxyz_path, "rb"), "output.extxyz"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(json.dumps(metadata)), "model_metadata.json"
    )

    node = _make_eval_node(aiida_localhost, retrieved)
    parser = EvalParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)
    assert "extxyz_output" in parser._outputs
    assert "results_dict" in parser._outputs
    assert "model_metadata" in parser._outputs

    results = parser._outputs["results_dict"].get_dict()
    assert results["num_configs"] == 1
    assert results["energies"] == [-1.23]

    meta = parser._outputs["model_metadata"].get_dict()
    assert meta["model_type"] == "MACE"


def test_eval_parser_missing_output(aiida_profile_clean, aiida_localhost) -> None:
    """Missing output.extxyz returns ERROR_MISSING_OUTPUT."""
    retrieved = FolderData()
    node = _make_eval_node(aiida_localhost, retrieved)
    parser = EvalParser(node)
    exit_code = parser.parse()

    assert exit_code == parser.exit_codes.ERROR_MISSING_OUTPUT


def test_eval_parser_missing_metadata(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Missing model_metadata.json logs a warning but job succeeds."""
    extxyz_path = tmp_path / "output.extxyz"
    _make_extxyz(extxyz_path)

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        open(extxyz_path, "rb"), "output.extxyz"
    )

    node = _make_eval_node(aiida_localhost, retrieved)
    parser = EvalParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)
    assert "extxyz_output" in parser._outputs
    assert "results_dict" in parser._outputs
    assert "model_metadata" not in parser._outputs
