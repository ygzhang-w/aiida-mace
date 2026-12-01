"""Parser tests for MaceRelaxCalculation."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import CalcJobNode, FolderData
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from aiida_mace.parsers.relax import RelaxParser
from aiida_mace.relax_protocol import build_summary


def _make_relax_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.relax",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.set_option("parser_name", "mace.relax_parser")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )
    return node


def _store(retrieved: FolderData, filename: str, path: Path) -> None:
    retrieved.base.repository.put_object_from_file(str(path), filename)


def _run_parser(aiida_localhost, retrieved: FolderData):
    node = _make_relax_node(aiida_localhost, retrieved)
    parser = RelaxParser(node)
    exit_code = parser.parse()
    return parser, exit_code


def _write_structure(path: Path, energy: float = -10.0, residual: float = 0.005) -> None:
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    forces = np.zeros((len(atoms), 3))
    forces[0, 0] = residual
    stress = np.zeros(6)
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces, stress=stress)
    atoms.info["step"] = 1
    atoms.info["MACE_energy"] = energy
    atoms.info["MACE_forces"] = forces
    atoms.info["MACE_stress"] = stress
    write(str(path), atoms, format="extxyz")


def _write_summary(path: Path, **overrides) -> None:
    summary = build_summary(
        status="completed",
        converged=True,
        n_steps=1,
        steps_requested=500,
        energy=-10.0,
        max_force=0.005,
        stress=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        selected_head=None,
        r_max=6.0,
        model_hash="abc",
    )
    summary.update(overrides)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def test_relax_parser_success(aiida_localhost, tmp_path: Path) -> None:
    retrieved = FolderData()
    _write_structure(tmp_path / "final_structure.extxyz")
    _write_summary(tmp_path / "run_summary.json")
    _store(retrieved, "final_structure.extxyz", tmp_path / "final_structure.extxyz")
    _store(retrieved, "run_summary.json", tmp_path / "run_summary.json")

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == ExitCode(0)
    outputs = parser.outputs
    assert "final_structure" in outputs
    assert outputs.results["converged"] is True
    assert outputs.results["energy"] == -10.0
    assert outputs.results["max_force"] == 0.005
    assert outputs.results["steps"] == 1
    assert outputs.results["r_max"] == 6.0
    assert "summary_file" in outputs
    assert "final_structure_file" in outputs


def test_relax_parser_not_converged_still_typed(aiida_localhost, tmp_path: Path) -> None:
    retrieved = FolderData()
    _write_structure(tmp_path / "final_structure.extxyz", energy=-9.5, residual=0.2)
    _write_summary(
        tmp_path / "run_summary.json",
        status="failed",
        failure_kind="ERROR_RELAX_NOT_CONVERGED",
        message="still above fmax",
        converged=False,
        energy=-9.5,
        max_force=0.2,
    )
    _store(retrieved, "final_structure.extxyz", tmp_path / "final_structure.extxyz")
    _store(retrieved, "run_summary.json", tmp_path / "run_summary.json")

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 340
    assert "final_structure" in parser.outputs
    assert parser.outputs.results["converged"] is False
    assert parser.outputs.results["energy"] == -9.5


def test_relax_parser_missing_summary(aiida_localhost) -> None:
    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(io.BytesIO(b""), "empty.txt")
    _parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 350


def test_relax_parser_missing_final_structure(aiida_localhost, tmp_path: Path) -> None:
    retrieved = FolderData()
    _write_summary(tmp_path / "run_summary.json")
    _store(retrieved, "run_summary.json", tmp_path / "run_summary.json")
    _parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
