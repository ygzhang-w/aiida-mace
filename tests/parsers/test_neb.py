"""Parser tests for MaceNebCalculation."""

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

from aiida_mace.neb_protocol import build_summary
from aiida_mace.parsers.neb import NebParser


def _make_neb_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.neb",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.set_option("parser_name", "mace.neb_parser")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )
    return node


def _store(retrieved: FolderData, filename: str, path: Path) -> None:
    retrieved.base.repository.put_object_from_file(str(path), filename)


def _run_parser(aiida_localhost, retrieved: FolderData):
    node = _make_neb_node(aiida_localhost, retrieved)
    parser = NebParser(node)
    exit_code = parser.parse()
    return parser, exit_code


def _write_path(path: Path, n_images: int = 2) -> list[float]:
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    frames = []
    energies = []
    for index in range(n_images + 2):
        frame = atoms.copy()
        frame.positions[0] += [0.05 * index, 0.0, 0.0]
        energy = -10.0 + 0.1 * index
        forces = np.zeros((len(frame), 3))
        frame.calc = SinglePointCalculator(frame, energy=energy, forces=forces)
        frame.info["image_index"] = index
        frame.info["MACE_energy"] = energy
        frame.info["MACE_forces"] = forces
        frames.append(frame)
        energies.append(energy)
    write(str(path), frames, format="extxyz")
    return energies


def _write_history(path: Path, energies: list[float], residual: float = 0.01) -> None:
    records = [
        {"step": 0, "fmax": 0.2, "energies": energies},
        {"step": 1, "fmax": residual, "energies": energies},
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _write_summary(path: Path, **overrides) -> None:
    summary = build_summary(
        status="completed",
        converged=True,
        n_steps=1,
        steps_requested=20,
        n_images=2,
        n_path=4,
        history_records=2,
        fmax=0.01,
        barrier_eV=0.3,
        barrier_image=3,
        model_hash="abc",
    )
    summary.update(overrides)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def test_neb_parser_success(aiida_localhost, tmp_path: Path) -> None:
    retrieved = FolderData()
    energies = _write_path(tmp_path / "final_path.extxyz")
    _write_history(tmp_path / "history.jsonl", energies)
    _write_summary(tmp_path / "run_summary.json")
    _store(retrieved, "final_path.extxyz", tmp_path / "final_path.extxyz")
    _store(retrieved, "history.jsonl", tmp_path / "history.jsonl")
    _store(retrieved, "run_summary.json", tmp_path / "run_summary.json")

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == ExitCode(0)
    outputs = parser.outputs
    assert "trajectory" in outputs
    assert "output_images.image_00" in outputs
    assert "output_images.image_03" in outputs
    assert outputs.output_parameters["converged"] is True
    assert len(outputs.output_energies.get_list()) == 4
    assert len(outputs.output_history.get_list()) == 2
    assert "path_file" in outputs
    assert "summary_file" in outputs


def test_neb_parser_not_converged_still_typed(aiida_localhost, tmp_path: Path) -> None:
    retrieved = FolderData()
    energies = _write_path(tmp_path / "final_path.extxyz")
    _write_history(tmp_path / "history.jsonl", energies, residual=0.2)
    _write_summary(
        tmp_path / "run_summary.json",
        status="failed",
        failure_kind="ERROR_NEB_NOT_CONVERGED",
        message="still above fmax",
        converged=False,
        fmax=0.2,
    )
    _store(retrieved, "final_path.extxyz", tmp_path / "final_path.extxyz")
    _store(retrieved, "history.jsonl", tmp_path / "history.jsonl")
    _store(retrieved, "run_summary.json", tmp_path / "run_summary.json")

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 340
    assert "trajectory" in parser.outputs
    assert parser.outputs.output_parameters["converged"] is False


def test_neb_parser_missing_summary(aiida_localhost) -> None:
    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(io.BytesIO(b""), "empty.txt")
    _parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 350


def test_neb_parser_model_load_failed(aiida_localhost, tmp_path: Path) -> None:
    retrieved = FolderData()
    summary = build_summary(
        status="failed",
        failure_kind="ERROR_MODEL_LOAD_FAILED",
        message="no model",
        steps_requested=20,
    )
    (tmp_path / "run_summary.json").write_text(json.dumps(summary) + "\n")
    _store(retrieved, "run_summary.json", tmp_path / "run_summary.json")
    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 310
    assert "trajectory" not in parser.outputs
