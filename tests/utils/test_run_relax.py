"""Calculator-independent tests for relax_protocol and run_relax."""

from __future__ import annotations

import json
from pathlib import Path

from ase.build import bulk
from ase.calculators.emt import EMT

from aiida_mace.relax_protocol import build_protocol
from aiida_mace.utils.run_relax import Writers, disable_tf32, run_relax


def test_disable_tf32_does_not_require_cuda() -> None:
    disable_tf32()


def test_run_relax_converged_writes_summary(tmp_path: Path) -> None:
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    protocol = build_protocol(fmax=10.0, max_steps=5)
    writers = Writers(
        final_structure_path=tmp_path / "final_structure.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_relax(atoms, EMT(), protocol, writers)
    assert summary["status"] == "completed"
    assert summary["converged"] is True
    assert summary["n_steps"] == 0
    assert (tmp_path / "final_structure.extxyz").exists()
    stored = json.loads((tmp_path / "run_summary.json").read_text())
    assert stored["status"] == "completed"
    assert stored["energy"] is not None
    assert stored["max_force"] < 10.0


def test_run_relax_not_converged_writes_summary(tmp_path: Path) -> None:
    atoms = bulk("Cu", "fcc", a=3.8, cubic=True)
    atoms.positions[0] += [0.15, 0.0, 0.0]
    protocol = build_protocol(fmax=1.0e-12, max_steps=1)
    writers = Writers(
        final_structure_path=tmp_path / "final_structure.extxyz",
        trajectory_path=tmp_path / "trajectory.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    protocol["output"] = {"trajectory_interval": 1}
    summary = run_relax(atoms, EMT(), protocol, writers)
    assert summary["status"] == "failed"
    assert summary["failure_kind"] == "ERROR_RELAX_NOT_CONVERGED"
    assert summary["converged"] is False
    assert summary["n_steps"] == 1
    assert (tmp_path / "final_structure.extxyz").exists()
    assert (tmp_path / "run_summary.json").exists()
    assert summary["energy"] is not None
    assert summary["max_force"] > 0.0


def test_run_relax_invalid_protocol(tmp_path: Path) -> None:
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    protocol = build_protocol()
    protocol["fmax"] = 0.0
    summary = run_relax(
        atoms,
        EMT(),
        protocol,
        Writers(summary_path=tmp_path / "run_summary.json"),
    )
    assert summary["failure_kind"] == "ERROR_INVALID_PROTOCOL"
