"""Calculator-independent tests for neb_protocol and run_neb."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from aiida_mace.neb_protocol import (
    build_interpolated_images,
    build_protocol,
    build_summary,
    interpolate_neb_path,
    parse_intermediate_labels,
    validate_protocol,
    validate_summary,
)
from aiida_mace.utils.run_neb import Writers, run_neb


def _cu_pair():
    initial = bulk("Cu", "fcc", a=3.6, cubic=True)
    final = initial.copy()
    final.positions[0] += [0.25, 0.0, 0.0]
    return initial, final


def test_parse_intermediate_labels_sorts_and_rejects_duplicates() -> None:
    parsed = parse_intermediate_labels(["image_02", "1"])
    assert [index for index, _ in parsed] == [1, 2]
    with pytest.raises(ValueError, match="duplicate"):
        parse_intermediate_labels(["image_01", "1"])
    with pytest.raises(ValueError, match="must match"):
        parse_intermediate_labels(["mid"])


def test_interpolate_linear_returns_intermediate_count() -> None:
    initial, final = _cu_pair()
    positions = interpolate_neb_path(
        cell=initial.cell.array,
        numbers=initial.get_atomic_numbers(),
        initial_positions=initial.get_positions(),
        final_positions=final.get_positions(),
        n_images=3,
        pbc=tuple(bool(value) for value in initial.pbc),
        method="linear",
    )
    assert len(positions) == 3
    assert positions[0].shape == initial.get_positions().shape
    mid = positions[1]
    expected = 0.5 * (initial.get_positions() + final.get_positions())
    assert np.allclose(mid, expected, atol=1.0e-6)


def test_interpolate_idpp_builds_full_band() -> None:
    initial, final = _cu_pair()
    images = build_interpolated_images(initial, final, 2, method="idpp")
    assert len(images) == 4
    assert np.allclose(images[0].get_positions(), initial.get_positions())
    assert np.allclose(images[-1].get_positions(), final.get_positions())


def test_validate_protocol_rejects_forbidden_kwargs() -> None:
    protocol = build_protocol(n_images=2, optimizer_kwargs={"logfile": "x"})
    assert "optimizer_kwargs" in (validate_protocol(protocol) or "")


def test_build_summary_completed_and_not_converged() -> None:
    completed = build_summary(
        status="completed",
        converged=True,
        n_steps=3,
        steps_requested=10,
        n_images=2,
        n_path=4,
        history_records=4,
        fmax=0.01,
        barrier_eV=0.2,
        barrier_image=1,
    )
    assert validate_summary(completed) is None
    failed = build_summary(
        status="failed",
        failure_kind="ERROR_NEB_NOT_CONVERGED",
        message="still above fmax",
        converged=False,
        n_steps=10,
        steps_requested=10,
        n_images=2,
        n_path=4,
        history_records=11,
        fmax=0.2,
        barrier_eV=0.4,
        barrier_image=2,
    )
    assert validate_summary(failed) is None


def test_run_neb_already_converged(tmp_path: Path) -> None:
    initial = bulk("Cu", "fcc", a=3.6, cubic=True)
    protocol = build_protocol(
        n_images=2,
        interpolate="linear",
        fmax=10.0,
        max_steps=5,
        climb=False,
    )
    writers = Writers(
        initial_path_path=tmp_path / "initial_path.extxyz",
        final_path_path=tmp_path / "final_path.extxyz",
        history_path=tmp_path / "history.jsonl",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_neb([initial.copy(), initial.copy()], EMT(), protocol, writers)
    assert summary["status"] == "completed"
    assert summary["converged"] is True
    assert summary["n_steps"] == 0
    assert summary["n_images"] == 2
    assert (tmp_path / "final_path.extxyz").exists()
    records = [
        json.loads(line)
        for line in (tmp_path / "history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert records[0]["step"] == 0


def test_run_neb_not_converged_writes_summary(tmp_path: Path) -> None:
    initial, final = _cu_pair()
    protocol = build_protocol(
        n_images=2,
        interpolate="linear",
        fmax=1.0e-12,
        max_steps=1,
        climb=False,
        optimizer="fire",
    )
    writers = Writers(
        final_path_path=tmp_path / "final_path.extxyz",
        history_path=tmp_path / "history.jsonl",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_neb([initial, final], EMT(), protocol, writers)
    assert summary["status"] == "failed"
    assert summary["failure_kind"] == "ERROR_NEB_NOT_CONVERGED"
    assert summary["converged"] is False
    assert (tmp_path / "final_path.extxyz").exists()
    assert summary["history_records"] >= 1


def test_run_neb_prebuilt_path_uses_single_calculator(tmp_path: Path) -> None:
    initial, final = _cu_pair()
    protocol = build_protocol(
        n_images=1,
        interpolate="none",
        fmax=10.0,
        max_steps=1,
        climb=False,
    )
    images = build_interpolated_images(initial, final, 1, method="linear")
    calculator = EMT()
    summary = run_neb(
        images,
        calculator,
        protocol,
        Writers(summary_path=tmp_path / "run_summary.json"),
    )
    assert summary["status"] == "completed"
    assert summary["n_path"] == 3


def test_run_neb_invalid_protocol(tmp_path: Path) -> None:
    initial, final = _cu_pair()
    protocol = build_protocol(n_images=2)
    protocol["fmax"] = 0.0
    summary = run_neb(
        [initial, final],
        EMT(),
        protocol,
        Writers(summary_path=tmp_path / "run_summary.json"),
    )
    assert summary["failure_kind"] == "ERROR_INVALID_PROTOCOL"
