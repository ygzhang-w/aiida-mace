"""Parser tests for MaceMdCalculation."""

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

from aiida_mace.parsers.md import MdParser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_md_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    """Create a stored CalcJobNode with the given retrieved folder."""
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.md",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.set_option("parser_name", "mace.md_parser")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )
    return node


def _make_nve_trajectory(path: Path, n_frames: int = 5) -> None:
    """Write a minimal NVE trajectory with MACE labels."""
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(42)
    for step in range(n_frames):
        frame = atoms.copy()
        frame.positions += rng.normal(scale=0.01, size=frame.positions.shape)
        frame.info["MACE_energy"] = -10.0 + step * 0.01
        frame.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame), 3))
        frame.info["step"] = step * 10
        frame.info["time_fs"] = step * 10.0
        frame.set_velocities(rng.normal(scale=0.1, size=(len(frame), 3)))
        write(str(path), frame, format="extxyz", append=path.exists())


def _make_npt_trajectory(path: Path, n_frames: int = 3) -> None:
    """Write NPT trajectory with stress."""
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(42)
    for step in range(n_frames):
        frame = atoms.copy()
        frame.positions += rng.normal(scale=0.01, size=frame.positions.shape)
        frame.info["MACE_energy"] = -10.0 + step * 0.01
        frame.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame), 3))
        frame.info["MACE_stress"] = rng.normal(scale=0.01, size=6)
        frame.info["step"] = step * 10
        frame.info["time_fs"] = step * 10.0
        frame.set_velocities(rng.normal(scale=0.1, size=(len(frame), 3)))
        write(str(path), frame, format="extxyz", append=path.exists())


def _make_statistics(
    path: Path,
    n_records: int = 5,
    include_pressure: bool = False,
    null_pressure: bool = False,
) -> None:
    """Write minimal statistics JSONL.

    *include_pressure* → finite values.
    *null_pressure* → pressure_GPa=null, stress_eV_A3=null in every record
    (Task-2/3 NVE schema).
    """
    with open(path, "w") as f:
        for i in range(n_records):
            record = {
                "step": i * 10,
                "time_fs": i * 10.0,
                "potential_energy_eV": -10.0 + i * 0.01,
                "kinetic_energy_eV": 0.5,
                "total_energy_eV": -9.5 + i * 0.01,
                "temperature_K": 300.0,
                "volume_A3": 46.656,
            }
            if include_pressure:
                record["pressure_GPa"] = 0.1
                record["stress_eV_A3"] = [0.01, 0.01, 0.01, 0.0, 0.0, 0.0]
            elif null_pressure:
                record["pressure_GPa"] = None
                record["stress_eV_A3"] = None
            f.write(json.dumps(record) + "\n")


_MODEL_HASH_SENTINEL = "default_abc123"


def _make_summary(path: Path, status: str = "completed", *, model_hash: str | None = _MODEL_HASH_SENTINEL, **kwargs) -> None:
    """Write a run summary JSON.

    *model_hash* defaults to a fixed hash for completed summaries.
    Pass ``model_hash=None`` to omit the key entirely.
    """
    if status == "completed":
        summary = {
            "schema_version": 1,
            "status": "completed",
            "failure_kind": None,
            "message": None,
            "steps_requested": 40,
            "steps_completed": 40,
            "last_valid_trajectory_step": 40,
            "trajectory_frames": 5,
            "statistics_records": 5,
        }
        if model_hash is not None:
            summary["model_hash"] = model_hash
    else:
        summary = {
            "schema_version": 1,
            "status": "failed",
            "failure_kind": "ERROR_DYNAMICS_FAILED",
            "message": "dynamics failure",
            "steps_requested": 40,
            "steps_completed": 20,
            "last_valid_trajectory_step": 20,
            "trajectory_frames": 2,
            "statistics_records": 2,
        }
    summary.update(kwargs)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _make_final_state(path: Path, match_last_frame=None, step: int = 40, time_fs: float = 40.0) -> None:
    """Write a one-frame final state extxyz."""
    if match_last_frame is not None:
        atoms = match_last_frame.copy()
    else:
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
        rng = np.random.default_rng(99)
        atoms.info["MACE_energy"] = -9.95
        atoms.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(atoms), 3))
        atoms.set_velocities(rng.normal(scale=0.1, size=(len(atoms), 3)))
    atoms.info["step"] = step
    atoms.info["time_fs"] = time_fs
    write(str(path), atoms, format="extxyz")


def _store(retrieved: FolderData, filename: str, path: Path) -> None:
    """Store a file into a FolderData."""
    retrieved.base.repository.put_object_from_file(str(path), filename)


def _store_bytes(retrieved: FolderData, filename: str, data: bytes) -> None:
    """Store raw bytes into a FolderData."""
    retrieved.base.repository.put_object_from_filelike(io.BytesIO(data), filename)


def _run_parser(aiida_localhost, retrieved: FolderData):
    """Create node, run parser, return (parser, exit_code)."""
    node = _make_md_node(aiida_localhost, retrieved)
    parser = MdParser(node)
    exit_code = parser.parse()
    return parser, exit_code


# ---------------------------------------------------------------------------
# Fixtures — full valid file sets
# ---------------------------------------------------------------------------

def _populate_nve(
    retrieved: FolderData,
    tmp_path: Path,
    n_frames: int = 5,
    null_pressure: bool = False,
) -> None:
    """Populate FolderData with a complete NVE file set."""
    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=n_frames)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=n_frames, null_pressure=null_pressure)
    _store(retrieved, "statistics.jsonl", stat_path)

    # Use last trajectory frame as final state (identity match)
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, match_last_frame=last_frame,
                      step=last_frame.info["step"],
                      time_fs=last_frame.info["time_fs"])
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    last_step = (n_frames - 1) * 10
    _make_summary(
        summary_path, status="completed",
        trajectory_frames=n_frames,
        statistics_records=n_frames,
        steps_completed=last_step,
        steps_requested=last_step,
        last_valid_trajectory_step=last_step,
    )
    _store(retrieved, "run_summary.json", summary_path)


def _populate_npt(retrieved: FolderData, tmp_path: Path, n_frames: int = 3) -> None:
    """Populate FolderData with a complete NPT file set."""
    traj_path = tmp_path / "trajectory.extxyz"
    _make_npt_trajectory(traj_path, n_frames=n_frames)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=n_frames, include_pressure=True)
    _store(retrieved, "statistics.jsonl", stat_path)

    # Use last trajectory frame as final state (identity match)
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, match_last_frame=last_frame,
                      step=last_frame.info["step"],
                      time_fs=last_frame.info["time_fs"])
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    last_step = (n_frames - 1) * 10
    _make_summary(
        summary_path, status="completed",
        trajectory_frames=n_frames,
        statistics_records=n_frames,
        steps_completed=last_step,
        steps_requested=last_step,
        last_valid_trajectory_step=last_step,
    )
    _store(retrieved, "run_summary.json", summary_path)


# ---------------------------------------------------------------------------
# 1. Success tests
# ---------------------------------------------------------------------------

def test_md_parser_nve_success(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """MdParser produces all typed outputs for a successful NVE run."""
    retrieved = FolderData()
    _populate_nve(retrieved, tmp_path, n_frames=5)
    parser, exit_code = _run_parser(aiida_localhost, retrieved)

    assert exit_code == ExitCode(0)

    from aiida.orm import ArrayData, Dict, SinglefileData, StructureData, TrajectoryData

    traj = parser.outputs["trajectory"]
    assert isinstance(traj, TrajectoryData)
    assert "potential_energy" in traj.get_arraynames()
    assert "forces" in traj.get_arraynames()
    assert "velocities" in traj.get_arraynames()
    assert traj.base.attributes.get("units")["potential_energy"] == "eV"
    assert traj.base.attributes.get("units")["forces"] == "eV / Angstrom"

    from ase import units as ase_units
    from ase.io import read as ase_read

    raw_frames = ase_read(str(tmp_path / "trajectory.extxyz"), index=":")
    expected_first_velocity = np.asarray(
        raw_frames[0].get_velocities(), dtype=float
    ) * ase_units.fs
    np.testing.assert_allclose(
        traj.get_array("velocities")[0], expected_first_velocity
    )
    assert traj.base.attributes.get("units")["velocities"] == "Angstrom / fs"

    final_state = parser.outputs["final_state"]
    expected_final_velocity = np.asarray(
        raw_frames[-1].get_velocities(), dtype=float
    ) * ase_units.fs
    np.testing.assert_allclose(
        final_state.get_array("velocities")[0], expected_final_velocity
    )
    assert (
        final_state.base.attributes.get("units")["velocities"]
        == "Angstrom / fs"
    )

    stats = parser.outputs["statistics"]
    assert isinstance(stats, ArrayData)
    assert "potential_energy_eV" in stats.get_arraynames()
    assert stats.base.attributes.get("statistics_schema_version") == 1
    assert stats.base.attributes.get("units")["potential_energy_eV"] == "eV"

    final_struct = parser.outputs["final_structure"]
    assert isinstance(final_struct, StructureData)

    final_state = parser.outputs["final_state"]
    assert isinstance(final_state, TrajectoryData)

    results = parser.outputs["results"]
    assert isinstance(results, Dict)
    assert results["status"] == "completed"

    assert isinstance(parser.outputs["trajectory_file"], SinglefileData)
    assert isinstance(parser.outputs["statistics_file"], SinglefileData)
    assert isinstance(parser.outputs["final_state_file"], SinglefileData)
    assert isinstance(parser.outputs["summary_file"], SinglefileData)


def test_md_parser_nve_null_pressure_success(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """NVE statistics with pressure_GPa=null and stress_eV_A3=null succeeds.

    Task-2/3 NVE runners emit these keys as consistently null.
    """
    retrieved = FolderData()
    _populate_nve(retrieved, tmp_path, n_frames=3, null_pressure=True)
    parser, exit_code = _run_parser(aiida_localhost, retrieved)

    assert exit_code == ExitCode(0)
    from aiida.orm import ArrayData
    stats = parser.outputs["statistics"]
    assert isinstance(stats, ArrayData)
    # All-null pressure/stress should NOT be materialized as arrays
    assert "pressure_GPa" not in stats.get_arraynames()
    assert "stress_eV_A3" not in stats.get_arraynames()


def test_md_parser_npt_with_stress(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """MdParser handles NPT trajectory with stress arrays."""
    retrieved = FolderData()
    _populate_npt(retrieved, tmp_path, n_frames=3)
    parser, exit_code = _run_parser(aiida_localhost, retrieved)

    assert exit_code == ExitCode(0)

    traj = parser.outputs["trajectory"]
    assert "stress" in traj.get_arraynames()
    stress = traj.get_array("stress")
    assert stress.shape == (3, 6)

    stats = parser.outputs["statistics"]
    assert "pressure_GPa" in stats.get_arraynames()
    assert "stress_eV_A3" in stats.get_arraynames()


# ---------------------------------------------------------------------------
# 2. Missing required success artifact → 350
# ---------------------------------------------------------------------------

def test_md_parser_completed_missing_trajectory_350(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Completed summary but trajectory.extxyz absent → 350."""
    retrieved = FolderData()
    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=3)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, step=20, time_fs=20.0)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path, status="completed",
        trajectory_frames=3, statistics_records=3,
        steps_completed=20, steps_requested=20,
        last_valid_trajectory_step=20,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_MISSING_OUTPUT


def test_md_parser_completed_missing_statistics_350(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Completed summary but statistics.jsonl absent → 350."""
    retrieved = FolderData()
    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=3)
    _store(retrieved, "trajectory.extxyz", traj_path)

    # Use last trajectory frame as final state (identity match)
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, match_last_frame=last_frame,
                      step=last_frame.info["step"],
                      time_fs=last_frame.info["time_fs"])
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path, status="completed",
        trajectory_frames=3, statistics_records=3,
        steps_completed=20, steps_requested=20,
        last_valid_trajectory_step=20,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_MISSING_OUTPUT


def test_md_parser_completed_missing_final_state_350(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Completed summary but final_state.extxyz absent → 350."""
    retrieved = FolderData()
    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=3)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=3)
    _store(retrieved, "statistics.jsonl", stat_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path, status="completed",
        trajectory_frames=3, statistics_records=3,
        steps_completed=20, steps_requested=20,
        last_valid_trajectory_step=20,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_MISSING_OUTPUT


# ---------------------------------------------------------------------------
# 3. Missing / malformed summary tests
# ---------------------------------------------------------------------------

def test_md_parser_missing_summary(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Missing run_summary.json returns ERROR_MISSING_OUTPUT."""
    retrieved = FolderData()
    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_MISSING_OUTPUT


def test_md_parser_malformed_summary_not_json(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Malformed JSON in run_summary.json returns 360 but still materializes raw files."""
    retrieved = FolderData()
    _store_bytes(retrieved, "run_summary.json", b"not json at all")
    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
    assert "summary_file" in parser.outputs
    assert "trajectory_file" in parser.outputs


def test_md_parser_malformed_summary_not_mapping(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Summary JSON that is not a dict returns 360."""
    retrieved = FolderData()
    _store_bytes(retrieved, "run_summary.json", json.dumps([1, 2, 3]).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_summary_missing_schema_version(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Summary missing schema_version returns 360."""
    retrieved = FolderData()
    summary = {"status": "completed", "failure_kind": None}
    _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_summary_schema_version_not_int(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """schema_version=True (bool), 1.0 (float), '1' (str) all return 360."""
    for bad_val in [True, 1.0, "1", 2]:
        retrieved = FolderData()
        summary = {"schema_version": bad_val, "status": "completed", "failure_kind": None}
        _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())
        parser, exit_code = _run_parser(aiida_localhost, retrieved)
        assert exit_code.status == 360, f"schema_version={bad_val!r} should yield 360"


def test_md_parser_summary_bad_status(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Summary with unknown status returns 360."""
    retrieved = FolderData()
    summary = {"schema_version": 1, "status": "exploded", "failure_kind": None}
    _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_summary_failed_without_failure_kind(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Failed summary with failure_kind=None returns 360."""
    retrieved = FolderData()
    summary = {"schema_version": 1, "status": "failed", "failure_kind": None}
    _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_summary_unknown_failure_kind(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Failed summary with unknown failure_kind returns 360."""
    retrieved = FolderData()
    summary = {"schema_version": 1, "status": "failed", "failure_kind": "BOGUS"}
    _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_summary_completed_with_failure_kind(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Completed summary with non-None failure_kind returns 360."""
    retrieved = FolderData()
    summary = {
        "schema_version": 1, "status": "completed",
        "failure_kind": "ERROR_DYNAMICS_FAILED",
        "steps_requested": 40, "steps_completed": 40,
        "last_valid_trajectory_step": 40,
        "trajectory_frames": 5, "statistics_records": 5,
    }
    _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_summary_bad_counter_type(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Summary with non-integer counter returns 360."""
    retrieved = FolderData()
    summary = {
        "schema_version": 1, "status": "completed", "failure_kind": None,
        "steps_requested": "forty", "steps_completed": 40,
        "last_valid_trajectory_step": 40,
        "trajectory_frames": 5, "statistics_records": 5,
    }
    _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_summary_steps_completed_gt_requested(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """steps_completed > steps_requested returns 360."""
    retrieved = FolderData()
    summary = {
        "schema_version": 1, "status": "completed", "failure_kind": None,
        "steps_requested": 10, "steps_completed": 50,
        "last_valid_trajectory_step": 50,
        "trajectory_frames": 5, "statistics_records": 5,
    }
    _store_bytes(retrieved, "run_summary.json", json.dumps(summary).encode())

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


# ---------------------------------------------------------------------------
# 4. Remote failure with partial outputs
# ---------------------------------------------------------------------------

def test_md_parser_dynamics_failure_with_partial_outputs(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """A failed summary preserves valid partial typed outputs."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path,
        status="failed",
        failure_kind="ERROR_DYNAMICS_FAILED",
        message="Non-finite positions at step 21",
        steps_completed=20,
        last_valid_trajectory_step=10,
        trajectory_frames=2,
        statistics_records=2,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_DYNAMICS_FAILED

    assert "trajectory" in parser.outputs
    assert "statistics" in parser.outputs
    assert parser.outputs["results"]["status"] == "failed"
    assert "final_structure" not in parser.outputs


def test_md_parser_model_load_failure(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """ERROR_MODEL_LOAD_FAILED maps to exit code 310."""
    retrieved = FolderData()
    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path,
        status="failed",
        failure_kind="ERROR_MODEL_LOAD_FAILED",
        message="CUDA out of memory",
        steps_completed=0, last_valid_trajectory_step=0,
        trajectory_frames=0, statistics_records=0,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_MODEL_LOAD_FAILED


def test_md_parser_integrator_setup_failure(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """ERROR_INTEGRATOR_SETUP_FAILED maps to exit code 320."""
    retrieved = FolderData()
    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path,
        status="failed",
        failure_kind="ERROR_INTEGRATOR_SETUP_FAILED",
        steps_completed=0, last_valid_trajectory_step=0,
        trajectory_frames=0, statistics_records=0,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_INTEGRATOR_SETUP_FAILED


def test_md_parser_invalid_protocol_failure(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """ERROR_INVALID_PROTOCOL maps to exit code 320."""
    retrieved = FolderData()
    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path,
        status="failed",
        failure_kind="ERROR_INVALID_PROTOCOL",
        message="invalid protocol",
        steps_completed=0, last_valid_trajectory_step=0,
        trajectory_frames=0, statistics_records=0,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_INTEGRATOR_SETUP_FAILED


# ---------------------------------------------------------------------------
# 5. Incomplete run
# ---------------------------------------------------------------------------

def test_md_parser_incomplete_run(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Fewer completed than requested steps returns ERROR_INCOMPLETE_RUN."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=3)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=3)
    _store(retrieved, "statistics.jsonl", stat_path)

    # Use last trajectory frame as final state (identity match)
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, match_last_frame=last_frame,
                      step=last_frame.info["step"],
                      time_fs=last_frame.info["time_fs"])
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path, status="completed",
        steps_completed=20, steps_requested=50,
        last_valid_trajectory_step=20,
        trajectory_frames=3, statistics_records=3,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code == parser.exit_codes.ERROR_INCOMPLETE_RUN
    assert "final_structure" not in parser.outputs


# ---------------------------------------------------------------------------
# 6. Counter mismatch (completed, no truncation) → 360
# ---------------------------------------------------------------------------

def test_md_parser_counter_mismatch_completed_360(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Completed summary with trajectory_frames mismatch returns 360.

    No truncation flag is set because the parser did not discard any record.
    """
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, step=40, time_fs=40.0)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path, status="completed",
        trajectory_frames=3,  # wrong: actual is 5
        statistics_records=5,
        steps_completed=40, steps_requested=40,
        last_valid_trajectory_step=40,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
    # No truncation flag — this is counter mismatch, not recovery
    results = parser.outputs["results"]
    assert results.get("truncated_trajectory") is False


# ---------------------------------------------------------------------------
# 7. Trajectory validation errors
# ---------------------------------------------------------------------------

def test_md_parser_trajectory_missing_energy(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Frame missing MACE_energy returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(42)
    frame0 = atoms.copy()
    frame0.info["MACE_energy"] = -10.0
    frame0.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    frame0.info["step"] = 0
    frame0.info["time_fs"] = 0.0
    frame0.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    write(str(traj_path), frame0, format="extxyz")
    frame1 = atoms.copy()
    frame1.positions += 0.01
    frame1.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    frame1.info["step"] = 10
    frame1.info["time_fs"] = 10.0
    frame1.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    write(str(traj_path), frame1, format="extxyz", append=True)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_trajectory_non_finite_positions(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Non-finite positions in trajectory returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(42)
    frame0 = atoms.copy()
    frame0.info["MACE_energy"] = -10.0
    frame0.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    frame0.info["step"] = 0
    frame0.info["time_fs"] = 0.0
    frame0.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    write(str(traj_path), frame0, format="extxyz")

    frame1 = atoms.copy()
    frame1.positions[0, 0] = np.nan
    frame1.info["MACE_energy"] = -10.0
    frame1.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    frame1.info["step"] = 10
    frame1.info["time_fs"] = 10.0
    frame1.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    write(str(traj_path), frame1, format="extxyz", append=True)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_trajectory_non_increasing_steps(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Non-increasing step IDs in trajectory returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(42)
    for step_val in [0, 10, 5]:  # 5 < 10 = bad
        frame = atoms.copy()
        frame.positions += rng.normal(scale=0.01, size=frame.positions.shape)
        frame.info["MACE_energy"] = -10.0
        frame.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame), 3))
        frame.info["step"] = step_val
        frame.info["time_fs"] = step_val * 1.0
        frame.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame), 3))
        write(str(traj_path), frame, format="extxyz", append=traj_path.exists())
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=3)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=3, statistics_records=3,
                  steps_completed=30, steps_requested=30,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_trajectory_species_mismatch(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Species mismatch between frames returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    rng = np.random.default_rng(42)

    frame0 = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    frame0.info["MACE_energy"] = -10.0
    frame0.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    frame0.info["step"] = 0
    frame0.info["time_fs"] = 0.0
    frame0.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    write(str(traj_path), frame0, format="extxyz")

    frame1 = bulk("Al", "fcc", a=4.0, cubic=True) * (2, 2, 2)
    frame1.info["MACE_energy"] = -5.0
    frame1.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    frame1.info["step"] = 10
    frame1.info["time_fs"] = 10.0
    frame1.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    write(str(traj_path), frame1, format="extxyz", append=True)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_trajectory_step_exceeds_steps_completed(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Step ID > steps_completed returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(42)
    frame0 = atoms.copy()
    frame0.info["MACE_energy"] = -10.0
    frame0.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    frame0.info["step"] = 999
    frame0.info["time_fs"] = 0.0
    frame0.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    write(str(traj_path), frame0, format="extxyz")
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=1)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=1, statistics_records=1,
                  steps_completed=10, steps_requested=10,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_trajectory_stress_inconsistent(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Stress present in frame 0 but absent in frame 1 returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(42)

    frame0 = atoms.copy()
    frame0.info["MACE_energy"] = -10.0
    frame0.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    frame0.info["MACE_stress"] = rng.normal(scale=0.01, size=6)
    frame0.info["step"] = 0
    frame0.info["time_fs"] = 0.0
    frame0.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame0), 3))
    write(str(traj_path), frame0, format="extxyz")

    frame1 = atoms.copy()
    frame1.positions += 0.01
    frame1.info["MACE_energy"] = -10.0
    frame1.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    # NO stress
    frame1.info["step"] = 10
    frame1.info["time_fs"] = 10.0
    frame1.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame1), 3))
    write(str(traj_path), frame1, format="extxyz", append=True)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


# ---------------------------------------------------------------------------
# 8. Statistics validation errors
# ---------------------------------------------------------------------------

def test_md_parser_statistics_empty(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Empty statistics JSONL returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    _store_bytes(retrieved, "statistics.jsonl", b"\n")

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_statistics_non_finite_energy(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Non-finite energy in statistics returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    with open(stat_path, "w") as f:
        for i in range(2):
            record = {
                "step": i * 10,
                "time_fs": i * 10.0,
                "potential_energy_eV": float("nan") if i == 1 else -10.0,
                "kinetic_energy_eV": 0.5,
                "total_energy_eV": -9.5,
                "temperature_K": 300.0,
                "volume_A3": 46.656,
            }
            f.write(json.dumps(record) + "\n")
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_statistics_malformed_middle_line(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Malformed JSONL in the middle is corruption → 360, not tail recovery."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=3)
    _store(retrieved, "trajectory.extxyz", traj_path)

    # 3 lines: valid, INVALID (newline-terminated), valid
    lines = []
    for i in range(3):
        rec = {
            "step": i * 10, "time_fs": i * 10.0,
            "potential_energy_eV": -10.0, "kinetic_energy_eV": 0.5,
            "total_energy_eV": -9.5, "temperature_K": 300.0, "volume_A3": 46.656,
        }
        lines.append(json.dumps(rec))
    lines[1] = "NOT JSON"  # middle corruption, still newline-terminated
    _store_bytes(retrieved, "statistics.jsonl", ("\n".join(lines) + "\n").encode())

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=3, statistics_records=3,
                  steps_completed=30, steps_requested=30,
                  last_valid_trajectory_step=20)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_statistics_malformed_newline_terminated_last(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Malformed last line WITH trailing newline is corruption → 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    # 2 lines: valid, INVALID (newline-terminated = not unterminated tail)
    lines = []
    rec = {
        "step": 0, "time_fs": 0.0,
        "potential_energy_eV": -10.0, "kinetic_energy_eV": 0.5,
        "total_energy_eV": -9.5, "temperature_K": 300.0, "volume_A3": 46.656,
    }
    lines.append(json.dumps(rec))
    lines.append("NOT JSON")
    _store_bytes(retrieved, "statistics.jsonl", ("\n".join(lines) + "\n").encode())

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_statistics_mixed_null_pressure(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Mixed null/non-null pressure_GPa across records → 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    with open(stat_path, "w") as f:
        # Record 0: null pressure
        rec0 = {
            "step": 0, "time_fs": 0.0,
            "potential_energy_eV": -10.0, "kinetic_energy_eV": 0.5,
            "total_energy_eV": -9.5, "temperature_K": 300.0, "volume_A3": 46.656,
            "pressure_GPa": None, "stress_eV_A3": None,
        }
        f.write(json.dumps(rec0) + "\n")
        # Record 1: finite pressure
        rec1 = {
            "step": 10, "time_fs": 10.0,
            "potential_energy_eV": -9.99, "kinetic_energy_eV": 0.5,
            "total_energy_eV": -9.49, "temperature_K": 300.0, "volume_A3": 46.656,
            "pressure_GPa": 0.1, "stress_eV_A3": [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
        }
        f.write(json.dumps(rec1) + "\n")
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


# ---------------------------------------------------------------------------
# 9. Final state validation
# ---------------------------------------------------------------------------

def test_md_parser_final_state_mismatched_species(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Final state with different species than trajectory returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    atoms_al = bulk("Al", "fcc", a=4.0, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(99)
    atoms_al.info["MACE_energy"] = -5.0
    atoms_al.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(atoms_al), 3))
    atoms_al.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(atoms_al), 3))
    write(str(final_path), atoms_al, format="extxyz")
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_final_state_missing_energy(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Final state missing MACE_energy returns 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(99)
    atoms.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(atoms), 3))
    atoms.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(atoms), 3))
    write(str(final_path), atoms, format="extxyz")
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=2, statistics_records=2,
                  steps_completed=20, steps_requested=20,
                  last_valid_trajectory_step=10)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_final_state_malformed_present_without_trajectory(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Final_state present but malformed, trajectory absent: 360 from final_state, not silent skip."""
    retrieved = FolderData()

    # Malformed final_state
    _store_bytes(retrieved, "final_state.extxyz", b"GARBAGE")

    # Valid statistics and summary
    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=3)
    _store(retrieved, "statistics.jsonl", stat_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path, status="failed",
        failure_kind="ERROR_DYNAMICS_FAILED",
        steps_completed=20, last_valid_trajectory_step=20,
        trajectory_frames=0, statistics_records=3,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    # Malformed present final_state → 360 (not the remote failure exit)
    assert exit_code.status == 360


# ---------------------------------------------------------------------------
# 10. Truncation: trailing incomplete record recovery
# ---------------------------------------------------------------------------

def test_md_parser_truncated_extxyz_recovers_prefix(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Genuine incomplete trailing extxyz tail: recovered prefix published,
    truncation flag set, counter mismatch → 360.
    """
    retrieved = FolderData()

    # Write 3 valid frames, then truncate to corrupt the 3rd
    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=3)
    content = traj_path.read_text()
    truncated = content[:int(len(content) * 0.7)]
    _store_bytes(retrieved, "trajectory.extxyz", truncated.encode())

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=3)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=3, statistics_records=3,
                  steps_completed=30, steps_requested=30,
                  last_valid_trajectory_step=20)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    # Counter mismatch (2 parsed vs 3 in summary) → 360
    assert exit_code.status == 360
    # Typed trajectory prefix is published
    assert "trajectory" in parser.outputs
    from aiida.orm import TrajectoryData
    traj = parser.outputs["trajectory"]
    assert isinstance(traj, TrajectoryData)
    assert len(traj.get_stepids()) == 2
    # Truncation flag set
    results = parser.outputs["results"]
    assert results.get("truncated_trajectory") is True


def test_md_parser_truncated_statistics_recovers_prefix(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Genuine incomplete trailing JSONL tail: recovered prefix published,
    truncation flag set, counter mismatch → 360.
    """
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=3)
    _store(retrieved, "trajectory.extxyz", traj_path)

    # Write 3 valid records then truncate (no trailing newline = unterminated)
    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=3)
    content = stat_path.read_text()
    truncated = content[:int(len(content) * 0.8)]
    # Remove trailing newline to make it genuinely unterminated
    truncated = truncated.rstrip("\n")
    _store_bytes(retrieved, "statistics.jsonl", truncated.encode())

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=3, statistics_records=3,
                  steps_completed=30, steps_requested=30,
                  last_valid_trajectory_step=20)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
    # Valid prefix statistics published
    assert "statistics" in parser.outputs
    from aiida.orm import ArrayData
    stats = parser.outputs["statistics"]
    assert isinstance(stats, ArrayData)
    assert len(stats.get_array("step")) == 2
    # Truncation flag set
    results = parser.outputs["results"]
    assert results.get("truncated_statistics") is True


def test_md_parser_non_tail_corruption_returns_360(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Non-tail corruption (mid-file byte flip) returns 360 without recovery."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    content = bytearray(traj_path.read_bytes())
    mid = len(content) // 2
    content[mid:mid + 10] = b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    _store_bytes(retrieved, "trajectory.extxyz", bytes(content))

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, step=40, time_fs=40.0)
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


# ---------------------------------------------------------------------------
# 11. Raw file materialization before early return
# ---------------------------------------------------------------------------

def test_md_parser_raw_files_materialized_before_early_return(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Raw SinglefileData outputs are materialized even when summary is malformed."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=2)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=2)
    _store(retrieved, "statistics.jsonl", stat_path)

    _store_bytes(retrieved, "run_summary.json", b"NOT JSON")

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
    assert "trajectory_file" in parser.outputs
    assert "statistics_file" in parser.outputs
    assert "summary_file" in parser.outputs
    assert "trajectory" not in parser.outputs
    assert "statistics" not in parser.outputs
    assert "results" not in parser.outputs


# ---------------------------------------------------------------------------
# Finding 6: Final-state identity comparison (positions, cell, velocities, etc.)
# ---------------------------------------------------------------------------

def test_md_parser_final_state_position_mismatch_returns_360(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Final state with different positions than last trajectory frame → 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    # Build final state with DIFFERENT positions than last trajectory frame
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    bad_final = last_frame.copy()
    bad_final.positions += 1.0  # shift all positions
    bad_final.info["step"] = last_frame.info["step"]
    bad_final.info["time_fs"] = last_frame.info["time_fs"]
    final_path = tmp_path / "final_state.extxyz"
    write(str(final_path), bad_final, format="extxyz")
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_final_state_energy_mismatch_returns_360(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Final state with different energy than last trajectory frame → 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    bad_final = last_frame.copy()
    bad_final.info["MACE_energy"] = last_frame.info["MACE_energy"] + 100.0  # wrong energy
    bad_final.info["step"] = last_frame.info["step"]
    bad_final.info["time_fs"] = last_frame.info["time_fs"]
    final_path = tmp_path / "final_state.extxyz"
    write(str(final_path), bad_final, format="extxyz")
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360


def test_md_parser_final_state_forces_mismatch_returns_360(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Final state with different forces than last trajectory frame → 360."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    bad_final = last_frame.copy()
    bad_final.info["MACE_forces"] = last_frame.info["MACE_forces"] + 1.0  # wrong forces
    bad_final.info["step"] = last_frame.info["step"]
    bad_final.info["time_fs"] = last_frame.info["time_fs"]
    final_path = tmp_path / "final_state.extxyz"
    write(str(final_path), bad_final, format="extxyz")
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360

# ---------------------------------------------------------------------------
# Finding 5: NPT stress consistency
# ---------------------------------------------------------------------------

def test_md_parser_npt_missing_stress_trajectory_returns_360(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """NPT ensemble requires stress in trajectory; NVE trajectory (no stress) + NPT summary → 360."""
    retrieved = FolderData()

    # Use NVE trajectory (no stress) but create NPT summary
    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    _store(retrieved, "trajectory.extxyz", traj_path)

    # NPT statistics with pressure
    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5, include_pressure=True)
    _store(retrieved, "statistics.jsonl", stat_path)

    # Build final state matching last trajectory frame
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(final_path, match_last_frame=last_frame,
                      step=last_frame.info["step"],
                      time_fs=last_frame.info["time_fs"])
    _store(retrieved, "final_state.extxyz", final_path)

    # NPT summary with ensemble='npt'
    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40,
                  ensemble="npt")
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
    results = parser.outputs["results"].get_dict()
    defects = results.get("parser_defects", [])
    assert any("NPT" in d and "stress" in d for d in defects)


# ---------------------------------------------------------------------------
# Finding 6: Gate final_state emission on identity defects
# ---------------------------------------------------------------------------

def test_md_parser_mismatched_final_state_not_emitted(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Final state with positions mismatched from trajectory should NOT be emitted as output."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    # Build final state with DIFFERENT positions than last trajectory frame
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    bad_final = last_frame.copy()
    bad_final.positions += 1.0  # shift all positions
    bad_final.info["step"] = last_frame.info["step"]
    bad_final.info["time_fs"] = last_frame.info["time_fs"]
    final_path = tmp_path / "final_state.extxyz"
    write(str(final_path), bad_final, format="extxyz")
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
    assert "final_state" not in parser.outputs


def test_md_parser_step_mismatched_final_state_not_emitted(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """A final state rejected for its endpoint step is not reusable output."""
    retrieved = FolderData()

    traj_path = tmp_path / "trajectory.extxyz"
    _make_nve_trajectory(traj_path, n_frames=5)
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    from ase.io import read as ase_read

    last_frame = ase_read(str(traj_path), index=":")[-1]
    final_path = tmp_path / "final_state.extxyz"
    _make_final_state(
        final_path,
        match_last_frame=last_frame,
        step=last_frame.info["step"] - 1,
        time_fs=last_frame.info["time_fs"],
    )
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(
        summary_path,
        status="completed",
        trajectory_frames=5,
        statistics_records=5,
        steps_completed=40,
        steps_requested=40,
        last_valid_trajectory_step=40,
    )
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
    assert "final_state" not in parser.outputs


# ---------------------------------------------------------------------------
# Finding 10: Absolute tolerance in identity comparison
# ---------------------------------------------------------------------------

def test_md_parser_final_state_absolute_tolerance(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Energy difference of 0.5 eV with large base energy (~-100000) should fail with rtol=0."""
    retrieved = FolderData()

    # Build trajectory with large MACE_energy values
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    traj_path = tmp_path / "trajectory.extxyz"
    rng = np.random.default_rng(42)
    for step in range(5):
        frame = atoms.copy()
        frame.positions += rng.normal(scale=0.01, size=frame.positions.shape)
        frame.info["MACE_energy"] = -100000.0 + step * 0.01
        frame.info["MACE_forces"] = rng.normal(scale=0.1, size=(len(frame), 3))
        frame.info["step"] = step * 10
        frame.info["time_fs"] = step * 10.0
        frame.arrays[" velocities"] = rng.normal(scale=0.1, size=(len(frame), 3))
        write(str(traj_path), frame, format="extxyz", append=traj_path.exists())
    _store(retrieved, "trajectory.extxyz", traj_path)

    stat_path = tmp_path / "statistics.jsonl"
    _make_statistics(stat_path, n_records=5)
    _store(retrieved, "statistics.jsonl", stat_path)

    # Build final state from last frame but with energy changed by 0.5 eV
    from ase.io import read as ase_read
    frames = ase_read(str(traj_path), index=":")
    last_frame = frames[-1]
    bad_final = last_frame.copy()
    bad_final.info["MACE_energy"] = last_frame.info["MACE_energy"] + 0.5
    bad_final.info["step"] = last_frame.info["step"]
    bad_final.info["time_fs"] = last_frame.info["time_fs"]
    final_path = tmp_path / "final_state.extxyz"
    write(str(final_path), bad_final, format="extxyz")
    _store(retrieved, "final_state.extxyz", final_path)

    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360

# ---------------------------------------------------------------------------
# Finding 3: model_hash required for completed
# ---------------------------------------------------------------------------

def test_md_parser_completed_missing_model_hash_returns_360(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """Completed summary without model_hash key returns 360."""
    from aiida.orm import FolderData
    retrieved = FolderData()
    _populate_nve(retrieved, tmp_path)

    # Overwrite summary with one that lacks model_hash
    summary_path = tmp_path / "run_summary.json"
    _make_summary(summary_path, status="completed",
                  model_hash=None,
                  trajectory_frames=5, statistics_records=5,
                  steps_completed=40, steps_requested=40,
                  last_valid_trajectory_step=40)
    _store(retrieved, "run_summary.json", summary_path)

    parser, exit_code = _run_parser(aiida_localhost, retrieved)
    assert exit_code.status == 360
