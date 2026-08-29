"""Calculator-independent dynamics tests for run_dynamics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from aiida_mace.md_protocol import build_protocol
from aiida_mace.utils.run_md import Writers, run_dynamics


def _make_atoms() -> "Atoms":
    """Small periodic Cu system for EMT."""
    from ase import Atoms
    return bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)


def _nve_protocol(steps: int = 10, interval: int = 2) -> dict:
    """Minimal NVE protocol."""
    return build_protocol(
        integrator="velocity_verlet",
        steps=steps,
        timestep_fs=1.0,
        integrator_parameters={},
        output={"trajectory_interval": interval, "statistics_interval": interval},
    )


def test_run_dynamics_nve_basic(tmp_path: Path) -> None:
    """VelocityVerlet NVE produces finite positions, energies, and forces."""
    atoms = _make_atoms()
    atoms.calc = EMT()
    protocol = _nve_protocol(steps=10, interval=2)

    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_dynamics(atoms, atoms.calc, protocol, writers)

    assert summary["status"] == "completed"
    assert summary["steps_completed"] == 10

    # Trajectory file has frames
    from ase.io import read
    frames = read(str(tmp_path / "trajectory.extxyz"), index=":")
    assert len(frames) >= 5  # initial + every 2 steps + final

    # Every frame has finite energy and forces
    for frame in frames:
        assert np.isfinite(frame.get_potential_energy())
        forces = frame.get_forces()
        assert forces.shape == (len(atoms), 3)
        assert np.all(np.isfinite(forces))


def _nvt_protocol(integrator: str = "langevin", steps: int = 20, interval: int = 5) -> dict:
    """Minimal NVT protocol."""
    params: dict = {}
    if integrator == "langevin":
        params["friction_per_fs"] = 0.01
    elif integrator == "andersen":
        params["collision_probability"] = 0.1
    elif integrator == "bussi":
        params["taut_fs"] = 100.0
    elif integrator == "nose_hoover_chain":
        params["tdamp_fs"] = 100.0
    return build_protocol(
        integrator=integrator,
        steps=steps,
        timestep_fs=1.0,
        integrator_parameters=params,
        temperature_K=300.0,
        output={"trajectory_interval": interval, "statistics_interval": interval},
    )


def _npt_protocol(integrator: str = "mtk", steps: int = 20, interval: int = 5) -> dict:
    """Minimal NPT protocol."""
    params: dict = {"tdamp_fs": 100.0, "pdamp_fs": 100.0}
    if integrator == "masked_mtk":
        params["mask"] = [True, True, True]
    return build_protocol(
        integrator=integrator,
        steps=steps,
        timestep_fs=1.0,
        integrator_parameters=params,
        temperature_K=300.0,
        pressure_GPa=0.0,
        output={"trajectory_interval": interval, "statistics_interval": interval},
    )


@pytest.mark.parametrize("integrator", ["langevin", "andersen", "bussi", "nose_hoover_chain"])
def test_run_dynamics_nvt(integrator: str, tmp_path: Path) -> None:
    """NVT integrators produce finite state with temperature coupling."""
    atoms = _make_atoms()
    atoms.calc = EMT()
    protocol = _nvt_protocol(integrator)

    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_dynamics(atoms, atoms.calc, protocol, writers)

    assert summary["status"] == "completed"
    assert summary["steps_completed"] == 20

    # Check temperature is nonzero (thermalized)
    import json
    with open(tmp_path / "statistics.jsonl") as f:
        records = [json.loads(line) for line in f]
    assert len(records) > 0
    assert all(r["temperature_K"] > 0 for r in records)


@pytest.mark.parametrize("integrator", ["isotropic_mtk", "mtk", "masked_mtk"])
def test_run_dynamics_npt(integrator: str, tmp_path: Path) -> None:
    """NPT integrators produce stress and cell response."""
    atoms = _make_atoms()
    atoms.calc = EMT()
    protocol = _npt_protocol(integrator)

    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_dynamics(atoms, atoms.calc, protocol, writers)

    assert summary["status"] == "completed"
    assert summary["steps_completed"] == 20

    # NPT frames must have stress
    from ase.io import read
    frames = read(str(tmp_path / "trajectory.extxyz"), index=":")
    assert len(frames) > 0
    for frame in frames:
        assert "MACE_stress" in frame.info
        stress = frame.info["MACE_stress"]
        assert stress.shape == (6,)
        assert np.all(np.isfinite(stress))


def test_run_dynamics_final_step_not_aligned(tmp_path: Path) -> None:
    """Final step is recorded even when not divisible by interval."""
    atoms = _make_atoms()
    atoms.calc = EMT()
    protocol = _nve_protocol(steps=10, interval=3)

    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_dynamics(atoms, atoms.calc, protocol, writers)

    from ase.io import read
    frames = read(str(tmp_path / "trajectory.extxyz"), index=":")
    # Steps: 0, 3, 6, 9, 10 (final)
    steps_recorded = [f.info["step"] for f in frames]
    assert 10 in steps_recorded  # final step always recorded


def test_warm_start_nve_continuity(tmp_path: Path) -> None:
    """5+5 warm-start NVE matches continuous 10-step run within tolerance."""
    from aiida_mace.md_protocol import build_protocol
    from ase.io import read

    # Use deterministic 300 K initialisation so atoms genuinely evolve.
    init = {"mode": "fresh", "initial_temperature_K": 300.0, "seed": 42,
            "remove_translation": True, "remove_rotation": False}
    out = {"trajectory_interval": 1, "statistics_interval": 1}

    # --- Segment 1: first 5 steps ---
    atoms = _make_atoms()
    atoms.calc = EMT()
    protocol1 = build_protocol(
        integrator="velocity_verlet", steps=5, timestep_fs=1.0,
        integrator_parameters={}, initialization=init,
        output=out,
    )
    run_dir_1 = tmp_path / "run1"
    run_dir_1.mkdir()
    writers1 = Writers(
        trajectory_path=run_dir_1 / "trajectory.extxyz",
        statistics_path=run_dir_1 / "statistics.jsonl",
        final_state_path=run_dir_1 / "final_state.extxyz",
        summary_path=run_dir_1 / "run_summary.json",
    )
    run_dynamics(atoms, atoms.calc, protocol1, writers1)
    final1 = read(str(run_dir_1 / "final_state.extxyz"))

    # --- Segment 2: continue 5 more steps from final state (warm start) ---
    protocol2 = build_protocol(
        integrator="velocity_verlet", steps=5, timestep_fs=1.0,
        integrator_parameters={},
        initialization={"mode": "warm_start"},
        output=out,
    )
    run_dir_2 = tmp_path / "run2"
    run_dir_2.mkdir()
    writers2 = Writers(
        trajectory_path=run_dir_2 / "trajectory.extxyz",
        statistics_path=run_dir_2 / "statistics.jsonl",
        final_state_path=run_dir_2 / "final_state.extxyz",
        summary_path=run_dir_2 / "run_summary.json",
    )
    run_dynamics(final1, EMT(), protocol2, writers2)

    # --- Continuous reference: single 10-step run from the same initial state ---
    atoms_cont = _make_atoms()
    atoms_cont.calc = EMT()
    protocol_cont = build_protocol(
        integrator="velocity_verlet", steps=10, timestep_fs=1.0,
        integrator_parameters={}, initialization=init,
        output=out,
    )
    run_dir_c = tmp_path / "continuous"
    run_dir_c.mkdir()
    writers_c = Writers(
        trajectory_path=run_dir_c / "trajectory.extxyz",
        statistics_path=run_dir_c / "statistics.jsonl",
        final_state_path=run_dir_c / "final_state.extxyz",
        summary_path=run_dir_c / "run_summary.json",
    )
    run_dynamics(atoms_cont, atoms_cont.calc, protocol_cont, writers_c)

    # --- Compare: warm-start must match continuous ---
    final_warm = read(str(run_dir_2 / "final_state.extxyz"))
    final_cont = read(str(run_dir_c / "final_state.extxyz"))
    # Tolerance 1e-7 accounts for extxyz write/read round-trip precision loss
    np.testing.assert_allclose(
        final_warm.get_positions(),
        final_cont.get_positions(),
        atol=1e-7,
    )

    # --- Negative check: a broken restart (cold fresh start) would differ ---
    atoms_broken = final1.copy()
    atoms_broken.calc = EMT()
    protocol_broken = build_protocol(
        integrator="velocity_verlet", steps=5, timestep_fs=1.0,
        integrator_parameters={},
        initialization={"mode": "fresh", "initial_temperature_K": 300.0,
                        "seed": 99, "remove_translation": True,
                        "remove_rotation": False},
        output=out,
    )
    run_dir_b = tmp_path / "broken"
    run_dir_b.mkdir()
    writers_b = Writers(
        trajectory_path=run_dir_b / "trajectory.extxyz",
        statistics_path=run_dir_b / "statistics.jsonl",
        final_state_path=run_dir_b / "final_state.extxyz",
        summary_path=run_dir_b / "run_summary.json",
    )
    run_dynamics(atoms_broken, EMT(), protocol_broken, writers_b)
    final_broken = read(str(run_dir_b / "final_state.extxyz"))
    # A broken restart with re-initialised velocities diverges by >> 1e-7
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            final_broken.get_positions(),
            final_cont.get_positions(),
            atol=1e-7,
        )


def test_synchronized_energy_forces(tmp_path: Path) -> None:
    """Saved frame energy and forces match a fresh evaluation on those positions."""
    atoms = _make_atoms()
    atoms.calc = EMT()
    protocol = _nve_protocol(steps=6, interval=3)

    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    run_dynamics(atoms, atoms.calc, protocol, writers)

    from ase.io import read
    frames = read(str(tmp_path / "trajectory.extxyz"), index=":")

    for frame in frames:
        # Recompute energy and forces on the saved positions
        test_atoms = frame.copy()
        test_atoms.calc = EMT()
        ref_energy = test_atoms.get_potential_energy()
        ref_forces = test_atoms.get_forces()

        np.testing.assert_allclose(frame.info["MACE_energy"], ref_energy, atol=1e-10)
        np.testing.assert_allclose(frame.info["MACE_forces"], ref_forces, atol=1e-10)

# ---------------------------------------------------------------------------
# Finding 2: Seeded RNG for stochastic integrators
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integrator", ["langevin", "andersen", "bussi"])
def test_stochastic_integrator_deterministic_with_seed(integrator: str, tmp_path: Path) -> None:
    """Two runs with the same seed produce identical trajectories."""
    from ase.io import read as ase_read

    def _run(seed: int, run_dir: Path) -> np.ndarray:
        atoms = _make_atoms()
        calc = EMT()
        protocol = _nvt_protocol(integrator=integrator, steps=20, interval=5)
        protocol["initialization"]["seed"] = seed
        writers = Writers(
            trajectory_path=run_dir / "trajectory.extxyz",
            statistics_path=run_dir / "statistics.jsonl",
            final_state_path=run_dir / "final_state.extxyz",
            summary_path=run_dir / "run_summary.json",
        )
        run_dynamics(atoms, calc, protocol, writers)
        frames = ase_read(str(run_dir / "trajectory.extxyz"), index=":")
        return np.array([f.get_positions() for f in frames])

    dir_a = tmp_path / "a"
    dir_a.mkdir()
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    pos_a = _run(42, dir_a)
    pos_b = _run(42, dir_b)
    np.testing.assert_array_equal(pos_a, pos_b)


@pytest.mark.parametrize("integrator", ["langevin", "andersen", "bussi"])
def test_stochastic_integrator_varies_with_different_seed(integrator: str, tmp_path: Path) -> None:
    """Two runs with different seeds produce different trajectories."""
    from ase.io import read as ase_read

    def _run(seed: int, run_dir: Path) -> np.ndarray:
        atoms = _make_atoms()
        calc = EMT()
        protocol = _nvt_protocol(integrator=integrator, steps=20, interval=5)
        protocol["initialization"]["seed"] = seed
        writers = Writers(
            trajectory_path=run_dir / "trajectory.extxyz",
            statistics_path=run_dir / "statistics.jsonl",
            final_state_path=run_dir / "final_state.extxyz",
            summary_path=run_dir / "run_summary.json",
        )
        run_dynamics(atoms, calc, protocol, writers)
        frames = ase_read(str(run_dir / "trajectory.extxyz"), index=":")
        return np.array([f.get_positions() for f in frames])

    dir_a = tmp_path / "a"
    dir_a.mkdir()
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    pos_a = _run(42, dir_a)
    pos_b = _run(99, dir_b)
    assert not np.array_equal(pos_a, pos_b)


def test_warm_start_stochastic_deterministic_with_seed(tmp_path: Path) -> None:
    """Warm-start Langevin with same seed produces identical results."""
    from ase.io import read as ase_read

    # First: create a warm-start source (NVE run)
    atoms = _make_atoms()
    calc = EMT()
    protocol1 = _nve_protocol(steps=10, interval=10)
    run_dir_1 = tmp_path / "source"
    run_dir_1.mkdir()
    writers1 = Writers(
        trajectory_path=run_dir_1 / "trajectory.extxyz",
        statistics_path=run_dir_1 / "statistics.jsonl",
        final_state_path=run_dir_1 / "final_state.extxyz",
        summary_path=run_dir_1 / "run_summary.json",
    )
    run_dynamics(atoms, calc, protocol1, writers1)
    source = ase_read(str(run_dir_1 / "final_state.extxyz"))

    def _warm_run(seed: int, run_dir: Path) -> np.ndarray:
        atoms_copy = source.copy()
        calc = EMT()
        protocol = _nvt_protocol(integrator="langevin", steps=10, interval=5)
        protocol["initialization"]["mode"] = "warm_start"
        protocol["initialization"]["seed"] = seed
        writers = Writers(
            trajectory_path=run_dir / "trajectory.extxyz",
            statistics_path=run_dir / "statistics.jsonl",
            final_state_path=run_dir / "final_state.extxyz",
            summary_path=run_dir / "run_summary.json",
        )
        run_dynamics(atoms_copy, calc, protocol, writers)
        frames = ase_read(str(run_dir / "trajectory.extxyz"), index=":")
        return np.array([f.get_positions() for f in frames])

    dir_a = tmp_path / "warm_a"
    dir_a.mkdir()
    dir_b = tmp_path / "warm_b"
    dir_b.mkdir()
    pos_a = _warm_run(42, dir_a)
    pos_b = _warm_run(42, dir_b)
    np.testing.assert_array_equal(pos_a, pos_b)


# ---------------------------------------------------------------------------
# Finding 4: Non-finite calculator results validation in _record_frame
# ---------------------------------------------------------------------------

class _NaNCalculator(EMT):
    """EMT calculator that returns NaN energy after a given step."""

    def __init__(self, fail_step: int = 1):
        super().__init__()
        self._step = 0
        self._fail_step = fail_step

    def get_potential_energy(self, atoms=None):
        self._step += 1
        if self._step >= self._fail_step:
            return float("nan")
        return super().get_potential_energy(atoms)


class _NaNForcesCalculator(EMT):
    """EMT calculator that returns NaN forces after a given step."""

    def __init__(self, fail_step: int = 1):
        super().__init__()
        self._step = 0
        self._fail_step = fail_step

    def get_forces(self, atoms=None):
        self._step += 1
        if self._step >= self._fail_step:
            forces = super().get_forces(atoms)
            forces[0, 0] = float("nan")
            return forces
        return super().get_forces(atoms)


def test_record_frame_rejects_nan_energy(tmp_path: Path) -> None:
    """NaN energy from calculator causes dynamics failure."""
    atoms = _make_atoms()
    calc = _NaNCalculator(fail_step=1)  # fail at step 0 (initial frame)
    protocol = _nve_protocol(steps=10, interval=2)
    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_dynamics(atoms, calc, protocol, writers)
    assert summary["status"] == "failed"
    assert summary["failure_kind"] == "ERROR_DYNAMICS_FAILED"


def test_record_frame_rejects_nan_forces(tmp_path: Path) -> None:
    """NaN forces from calculator causes dynamics failure."""
    atoms = _make_atoms()
    calc = _NaNForcesCalculator(fail_step=1)  # fail at step 0 (initial frame)
    protocol = _nve_protocol(steps=10, interval=2)
    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_dynamics(atoms, calc, protocol, writers)
    assert summary["status"] == "failed"
    assert summary["failure_kind"] == "ERROR_DYNAMICS_FAILED"

# ---------------------------------------------------------------------------
# Finding 11: Statistics finiteness validation
# ---------------------------------------------------------------------------


def test_record_statistics_rejects_nan_energy(tmp_path: Path) -> None:
    """NaN energy from calculator raises ValueError in _record_statistics."""
    from ase.calculators.emt import EMT
    from aiida_mace.utils.run_md import _record_statistics

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)

    class BadCalc(EMT):
        def get_potential_energy(self, atoms=None):
            return float("nan")

    atoms.calc = BadCalc()
    stats_path = tmp_path / "stats.jsonl"
    with pytest.raises(ValueError, match="Non-finite"):
        _record_statistics(atoms, 0, 0.0, "nve", None, stats_path)


# ---------------------------------------------------------------------------
# Finding 12: Non-periodic molecule volume
# ---------------------------------------------------------------------------


def test_run_dynamics_handles_nonperiodic_molecule(tmp_path: Path) -> None:
    """Non-periodic molecule runs successfully with volume = 0.0."""
    from ase import Atoms as AseAtoms
    from ase.calculators.emt import EMT
    from aiida_mace.utils.run_md import Writers, run_dynamics

    atoms = AseAtoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], pbc=False)
    atoms.calc = EMT()

    protocol = _nve_protocol(steps=5, interval=1)
    writers = Writers(
        trajectory_path=tmp_path / "traj.extxyz",
        statistics_path=tmp_path / "stats.jsonl",
        final_state_path=tmp_path / "final.extxyz",
        summary_path=tmp_path / "summary.json",
    )
    summary = run_dynamics(atoms, atoms.calc, protocol, writers)
    assert summary["status"] == "completed"

    import json
    with open(writers.statistics_path) as f:
        record = json.loads(f.readline())
    assert record["volume_A3"] == 0.0

# ---------------------------------------------------------------------------
# Finding 8: Model-load provenance
# ---------------------------------------------------------------------------

def test_main_model_load_failure_includes_provenance(tmp_path, monkeypatch) -> None:
    """Model-load failure summary includes provenance fields."""
    from aiida_mace.md_protocol import build_protocol
    from aiida_mace.utils.run_md import main
    from ase.build import bulk
    from ase.io import write

    # Write protocol file
    proto = build_protocol(
        integrator="nose_hoover_chain",
        steps=10,
        timestep_fs=1.0,
        integrator_parameters={"tdamp_fs": 100.0},
        temperature_K=300.0,
        output={"trajectory_interval": 2, "statistics_interval": 2},
    )
    proto["model_uuid"] = "model-uuid-123"
    proto_path = tmp_path / "protocol.json"
    proto_path.write_text(json.dumps(proto))

    # Write initial structure
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    initial_path = tmp_path / "initial.extxyz"
    write(str(initial_path), atoms, format="extxyz")

    # Write a dummy model file
    model_path = tmp_path / "model.model"
    model_path.write_bytes(b"fake model data")

    # mace is not installed in the test env — import will fail naturally
    monkeypatch.chdir(tmp_path)
    ret = main(["--protocol", str(proto_path), "--model", str(model_path), "--initial", str(initial_path)])
    assert ret == 1

    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["failure_kind"] == "ERROR_MODEL_LOAD_FAILED"
    assert "model_hash" in summary
    assert "integrator" in summary
    assert "ensemble" in summary
    assert "seed" in summary
    assert summary["model_uuid"] == "model-uuid-123"
    assert summary["protocol"]["integrator_parameters"] == {
        "tdamp_fs": 100.0,
        "tchain": 3,
        "tloop": 1,
    }


# ---------------------------------------------------------------------------
# Finding 1: NPT PBC validation
# ---------------------------------------------------------------------------

def test_run_dynamics_npt_rejects_nonperiodic(tmp_path: Path) -> None:
    """NPT with non-periodic atoms returns failed summary."""
    from ase import Atoms

    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], pbc=False)
    atoms.calc = EMT()
    protocol = _npt_protocol()
    writers = Writers(
        trajectory_path=tmp_path / "trajectory.extxyz",
        statistics_path=tmp_path / "statistics.jsonl",
        final_state_path=tmp_path / "final_state.extxyz",
        summary_path=tmp_path / "run_summary.json",
    )
    summary = run_dynamics(atoms, atoms.calc, protocol, writers)
    assert summary["status"] == "failed"
    assert summary["failure_kind"] == "ERROR_INTEGRATOR_SETUP_FAILED"
