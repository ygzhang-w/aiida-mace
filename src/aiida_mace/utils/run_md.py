"""Remote MD runner: combines ASE dynamics with a MACE calculator.

Staged to the remote node as ``run_mace_md.py``. Imports ``md_protocol``
from the local working directory.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ase import Atoms

# Import md_protocol from the local directory when staged remotely,
# or from the installed package when imported locally for testing.
try:
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    from md_protocol import (  # noqa: E402
        INTEGRATORS,
        build_dynamics_kwargs,
        build_summary,
        get_dynamics_class,
        resolve_integrator_parameters,
        validate_protocol,
    )
except ImportError:
    from aiida_mace.md_protocol import (  # noqa: E402
        INTEGRATORS,
        build_dynamics_kwargs,
        build_summary,
        get_dynamics_class,
        resolve_integrator_parameters,
        validate_protocol,
    )


@dataclass
class Writers:
    """Output file paths for run_dynamics. All paths are optional."""

    trajectory_path: Path | None = None
    statistics_path: Path | None = None
    final_state_path: Path | None = None
    summary_path: Path | None = None


def _check_finite(atoms: "Atoms", label: str) -> None:
    """Raise ValueError if any state array is non-finite."""
    positions = atoms.get_positions()
    if not np.all(np.isfinite(positions)):
        raise ValueError(f"Non-finite positions at {label}")
    cell = atoms.cell.array
    if not np.all(np.isfinite(cell)):
        raise ValueError(f"Non-finite cell at {label}")
    momenta = atoms.get_momenta()
    if not np.all(np.isfinite(momenta)):
        raise ValueError(f"Non-finite momenta at {label}")
    velocities = atoms.get_velocities()
    if not np.all(np.isfinite(velocities)):
        raise ValueError(f"Non-finite velocities at {label}")


def _record_frame(
    atoms: "Atoms",
    calculator: Any,
    step: int,
    time_fs: float,
    ensemble: str,
    trajectory_path: Path | None,
) -> None:
    """Write one synchronized trajectory frame to extxyz.

    Validates calculator results (energy, forces, stress) for finiteness
    before writing, so the dynamics failure path handles non-finite values.
    """
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    pe = calculator.get_potential_energy(atoms)
    forces = calculator.get_forces(atoms)

    # Validate calculator results before writing
    n_atoms = len(atoms)
    pe_float = float(pe)
    if not np.isfinite(pe_float):
        raise ValueError(f"Non-finite energy at step {step}: {pe_float}")
    forces_arr = np.asarray(forces, dtype=float)
    if forces_arr.shape != (n_atoms, 3):
        raise ValueError(f"Forces shape {forces_arr.shape} != ({n_atoms}, 3) at step {step}")
    if not np.all(np.isfinite(forces_arr)):
        raise ValueError(f"Non-finite forces at step {step}")

    atoms.info["MACE_energy"] = pe_float
    atoms.info["MACE_forces"] = forces
    atoms.info["step"] = step
    atoms.info["time_fs"] = time_fs

    if ensemble == "npt":
        stress = calculator.get_stress(atoms)
        stress_arr = np.asarray(stress, dtype=float)
        if stress_arr.shape != (6,):
            raise ValueError(f"Stress shape {stress_arr.shape} != (6,) at step {step}")
        if not np.all(np.isfinite(stress_arr)):
            raise ValueError(f"Non-finite stress at step {step}")
        atoms.info["MACE_stress"] = stress

    if trajectory_path is not None:
        orig_calc = atoms.calc
        spc = SinglePointCalculator(atoms, energy=pe_float, forces=forces)
        if ensemble == "npt":
            spc = SinglePointCalculator(
                atoms, energy=pe_float, forces=forces,
                stress=atoms.info["MACE_stress"],
            )
        atoms.calc = spc
        try:
            write(str(trajectory_path), atoms, format="extxyz", append=True)
        finally:
            atoms.calc = orig_calc


def _snapshot_atoms(atoms: "Atoms") -> dict[str, Any]:
    """Capture a deep copy of atomic state for safe final-state recovery."""
    return {
        "positions": atoms.get_positions().copy(),
        "cell": atoms.cell.array.copy(),
        "momenta": atoms.get_momenta().copy(),
        "symbols": list(atoms.get_chemical_symbols()),
        "pbc": tuple(atoms.pbc),
        "info": {k: v if not hasattr(v, 'copy') else v.copy() for k, v in atoms.info.items()},
        "arrays": {k: np.array(v, copy=True) for k, v in atoms.arrays.items()},
    }


def _restore_snapshot(snapshot: dict[str, Any]) -> "Atoms":
    """Rebuild an Atoms object from a snapshot dict."""
    from ase import Atoms
    restored = Atoms(
        symbols=snapshot["symbols"],
        positions=snapshot["positions"],
        cell=snapshot["cell"],
        pbc=snapshot["pbc"],
        momenta=snapshot["momenta"],
    )
    restored.info.update(snapshot["info"])
    for k, v in snapshot["arrays"].items():
        restored.arrays[k] = v
    return restored


def _record_statistics(
    atoms: "Atoms",
    step: int,
    time_fs: float,
    ensemble: str,
    pressure_au: float | None,
    statistics_path: Path | None,
) -> None:
    """Write one statistics record to JSONL."""
    pe = atoms.get_potential_energy()
    ke = atoms.get_kinetic_energy()
    te = pe + ke

    from ase import units
    temp = 2 * ke / (atoms.get_number_of_degrees_of_freedom() * units.kB)

    # Cell volume: 0.0 for non-periodic (finding 12)
    cell = atoms.cell
    volume = cell.volume if cell.rank == 3 else 0.0

    # Validate finiteness BEFORE building record (finding 11)
    for name, val in [
        ("potential_energy_eV", pe),
        ("kinetic_energy_eV", ke),
        ("total_energy_eV", te),
        ("temperature_K", temp),
        ("volume_A3", volume),
    ]:
        if not np.isfinite(float(val)):
            raise ValueError(f"Non-finite {name} at step {step}")

    record: dict[str, Any] = {
        "step": step,
        "time_fs": time_fs,
        "potential_energy_eV": float(pe),
        "kinetic_energy_eV": float(ke),
        "total_energy_eV": float(te),
        "temperature_K": float(temp),
        "volume_A3": float(volume),
        "pressure_GPa": None,
        "stress_eV_A3": None,
    }

    if ensemble == "npt":
        stress = atoms.get_stress()
        if not np.all(np.isfinite(stress)):
            raise ValueError(f"Non-finite stress at step {step}")
        record["stress_eV_A3"] = stress.tolist()
        pressure = -(stress[0] + stress[1] + stress[2]) / 3
        pressure_gpa = float(pressure / (1.0 / 160.21766208))
        if not np.isfinite(pressure_gpa):
            raise ValueError(f"Non-finite pressure at step {step}")
        record["pressure_GPa"] = pressure_gpa

    if statistics_path is not None:
        with open(statistics_path, "a") as f:
            f.write(json.dumps(record) + "\n")


def _write_summary(summary: dict, path: Path) -> None:
    """Atomically write summary JSON via temp file + rename."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.rename(path)


def _return_summary(summary: dict[str, Any], writers: Writers) -> dict[str, Any]:
    """Persist summary when a writer is configured, then return it."""
    if writers.summary_path is not None:
        _write_summary(summary, writers.summary_path)
    return summary


def _write_final_state_from_snapshot(
    snapshot: dict[str, Any],
    path: Path,
) -> None:
    """Write final state from a saved snapshot (no calculator needed)."""
    from ase.io import write
    atoms = _restore_snapshot(snapshot)
    tmp = path.with_suffix(".tmp")
    write(str(tmp), atoms, format="extxyz")
    tmp.rename(path)


def run_dynamics(
    atoms: "Atoms",
    calculator: Any,
    protocol: dict[str, Any],
    writers: Writers | None = None,
) -> dict[str, Any]:
    """Run MD with the given calculator and protocol. Return a summary dict.

    This function is calculator-independent: it works with any ASE calculator
    that provides get_potential_energy, get_forces, and optionally get_stress.
    """
    if writers is None:
        writers = Writers()

    raw_steps = protocol.get("steps", 0)
    steps_requested = raw_steps if type(raw_steps) is int and raw_steps >= 0 else 0

    # Validate protocol
    error = validate_protocol(protocol)
    if error is not None:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_INVALID_PROTOCOL",
                message=error,
                steps_requested=steps_requested,
            ),
            writers,
        )

    key = protocol["integrator"]
    entry = INTEGRATORS[key]
    ensemble = entry.ensemble
    steps = protocol["steps"]
    timestep_fs = protocol["timestep_fs"]
    traj_interval = protocol["output"]["trajectory_interval"]
    stat_interval = protocol["output"]["statistics_interval"]

    # NPT requires fully periodic structure
    if ensemble == "npt" and not all(atoms.pbc):
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_INTEGRATOR_SETUP_FAILED",
                message="NPT requires a fully periodic structure (all PBC True)",
                steps_requested=steps,
            ),
            writers,
        )

    # Attach calculator
    atoms.calc = calculator

    # Create seeded RNG for both fresh and warm modes
    init = protocol.get("initialization", {})
    seed = init.get("seed", 0)
    rng = np.random.default_rng(seed)

    # Initialize momenta for fresh runs
    if init.get("mode", "fresh") == "fresh":
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

        temp_init = init.get("initial_temperature_K", 0.0)

        if temp_init > 0:
            MaxwellBoltzmannDistribution(atoms, temperature_K=temp_init, rng=rng)
        if init.get("remove_translation", True):
            Stationary(atoms, preserve_temperature=True)
        if init.get("remove_rotation", False):
            ZeroRotation(atoms)

    # Build dynamics — pass rng to stochastic integrators
    try:
        DynCls = get_dynamics_class(key)
        dyn_kwargs = build_dynamics_kwargs(key, protocol)
        if entry.requires_rng:
            dyn_kwargs["rng"] = rng
        dyn = DynCls(atoms, **dyn_kwargs)
    except Exception as exc:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_INTEGRATOR_SETUP_FAILED",
                message=str(exc),
                steps_requested=steps,
            ),
            writers,
        )

    # NPT stress preflight
    if ensemble == "npt":
        try:
            _ = calculator.get_stress(atoms)
        except Exception as exc:
            return _return_summary(
                build_summary(
                    status="failed",
                    failure_kind="ERROR_INTEGRATOR_SETUP_FAILED",
                    message=f"NPT stress preflight failed: {exc}",
                    steps_requested=steps,
                ),
                writers,
            )

    # Track counts and safe snapshot
    last_trajectory_step = 0
    n_traj_frames = 0
    n_stat_records = 0
    last_safe_snapshot: dict[str, Any] | None = None

    # Record initial frame (step 0)
    try:
        _check_finite(atoms, "step 0")
        _record_frame(atoms, calculator, 0, 0.0, ensemble, writers.trajectory_path)
        n_traj_frames += 1
        last_trajectory_step = 0
        last_safe_snapshot = _snapshot_atoms(atoms)
        _record_statistics(atoms, 0, 0.0, ensemble, protocol.get("pressure_GPa"), writers.statistics_path)
        n_stat_records += 1
    except Exception as exc:
        if writers.final_state_path and last_safe_snapshot is not None:
            try:
                _write_final_state_from_snapshot(last_safe_snapshot, writers.final_state_path)
            except Exception:
                pass
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_DYNAMICS_FAILED",
                message=str(exc),
                steps_requested=steps,
                steps_completed=0,
                last_valid_trajectory_step=last_trajectory_step if n_traj_frames else 0,
                trajectory_frames=n_traj_frames,
                statistics_records=n_stat_records,
            ),
            writers,
        )

    # Run
    step = 0
    completed_steps = 0
    try:
        for step in range(1, steps + 1):
            dyn.step()
            _check_finite(atoms, f"step {step}")
            # Dynamics for this step succeeded; count it even if later
            # artifact writes fail, so emitted endpoints never exceed
            # steps_completed.
            completed_steps = step

            time_fs = step * timestep_fs

            # Statistics
            if step % stat_interval == 0 or step == steps:
                _record_statistics(
                    atoms, step, time_fs, ensemble,
                    protocol.get("pressure_GPa"),
                    writers.statistics_path,
                )
                n_stat_records += 1

            # Trajectory
            if (step % traj_interval == 0 or step == steps) and step != last_trajectory_step:
                _record_frame(atoms, calculator, step, time_fs, ensemble, writers.trajectory_path)
                n_traj_frames += 1
                last_trajectory_step = step
                last_safe_snapshot = _snapshot_atoms(atoms)

    except Exception as exc:
        # Dynamics failure — write final state from last safe snapshot
        if writers.final_state_path and last_safe_snapshot is not None:
            try:
                _write_final_state_from_snapshot(last_safe_snapshot, writers.final_state_path)
            except Exception:
                pass
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_DYNAMICS_FAILED",
                message=str(exc),
                steps_requested=steps,
                steps_completed=completed_steps,
                last_valid_trajectory_step=last_trajectory_step,
                trajectory_frames=n_traj_frames,
                statistics_records=n_stat_records,
            ),
            writers,
        )

    # Write final state from the last safe snapshot
    if writers.final_state_path and last_safe_snapshot is not None:
        _write_final_state_from_snapshot(last_safe_snapshot, writers.final_state_path)

    return _return_summary(
        build_summary(
            status="completed",
            steps_requested=steps,
            steps_completed=steps,
            last_valid_trajectory_step=last_trajectory_step,
            trajectory_frames=n_traj_frames,
            statistics_records=n_stat_records,
        ),
        writers,
    )



def _load_atoms_from_extxyz(path: str) -> "Atoms":
    """Load an Atoms object from an extxyz file."""
    from ase.io import read
    return read(path)


def _compute_model_hash(path: str) -> str:
    """Compute SHA-256 hex digest of a model file."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _effective_protocol_for_summary(protocol: dict[str, Any]) -> dict[str, Any]:
    """Return all effective controls in public units for provenance."""
    return {
        "timestep_fs": protocol["timestep_fs"],
        "temperature_K": protocol.get("temperature_K"),
        "pressure_GPa": protocol.get("pressure_GPa"),
        "integrator_parameters": resolve_integrator_parameters(
            protocol["integrator"],
            protocol.get("integrator_parameters", {}),
        ),
        "output": dict(protocol["output"]),
        "calculator": dict(protocol.get("calculator", {})),
        "initialization": dict(protocol["initialization"]),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: load protocol, model, and run dynamics."""
    import argparse

    parser = argparse.ArgumentParser(description="Run MACE molecular dynamics.")
    parser.add_argument("--protocol", required=True, help="Path to md_protocol.json")
    parser.add_argument("--model", required=True, help="Path to model.model")
    parser.add_argument("--initial", required=True, help="Path to initial.extxyz")
    args = parser.parse_args(argv)

    # Load protocol
    with open(args.protocol) as f:
        protocol = json.load(f)

    raw_steps = protocol.get("steps", 0)
    steps_requested = raw_steps if type(raw_steps) is int and raw_steps >= 0 else 0

    error = validate_protocol(protocol)
    if error is not None:
        summary = build_summary(
            status="failed",
            failure_kind="ERROR_INVALID_PROTOCOL",
            message=error,
            steps_requested=steps_requested,
        )
        _write_summary(summary, Path("run_summary.json"))
        return 1

    # Load atoms
    atoms = _load_atoms_from_extxyz(args.initial)

    # Compute model hash and extract provenance BEFORE model construction
    model_hash = _compute_model_hash(args.model)
    init = protocol.get("initialization", {})
    seed = init.get("seed", 0)
    continuation = init.get("continuation")
    model_uuid = protocol.get("model_uuid")
    effective_protocol = _effective_protocol_for_summary(protocol)

    # Load MACE calculator
    try:
        from mace.calculators import MACECalculator

        calc_config = protocol.get("calculator", {})
        calc = MACECalculator(
            model_paths=args.model,
            device=calc_config.get("device", "cpu"),
            default_dtype=calc_config.get("default_dtype", "float64"),
            head=calc_config.get("head"),
        )
    except Exception as exc:
        summary = build_summary(
            status="failed",
            failure_kind="ERROR_MODEL_LOAD_FAILED",
            message=str(exc),
            steps_requested=protocol.get("steps", 0),
            software_versions=_collect_versions(),
            integrator=protocol.get("integrator"),
            ensemble=protocol.get("ensemble"),
            seed=seed,
            continuation=continuation,
            model_hash=model_hash,
            model_uuid=model_uuid,
            protocol=effective_protocol,
        )
        _write_summary(summary, Path("run_summary.json"))
        return 1

    writers = Writers(
        trajectory_path=Path("trajectory.extxyz"),
        statistics_path=Path("statistics.jsonl"),
        final_state_path=Path("final_state.extxyz"),
        summary_path=Path("run_summary.json"),
    )

    summary = run_dynamics(atoms, calc, protocol, writers)


    # Rebuild once with software versions and provenance so the final summary stays schema-valid.
    summary = build_summary(
        status=summary["status"],
        failure_kind=summary["failure_kind"],
        message=summary["message"],
        steps_requested=summary["steps_requested"],
        steps_completed=summary["steps_completed"],
        last_valid_trajectory_step=summary["last_valid_trajectory_step"],
        trajectory_frames=summary["trajectory_frames"],
        statistics_records=summary["statistics_records"],
        software_versions=_collect_versions(),
        integrator=protocol.get("integrator"),
        ensemble=protocol.get("ensemble"),
        seed=seed,
        continuation=continuation,
        model_hash=model_hash,
        model_uuid=model_uuid,
        protocol=effective_protocol,
    )
    _write_summary(summary, Path("run_summary.json"))

    if summary["status"] == "completed":
        return 0
    return 1


def _collect_versions() -> dict[str, str]:
    """Collect remote software versions for provenance."""
    import sys as _sys
    versions: dict[str, str] = {"python": _sys.version.split()[0]}
    try:
        import ase
        versions["ase"] = ase.__version__
    except ImportError:
        versions["ase"] = "unknown"
    try:
        import mace
        versions["mace"] = getattr(mace, "__version__", "unknown")
    except ImportError:
        versions["mace"] = "unknown"
    try:
        import torch
        versions["torch"] = torch.__version__
    except ImportError:
        versions["torch"] = "unknown"
    try:
        import numpy
        versions["numpy"] = numpy.__version__
    except ImportError:
        versions["numpy"] = "unknown"
    return versions


if __name__ == "__main__":
    sys.exit(main())
