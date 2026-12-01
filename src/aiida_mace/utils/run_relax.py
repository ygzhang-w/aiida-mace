"""Remote relax runner: ASE ion+cell optimization with a MACE calculator.

Staged to the remote node as ``run_mace_relax.py``. Imports ``relax_protocol``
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

try:
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    from relax_protocol import (  # noqa: E402
        build_cell_filter_kwargs,
        build_summary,
        clean_optimizer_kwargs,
        get_cell_filter_class,
        get_optimizer_class,
        uses_cell_filter,
        validate_protocol,
    )
except ImportError:
    from aiida_mace.relax_protocol import (  # noqa: E402
        build_cell_filter_kwargs,
        build_summary,
        clean_optimizer_kwargs,
        get_cell_filter_class,
        get_optimizer_class,
        uses_cell_filter,
        validate_protocol,
    )


@dataclass
class Writers:
    """Output file paths for ``run_relax``. All paths are optional."""

    final_structure_path: Path | None = None
    trajectory_path: Path | None = None
    summary_path: Path | None = None


def disable_tf32() -> None:
    """Turn off TF32 matmul/cuDNN so float64 relax stays deterministic."""
    try:
        import torch
    except ImportError:
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_precision = getattr(torch, "set_float32_matmul_precision", None)
    if callable(set_precision):
        set_precision("highest")


def _write_summary(summary: dict[str, Any], path: Path) -> None:
    """Atomically write summary JSON via temp file + rename."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.rename(path)


def _return_summary(summary: dict[str, Any], writers: Writers) -> dict[str, Any]:
    """Persist summary when a writer is configured, then return it."""
    if writers.summary_path is not None:
        _write_summary(summary, writers.summary_path)
    return summary


def _underlying_atoms(opt_atoms: Any) -> "Atoms":
    return getattr(opt_atoms, "atoms", opt_atoms)


def _max_force(opt_atoms: Any) -> float:
    forces = np.asarray(opt_atoms.get_forces(), dtype=float)
    if forces.ndim != 2 or forces.shape[-1] != 3:
        raise ValueError(f"forces shape {forces.shape} is not (N, 3)")
    if not np.all(np.isfinite(forces)):
        raise ValueError("non-finite forces")
    return float(np.sqrt((forces**2).sum(axis=1)).max())


def _read_metrics(opt_atoms: Any) -> tuple[float, float, list[float] | None]:
    atoms = _underlying_atoms(opt_atoms)
    energy = float(atoms.get_potential_energy())
    if not np.isfinite(energy):
        raise ValueError(f"non-finite energy: {energy}")
    max_force = _max_force(opt_atoms)
    stress: list[float] | None
    try:
        raw = np.asarray(atoms.get_stress(), dtype=float)
    except Exception:
        stress = None
    else:
        if raw.shape != (6,) or not np.all(np.isfinite(raw)):
            raise ValueError(f"invalid stress: shape={raw.shape}")
        stress = [float(value) for value in raw]
    return energy, max_force, stress


def _snapshot_frame(opt_atoms: Any, step: int) -> "Atoms":
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = _underlying_atoms(opt_atoms).copy()
    energy, _max_force, stress = _read_metrics(opt_atoms)
    forces = np.asarray(_underlying_atoms(opt_atoms).get_forces(), dtype=float)
    kwargs: dict[str, Any] = {"energy": energy, "forces": forces}
    if stress is not None:
        kwargs["stress"] = stress
    atoms.calc = SinglePointCalculator(atoms, **kwargs)
    atoms.info["step"] = int(step)
    atoms.info["MACE_energy"] = energy
    atoms.info["MACE_forces"] = forces
    if stress is not None:
        atoms.info["MACE_stress"] = stress
    return atoms


def _write_structure(opt_atoms: Any, path: Path, step: int) -> None:
    from ase.io import write

    tmp = path.with_suffix(".tmp")
    write(str(tmp), _snapshot_frame(opt_atoms, step), format="extxyz")
    tmp.rename(path)


def _append_trajectory(opt_atoms: Any, path: Path, step: int) -> None:
    from ase.io import write

    write(str(path), _snapshot_frame(opt_atoms, step), format="extxyz", append=True)


def _apply_position_constraints(atoms: "Atoms", protocol: dict[str, Any]) -> None:
    if protocol["positions"]:
        return
    from ase.constraints import FixAtoms

    atoms.set_constraint(FixAtoms(indices=list(range(len(atoms)))))


def _build_opt_atoms(atoms: "Atoms", protocol: dict[str, Any]) -> Any:
    if not uses_cell_filter(protocol):
        return atoms
    filter_cls = get_cell_filter_class(str(protocol["cell_filter"]))
    kwargs = build_cell_filter_kwargs(protocol)
    assert kwargs is not None
    return filter_cls(atoms, **kwargs)


def _build_optimizer(opt_atoms: Any, protocol: dict[str, Any]) -> Any:
    opt_cls = get_optimizer_class(str(protocol["optimizer"]))
    cleaned = clean_optimizer_kwargs(protocol.get("optimizer_kwargs") or {})
    try:
        return opt_cls(opt_atoms, logfile=None, trajectory=None, restart=None, **cleaned)
    except TypeError:
        return opt_cls(opt_atoms, logfile=None, **cleaned)


def _summary_kwargs(
    protocol: dict[str, Any],
    *,
    selected_head: str | None = None,
    r_max: float | None = None,
) -> dict[str, Any]:
    calculator = protocol.get("calculator") or {}
    head = selected_head if selected_head is not None else calculator.get("head")
    return {
        "steps_requested": int(protocol.get("max_steps", 0) or 0),
        "cell_filter": str(protocol.get("cell_filter", "frechet")),
        "optimizer": str(protocol.get("optimizer", "lbfgs")),
        "selected_head": head,
        "r_max": r_max,
        "protocol": dict(protocol),
    }


def run_relax(
    atoms: "Atoms",
    calculator: Any,
    protocol: dict[str, Any],
    writers: Writers | None = None,
    *,
    selected_head: str | None = None,
    r_max: float | None = None,
) -> dict[str, Any]:
    """Run ASE ion+cell relax with the given calculator and protocol.

    Calculator-independent: any ASE calculator exposing
    ``get_potential_energy`` / ``get_forces`` (and optionally ``get_stress``)
    is accepted.
    """
    if writers is None:
        writers = Writers()

    extra = _summary_kwargs(protocol, selected_head=selected_head, r_max=r_max)
    error = validate_protocol(protocol)
    if error is not None:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_INVALID_PROTOCOL",
                message=error,
                **extra,
            ),
            writers,
        )

    working = atoms.copy()
    working.calc = calculator
    interval = int(protocol.get("output", {}).get("trajectory_interval", 0) or 0)
    fmax = float(protocol["fmax"])
    max_steps = int(protocol["max_steps"])
    n_traj = 0
    last_traj_step = -1

    try:
        _apply_position_constraints(working, protocol)
        opt_atoms = _build_opt_atoms(working, protocol)
        optimizer = _build_optimizer(opt_atoms, protocol)
    except Exception as exc:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_RELAX_SETUP_FAILED",
                message=str(exc),
                **extra,
            ),
            writers,
        )

    def record_trajectory(step: int) -> None:
        nonlocal n_traj, last_traj_step
        if writers.trajectory_path is None or interval <= 0:
            return
        if step == last_traj_step:
            return
        _append_trajectory(opt_atoms, writers.trajectory_path, step)
        n_traj += 1
        last_traj_step = step

    try:
        energy, max_force, stress = _read_metrics(opt_atoms)
        record_trajectory(0)
        n_steps = 0
        if max_force < fmax:
            converged = True
        else:
            if interval > 0:
                optimizer.attach(
                    lambda: record_trajectory(optimizer.nsteps)
                    if optimizer.nsteps % interval == 0
                    else None,
                    interval=1,
                )
            converged = bool(optimizer.run(fmax=fmax, steps=max_steps))
            n_steps = int(optimizer.nsteps)
            energy, max_force, stress = _read_metrics(opt_atoms)
            record_trajectory(n_steps)
    except Exception as exc:
        try:
            if writers.final_structure_path is not None:
                _write_structure(opt_atoms, writers.final_structure_path, int(getattr(optimizer, "nsteps", 0) or 0))
        except Exception:
            pass
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_RELAX_FAILED",
                message=str(exc),
                n_steps=int(getattr(optimizer, "nsteps", 0) or 0),
                trajectory_frames=n_traj,
                **extra,
            ),
            writers,
        )

    if writers.final_structure_path is not None:
        try:
            _write_structure(opt_atoms, writers.final_structure_path, n_steps)
        except Exception as exc:
            return _return_summary(
                build_summary(
                    status="failed",
                    failure_kind="ERROR_RELAX_FAILED",
                    message=str(exc),
                    n_steps=n_steps,
                    energy=energy,
                    max_force=max_force,
                    stress=stress,
                    trajectory_frames=n_traj,
                    **extra,
                ),
                writers,
            )

    if converged:
        return _return_summary(
            build_summary(
                status="completed",
                converged=True,
                n_steps=n_steps,
                energy=energy,
                max_force=max_force,
                stress=stress,
                trajectory_frames=n_traj,
                **extra,
            ),
            writers,
        )

    return _return_summary(
        build_summary(
            status="failed",
            failure_kind="ERROR_RELAX_NOT_CONVERGED",
            message=(
                f"relax residual {max_force:.6g} eV/A still exceeds "
                f"fmax={fmax} after {n_steps} step(s)"
            ),
            converged=False,
            n_steps=n_steps,
            energy=energy,
            max_force=max_force,
            stress=stress,
            trajectory_frames=n_traj,
            **extra,
        ),
        writers,
    )


def _load_atoms(path: str) -> "Atoms":
    from ase.io import read

    loaded = read(path)
    if isinstance(loaded, list):
        if not loaded:
            raise ValueError(f"no frames in {path}")
        return loaded[0]
    return loaded


def _compute_model_hash(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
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


def _extract_calculator_info(
    calculator: Any, protocol: dict[str, Any]
) -> tuple[str | None, float | None]:
    selected = protocol.get("calculator", {}).get("head")
    for attr in ("head", "selected_head"):
        value = getattr(calculator, attr, None)
        if isinstance(value, str) and value:
            selected = value
            break
    r_max = getattr(calculator, "r_max", None)
    if r_max is None:
        models = getattr(calculator, "models", None)
        if models:
            r_max = getattr(models[0], "r_max", None)
    if r_max is not None:
        r_max = float(r_max)
    return selected, r_max


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: load protocol, model, and run relax."""
    import argparse

    parser = argparse.ArgumentParser(description="Run MACE ASE ion+cell relax.")
    parser.add_argument("--protocol", required=True, help="Path to relax_protocol.json")
    parser.add_argument("--model", required=True, help="Path to model.model")
    parser.add_argument("--structure", required=True, help="Path to structure.extxyz")
    args = parser.parse_args(argv)

    with open(args.protocol, encoding="utf-8") as handle:
        protocol = json.load(handle)

    atoms = _load_atoms(args.structure)
    model_hash = _compute_model_hash(args.model)
    model_uuid = protocol.get("model_uuid")
    extra = _summary_kwargs(protocol)

    error = validate_protocol(protocol)
    if error is not None:
        summary = build_summary(
            status="failed",
            failure_kind="ERROR_INVALID_PROTOCOL",
            message=error,
            **extra,
        )
        _write_summary(summary, Path("run_summary.json"))
        return 1

    disable_tf32()
    try:
        from mace.calculators import MACECalculator

        calc_config = protocol.get("calculator", {})
        calculator = MACECalculator(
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
            software_versions=_collect_versions(),
            model_hash=model_hash,
            model_uuid=model_uuid,
            **extra,
        )
        _write_summary(summary, Path("run_summary.json"))
        return 1

    selected_head, r_max = _extract_calculator_info(calculator, protocol)
    writers = Writers(
        final_structure_path=Path("final_structure.extxyz"),
        trajectory_path=Path("trajectory.extxyz")
        if int(protocol.get("output", {}).get("trajectory_interval", 0) or 0) > 0
        else None,
        summary_path=Path("run_summary.json"),
    )
    summary = run_relax(
        atoms,
        calculator,
        protocol,
        writers,
        selected_head=selected_head,
        r_max=r_max,
    )
    summary = build_summary(
        status=summary["status"],
        failure_kind=summary["failure_kind"],
        message=summary["message"],
        converged=summary["converged"],
        n_steps=summary["n_steps"],
        steps_requested=summary["steps_requested"],
        energy=summary["energy"],
        max_force=summary["max_force"],
        stress=summary["stress"],
        cell_filter=summary["cell_filter"],
        optimizer=summary["optimizer"],
        selected_head=summary["selected_head"],
        r_max=summary["r_max"],
        software_versions=_collect_versions(),
        model_uuid=model_uuid,
        model_hash=model_hash,
        protocol=dict(protocol),
        trajectory_frames=summary.get("trajectory_frames"),
    )
    _write_summary(summary, Path("run_summary.json"))
    if summary["status"] == "completed":
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
