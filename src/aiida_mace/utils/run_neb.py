"""Remote NEB runner: ASE CI-NEB driven by a shared MACE calculator.

Staged to the remote node as ``run_mace_neb.py``. Imports ``neb_protocol``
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
    from ase.mep.neb import NEB

try:
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    from neb_protocol import (  # noqa: E402
        band_residual,
        barrier_from_energies,
        build_interpolated_images,
        build_summary,
        clean_optimizer_kwargs,
        get_optimizer_class,
        validate_path_images,
        validate_protocol,
    )
except ImportError:
    from aiida_mace.neb_protocol import (  # noqa: E402
        band_residual,
        barrier_from_energies,
        build_interpolated_images,
        build_summary,
        clean_optimizer_kwargs,
        get_optimizer_class,
        validate_path_images,
        validate_protocol,
    )


@dataclass
class Writers:
    """Output file paths for ``run_neb``. All paths are optional."""

    initial_path_path: Path | None = None
    final_path_path: Path | None = None
    history_path: Path | None = None
    summary_path: Path | None = None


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


def _write_path_geometry(images: list["Atoms"], path: Path) -> None:
    """Write the current band geometry without requiring energies."""
    from ase.io import write

    frames = [image.copy() for image in images]
    for index, frame in enumerate(frames):
        frame.info["image_index"] = index
    tmp = path.with_suffix(".tmp")
    write(str(tmp), frames, format="extxyz")
    tmp.rename(path)


def _write_path_with_results(
    images: list["Atoms"],
    path: Path,
    calculator: Any,
) -> None:
    """Write the band with PES energy and forces on every image."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    frames = []
    for index, image in enumerate(images):
        energy = float(calculator.get_potential_energy(image))
        forces = np.asarray(calculator.get_forces(image), dtype=float)
        if not np.isfinite(energy):
            raise ValueError(f"Non-finite energy on image {index}: {energy}")
        if forces.shape != (len(image), 3):
            raise ValueError(
                f"Forces shape {forces.shape} != ({len(image)}, 3) on image {index}"
            )
        if not np.all(np.isfinite(forces)):
            raise ValueError(f"Non-finite forces on image {index}")
        atoms = image.copy()
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
        atoms.info["image_index"] = index
        atoms.info["MACE_energy"] = energy
        atoms.info["MACE_forces"] = forces
        frames.append(atoms)
    tmp = path.with_suffix(".tmp")
    write(str(tmp), frames, format="extxyz")
    tmp.rename(path)


def _append_history(path: Path | None, record: dict[str, Any]) -> None:
    if path is None:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _collect_energies(neb: "NEB") -> list[float]:
    energies = getattr(neb, "energies", None)
    if energies is None:
        return [float(image.get_potential_energy()) for image in neb.images]
    return [float(value) for value in np.asarray(energies, dtype=float)]


def _snapshot(
    neb: "NEB",
    step: int,
    history_path: Path | None,
    records: list[dict[str, Any]],
) -> float:
    """Record residual and energies for the current band."""
    residual = band_residual(neb)
    record = {
        "step": int(step),
        "fmax": float(residual),
        "energies": _collect_energies(neb),
    }
    records.append(record)
    _append_history(history_path, record)
    return residual


def _build_neb(images: list["Atoms"], protocol: dict[str, Any]) -> "NEB":
    from ase.mep.neb import NEB

    return NEB(
        images,
        climb=bool(protocol["climb"]),
        parallel=False,
        method=str(protocol["method"]),
        k=float(protocol["k"]),
        allow_shared_calculator=True,
    )


def _build_optimizer(neb: "NEB", protocol: dict[str, Any]) -> Any:
    opt_cls = get_optimizer_class(str(protocol["optimizer"]))
    cleaned = clean_optimizer_kwargs(protocol.get("optimizer_kwargs") or {})
    try:
        return opt_cls(neb, logfile=None, trajectory=None, restart=None, **cleaned)
    except TypeError:
        return opt_cls(neb, logfile=None, **cleaned)


def _summary_kwargs(protocol: dict[str, Any], images: list["Atoms"] | None) -> dict[str, Any]:
    n_path = 0 if images is None else len(images)
    n_images = max(n_path - 2, 0)
    return {
        "steps_requested": int(protocol.get("max_steps", 0) or 0),
        "n_images": n_images,
        "n_path": n_path,
        "climb": bool(protocol.get("climb", True)),
        "method": str(protocol.get("method", "improvedtangent")),
        "optimizer": str(protocol.get("optimizer", "fire")),
        "protocol": dict(protocol),
    }


def run_neb(
    images: list["Atoms"],
    calculator: Any,
    protocol: dict[str, Any],
    writers: Writers | None = None,
) -> dict[str, Any]:
    """Run ASE NEB with the given calculator and protocol.

    Calculator-independent: any ASE calculator exposing
    ``get_potential_energy`` and ``get_forces`` is accepted.
    """
    if writers is None:
        writers = Writers()

    error = validate_protocol(protocol)
    if error is not None:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_INVALID_PROTOCOL",
                message=error,
                **_summary_kwargs(protocol, images),
            ),
            writers,
        )

    path_error = validate_path_images(images)
    if path_error is not None:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_NEB_SETUP_FAILED",
                message=path_error,
                **_summary_kwargs(protocol, images),
            ),
            writers,
        )

    interpolate = str(protocol["interpolate"])
    working = [image.copy() for image in images]
    try:
        if interpolate != "none":
            if len(working) != 2:
                raise ValueError(
                    "interpolate requires a two-image path (initial and final)"
                )
            working = build_interpolated_images(
                working[0],
                working[1],
                int(protocol["n_images"]),
                method=interpolate,
            )
        elif len(working) < 3:
            raise ValueError(
                "path must include at least one intermediate image "
                "when interpolate is 'none'"
            )
        if len(working) - 2 != int(protocol["n_images"]):
            raise ValueError(
                f"path has {len(working) - 2} intermediate image(s), "
                f"protocol n_images is {protocol['n_images']}"
            )
    except Exception as exc:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_NEB_SETUP_FAILED",
                message=str(exc),
                **_summary_kwargs(protocol, images),
            ),
            writers,
        )

    if writers.initial_path_path is not None:
        _write_path_geometry(working, writers.initial_path_path)

    for image in working:
        image.calc = calculator

    try:
        neb = _build_neb(working, protocol)
        optimizer = _build_optimizer(neb, protocol)
    except Exception as exc:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_NEB_SETUP_FAILED",
                message=str(exc),
                **_summary_kwargs(protocol, working),
            ),
            writers,
        )

    fmax = float(protocol["fmax"])
    max_steps = int(protocol["max_steps"])
    interval = int(protocol["output"]["history_interval"])
    records: list[dict[str, Any]] = []

    def snapshot(step: int) -> float:
        return _snapshot(neb, step, writers.history_path, records)

    try:
        residual = snapshot(0)
        n_steps = 0
        if residual < fmax:
            converged = True
        else:
            optimizer.attach(
                lambda: snapshot(optimizer.nsteps)
                if optimizer.nsteps % interval == 0
                else None,
                interval=1,
            )
            converged = bool(optimizer.run(fmax=fmax, steps=max_steps))
            n_steps = int(optimizer.nsteps)
            if not records or int(records[-1]["step"]) != n_steps:
                residual = snapshot(n_steps)
            else:
                residual = float(records[-1]["fmax"])
    except Exception as exc:
        try:
            if writers.final_path_path is not None and working:
                _write_path_with_results(working, writers.final_path_path, calculator)
        except Exception:
            pass
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_NEB_FAILED",
                message=str(exc),
                n_steps=int(getattr(optimizer, "nsteps", 0) or 0),
                history_records=len(records),
                fmax=float(records[-1]["fmax"]) if records else None,
                **_summary_kwargs(protocol, working),
            ),
            writers,
        )

    last_energies = records[-1]["energies"] if records else []
    barrier, barrier_image = barrier_from_energies(last_energies)

    try:
        if writers.final_path_path is not None:
            _write_path_with_results(working, writers.final_path_path, calculator)
    except Exception as exc:
        return _return_summary(
            build_summary(
                status="failed",
                failure_kind="ERROR_NEB_FAILED",
                message=str(exc),
                n_steps=n_steps,
                history_records=len(records),
                fmax=float(residual),
                barrier_eV=barrier,
                barrier_image=barrier_image,
                **_summary_kwargs(protocol, working),
            ),
            writers,
        )

    if converged:
        return _return_summary(
            build_summary(
                status="completed",
                converged=True,
                n_steps=n_steps,
                history_records=len(records),
                fmax=float(residual),
                barrier_eV=barrier,
                barrier_image=barrier_image,
                **_summary_kwargs(protocol, working),
            ),
            writers,
        )

    return _return_summary(
        build_summary(
            status="failed",
            failure_kind="ERROR_NEB_NOT_CONVERGED",
            message=(
                f"NEB residual {residual:.6g} eV/A still exceeds "
                f"fmax={fmax} after {n_steps} step(s)"
            ),
            converged=False,
            n_steps=n_steps,
            history_records=len(records),
            fmax=float(residual),
            barrier_eV=barrier,
            barrier_image=barrier_image,
            **_summary_kwargs(protocol, working),
        ),
        writers,
    )


def _load_images(path: str) -> list["Atoms"]:
    from ase.io import read

    loaded = read(path, index=":")
    if isinstance(loaded, list):
        return loaded
    return [loaded]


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


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: load protocol, model, and run NEB."""
    import argparse

    parser = argparse.ArgumentParser(description="Run MACE ASE CI-NEB.")
    parser.add_argument("--protocol", required=True, help="Path to neb_protocol.json")
    parser.add_argument("--model", required=True, help="Path to model.model")
    parser.add_argument("--path", required=True, help="Path to path.extxyz")
    args = parser.parse_args(argv)

    with open(args.protocol, encoding="utf-8") as handle:
        protocol = json.load(handle)

    images = _load_images(args.path)
    model_hash = _compute_model_hash(args.model)
    model_uuid = protocol.get("model_uuid")

    error = validate_protocol(protocol)
    if error is not None:
        summary = build_summary(
            status="failed",
            failure_kind="ERROR_INVALID_PROTOCOL",
            message=error,
            **_summary_kwargs(protocol, images),
        )
        _write_summary(summary, Path("run_summary.json"))
        return 1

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
            **_summary_kwargs(protocol, images),
        )
        _write_summary(summary, Path("run_summary.json"))
        return 1

    writers = Writers(
        initial_path_path=Path("initial_path.extxyz"),
        final_path_path=Path("final_path.extxyz"),
        history_path=Path("history.jsonl"),
        summary_path=Path("run_summary.json"),
    )
    summary = run_neb(images, calculator, protocol, writers)
    summary = build_summary(
        status=summary["status"],
        failure_kind=summary["failure_kind"],
        message=summary["message"],
        converged=summary["converged"],
        n_steps=summary["n_steps"],
        steps_requested=summary["steps_requested"],
        n_images=summary["n_images"],
        n_path=summary["n_path"],
        history_records=summary["history_records"],
        fmax=summary["fmax"],
        barrier_eV=summary["barrier_eV"],
        barrier_image=summary["barrier_image"],
        climb=summary["climb"],
        method=summary["method"],
        optimizer=summary["optimizer"],
        software_versions=_collect_versions(),
        model_uuid=model_uuid,
        model_hash=model_hash,
        protocol=dict(protocol),
    )
    _write_summary(summary, Path("run_summary.json"))
    if summary["status"] == "completed":
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
