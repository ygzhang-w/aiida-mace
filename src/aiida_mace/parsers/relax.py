"""Parser for MaceRelaxCalculation.

Phased architecture:
  1. MaterializeRaw   — emit all present SinglefileData
  2. ValidateSummary  — decode + shared schema validation
  3. ParseArtifacts   — final structure and optional trajectory
  4. CrossValidate    — identity / completeness checks
  5. SelectOutcome    — exit code
  6. MaterializeTyped — emit only valid typed AiiDA nodes
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase.io import read as ase_read

from aiida.engine import ExitCode
from aiida.orm import Dict, SinglefileData, StructureData, TrajectoryData
from aiida.parsers.parser import Parser

from aiida_mace.relax_protocol import validate_summary


@dataclass(frozen=True)
class _StructureResult:
    structure: StructureData | None = None
    atoms: Any = None
    energy: float | None = None
    max_force: float | None = None
    stress: tuple[float, ...] | None = None
    n_atoms: int = 0
    error: str | None = None


@dataclass(frozen=True)
class _TrajectoryResult:
    traj: TrajectoryData | None = None
    n_frames: int = 0
    error: str | None = None


class RelaxParser(Parser):
    """Parser for ``MaceRelaxCalculation``."""

    def _read_raw(self, filename: str) -> bytes | None:
        try:
            return self.retrieved.get_object_content(filename, mode="rb")
        except Exception:
            return None

    @staticmethod
    def _write_temp(data: bytes, suffix: str) -> str:
        fd, path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
        except Exception:
            os.unlink(path)
            raise
        return path

    def _phase_1_raw(self, retrieved_files: set[str]) -> None:
        raw_map = [
            ("final_structure.extxyz", "final_structure_file"),
            ("run_summary.json", "summary_file"),
            ("trajectory.extxyz", "trajectory_file"),
        ]
        for filename, output_key in raw_map:
            if filename not in retrieved_files:
                continue
            try:
                with self.retrieved.open(filename, "rb") as handle:
                    self.out(
                        output_key,
                        SinglefileData(file=handle, filename=filename),
                    )
            except Exception:
                pass

    def _phase_2_summary(self, retrieved_files: set[str]) -> dict | ExitCode:
        ec = self.exit_codes
        if "run_summary.json" not in retrieved_files:
            return ec.ERROR_MISSING_OUTPUT
        raw = self._read_raw("run_summary.json")
        if raw is None:
            return ec.ERROR_PARSING_OUTPUT
        try:
            summary = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return ec.ERROR_PARSING_OUTPUT
        if not isinstance(summary, dict):
            return ec.ERROR_PARSING_OUTPUT
        error = validate_summary(summary)
        if error is not None:
            self.logger.error("Summary validation failed: %s", error)
            return ec.ERROR_PARSING_OUTPUT
        return summary

    def _parse_atoms(self, raw: bytes, label: str) -> _StructureResult:
        tmp_path = self._write_temp(raw, ".extxyz")
        try:
            frames = ase_read(tmp_path, index=":")
        except Exception as exc:
            return _StructureResult(error=f"{label}: ASE read failed: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        if not isinstance(frames, list):
            frames = [frames]
        if len(frames) != 1:
            return _StructureResult(
                error=f"{label}: expected exactly 1 frame, got {len(frames)}"
            )
        frame = frames[0]
        energy = frame.info.get("MACE_energy")
        forces = frame.info.get("MACE_forces")
        if forces is None:
            forces = frame.arrays.get("MACE_forces")
        if energy is None or forces is None:
            return _StructureResult(error=f"{label}: missing MACE energy or forces")
        try:
            energy_value = float(energy)
            force_array = np.asarray(forces, dtype=float)
        except (TypeError, ValueError) as exc:
            return _StructureResult(error=f"{label}: invalid energy/forces: {exc}")
        n_atoms = len(frame)
        if force_array.shape != (n_atoms, 3):
            return _StructureResult(
                error=f"{label}: forces shape {force_array.shape}"
            )
        if not np.isfinite(energy_value) or not np.all(np.isfinite(force_array)):
            return _StructureResult(error=f"{label}: non-finite energy or forces")
        max_force = float(np.sqrt((force_array**2).sum(axis=1)).max())
        stress = None
        if "MACE_stress" in frame.info:
            try:
                stress_array = np.asarray(frame.info["MACE_stress"], dtype=float)
            except (TypeError, ValueError) as exc:
                return _StructureResult(error=f"{label}: invalid stress: {exc}")
            if stress_array.shape != (6,) or not np.all(np.isfinite(stress_array)):
                return _StructureResult(error=f"{label}: invalid stress")
            stress = tuple(float(value) for value in stress_array)
        return _StructureResult(
            structure=StructureData(ase=frame),
            atoms=frame,
            energy=energy_value,
            max_force=max_force,
            stress=stress,
            n_atoms=n_atoms,
        )

    def _phase_3a_structure(self) -> _StructureResult:
        retrieved = set(self.retrieved.list_object_names())
        if "final_structure.extxyz" not in retrieved:
            return _StructureResult(error="absent")
        raw = self._read_raw("final_structure.extxyz")
        if raw is None:
            return _StructureResult(error="could not read raw bytes")
        return self._parse_atoms(raw, "final_structure")

    def _phase_3b_trajectory(self) -> _TrajectoryResult:
        retrieved = set(self.retrieved.list_object_names())
        if "trajectory.extxyz" not in retrieved:
            return _TrajectoryResult(error="absent")
        raw = self._read_raw("trajectory.extxyz")
        if raw is None:
            return _TrajectoryResult(error="could not read raw bytes")
        tmp_path = self._write_temp(raw, ".extxyz")
        try:
            frames = ase_read(tmp_path, index=":")
        except Exception as exc:
            return _TrajectoryResult(error=f"ASE read failed: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        if not isinstance(frames, list):
            frames = [frames]
        if not frames:
            return _TrajectoryResult(error="trajectory is empty")
        n_atoms = len(frames[0])
        symbols = tuple(frames[0].get_chemical_symbols())
        n_frames = len(frames)
        positions = np.empty((n_frames, n_atoms, 3), dtype=float)
        cells = np.empty((n_frames, 3, 3), dtype=float)
        energies = np.empty(n_frames, dtype=float)
        forces = np.empty((n_frames, n_atoms, 3), dtype=float)
        steps = np.empty(n_frames, dtype=np.int64)
        for index, frame in enumerate(frames):
            if len(frame) != n_atoms:
                return _TrajectoryResult(error=f"frame {index}: atom count mismatch")
            if tuple(frame.get_chemical_symbols()) != symbols:
                return _TrajectoryResult(error=f"frame {index}: species mismatch")
            energy = frame.info.get("MACE_energy")
            force = frame.info.get("MACE_forces")
            if force is None:
                force = frame.arrays.get("MACE_forces")
            if energy is None or force is None:
                return _TrajectoryResult(
                    error=f"frame {index}: missing MACE energy or forces"
                )
            try:
                energy_value = float(energy)
                force_array = np.asarray(force, dtype=float)
                raw_step = frame.info.get("step", index)
                if isinstance(raw_step, bool) or not isinstance(
                    raw_step, (int, np.integer)
                ):
                    return _TrajectoryResult(error=f"frame {index}: step must be integer")
                step_val = int(raw_step)
            except (TypeError, ValueError) as exc:
                return _TrajectoryResult(
                    error=f"frame {index}: invalid energy/forces: {exc}"
                )
            if force_array.shape != (n_atoms, 3):
                return _TrajectoryResult(
                    error=f"frame {index}: forces shape {force_array.shape}"
                )
            if not np.isfinite(energy_value) or not np.all(np.isfinite(force_array)):
                return _TrajectoryResult(
                    error=f"frame {index}: non-finite energy or forces"
                )
            positions[index] = frame.get_positions()
            cells[index] = frame.cell.array
            energies[index] = energy_value
            forces[index] = force_array
            steps[index] = step_val
        traj = TrajectoryData()
        traj.set_trajectory(
            symbols=list(symbols),
            positions=positions,
            stepids=steps,
            cells=cells,
            pbc=tuple(bool(value) for value in frames[0].pbc),
        )
        traj.set_array("energies", energies)
        traj.set_array("forces", forces)
        return _TrajectoryResult(traj=traj, n_frames=n_frames)

    def _phase_4_cross(
        self,
        summary: dict[str, Any],
        structure: _StructureResult,
        trajectory: _TrajectoryResult,
    ) -> tuple[str, ...]:
        defects: list[str] = []
        if structure.error is not None and structure.error != "absent":
            defects.append(f"final_structure: {structure.error}")
        if trajectory.error is not None and trajectory.error != "absent":
            defects.append(f"trajectory: {trajectory.error}")
        emit_metrics = summary.get("status") == "completed" or summary.get(
            "failure_kind"
        ) == "ERROR_RELAX_NOT_CONVERGED"
        if emit_metrics and structure.error == "absent":
            defects.append("final_structure: absent")
        if structure.error is None and summary.get("energy") is not None:
            if not np.isclose(
                float(structure.energy),
                float(summary["energy"]),
                atol=1.0e-8,
                rtol=0.0,
            ):
                defects.append("final_structure energy mismatch with summary")
        if (
            trajectory.error is None
            and summary.get("trajectory_frames") not in (None, 0, trajectory.n_frames)
        ):
            defects.append(
                "summary trajectory_frames "
                f"{summary.get('trajectory_frames')} != {trajectory.n_frames}"
            )
        return tuple(defects)

    def _phase_5_outcome(
        self,
        summary: dict[str, Any],
        defects: tuple[str, ...],
    ) -> ExitCode:
        ec = self.exit_codes
        kind_map = {
            "ERROR_MODEL_LOAD_FAILED": ec.ERROR_MODEL_LOAD_FAILED,
            "ERROR_RELAX_SETUP_FAILED": ec.ERROR_RELAX_SETUP_FAILED,
            "ERROR_INVALID_PROTOCOL": ec.ERROR_RELAX_SETUP_FAILED,
            "ERROR_RELAX_FAILED": ec.ERROR_RELAX_FAILED,
            "ERROR_RELAX_NOT_CONVERGED": ec.ERROR_RELAX_NOT_CONVERGED,
        }
        if defects:
            return ec.ERROR_PARSING_OUTPUT
        if summary.get("status") == "completed":
            return ExitCode(0)
        failure_kind = summary.get("failure_kind")
        if failure_kind == "ERROR_RELAX_NOT_CONVERGED":
            return ec.ERROR_RELAX_NOT_CONVERGED
        if failure_kind in kind_map:
            return kind_map[failure_kind]
        return ec.ERROR_RELAX_FAILED

    def _phase_6_typed(
        self,
        summary: dict[str, Any],
        structure: _StructureResult,
        trajectory: _TrajectoryResult,
        emit_typed: bool,
    ) -> None:
        if not emit_typed:
            return
        if structure.error is None and structure.structure is not None:
            self.out("final_structure", structure.structure)
        if trajectory.error is None and trajectory.traj is not None:
            self.out("trajectory", trajectory.traj)
        results = {
            "energy": summary.get("energy"),
            "max_force": summary.get("max_force"),
            "stress": summary.get("stress"),
            "steps": summary.get("n_steps"),
            "converged": bool(summary.get("converged", False)),
            "selected_head": summary.get("selected_head"),
            "r_max": summary.get("r_max"),
        }
        self.out("results", Dict(results))

    def parse(self, **kwargs) -> ExitCode:
        retrieved_files = set(self.retrieved.list_object_names())
        self._phase_1_raw(retrieved_files)
        summary = self._phase_2_summary(retrieved_files)
        if isinstance(summary, ExitCode):
            return summary
        structure = self._phase_3a_structure()
        trajectory = self._phase_3b_trajectory()
        defects = self._phase_4_cross(summary, structure, trajectory)
        if defects:
            self.logger.error("Relax parse defects: %s", "; ".join(defects))
        outcome = self._phase_5_outcome(summary, defects)
        emit_typed = outcome.status in {0, 340}
        self._phase_6_typed(summary, structure, trajectory, emit_typed)
        return outcome
