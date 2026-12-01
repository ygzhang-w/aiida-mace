"""Parser for MaceNebCalculation.

Phased architecture:
  1. MaterializeRaw   — emit all present SinglefileData
  2. ValidateSummary  — decode + shared schema validation
  3. ParseArtifacts   — final path and history
  4. CrossValidate    — length / identity checks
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
from aiida.orm import Dict, List, SinglefileData, StructureData, TrajectoryData
from aiida.parsers.parser import Parser

from aiida_mace.neb_protocol import canonical_image_label, validate_summary


@dataclass(frozen=True)
class _PathResult:
    traj: TrajectoryData | None = None
    images: tuple[StructureData, ...] = ()
    energies: tuple[float, ...] = ()
    n_frames: int = 0
    error: str | None = None


@dataclass(frozen=True)
class _HistoryResult:
    records: tuple[dict[str, Any], ...] = ()
    error: str | None = None


class NebParser(Parser):
    """Parser for ``MaceNebCalculation``."""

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
            ("final_path.extxyz", "path_file"),
            ("history.jsonl", "history_file"),
            ("run_summary.json", "summary_file"),
            ("initial_path.extxyz", "initial_path_file"),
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

    def _phase_3a_path(self) -> _PathResult:
        retrieved = set(self.retrieved.list_object_names())
        if "final_path.extxyz" not in retrieved:
            return _PathResult(error="absent")
        raw = self._read_raw("final_path.extxyz")
        if raw is None:
            return _PathResult(error="could not read raw bytes")
        tmp_path = self._write_temp(raw, ".extxyz")
        try:
            frames = ase_read(tmp_path, index=":")
        except Exception as exc:
            return _PathResult(error=f"ASE read failed: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        if not isinstance(frames, list):
            frames = [frames]
        if len(frames) < 2:
            return _PathResult(error="final path must contain at least two images")

        n_atoms = len(frames[0])
        symbols = tuple(frames[0].get_chemical_symbols())
        n_frames = len(frames)
        positions = np.empty((n_frames, n_atoms, 3), dtype=float)
        cells = np.empty((n_frames, 3, 3), dtype=float)
        energies = np.empty(n_frames, dtype=float)
        forces = np.empty((n_frames, n_atoms, 3), dtype=float)
        images: list[StructureData] = []

        for index, frame in enumerate(frames):
            if len(frame) != n_atoms:
                return _PathResult(error=f"image {index}: atom count mismatch")
            if tuple(frame.get_chemical_symbols()) != symbols:
                return _PathResult(error=f"image {index}: species mismatch")
            energy = frame.info.get("MACE_energy")
            force = frame.info.get("MACE_forces")
            if force is None:
                force = frame.arrays.get("MACE_forces")
            if energy is None or force is None:
                return _PathResult(error=f"image {index}: missing MACE energy or forces")
            try:
                energy_value = float(energy)
                force_array = np.asarray(force, dtype=float)
            except (TypeError, ValueError) as exc:
                return _PathResult(error=f"image {index}: invalid energy/forces: {exc}")
            if force_array.shape != (n_atoms, 3):
                return _PathResult(error=f"image {index}: forces shape {force_array.shape}")
            if not np.isfinite(energy_value) or not np.all(np.isfinite(force_array)):
                return _PathResult(error=f"image {index}: non-finite energy or forces")
            positions[index] = frame.get_positions()
            cells[index] = frame.cell.array
            energies[index] = energy_value
            forces[index] = force_array
            images.append(StructureData(ase=frame))

        traj = TrajectoryData()
        traj.set_trajectory(
            symbols=list(symbols),
            positions=positions,
            stepids=np.arange(n_frames, dtype=int),
            cells=cells,
            pbc=tuple(bool(value) for value in frames[0].pbc),
        )
        traj.set_array("energies", energies)
        traj.set_array("forces", forces)
        return _PathResult(
            traj=traj,
            images=tuple(images),
            energies=tuple(float(value) for value in energies),
            n_frames=n_frames,
        )

    def _phase_3b_history(self) -> _HistoryResult:
        retrieved = set(self.retrieved.list_object_names())
        if "history.jsonl" not in retrieved:
            return _HistoryResult(error="absent")
        raw = self._read_raw("history.jsonl")
        if raw is None:
            return _HistoryResult(error="could not read raw bytes")
        records: list[dict[str, Any]] = []
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            return _HistoryResult(error=f"history is not utf-8: {exc}")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                return _HistoryResult(error=f"history line {line_number}: {exc}")
            if not isinstance(record, dict):
                return _HistoryResult(error=f"history line {line_number}: not a mapping")
            if "step" not in record or "fmax" not in record or "energies" not in record:
                return _HistoryResult(
                    error=f"history line {line_number}: missing step/fmax/energies"
                )
            records.append(record)
        if not records:
            return _HistoryResult(error="history is empty")
        return _HistoryResult(records=tuple(records))

    def _phase_4_cross(
        self,
        summary: dict[str, Any],
        path: _PathResult,
        history: _HistoryResult,
    ) -> tuple[str, ...]:
        defects: list[str] = []
        if path.error is not None:
            defects.append(f"path: {path.error}")
        if history.error is not None:
            defects.append(f"history: {history.error}")
        if path.error is None and summary.get("n_path") not in (0, path.n_frames):
            defects.append(
                f"summary n_path {summary.get('n_path')} != path frames {path.n_frames}"
            )
        if (
            history.error is None
            and summary.get("history_records") not in (0, len(history.records))
        ):
            defects.append(
                "summary history_records "
                f"{summary.get('history_records')} != {len(history.records)}"
            )
        if path.error is None and history.error is None:
            last_energies = history.records[-1].get("energies")
            if isinstance(last_energies, list) and len(last_energies) != path.n_frames:
                defects.append("last history energies length != path frames")
        return tuple(defects)

    def _phase_5_outcome(
        self,
        summary: dict[str, Any],
        defects: tuple[str, ...],
    ) -> ExitCode:
        ec = self.exit_codes
        failure_kind = summary.get("failure_kind")
        kind_map = {
            "ERROR_MODEL_LOAD_FAILED": ec.ERROR_MODEL_LOAD_FAILED,
            "ERROR_NEB_SETUP_FAILED": ec.ERROR_NEB_SETUP_FAILED,
            "ERROR_INVALID_PROTOCOL": ec.ERROR_NEB_SETUP_FAILED,
            "ERROR_NEB_FAILED": ec.ERROR_NEB_FAILED,
            "ERROR_NEB_NOT_CONVERGED": ec.ERROR_NEB_NOT_CONVERGED,
        }
        if summary.get("status") == "completed":
            if defects:
                return ec.ERROR_PARSING_OUTPUT
            return ExitCode(0)
        if failure_kind == "ERROR_NEB_NOT_CONVERGED":
            if defects:
                return ec.ERROR_PARSING_OUTPUT
            return ec.ERROR_NEB_NOT_CONVERGED
        if failure_kind in kind_map:
            return kind_map[failure_kind]
        if defects:
            return ec.ERROR_PARSING_OUTPUT
        return ec.ERROR_NEB_FAILED

    def _phase_6_typed(
        self,
        summary: dict[str, Any],
        path: _PathResult,
        history: _HistoryResult,
        emit_typed: bool,
    ) -> None:
        if not emit_typed or path.error is not None or history.error is not None:
            return
        assert path.traj is not None
        self.out("trajectory", path.traj)
        for index, image in enumerate(path.images):
            self.out(f"output_images.{canonical_image_label(index)}", image)
        self.out("output_energies", List(list(path.energies)))
        last = history.records[-1]
        parameters = {
            "converged": bool(summary.get("converged", False)),
            "n_steps": int(summary.get("n_steps", 0)),
            "fmax": summary.get("fmax"),
            "barrier_eV": summary.get("barrier_eV"),
            "barrier_image": summary.get("barrier_image"),
            "climb": bool(summary.get("climb", True)),
            "method": summary.get("method"),
            "optimizer": summary.get("optimizer"),
        }
        if last.get("fmax") is not None:
            parameters["fmax"] = float(last["fmax"])
        self.out("output_parameters", Dict(parameters))
        self.out("output_history", List(list(history.records)))

    def parse(self, **kwargs) -> ExitCode:
        retrieved_files = set(self.retrieved.list_object_names())
        self._phase_1_raw(retrieved_files)
        summary = self._phase_2_summary(retrieved_files)
        if isinstance(summary, ExitCode):
            return summary
        path = self._phase_3a_path()
        history = self._phase_3b_history()
        defects = self._phase_4_cross(summary, path, history)
        if defects:
            self.logger.error("NEB parse defects: %s", "; ".join(defects))
        outcome = self._phase_5_outcome(summary, defects)
        emit_typed = outcome.status in {0, 340}
        self._phase_6_typed(summary, path, history, emit_typed)
        return outcome
