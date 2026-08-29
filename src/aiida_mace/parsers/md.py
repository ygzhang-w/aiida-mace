"""Parser for MaceMdCalculation.

Phased architecture:
  1. MaterializeRaw   — emit all present SinglefileData
  2. ValidateSummary  — decode + shared schema validation
  3. ParseArtifacts   — independent per-artifact parsing
  4. CrossValidate    — counter/identity/completeness checks
  5. SelectOutcome    — exit code + metadata
  6. MaterializeTyped — emit only valid typed AiiDA nodes
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import units as ase_units
from ase.io import read as ase_read

from aiida.engine import ExitCode
from aiida.orm import (
    ArrayData,
    Dict,
    SinglefileData,
    StructureData,
    TrajectoryData,
)
from aiida.parsers.parser import Parser

from aiida_mace.md_protocol import validate_summary as shared_validate_summary


# ---------------------------------------------------------------------------
# Phase result dataclasses (immutable within a phase)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _TrajectoryResult:
    """Result of parsing trajectory.extxyz."""
    traj: TrajectoryData | None = None
    n_frames: int = 0
    symbols: tuple = ()
    n_atoms: int = 0
    last_step: int = -1
    last_atoms: Any = None  # ASE Atoms, not dataclass-frozen-safe but internal
    discarded_trailing: bool = False
    error: str | None = None


@dataclass(frozen=True)
class _StatisticsResult:
    """Result of parsing statistics.jsonl."""
    array_data: ArrayData | None = None
    n_records: int = 0
    last_step: int = -1
    discarded_trailing: bool = False
    error: str | None = None


@dataclass(frozen=True)
class _FinalStateResult:
    """Result of parsing final_state.extxyz (raw, before identity check)."""
    atoms: Any = None
    symbols: tuple = ()
    n_atoms: int = 0
    step: int = -1
    time_fs: float = 0.0
    pos: Any = None
    frc: Any = None
    cell: Any = None
    vel: Any = None
    ene: float = 0.0
    stress: Any = None
    error: str | None = None


@dataclass(frozen=True)
class _CrossValidationResult:
    """Artifact defects plus whether final_state is safe to reuse."""

    defects: tuple[str, ...] = ()
    final_state_valid: bool = False


@dataclass(frozen=True)
class _Outcome:
    """Final parse outcome: exit code + metadata for results."""
    exit_code: ExitCode
    parser_status: str = "failed"  # always "failed" unless ExitCode(0)
    truncation_trajectory: bool = False
    truncation_statistics: bool = False
    trajectory_frames_parsed: int | None = None
    statistics_records_parsed: int | None = None
    defects: tuple = ()  # tuple of defect strings


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class MdParser(Parser):
    """Parser for ``MaceMdCalculation``.

    Six-phase architecture with no shared mutable state between phases.
    """

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _read_raw(self, filename: str) -> bytes | None:
        try:
            return self.retrieved.get_object_content(filename, mode="rb")
        except Exception:
            return None

    @staticmethod
    def _write_temp(data: bytes, suffix: str) -> str:
        fd, path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
        except Exception:
            os.unlink(path)
            raise
        return path

    @staticmethod
    def _split_extxyz_records(raw: bytes) -> tuple[list[bytes], bytes | None, str | None]:
        """Split an extxyz blob into complete physical records.

        Returns ``(complete_records, residual_or_none, error_or_none)``.
        A residual is returned only when the incomplete bytes are a trailing
        partial record. Mid-file corruption yields an error.
        """
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        records: list[bytes] = []
        i = 0
        while i < len(lines):
            header = lines[i].strip()
            if not header:
                i += 1
                continue

            try:
                natoms = int(header)
            except ValueError:
                # Arbitrary non-integer text is never a recoverable incomplete
                # natoms header.
                return records, None, "corrupt extxyz record header"

            if natoms < 0:
                return records, None, "negative extxyz atom count"

            end = i + 2 + natoms
            if end > len(lines):
                residual = "".join(lines[i:]).encode("utf-8")
                return records, residual, None

            chunk = "".join(lines[i:end]).encode("utf-8")
            tmp_path = None
            try:
                tmp_path = MdParser._write_temp(chunk, ".extxyz")
                parsed = ase_read(tmp_path, index=":")
                if not parsed:
                    raise ValueError("empty ASE parse")
            except Exception:
                # Only a physically incomplete final record is recoverable.
                # A fully terminated record that ASE cannot parse is corruption.
                candidate_lines = lines[i:end]
                physically_incomplete = end > len(lines) or (
                    candidate_lines and not candidate_lines[-1].endswith(("\n", "\r"))
                )
                if physically_incomplete and (
                    end >= len(lines) or not "".join(lines[end:]).strip()
                ):
                    residual = "".join(lines[i:]).encode("utf-8")
                    return records, residual, None
                return records, None, "ASE-invalid complete extxyz record"
            finally:
                if tmp_path is not None and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

            records.append(chunk)
            i = end

        return records, None, None

    def _read_extxyz_frames(self, raw: bytes, tmp_path: str) -> tuple[list, bool]:
        """Read complete extxyz frames with genuine trailing-record recovery.

        Returns ``(frames, discarded_trailing)``. Raises ``ValueError`` for
        non-recoverable corruption.
        """
        records, residual, error = self._split_extxyz_records(raw)
        if error is not None and not records:
            raise ValueError(error)
        if error is not None and records:
            # Complete prefix exists, but residual is not a clean trailing
            # incomplete record (for example mid-file corruption after a
            # complete frame). Reject.
            raise ValueError(error)

        if residual is not None and residual.strip():
            # Residual must not itself parse as one or more complete frames.
            residual_tmp = self._write_temp(residual, ".extxyz")
            try:
                try:
                    residual_frames = ase_read(residual_tmp, index=":")
                except Exception:
                    residual_frames = None
                if residual_frames:
                    raise ValueError("non-trailing extxyz corruption")
            finally:
                if os.path.exists(residual_tmp):
                    os.unlink(residual_tmp)

            if not records:
                raise ValueError("ASE read failed: no recoverable frames")

            prefix = b"".join(records)
            prefix_tmp = self._write_temp(prefix, ".extxyz")
            try:
                frames = ase_read(prefix_tmp, index=":")
            finally:
                if os.path.exists(prefix_tmp):
                    os.unlink(prefix_tmp)
            if not frames:
                raise ValueError("ASE read failed: no recoverable frames")
            return list(frames), True

        # No residual: either clean full read or empty.
        try:
            frames = ase_read(tmp_path, index=":")
        except Exception as exc:
            raise ValueError(f"ASE read failed: {exc}") from exc
        if not frames:
            raise ValueError("ASE read failed: no recoverable frames")
        return list(frames), False


    # ------------------------------------------------------------------
    # Phase 1: MaterializeRaw
    # ------------------------------------------------------------------

    def _phase_1_raw(self, retrieved_files: set[str]) -> None:
        """Emit all present raw files as SinglefileData."""
        raw_map = [
            ("trajectory.extxyz", "trajectory_file"),
            ("statistics.jsonl", "statistics_file"),
            ("final_state.extxyz", "final_state_file"),
            ("run_summary.json", "summary_file"),
        ]
        for filename, output_key in raw_map:
            if filename in retrieved_files:
                try:
                    with self.retrieved.open(filename, "rb") as handle:
                        self.out(output_key, SinglefileData(file=handle, filename=filename))
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Phase 2: ValidateSummary
    # ------------------------------------------------------------------

    def _phase_2_summary(self, retrieved_files: set[str]) -> dict | ExitCode:
        """Decode and validate summary. Returns dict on success, ExitCode on failure."""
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

        err = shared_validate_summary(summary)
        if err is not None:
            self.logger.error("Summary validation failed: %s", err)
            return ec.ERROR_PARSING_OUTPUT

        return summary

    # ------------------------------------------------------------------
    # Phase 3: ParseArtifacts (independent, no cross-checks)
    # ------------------------------------------------------------------

    def _phase_3a_trajectory(self, steps_completed: int) -> _TrajectoryResult:
        """Parse trajectory.extxyz. Returns _TrajectoryResult."""
        if "trajectory.extxyz" not in set(self.retrieved.list_object_names()):
            return _TrajectoryResult(error="absent")

        raw = self._read_raw("trajectory.extxyz")
        if raw is None:
            return _TrajectoryResult(error="could not read raw bytes")

        tmp_path = self._write_temp(raw, ".extxyz")
        frames = None
        did_recovery = False
        try:
            frames, did_recovery = self._read_extxyz_frames(raw, tmp_path)
        except Exception as exc:
            return _TrajectoryResult(error=f"ASE read failed: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if not frames:
            return _TrajectoryResult(error="ASE read failed: no recoverable frames")

        n_atoms = len(frames[0])
        symbols = tuple(frames[0].get_chemical_symbols())
        n_frames = len(frames)

        positions = np.empty((n_frames, n_atoms, 3), dtype=float)
        cells = np.empty((n_frames, 3, 3), dtype=float)
        velocities = np.empty((n_frames, n_atoms, 3), dtype=float)
        steps = np.empty(n_frames, dtype=np.int64)
        times = np.empty(n_frames, dtype=float)
        energies = np.empty(n_frames, dtype=float)
        forces = np.empty((n_frames, n_atoms, 3), dtype=float)

        stress_required: bool | None = None
        stresses: np.ndarray | None = None

        for i, frame in enumerate(frames):
            if len(frame) != n_atoms:
                return _TrajectoryResult(error=f"frame {i}: {len(frame)} atoms != {n_atoms}")
            if tuple(frame.get_chemical_symbols()) != symbols:
                return _TrajectoryResult(error=f"frame {i}: species mismatch")

            for key in ("step", "time_fs", "MACE_energy", "MACE_forces"):
                if key not in frame.info:
                    return _TrajectoryResult(error=f"frame {i}: missing '{key}'")

            vel = frame.arrays.get(" velocities")
            if vel is None:
                vel = frame.get_velocities()
            if vel is None:
                return _TrajectoryResult(error=f"frame {i}: missing velocities")

            # Safe numeric conversions (catch OverflowError too)
            try:
                pos = frame.get_positions()
                cell = frame.cell.array
                frc = np.asarray(frame.info["MACE_forces"], dtype=float)
                ene = float(frame.info["MACE_energy"])
                vel = np.asarray(vel, dtype=float)
                # Validate step as non-boolean integer without coercive truncation
                raw_step = frame.info["step"]
                if isinstance(raw_step, bool) or not isinstance(raw_step, (int, np.integer)):
                    return _TrajectoryResult(error=f"frame {i}: step must be integer, got {type(raw_step).__name__}")
                step_val = int(raw_step)
                if step_val < 0:
                    return _TrajectoryResult(error=f"frame {i}: negative step {step_val}")
                if step_val > np.iinfo(np.int64).max:
                    return _TrajectoryResult(error=f"frame {i}: step exceeds int64 range")
                raw_time = frame.info["time_fs"]
                if isinstance(raw_time, bool):
                    return _TrajectoryResult(error=f"frame {i}: time_fs must be numeric")
                time_val = float(raw_time)
            except (ValueError, TypeError, IndexError, OverflowError) as exc:
                return _TrajectoryResult(error=f"frame {i}: numeric conversion failed: {exc}")

            # Shape checks
            if pos.shape != (n_atoms, 3):
                return _TrajectoryResult(error=f"frame {i}: positions shape {pos.shape}")
            if cell.shape != (3, 3):
                return _TrajectoryResult(error=f"frame {i}: cell shape {cell.shape}")
            if frc.shape != (n_atoms, 3):
                return _TrajectoryResult(error=f"frame {i}: forces shape {frc.shape}")
            if vel.shape != (n_atoms, 3):
                return _TrajectoryResult(error=f"frame {i}: velocities shape {vel.shape}")

            # Finite checks
            for name, arr in [("positions", pos), ("cell", cell),
                              ("velocities", vel), ("forces", frc)]:
                if not np.all(np.isfinite(arr)):
                    return _TrajectoryResult(error=f"frame {i}: non-finite {name}")
            if not np.isfinite(ene):
                return _TrajectoryResult(error=f"frame {i}: non-finite energy")
            if not np.isfinite(time_val):
                return _TrajectoryResult(error=f"frame {i}: non-finite time")

            # ASE stores velocities in Angstrom / ASE_time; publish Angstrom / fs.
            vel = vel * ase_units.fs

            # Step bounds
            if step_val > steps_completed:
                return _TrajectoryResult(error=f"frame {i}: step {step_val} > steps_completed {steps_completed}")

            # Stress consistency from frame 0
            if "MACE_stress" in frame.info:
                try:
                    stk = np.asarray(frame.info["MACE_stress"], dtype=float)
                except (ValueError, TypeError, OverflowError) as exc:
                    return _TrajectoryResult(error=f"frame {i}: stress conversion failed: {exc}")
                if stk.shape != (6,):
                    return _TrajectoryResult(error=f"frame {i}: stress shape {stk.shape}")
                if not np.all(np.isfinite(stk)):
                    return _TrajectoryResult(error=f"frame {i}: non-finite stress")
                if stress_required is False:
                    return _TrajectoryResult(error=f"frame {i}: stress present but earlier frames lacked it")
                if stress_required is None:
                    stress_required = True
                    stresses = np.empty((n_frames, 6), dtype=float)
                stresses[i] = stk
            else:
                if stress_required is True:
                    return _TrajectoryResult(error=f"frame {i}: stress missing but earlier frames had it")
                if stress_required is None:
                    stress_required = False

            positions[i] = pos
            cells[i] = cell
            velocities[i] = vel
            steps[i] = step_val
            times[i] = time_val
            energies[i] = ene
            forces[i] = frc

        # Strictly increasing steps
        if n_frames > 1:
            diffs = np.diff(steps)
            if not np.all(diffs > 0):
                return _TrajectoryResult(error="steps not strictly increasing")

        # Build TrajectoryData
        pbc = tuple(bool(x) for x in frames[0].pbc)
        traj = TrajectoryData()
        traj.set_trajectory(
            symbols=list(symbols),
            positions=positions,
            stepids=steps,
            cells=cells,
            times=times,
            velocities=velocities,
            pbc=pbc,
        )
        traj.set_array("potential_energy", energies)
        traj.set_array("forces", forces)
        if stress_required is True and stresses is not None:
            traj.set_array("stress", stresses)

        traj.base.attributes.set(
            "units",
            {
                "positions": "Angstrom",
                "cells": "Angstrom",
                "velocities": "Angstrom / fs",
                "times": "fs",
                "potential_energy": "eV",
                "forces": "eV / Angstrom",
                "stress": "eV / Angstrom^3",
            },
        )

        return _TrajectoryResult(
            traj=traj,
            n_frames=n_frames,
            symbols=symbols,
            n_atoms=n_atoms,
            last_step=int(steps[-1]),
            last_atoms=frames[-1],
            discarded_trailing=did_recovery,
        )

    def _phase_3b_statistics(self) -> _StatisticsResult:
        """Parse statistics.jsonl. Returns _StatisticsResult."""
        if "statistics.jsonl" not in set(self.retrieved.list_object_names()):
            return _StatisticsResult(error="absent")

        raw = self._read_raw("statistics.jsonl")
        if raw is None:
            return _StatisticsResult(error="could not read raw bytes")

        text = raw.decode("utf-8", errors="replace")
        raw_lines = text.split("\n")
        has_trailing_newline = text.endswith("\n")
        nonempty = [(i, line.strip()) for i, line in enumerate(raw_lines) if line.strip()]

        records: list[dict] = []
        discarded_trailing = False

        for idx, (line_no, line) in enumerate(nonempty):
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, ValueError) as exc:
                is_last = idx == len(nonempty) - 1
                # Recover only unexpected EOF after a valid JSON prefix.
                # Errors on the final available byte are syntax errors, not EOF.
                msg = str(exc).lower()
                pos = getattr(exc, "pos", None)
                past_input = isinstance(pos, int) and pos >= len(line)
                is_unexpected_eof = isinstance(exc, json.JSONDecodeError) and (
                    "unterminated" in msg
                    or "end of data" in msg
                    or "eof" in msg
                    or (
                        past_input
                        and pos > 0
                        and (
                            "expecting" in msg
                            or "delimiter" in msg
                            or "expecting value" in msg
                        )
                    )
                )
                if is_last and not has_trailing_newline and is_unexpected_eof:
                    self.logger.warning(
                        "statistics.jsonl: discarding incomplete trailing record"
                    )
                    discarded_trailing = True
                    break
                return _StatisticsResult(error=f"line {line_no}: malformed JSON")
            if not isinstance(obj, dict):
                return _StatisticsResult(error=f"line {line_no}: not a mapping")
            records.append(obj)

        if not records:
            return _StatisticsResult(error="no valid records")

        # Validate required scalar keys with exact types
        required_scalar_keys = [
            "step", "time_fs", "potential_energy_eV", "kinetic_energy_eV",
            "total_energy_eV", "temperature_K", "volume_A3",
        ]
        allowed_key_sets = (
            frozenset(required_scalar_keys),
            frozenset(required_scalar_keys + ["pressure_GPa", "stress_eV_A3"]),
        )

        # Check schema consistency first
        first_keys = frozenset(records[0].keys())
        if first_keys not in allowed_key_sets:
            return _StatisticsResult(error=f"undeclared or incomplete statistics keys: {sorted(first_keys)}")
        for idx, rec in enumerate(records[1:], 1):
            if frozenset(rec.keys()) != first_keys:
                return _StatisticsResult(error=f"record {idx}: schema mismatch with record 0")

        # Validate each record
        prev_step: int | None = None
        for idx, rec in enumerate(records):
            for key in required_scalar_keys:
                if key not in rec:
                    return _StatisticsResult(error=f"record {idx}: missing '{key}'")
                val = rec[key]
                if key == "step":
                    if isinstance(val, bool) or type(val) is not int:
                        return _StatisticsResult(error=f"record {idx}: step must be integer")
                    if val < 0:
                        return _StatisticsResult(error=f"record {idx}: negative step")
                    if val > np.iinfo(np.int64).max:
                        return _StatisticsResult(error=f"record {idx}: step exceeds int64 range")
                    if prev_step is not None and val <= prev_step:
                        return _StatisticsResult(
                            error=f"record {idx}: step {val} is not strictly increasing from {prev_step}"
                        )
                    prev_step = val
                else:
                    # Other scalars: exact JSON number (not bool/string), finite
                    if isinstance(val, bool) or type(val) not in (int, float):
                        return _StatisticsResult(
                            error=f"record {idx}: '{key}' must be a JSON number, got {type(val).__name__}"
                        )
                    try:
                        fval = float(val)
                    except (OverflowError, ValueError, TypeError):
                        return _StatisticsResult(
                            error=f"record {idx}: '{key}' not convertible to float"
                        )
                    if not np.isfinite(fval):
                        return _StatisticsResult(error=f"record {idx}: '{key}' not finite")

        # Pressure / stress coherence
        has_pressure = "pressure_GPa" in first_keys
        has_stress = "stress_eV_A3" in first_keys

        pressure_arr = None
        stress_arr = None

        # Enforce coherent mode: both present or both absent/null
        if has_pressure != has_stress:
            return _StatisticsResult(error="pressure_GPa and stress_eV_A3 must both be present or both absent")

        if has_pressure:
            all_null_p = all(r.get("pressure_GPa") is None for r in records)
            all_present_p = all(r.get("pressure_GPa") is not None for r in records)
            all_null_s = all(r.get("stress_eV_A3") is None for r in records)
            all_present_s = all(r.get("stress_eV_A3") is not None for r in records)

            if not (all_null_p == all_null_s and all_present_p == all_present_s):
                return _StatisticsResult(error="pressure_GPa and stress_eV_A3 must share null/present mode")

            if all_null_p:
                pass  # coherent NVE/NVT absence
            elif all_present_p:
                # NPT: validate finite values
                pvals = []
                svals = []
                for idx, rec in enumerate(records):
                    pv_raw = rec["pressure_GPa"]
                    if isinstance(pv_raw, bool) or type(pv_raw) not in (int, float):
                        return _StatisticsResult(error=f"record {idx}: bad pressure_GPa type")
                    try:
                        pv = float(pv_raw)
                    except (OverflowError, ValueError, TypeError):
                        return _StatisticsResult(error=f"record {idx}: pressure_GPa not convertible")
                    if not np.isfinite(pv):
                        return _StatisticsResult(error=f"record {idx}: non-finite pressure_GPa")
                    pvals.append(pv)

                    sv = rec["stress_eV_A3"]
                    if not isinstance(sv, list) or len(sv) != 6:
                        return _StatisticsResult(error=f"record {idx}: stress_eV_A3 must be list of 6")
                    for j, elem in enumerate(sv):
                        if isinstance(elem, bool) or type(elem) not in (int, float):
                            return _StatisticsResult(
                                error=f"record {idx}: stress_eV_A3[{j}] must be a JSON number"
                            )
                    try:
                        arr = np.asarray(sv, dtype=float)
                    except (ValueError, TypeError, OverflowError):
                        return _StatisticsResult(error=f"record {idx}: stress_eV_A3 not numeric")
                    if arr.shape != (6,):
                        return _StatisticsResult(error=f"record {idx}: stress_eV_A3 shape {arr.shape}")
                    if not np.all(np.isfinite(arr)):
                        return _StatisticsResult(error=f"record {idx}: non-finite stress_eV_A3")
                    svals.append(arr)
                pressure_arr = np.array(pvals, dtype=float)
                stress_arr = np.array(svals, dtype=float)
            else:
                return _StatisticsResult(error="mixed null/non-null pressure/stress")

        # Build ArrayData
        ad = ArrayData()
        # step as integer array
        ad.set_array("step", np.array([int(r["step"]) for r in records], dtype=np.int64))
        for key in required_scalar_keys:
            if key == "step":
                continue
            ad.set_array(key, np.array([float(r[key]) for r in records], dtype=float))

        if pressure_arr is not None:
            ad.set_array("pressure_GPa", pressure_arr)
        if stress_arr is not None:
            ad.set_array("stress_eV_A3", stress_arr)

        ad.base.attributes.set("statistics_schema_version", 1)
        ad.base.attributes.set(
            "units",
            {
                "step": "1",
                "time_fs": "fs",
                "potential_energy_eV": "eV",
                "kinetic_energy_eV": "eV",
                "total_energy_eV": "eV",
                "temperature_K": "K",
                "volume_A3": "Angstrom^3",
                "pressure_GPa": "GPa",
                "stress_eV_A3": "eV / Angstrom^3",
            },
        )

        return _StatisticsResult(
            array_data=ad,
            n_records=len(records),
            last_step=int(records[-1]["step"]),
            discarded_trailing=discarded_trailing,
        )

    def _phase_3c_final_state(self) -> _FinalStateResult:
        """Parse final_state.extxyz. Returns _FinalStateResult."""
        if "final_state.extxyz" not in set(self.retrieved.list_object_names()):
            return _FinalStateResult(error="absent")

        raw = self._read_raw("final_state.extxyz")
        if raw is None:
            return _FinalStateResult(error="could not read raw bytes")

        tmp_path = self._write_temp(raw, ".extxyz")
        try:
            frames = ase_read(tmp_path, index=":")
        except Exception as exc:
            return _FinalStateResult(error=f"ASE read failed: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if not frames:
            return _FinalStateResult(error="no frames")

        # Require exactly one frame
        if len(frames) != 1:
            return _FinalStateResult(error=f"expected exactly 1 frame, got {len(frames)}")

        atoms = frames[0]

        # Required info
        for key in ("MACE_energy", "MACE_forces", "step", "time_fs"):
            if key not in atoms.info:
                return _FinalStateResult(error=f"missing {key}")

        # Velocities
        vel = atoms.arrays.get(" velocities")
        if vel is None:
            vel = atoms.get_velocities()
        if vel is None:
            return _FinalStateResult(error="missing velocities")

        # Safe numeric conversions
        try:
            pos = atoms.get_positions()
            frc = np.asarray(atoms.info["MACE_forces"], dtype=float)
            cell = atoms.cell.array
            vel = np.asarray(vel, dtype=float)
            ene = float(atoms.info["MACE_energy"])
            raw_step = atoms.info["step"]
            if isinstance(raw_step, bool) or not isinstance(raw_step, (int, np.integer)):
                return _FinalStateResult(error="step must be integer")
            step_val = int(raw_step)
            if step_val < 0:
                return _FinalStateResult(error=f"negative step {step_val}")
            if step_val > np.iinfo(np.int64).max:
                return _FinalStateResult(error="step exceeds int64 range")
            raw_time = atoms.info["time_fs"]
            if isinstance(raw_time, bool):
                return _FinalStateResult(error="time_fs must be numeric")
            time_val = float(raw_time)
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            return _FinalStateResult(error=f"numeric conversion failed: {exc}")

        n = len(atoms)

        if pos.shape != (n, 3):
            return _FinalStateResult(error=f"positions shape {pos.shape}")
        if frc.shape != (n, 3):
            return _FinalStateResult(error=f"forces shape {frc.shape}")
        if vel.shape != (n, 3):
            return _FinalStateResult(error=f"velocities shape {vel.shape}")
        if cell.shape != (3, 3):
            return _FinalStateResult(error=f"cell shape {cell.shape}")

        for name, arr in [("positions", pos), ("cell", cell),
                          ("velocities", vel), ("forces", frc)]:
            if not np.all(np.isfinite(arr)):
                return _FinalStateResult(error=f"non-finite {name}")
        if not np.isfinite(ene):
            return _FinalStateResult(error="non-finite energy")
        if not np.isfinite(time_val):
            return _FinalStateResult(error="non-finite time_fs")

        # ASE stores velocities in Angstrom / ASE_time; publish Angstrom / fs.
        vel = vel * ase_units.fs

        # Stress (optional)
        stress = None
        if "MACE_stress" in atoms.info:
            try:
                stk = np.asarray(atoms.info["MACE_stress"], dtype=float)
            except (ValueError, TypeError, OverflowError) as exc:
                return _FinalStateResult(error=f"MACE_stress conversion failed: {exc}")
            if stk.shape != (6,):
                return _FinalStateResult(error=f"stress shape {stk.shape}")
            if not np.all(np.isfinite(stk)):
                return _FinalStateResult(error="non-finite stress")
            stress = stk

        return _FinalStateResult(
            atoms=atoms,
            symbols=tuple(atoms.get_chemical_symbols()),
            n_atoms=n,
            step=step_val,
            time_fs=time_val,
            pos=pos, frc=frc, cell=cell, vel=vel, ene=ene, stress=stress,
        )

    # ------------------------------------------------------------------
    # Phase 4: CrossValidate
    # ------------------------------------------------------------------

    @staticmethod
    def _phase_4_cross_validate(
        summary: dict,
        traj: _TrajectoryResult,
        stat: _StatisticsResult,
        final: _FinalStateResult,
        expected_model_hash: str | None = None,
    ) -> _CrossValidationResult:
        """Cross-check artifacts and report reusable final-state validity."""
        defects: list[str] = []
        final_state_defects: list[str] = []

        def add_final_state_defect(message: str) -> None:
            defects.append(message)
            final_state_defects.append(message)

        # Present-but-malformed artifacts are always parser defects (not "missing").
        if traj.error is not None and traj.error != "absent":
            defects.append(f"trajectory: {traj.error}")
        if stat.error is not None and stat.error != "absent":
            defects.append(f"statistics: {stat.error}")
        if final.error is not None and final.error != "absent":
            add_final_state_defect(f"final_state: {final.error}")

        # Trajectory checks (if present and valid)
        if traj.error is None and traj.n_frames > 0:
            if traj.n_frames != summary["trajectory_frames"]:
                defects.append(
                    f"trajectory_frames: parsed {traj.n_frames} != summary {summary['trajectory_frames']}"
                )
            if traj.last_step != summary["last_valid_trajectory_step"]:
                defects.append(
                    f"last_valid_trajectory_step: parsed {traj.last_step} != summary {summary['last_valid_trajectory_step']}"
                )
            if traj.last_step > summary["steps_completed"]:
                defects.append(
                    f"trajectory last step {traj.last_step} > steps_completed {summary['steps_completed']}"
                )
            if (
                summary["status"] == "completed"
                and traj.last_step != summary["steps_completed"]
            ):
                defects.append(
                    f"completed trajectory endpoint {traj.last_step} != steps_completed {summary['steps_completed']}"
                )

        # Statistics checks (if present and valid)
        if stat.error is None:
            if stat.n_records != summary["statistics_records"]:
                defects.append(
                    f"statistics_records: parsed {stat.n_records} != summary {summary['statistics_records']}"
                )
            if stat.last_step > summary["steps_completed"]:
                defects.append(
                    f"statistics last step {stat.last_step} > steps_completed {summary['steps_completed']}"
                )
            if (
                summary["status"] == "completed"
                and stat.last_step != summary["steps_completed"]
            ):
                defects.append(
                    f"completed statistics endpoint {stat.last_step} != steps_completed {summary['steps_completed']}"
                )

        # Final-state endpoint checks are independent of trajectory presence.
        if final.error is None:
            if final.step > summary["steps_completed"]:
                add_final_state_defect(
                    f"final_state step {final.step} > steps_completed {summary['steps_completed']}"
                )
            if (
                summary["status"] == "completed"
                and final.step != summary["steps_completed"]
            ):
                add_final_state_defect(
                    f"completed final_state endpoint {final.step} != steps_completed {summary['steps_completed']}"
                )

        # Final state identity check against trajectory when both are valid.
        if final.error is None and traj.error is None and traj.n_frames > 0:
            if final.n_atoms != traj.n_atoms:
                add_final_state_defect(
                    f"final_state atom count {final.n_atoms} != trajectory {traj.n_atoms}"
                )
            elif final.symbols != traj.symbols:
                add_final_state_defect("final_state species mismatch with trajectory")
            if final.step != traj.last_step:
                add_final_state_defect(
                    f"final_state step {final.step} != trajectory last step {traj.last_step}"
                )

            # Detailed state comparison when atom counts match
            if final.n_atoms == traj.n_atoms and final.symbols == traj.symbols:
                t = traj.traj
                last = traj.n_frames - 1
                atol = 1e-8

                # Positions
                traj_pos = t.get_array("positions")[last]
                if not np.allclose(final.pos, traj_pos, atol=atol, rtol=0):
                    add_final_state_defect("final_state positions mismatch with trajectory")

                # Cell
                traj_cell = t.get_array("cells")[last]
                if not np.allclose(final.cell, traj_cell, atol=atol, rtol=0):
                    add_final_state_defect("final_state cell mismatch with trajectory")

                # PBC
                traj_pbc = tuple(bool(x) for x in traj.last_atoms.pbc)
                final_pbc = tuple(bool(x) for x in final.atoms.pbc)
                if traj_pbc != final_pbc:
                    add_final_state_defect("final_state PBC mismatch with trajectory")

                # Velocities
                traj_vel = t.get_array("velocities")[last]
                if not np.allclose(final.vel, traj_vel, atol=atol, rtol=0):
                    add_final_state_defect("final_state velocities mismatch with trajectory")

                # Energy
                traj_ene = t.get_array("potential_energy")[last]
                if not np.isclose(final.ene, traj_ene, atol=atol, rtol=0):
                    add_final_state_defect("final_state energy mismatch with trajectory")

                # Forces
                traj_frc = t.get_array("forces")[last]
                if not np.allclose(final.frc, traj_frc, atol=atol, rtol=0):
                    add_final_state_defect("final_state forces mismatch with trajectory")

                # Stress (if present in both trajectory and final state)
                try:
                    traj_stress_arr = t.get_array("stress")
                except (KeyError, AttributeError):
                    traj_stress_arr = None
                if traj_stress_arr is not None and final.stress is not None:
                    traj_stress = traj_stress_arr[last]
                    if not np.allclose(final.stress, traj_stress, atol=atol, rtol=0):
                        add_final_state_defect("final_state stress mismatch with trajectory")

        # NPT requires stress in all artifacts
        if summary.get("ensemble") == "npt":
            if traj.error is None and traj.n_frames > 0:
                try:
                    traj.traj.get_array("stress")
                except (KeyError, AttributeError):
                    defects.append("NPT ensemble requires stress in trajectory")
            if final.error is None and final.stress is None:
                add_final_state_defect("NPT ensemble requires stress in final_state")
            if stat.error is None:
                try:
                    stat.array_data.get_array("pressure_GPa")
                except (KeyError, AttributeError):
                    defects.append("NPT ensemble requires stress/pressure in statistics")

        # Model hash provenance check
        summary_hash = summary.get("model_hash")
        if summary["status"] == "completed":
            if summary_hash is None:
                defects.append("completed summary missing model_hash")
            elif expected_model_hash is not None and summary_hash != expected_model_hash:
                defects.append(
                    f"model_hash mismatch: summary {summary_hash} != inputs {expected_model_hash}"
                )

        return _CrossValidationResult(
            defects=tuple(defects),
            final_state_valid=(
                final.error is None
                and traj.error is None
                and traj.n_frames > 0
                and not final_state_defects
            ),
        )

    # ------------------------------------------------------------------
    # Phase 5: SelectOutcome
    # ------------------------------------------------------------------

    def _phase_5_outcome(
        self,
        summary: dict,
        traj: _TrajectoryResult,
        stat: _StatisticsResult,
        final: _FinalStateResult,
        defects: tuple[str, ...],
    ) -> _Outcome:
        """Select exit code and metadata from validated state."""
        ec = self.exit_codes
        status = summary["status"]
        failure_kind = summary["failure_kind"]

        # Genuine truncation flags (only from actual discard)
        trunc_traj = traj.error is None and traj.discarded_trailing
        trunc_stat = stat.error is None and stat.discarded_trailing

        # Parser defects (malformed/count mismatch) always take precedence
        # over missing-output, so present-but-malformed yields 360.
        if defects:
            return _Outcome(
                exit_code=ec.ERROR_PARSING_OUTPUT,
                parser_status="failed",
                truncation_trajectory=trunc_traj,
                truncation_statistics=trunc_stat,
                trajectory_frames_parsed=traj.n_frames if traj.error is None else None,
                statistics_records_parsed=stat.n_records if stat.error is None else None,
                defects=tuple(defects),
            )

        # Any genuine trailing discard means the retrieved product is not a
        # clean semantic artifact for either completed or failed summaries.
        if trunc_traj or trunc_stat:
            return _Outcome(
                exit_code=ec.ERROR_PARSING_OUTPUT,
                parser_status="failed",
                truncation_trajectory=trunc_traj,
                truncation_statistics=trunc_stat,
                trajectory_frames_parsed=traj.n_frames if traj.error is None else None,
                statistics_records_parsed=stat.n_records if stat.error is None else None,
                defects=("trailing record discarded",),
            )

        # Completed status: only true absence maps to 350.
        if status == "completed":
            if traj.error == "absent" or stat.error == "absent" or final.error == "absent":
                return _Outcome(
                    exit_code=ec.ERROR_MISSING_OUTPUT,
                    parser_status="failed",
                    truncation_trajectory=False,
                    truncation_statistics=False,
                )

            # Incomplete run
            if summary["steps_completed"] < summary["steps_requested"]:
                return _Outcome(
                    exit_code=ec.ERROR_INCOMPLETE_RUN,
                    parser_status="failed",
                )

            # Success
            return _Outcome(
                exit_code=ExitCode(0),
                parser_status="completed",
                truncation_trajectory=False,
                truncation_statistics=False,
                trajectory_frames_parsed=traj.n_frames if traj.error is None else None,
                statistics_records_parsed=stat.n_records if stat.error is None else None,
            )

        # Failed status → semantic exit
        kind_to_exit = {
            "ERROR_MODEL_LOAD_FAILED": ec.ERROR_MODEL_LOAD_FAILED,
            "ERROR_INTEGRATOR_SETUP_FAILED": ec.ERROR_INTEGRATOR_SETUP_FAILED,
            "ERROR_DYNAMICS_FAILED": ec.ERROR_DYNAMICS_FAILED,
            "ERROR_INVALID_PROTOCOL": ec.ERROR_INTEGRATOR_SETUP_FAILED,
        }
        exit_code = kind_to_exit.get(failure_kind, ec.ERROR_DYNAMICS_FAILED)
        return _Outcome(
            exit_code=exit_code,
            parser_status="failed",
            truncation_trajectory=False,
            truncation_statistics=False,
            trajectory_frames_parsed=traj.n_frames if traj.error is None else None,
            statistics_records_parsed=stat.n_records if stat.error is None else None,
        )

    # ------------------------------------------------------------------
    # Phase 6: MaterializeTyped
    # ------------------------------------------------------------------

    def _phase_6_emit(
        self,
        summary: dict,
        traj: _TrajectoryResult,
        stat: _StatisticsResult,
        final: _FinalStateResult,
        outcome: _Outcome,
        validation: _CrossValidationResult,
    ) -> None:
        """Emit typed AiiDA nodes and results dict."""
        # Emit valid typed artifacts
        if traj.error is None and traj.n_frames > 0:
            self.out("trajectory", traj.traj)

        if stat.error is None:
            self.out("statistics", stat.array_data)

        if validation.final_state_valid:
            self.out("final_state", self._build_final_state_traj(final))

        # final_structure only on fully validated success
        if outcome.exit_code == ExitCode(0) and traj.error is None and traj.n_frames > 0:
            self.out("final_structure", StructureData(ase=traj.last_atoms))

        # Build results dict exactly once from validated summary + outcome
        results = dict(summary)
        results["status"] = outcome.parser_status
        results["truncated_trajectory"] = outcome.truncation_trajectory
        results["truncated_statistics"] = outcome.truncation_statistics
        if outcome.trajectory_frames_parsed is not None:
            results["trajectory_frames_parsed"] = outcome.trajectory_frames_parsed
        if outcome.statistics_records_parsed is not None:
            results["statistics_records_parsed"] = outcome.statistics_records_parsed
        if outcome.defects:
            results["parser_defects"] = list(outcome.defects)

        self.out("results", Dict(results))

    def _build_final_state_traj(self, result: _FinalStateResult) -> TrajectoryData:
        """Build TrajectoryData from a validated final-state result."""
        n = result.n_atoms
        pbc = tuple(bool(x) for x in result.atoms.pbc)
        final_traj = TrajectoryData()
        final_traj.set_trajectory(
            symbols=list(result.symbols),
            positions=result.pos.reshape(1, n, 3),
            stepids=np.array([result.step], dtype=np.int64),
            cells=result.cell.reshape(1, 3, 3),
            times=np.array([result.time_fs], dtype=float),
            velocities=result.vel.reshape(1, n, 3),
            pbc=pbc,
        )
        final_traj.set_array("potential_energy", np.array([result.ene]))
        final_traj.set_array("forces", result.frc.reshape(1, n, 3))
        if result.stress is not None:
            final_traj.set_array("stress", result.stress.reshape(1, 6))
        final_traj.base.attributes.set(
            "units",
            {
                "positions": "Angstrom",
                "cells": "Angstrom",
                "velocities": "Angstrom / fs",
                "times": "fs",
                "potential_energy": "eV",
                "forces": "eV / Angstrom",
                "stress": "eV / Angstrom^3",
            },
        )
        return final_traj

    # ------------------------------------------------------------------
    # Main parse: orchestrate phases
    # ------------------------------------------------------------------

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        retrieved_files = set(self.retrieved.list_object_names())

        # Phase 1: Materialize raw files
        self._phase_1_raw(retrieved_files)

        # Phase 2: Validate summary
        summary_or_err = self._phase_2_summary(retrieved_files)
        if isinstance(summary_or_err, ExitCode):
            return summary_or_err
        summary = summary_or_err

        steps_completed = summary["steps_completed"]

        # Phase 3: Parse artifacts independently
        traj = self._phase_3a_trajectory(steps_completed)
        stat = self._phase_3b_statistics()
        final = self._phase_3c_final_state()

        # Phase 4: Cross-validate
        expected_model_hash = None
        try:
            expected_model_hash = self.node.inputs.model.model_hash
        except Exception:
            pass
        validation = self._phase_4_cross_validate(
            summary, traj, stat, final, expected_model_hash
        )

        # Phase 5: Select outcome
        outcome = self._phase_5_outcome(
            summary, traj, stat, final, validation.defects
        )

        # Phase 6: Materialize typed outputs
        self._phase_6_emit(
            summary, traj, stat, final, outcome, validation
        )

        return outcome.exit_code
