"""MD integrator registry, protocol schema, and validation.

This module has zero AiiDA imports. It is staged to the remote compute
node and imported by the runner helper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


PROTOCOL_SCHEMA_VERSION: int = 1


@dataclass(frozen=True)
class IntegratorEntry:
    """Registry entry for one ASE molecular dynamics integrator."""

    key: str
    ase_class_path: str
    ase_class_name: str
    ensemble: str
    required_params: set[str] = field(default_factory=set)
    optional_params: set[str] = field(default_factory=set)
    defaults: dict[str, Any] = field(default_factory=dict)
    requires_temperature: bool = False
    requires_pressure: bool = False
    requires_stress: bool = False
    requires_rng: bool = False
    requires_mask: bool = False


INTEGRATORS: dict[str, IntegratorEntry] = {
    "velocity_verlet": IntegratorEntry(
        key="velocity_verlet",
        ase_class_path="ase.md.verlet",
        ase_class_name="VelocityVerlet",
        ensemble="nve",
    ),
    "langevin": IntegratorEntry(
        key="langevin",
        ase_class_path="ase.md.langevin",
        ase_class_name="Langevin",
        ensemble="nvt",
        required_params={"friction_per_fs"},
        optional_params={"fixcm"},
        requires_temperature=True,
        requires_rng=True,
    ),
    "andersen": IntegratorEntry(
        key="andersen",
        ase_class_path="ase.md.andersen",
        ase_class_name="Andersen",
        ensemble="nvt",
        required_params={"collision_probability"},
        optional_params={"fixcm"},
        requires_temperature=True,
        requires_rng=True,
    ),
    "bussi": IntegratorEntry(
        key="bussi",
        ase_class_path="ase.md.bussi",
        ase_class_name="Bussi",
        ensemble="nvt",
        required_params={"taut_fs"},
        requires_temperature=True,
        requires_rng=True,
    ),
    "nose_hoover_chain": IntegratorEntry(
        key="nose_hoover_chain",
        ase_class_path="ase.md.nose_hoover_chain",
        ase_class_name="NoseHooverChainNVT",
        ensemble="nvt",
        required_params={"tdamp_fs"},
        optional_params={"tchain", "tloop"},
        defaults={"tchain": 3, "tloop": 1},
        requires_temperature=True,
    ),
    "isotropic_mtk": IntegratorEntry(
        key="isotropic_mtk",
        ase_class_path="ase.md.nose_hoover_chain",
        ase_class_name="IsotropicMTKNPT",
        ensemble="npt",
        required_params={"tdamp_fs", "pdamp_fs"},
        optional_params={"tchain", "pchain", "tloop", "ploop"},
        defaults={"tchain": 3, "pchain": 3, "tloop": 1, "ploop": 1},
        requires_temperature=True,
        requires_pressure=True,
        requires_stress=True,
    ),
    "mtk": IntegratorEntry(
        key="mtk",
        ase_class_path="ase.md.nose_hoover_chain",
        ase_class_name="MTKNPT",
        ensemble="npt",
        required_params={"tdamp_fs", "pdamp_fs"},
        optional_params={"tchain", "pchain", "tloop", "ploop"},
        defaults={"tchain": 3, "pchain": 3, "tloop": 1, "ploop": 1},
        requires_temperature=True,
        requires_pressure=True,
        requires_stress=True,
    ),
    "masked_mtk": IntegratorEntry(
        key="masked_mtk",
        ase_class_path="ase.md.nose_hoover_chain",
        ase_class_name="MaskedMTKNPT",
        ensemble="npt",
        required_params={"tdamp_fs", "pdamp_fs", "mask"},
        optional_params={"tchain", "pchain", "tloop", "ploop"},
        defaults={"tchain": 3, "pchain": 3, "tloop": 1, "ploop": 1},
        requires_temperature=True,
        requires_pressure=True,
        requires_stress=True,
        requires_mask=True,
    ),
}


def derive_ensemble(integrator_key: str) -> str:
    """Return the ensemble string for the given integrator key."""
    if integrator_key not in INTEGRATORS:
        raise KeyError(f"Unknown integrator: {integrator_key}")
    return INTEGRATORS[integrator_key].ensemble

def validate_protocol(protocol: dict[str, Any]) -> str | None:
    """Validate a complete protocol dict. Return error message or None."""
    # Schema version
    sv = protocol.get("schema_version")
    if sv != PROTOCOL_SCHEMA_VERSION:
        return f"schema_version must be {PROTOCOL_SCHEMA_VERSION}, got {sv}"

    # Integrator
    key = protocol.get("integrator")
    if key not in INTEGRATORS:
        return f"Unknown integrator: {key}"
    entry = INTEGRATORS[key]

    # Ensemble consistency
    if protocol.get("ensemble") != entry.ensemble:
        return (
            f"ensemble mismatch: protocol says {protocol.get('ensemble')}, "
            f"integrator {key} requires {entry.ensemble}"
        )

    # Steps and timestep
    steps = protocol.get("steps")
    if not isinstance(steps, int) or steps <= 0:
        return "steps must be a positive integer"

    timestep = protocol.get("timestep_fs")
    if isinstance(timestep, bool) or not isinstance(timestep, (int, float)) or not math.isfinite(timestep) or timestep <= 0:
        return "timestep_fs must be a positive finite number"

    # Temperature
    temp = protocol.get("temperature_K")
    if entry.requires_temperature:
        if temp is None or isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp <= 0:
            return "temperature_K must be a positive finite number for this integrator"
    else:
        if temp is not None:
            return "temperature_K is forbidden for NVE integrators"

    # Pressure
    pressure = protocol.get("pressure_GPa")
    if entry.requires_pressure:
        if pressure is None:
            return "pressure_GPa is required for NPT integrators"
        if isinstance(pressure, bool) or not isinstance(pressure, (int, float)) or not math.isfinite(pressure):
            return "pressure_GPa must be a finite number"
    else:
        if pressure is not None:
            return "pressure_GPa is forbidden for non-NPT integrators"

    # Integrator-specific parameters
    params = protocol.get("integrator_parameters", {})
    if not isinstance(params, dict):
        return "integrator_parameters must be a dict"

    known = entry.required_params | entry.optional_params
    unknown = set(params) - known
    if unknown:
        return f"unknown integrator parameters: {sorted(unknown)}"

    missing = entry.required_params - set(params)
    if missing:
        return f"missing required integrator parameters: {sorted(missing)}"

    # Validate specific parameter values — reject bools, require finite, positive
    for p in ("tdamp_fs", "pdamp_fs", "taut_fs", "friction_per_fs"):
        if p in params:
            val = params[p]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return f"{p} must be a finite positive number"
            if not math.isfinite(val) or val <= 0:
                return f"{p} must be a finite positive number"

    if "collision_probability" in params:
        val = params["collision_probability"]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return "collision_probability must be a finite float in (0, 1]"
        if not math.isfinite(val) or val <= 0 or val > 1:
            return "collision_probability must be a finite float in (0, 1]"

    # Chain/loop counts must be positive integers (not bool, not float)
    for p in ("tchain", "pchain", "tloop", "ploop"):
        if p in params:
            val = params[p]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                return f"{p} must be a positive integer"

    if "fixcm" in params:
        if not isinstance(params["fixcm"], bool):
            return "fixcm must be a boolean"

    if entry.requires_mask:
        mask = params.get("mask")
        if not isinstance(mask, (list, tuple)) or len(mask) != 3:
            return "mask must be a list/tuple of exactly three Booleans"
        if not all(isinstance(m, bool) for m in mask):
            return "mask must contain only Booleans"
        if not any(mask):
            return "mask must enable at least one axis"

    # Output intervals
    output = protocol.get("output", {})
    if not isinstance(output, dict):
        return "output must be a dict"
    for interval_key in ("trajectory_interval", "statistics_interval"):
        val = output.get(interval_key)
        if not isinstance(val, int) or val <= 0:
            return f"output.{interval_key} must be a positive integer"

    # Initialization
    init = protocol.get("initialization", {})
    if not isinstance(init, dict):
        return "initialization must be a dict"
    mode = init.get("mode")
    if mode not in ("fresh", "warm_start"):
        return f"initialization.mode must be 'fresh' or 'warm_start', got {mode}"

    # seed: non-negative integer (not bool, not float, not negative)
    seed = init.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        return "initialization.seed must be a non-negative integer"

    # initial_temperature_K: non-negative finite (not bool)
    init_temp = init.get("initial_temperature_K", 0.0)
    if isinstance(init_temp, bool) or not isinstance(init_temp, (int, float)):
        return "initialization.initial_temperature_K must be a non-negative finite number"
    if not math.isfinite(init_temp) or init_temp < 0:
        return "initialization.initial_temperature_K must be a non-negative finite number"
    model_uuid = protocol.get("model_uuid")
    if model_uuid is not None and (
        not isinstance(model_uuid, str) or not model_uuid
    ):
        return "model_uuid must be a non-empty string when provided"

    return None

# ASE unit conversion constants
_FS_TO_ASE_TIME = 0.09822694788464063  # 1 fs in ASE time units; = ase.units.fs
_GPA_TO_EV_A3 = 1.0 / 160.21766208  # 1 GPa in eV/Angstrom^3


def get_dynamics_class(integrator_key: str) -> type:
    """Return the ASE dynamics class for the given integrator key."""
    entry = INTEGRATORS[integrator_key]
    module = __import__(entry.ase_class_path, fromlist=[entry.ase_class_name])
    return getattr(module, entry.ase_class_name)


def resolve_integrator_parameters(
    integrator_key: str, parameters: dict[str, Any]
) -> dict[str, Any]:
    """Return public-unit integrator parameters with registry defaults applied."""
    resolved = dict(INTEGRATORS[integrator_key].defaults)
    resolved.update(parameters)
    return resolved


def build_dynamics_kwargs(integrator_key: str, protocol: dict[str, Any]) -> dict[str, Any]:
    """Build ASE constructor kwargs from the protocol, with unit conversions."""
    entry = INTEGRATORS[integrator_key]
    params = resolve_integrator_parameters(
        integrator_key, protocol.get("integrator_parameters", {})
    )


    kwargs: dict[str, Any] = {
        "timestep": protocol["timestep_fs"] * _FS_TO_ASE_TIME,
    }

    if entry.requires_temperature:
        kwargs["temperature_K"] = protocol["temperature_K"]

    if entry.requires_pressure:
        kwargs["pressure_au"] = protocol["pressure_GPa"] * _GPA_TO_EV_A3

    # Map public parameter names to ASE parameter names with unit conversion
    if "friction_per_fs" in params:
        kwargs["friction"] = params["friction_per_fs"] / _FS_TO_ASE_TIME

    if "collision_probability" in params:
        kwargs["andersen_prob"] = params["collision_probability"]

    if "taut_fs" in params:
        kwargs["taut"] = params["taut_fs"] * _FS_TO_ASE_TIME

    if "tdamp_fs" in params:
        kwargs["tdamp"] = params["tdamp_fs"] * _FS_TO_ASE_TIME

    if "pdamp_fs" in params:
        kwargs["pdamp"] = params["pdamp_fs"] * _FS_TO_ASE_TIME

    if "tchain" in params:
        kwargs["tchain"] = params["tchain"]

    if "pchain" in params:
        kwargs["pchain"] = params["pchain"]

    if "tloop" in params:
        kwargs["tloop"] = params["tloop"]

    if "ploop" in params:
        kwargs["ploop"] = params["ploop"]

    if "fixcm" in params:
        kwargs["fixcm"] = params["fixcm"]

    if "mask" in params:
        kwargs["mask"] = tuple(params["mask"])

    return kwargs


def build_protocol(
    integrator: str,
    steps: int,
    timestep_fs: float,
    integrator_parameters: dict[str, Any],
    *,
    temperature_K: float | None = None,
    pressure_GPa: float | None = None,
    initialization: dict[str, Any] | None = None,
    calculator: dict[str, Any] | None = None,
    output: dict[str, Any] | None = None,
    model_uuid: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable protocol dict from typed inputs."""
    entry = INTEGRATORS[integrator]
    if initialization is None:
        initialization = {
            "mode": "fresh",
            "initial_temperature_K": temperature_K if entry.requires_temperature else 0.0,
            "seed": 0,
            "remove_translation": True,
            "remove_rotation": False,
        }
    if calculator is None:
        calculator = {"device": "cpu", "default_dtype": "float64", "head": None}
    if output is None:
        output = {"trajectory_interval": 100, "statistics_interval": 100}

    protocol = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "integrator": integrator,
        "ensemble": entry.ensemble,
        "steps": steps,
        "timestep_fs": timestep_fs,
        "temperature_K": temperature_K,
        "pressure_GPa": pressure_GPa,
        "integrator_parameters": integrator_parameters,
        "initialization": initialization,
        "calculator": calculator,
        "output": output,
    }
    if model_uuid is not None:
        protocol["model_uuid"] = model_uuid
    return protocol

# ---------------------------------------------------------------------------
# Run-summary schema (shared between producer and parser)
# ---------------------------------------------------------------------------

SUMMARY_SCHEMA_VERSION: int = 1

# Canonical key sets for each status
_SUMMARY_COMMON_KEYS = frozenset({
    "schema_version", "status", "failure_kind", "message",
    "steps_requested", "steps_completed", "last_valid_trajectory_step",
    "trajectory_frames", "statistics_records",
})
_SUMMARY_OPTIONAL_KEYS = frozenset({
    "software_versions",
    "integrator", "ensemble", "seed",
    "continuation", "model_uuid", "model_hash",
    "protocol",
})
_SUMMARY_VALID_KEYS = _SUMMARY_COMMON_KEYS | _SUMMARY_OPTIONAL_KEYS

_VALID_STATUSES = frozenset({"completed", "failed"})
_VALID_FAILURE_KINDS = frozenset({
    "ERROR_MODEL_LOAD_FAILED",
    "ERROR_INTEGRATOR_SETUP_FAILED",
    "ERROR_DYNAMICS_FAILED",
    "ERROR_INVALID_PROTOCOL",
})

def validate_summary(summary: Any) -> str | None:
    """Validate a run-summary dict against the v1 schema.

    Returns an error string on failure, None on success.
    Used by both the runner (to verify its own output) and the parser
    (to validate retrieved summaries).
    """
    if not isinstance(summary, dict):
        return "summary is not a mapping"

    # Require every common key, then reject unknown keys.
    missing = _SUMMARY_COMMON_KEYS - set(summary.keys())
    if missing:
        return f"missing summary keys: {sorted(missing)}"

    extra = set(summary.keys()) - _SUMMARY_VALID_KEYS
    if extra:
        return f"unknown summary keys: {extra}"

    # schema_version: exactly int 1
    sv = summary["schema_version"]
    if type(sv) is not int or sv != SUMMARY_SCHEMA_VERSION:
        return "schema_version must be exactly integer 1"

    # status: must be a string
    status = summary["status"]
    if not isinstance(status, str):
        return "status must be a string"
    if status not in _VALID_STATUSES:
        return f"unknown status: {status!r}"

    # failure_kind + message: status-dependent
    fk = summary["failure_kind"]
    msg = summary["message"]

    if status == "failed":
        if not isinstance(fk, str):
            return "failure_kind must be a string for failed status"
        if fk not in _VALID_FAILURE_KINDS:
            return f"unknown failure_kind: {fk!r}"
        if not isinstance(msg, str):
            return "message must be a string for failed status"
    else:
        # completed
        if fk is not None:
            return "completed status must have failure_kind=None"
        if msg is not None:
            return "completed status must have message=None"

    # Required counters: non-negative integers
    _COUNTER_KEYS = (
        "steps_requested", "steps_completed", "last_valid_trajectory_step",
        "trajectory_frames", "statistics_records",
    )
    for key in _COUNTER_KEYS:
        val = summary[key]
        if type(val) is not int or val < 0:
            return f"{key} must be a non-negative integer"

    # Counter relationships
    if summary["steps_completed"] > summary["steps_requested"]:
        return "steps_completed > steps_requested"
    if summary["last_valid_trajectory_step"] > summary["steps_completed"]:
        return "last_valid_trajectory_step > steps_completed"

    if "software_versions" in summary:
        versions = summary["software_versions"]
        if not isinstance(versions, dict):
            return "software_versions must be a mapping"
        for key, value in versions.items():
            if not isinstance(key, str) or not isinstance(value, str):
                return "software_versions values must be strings"

    # Provenance fields (optional)
    if "integrator" in summary:
        if not isinstance(summary["integrator"], str):
            return "integrator must be a string"
    if "ensemble" in summary:
        if not isinstance(summary["ensemble"], str):
            return "ensemble must be a string"
    if "seed" in summary:
        val = summary["seed"]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return "seed must be a non-negative integer"
    if "model_hash" in summary:
        if not isinstance(summary["model_hash"], str):
            return "model_hash must be a string"
    if "model_uuid" in summary:
        if summary["model_uuid"] is not None and not isinstance(summary["model_uuid"], str):
            return "model_uuid must be a string or None"
    if "continuation" in summary:
        cont = summary["continuation"]
        if cont is not None:
            if not isinstance(cont, dict):
                return "continuation must be a dict or None"
            if "source" not in cont:
                return "continuation dict must have 'source' key"
    if "protocol" in summary:
        if not isinstance(summary["protocol"], dict):
            return "protocol must be a dict"
    return None


def build_summary(
    *,
    status: str,
    failure_kind: str | None = None,
    message: str | None = None,
    steps_requested: int = 0,
    steps_completed: int = 0,
    last_valid_trajectory_step: int = 0,
    trajectory_frames: int = 0,
    statistics_records: int = 0,
    software_versions: dict[str, str] | None = None,
    integrator: str | None = None,
    ensemble: str | None = None,
    seed: int | None = None,
    continuation: dict[str, Any] | None = None,
    model_uuid: str | None = None,
    model_hash: str | None = None,
    protocol: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a valid v1 run-summary dict.

    The returned dict passes ``validate_summary``.
    """
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "status": status,
        "failure_kind": failure_kind,
        "message": message,
        "steps_requested": steps_requested,
        "steps_completed": steps_completed,
        "last_valid_trajectory_step": last_valid_trajectory_step,
        "trajectory_frames": trajectory_frames,
        "statistics_records": statistics_records,
    }
    if software_versions is not None:
        summary["software_versions"] = software_versions
    if integrator is not None:
        summary["integrator"] = integrator
    if ensemble is not None:
        summary["ensemble"] = ensemble
    if seed is not None:
        summary["seed"] = seed
    if continuation is not None:
        summary["continuation"] = continuation
    if model_uuid is not None:
        summary["model_uuid"] = model_uuid
    if model_hash is not None:
        summary["model_hash"] = model_hash
    if protocol is not None:
        summary["protocol"] = protocol
    err = validate_summary(summary)
    if err is not None:
        raise ValueError(f"build_summary produced invalid summary: {err}")
    return summary
