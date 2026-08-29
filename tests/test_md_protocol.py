"""Tests for the MD integrator registry and protocol validation."""

from __future__ import annotations

from typing import Any

import pytest

from aiida_mace.md_protocol import (
    INTEGRATORS,
    PROTOCOL_SCHEMA_VERSION,
    IntegratorEntry,
    derive_ensemble,
    validate_protocol,
)


@pytest.mark.parametrize(
    "key,ensemble",
    [
        ("velocity_verlet", "nve"),
        ("langevin", "nvt"),
        ("andersen", "nvt"),
        ("bussi", "nvt"),
        ("nose_hoover_chain", "nvt"),
        ("isotropic_mtk", "npt"),
        ("mtk", "npt"),
        ("masked_mtk", "npt"),
    ],
)
def test_integrator_ensemble(key: str, ensemble: str) -> None:
    """Each integrator maps to the correct ensemble."""
    assert key in INTEGRATORS
    assert INTEGRATORS[key].ensemble == ensemble
    assert derive_ensemble(key) == ensemble


def test_protocol_schema_version() -> None:
    """Schema version is 1."""
    assert PROTOCOL_SCHEMA_VERSION == 1


def test_integrator_entry_fields() -> None:
    """Every entry has all required fields populated."""
    for key, entry in INTEGRATORS.items():
        assert isinstance(entry, IntegratorEntry)
        assert entry.key == key
        assert entry.ase_class_path.startswith("ase.md.")
        assert entry.ase_class_name
        assert entry.ensemble in ("nve", "nvt", "npt")
        assert isinstance(entry.required_params, set)
        assert isinstance(entry.optional_params, set)


def _base_protocol(integrator: str, **overrides) -> dict:
    """Build a minimal valid protocol for the given integrator."""
    entry = INTEGRATORS[integrator]
    protocol: dict[str, Any] = {
        "schema_version": 1,
        "integrator": integrator,
        "ensemble": entry.ensemble,
        "steps": 100,
        "timestep_fs": 1.0,
        "temperature_K": 300.0 if entry.requires_temperature else None,
        "pressure_GPa": 0.0 if entry.requires_pressure else None,
        "integrator_parameters": {},
        "initialization": {
            "mode": "fresh",
            "initial_temperature_K": 300.0,
            "seed": 0,
            "remove_translation": True,
            "remove_rotation": False,
        },
        "calculator": {
            "device": "cpu",
            "default_dtype": "float64",
            "head": None,
        },
        "output": {
            "trajectory_interval": 10,
            "statistics_interval": 10,
        },
    }
    if entry.requires_pressure:
        protocol["integrator_parameters"]["pdamp_fs"] = 100.0
    if "tdamp_fs" in entry.required_params:
        protocol["integrator_parameters"]["tdamp_fs"] = 100.0
    if "pdamp_fs" in entry.required_params:
        protocol["integrator_parameters"]["pdamp_fs"] = 100.0
    if "friction_per_fs" in entry.required_params:
        protocol["integrator_parameters"]["friction_per_fs"] = 0.01
    if "collision_probability" in entry.required_params:
        protocol["integrator_parameters"]["collision_probability"] = 0.1
    if "taut_fs" in entry.required_params:
        protocol["integrator_parameters"]["taut_fs"] = 100.0
    if "mask" in entry.required_params:
        protocol["integrator_parameters"]["mask"] = [True, True, True]
    protocol.update(overrides)
    return protocol


@pytest.mark.parametrize(
    "key",
    list(INTEGRATORS.keys()),
)
def test_validate_protocol_minimum_valid(key: str) -> None:
    """Minimum valid protocol for each integrator passes validation."""
    assert validate_protocol(_base_protocol(key)) is None


def test_validate_protocol_unknown_integrator() -> None:
    """Unknown integrator key is rejected."""
    protocol = _base_protocol("velocity_verlet")
    protocol["integrator"] = "nonsense"
    assert "Unknown integrator" in validate_protocol(protocol)


def test_validate_protocol_unknown_param() -> None:
    """Unknown integrator-specific parameter is rejected."""
    protocol = _base_protocol("velocity_verlet")
    protocol["integrator_parameters"]["bogus"] = 1
    msg = validate_protocol(protocol)
    assert msg is not None and "bogus" in msg


def test_validate_protocol_missing_required_param() -> None:
    """Missing required parameter is rejected."""
    protocol = _base_protocol("langevin")
    del protocol["integrator_parameters"]["friction_per_fs"]
    msg = validate_protocol(protocol)
    assert msg is not None and "friction_per_fs" in msg


def test_validate_protocol_temperature_forbidden_for_nve() -> None:
    """Temperature is forbidden for NVE."""
    protocol = _base_protocol("velocity_verlet")
    protocol["temperature_K"] = 300.0
    msg = validate_protocol(protocol)
    assert msg is not None and "temperature" in msg.lower()


def test_validate_protocol_pressure_required_for_npt() -> None:
    """Pressure is required for NPT."""
    protocol = _base_protocol("mtk")
    protocol["pressure_GPa"] = None
    msg = validate_protocol(protocol)
    assert msg is not None and "pressure" in msg.lower()

@pytest.mark.parametrize("bad_pressure", ["1.0", True, False, float("nan"), float("inf")])
def test_validate_protocol_pressure_nonnumeric(bad_pressure) -> None:
    """Non-numeric, bool, NaN, and inf pressure values are rejected."""
    protocol = _base_protocol("mtk")
    protocol["pressure_GPa"] = bad_pressure
    msg = validate_protocol(protocol)
    assert msg is not None and "finite number" in msg


def test_validate_protocol_pressure_forbidden_for_nve() -> None:
    """Pressure is forbidden for NVE."""
    protocol = _base_protocol("velocity_verlet")
    protocol["pressure_GPa"] = 0.0
    msg = validate_protocol(protocol)
    assert msg is not None and "pressure" in msg.lower()


def test_validate_protocol_nonpositive_steps() -> None:
    """Non-positive steps is rejected."""
    protocol = _base_protocol("velocity_verlet", steps=0)
    assert "steps" in validate_protocol(protocol)


def test_validate_protocol_nonpositive_timestep() -> None:
    """Non-positive timestep is rejected."""
    protocol = _base_protocol("velocity_verlet", timestep_fs=0.0)
    assert "timestep" in validate_protocol(protocol)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), True, False])
def test_validate_protocol_timestep_nonfinite(bad_val) -> None:
    """Non-finite and bool timestep values are rejected."""
    protocol = _base_protocol("velocity_verlet", timestep_fs=bad_val)
    msg = validate_protocol(protocol)
    assert msg is not None and "timestep" in msg.lower()


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), True, False])
def test_validate_protocol_temperature_nonfinite(bad_val) -> None:
    """Non-finite and bool temperature values are rejected."""
    protocol = _base_protocol("langevin", temperature_K=bad_val)
    msg = validate_protocol(protocol)
    assert msg is not None and "temperature" in msg.lower()


def test_validate_protocol_collision_probability_range() -> None:
    """Collision probability outside (0, 1] is rejected."""
    protocol = _base_protocol("andersen")
    protocol["integrator_parameters"]["collision_probability"] = 0.0
    assert "collision_probability" in validate_protocol(protocol)

    protocol["integrator_parameters"]["collision_probability"] = 1.5
    assert "collision_probability" in validate_protocol(protocol)


def test_validate_protocol_mask_must_be_three_bools() -> None:
    """Mask must be exactly three Booleans."""
    protocol = _base_protocol("masked_mtk")
    protocol["integrator_parameters"]["mask"] = [True, False]
    assert "mask" in validate_protocol(protocol)


def test_validate_protocol_mask_all_false() -> None:
    """Mask with no enabled axis is rejected."""
    protocol = _base_protocol("masked_mtk")
    protocol["integrator_parameters"]["mask"] = [False, False, False]
    msg = validate_protocol(protocol)
    assert msg is not None and "mask" in msg.lower()


def test_validate_protocol_nonpositive_damping() -> None:
    """Non-positive damping time is rejected."""
    protocol = _base_protocol("nose_hoover_chain")
    protocol["integrator_parameters"]["tdamp_fs"] = 0.0
    assert "tdamp_fs" in validate_protocol(protocol)


def test_validate_protocol_nonpositive_interval() -> None:
    """Non-positive trajectory interval is rejected."""
    protocol = _base_protocol("velocity_verlet")
    protocol["output"]["trajectory_interval"] = 0
    assert "trajectory_interval" in validate_protocol(protocol)

import inspect

import numpy as np

from ase.md import VelocityVerlet, Langevin, NoseHooverChainNVT, MTKNPT
from aiida_mace.md_protocol import (
    build_dynamics_kwargs,
    get_dynamics_class,
)


def test_get_dynamics_class() -> None:
    """get_dynamics_class returns the correct ASE class."""
    assert get_dynamics_class("velocity_verlet") is VelocityVerlet
    assert get_dynamics_class("langevin") is Langevin
    assert get_dynamics_class("nose_hoover_chain") is NoseHooverChainNVT
    assert get_dynamics_class("mtk") is MTKNPT


def test_build_dynamics_kwargs_velocity_verlet() -> None:
    """VelocityVerlet needs only timestep."""
    protocol = _base_protocol("velocity_verlet")
    kwargs = build_dynamics_kwargs("velocity_verlet", protocol)
    assert "timestep" in kwargs
    assert kwargs["timestep"] == pytest.approx(1.0 * 0.09822694788464063)  # 1 fs in ASE time units


def test_build_dynamics_kwargs_langevin() -> None:
    """Langevin maps friction_per_fs to ASE friction and temperature_K."""
    protocol = _base_protocol("langevin")
    kwargs = build_dynamics_kwargs("langevin", protocol)
    assert kwargs["temperature_K"] == 300.0
    assert kwargs["friction"] == pytest.approx(0.01 / 0.09822694788464063)  # per fs -> per ASE time


def test_build_dynamics_kwargs_nhc() -> None:
    """NoseHooverChainNVT maps tdamp_fs and applies defaults."""
    protocol = _base_protocol("nose_hoover_chain")
    kwargs = build_dynamics_kwargs("nose_hoover_chain", protocol)
    assert kwargs["temperature_K"] == 300.0
    assert kwargs["tdamp"] == pytest.approx(100.0 * 0.09822694788464063)
    assert kwargs["tchain"] == 3
    assert kwargs["tloop"] == 1


def test_build_dynamics_kwargs_mtk() -> None:
    """MTKNPT maps pressure_GPa to eV/Angstrom^3."""
    protocol = _base_protocol("mtk")
    protocol["pressure_GPa"] = 1.0
    kwargs = build_dynamics_kwargs("mtk", protocol)
    assert kwargs["temperature_K"] == 300.0
    assert kwargs["tdamp"] == pytest.approx(100.0 * 0.09822694788464063)
    assert kwargs["pdamp"] == pytest.approx(100.0 * 0.09822694788464063)
    # 1 GPa = 1e9 Pa = 1e9 * 1e-30 eV / 1e-20 m^3 = 0.01 eV/A^3
    assert kwargs["pressure_au"] == pytest.approx(1.0 / 160.21766208)
    assert kwargs["tchain"] == 3
    assert kwargs["pchain"] == 3


def test_build_dynamics_kwargs_masked_mtk() -> None:
    """MaskedMTKNPT passes mask as tuple."""
    protocol = _base_protocol("masked_mtk")
    protocol["integrator_parameters"]["mask"] = [True, False, True]
    kwargs = build_dynamics_kwargs("masked_mtk", protocol)
    assert kwargs["mask"] == (True, False, True)


def _collect_ase_params(cls: type) -> set[str]:
    """Collect accepted parameters from cls and its parent chain.

    Only traverse to a parent class when the child's ``__init__`` signature
    contains a variadic keyword parameter (``**kwargs``).  If a class stops
    forwarding kwargs to its parent, the walk stops there so the drift test
    detects the boundary.
    """
    params: set[str] = set()
    for klass in cls.__mro__:
        init = getattr(klass, "__init__", None)
        if init is None:
            continue
        sig = inspect.signature(init)
        params |= set(sig.parameters) - {"self", "atoms", "timestep", "kwargs"}
        # Stop if we hit object.__init__
        if klass is object:
            break
        # Only continue to parent if this class forwards **kwargs
        has_var_keyword = any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        if not has_var_keyword:
            break
    return params


@pytest.mark.parametrize("key", list(INTEGRATORS.keys()))
def test_ase_constructor_drift(key: str) -> None:
    """Registry parameter names must match ASE constructor signatures."""
    entry = INTEGRATORS[key]
    cls = get_dynamics_class(key)
    ase_params = _collect_ase_params(cls)

    # Map our public param names to expected ASE param names
    public_to_ase = {
        "friction_per_fs": "friction",
        "collision_probability": "andersen_prob",
        "taut_fs": "taut",
        "tdamp_fs": "tdamp",
        "pdamp_fs": "pdamp",
        "tchain": "tchain",
        "pchain": "pchain",
        "tloop": "tloop",
        "ploop": "ploop",
        "fixcm": "fixcm",
        "mask": "mask",
    }

    # Every mapped ASE param must still exist in the constructor
    for public_name in entry.required_params | entry.optional_params:
        ase_name = public_to_ase.get(public_name, public_name)
        assert ase_name in ase_params, (
            f"ASE {entry.ase_class_name} no longer accepts parameter '{ase_name}' "
            f"(mapped from registry key '{public_name}')"
        )


# ---------------------------------------------------------------------------
# Finding 7: Strict protocol numeric validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5])
def test_validate_protocol_tchain_must_be_positive_int(bad_val) -> None:
    """tchain must be a positive integer (not bool, not float, not zero/negative)."""
    protocol = _base_protocol("nose_hoover_chain")
    protocol["integrator_parameters"]["tchain"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "tchain" in msg


@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5])
def test_validate_protocol_pchain_must_be_positive_int(bad_val) -> None:
    """pchain must be a positive integer."""
    protocol = _base_protocol("mtk")
    protocol["integrator_parameters"]["pchain"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "pchain" in msg


@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5])
def test_validate_protocol_tloop_must_be_positive_int(bad_val) -> None:
    """tloop must be a positive integer."""
    protocol = _base_protocol("nose_hoover_chain")
    protocol["integrator_parameters"]["tloop"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "tloop" in msg


@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5])
def test_validate_protocol_ploop_must_be_positive_int(bad_val) -> None:
    """ploop must be a positive integer."""
    protocol = _base_protocol("mtk")
    protocol["integrator_parameters"]["ploop"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "ploop" in msg


@pytest.mark.parametrize("bad_val", [True, False, 0.0, -0.5, float("nan"), float("inf")])
def test_validate_protocol_collision_probability_finite(bad_val) -> None:
    """collision_probability must be finite float in (0, 1]."""
    protocol = _base_protocol("andersen")
    protocol["integrator_parameters"]["collision_probability"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "collision_probability" in msg


@pytest.mark.parametrize("bad_val", [True, False, 0.0, -0.1, float("nan"), float("inf")])
def test_validate_protocol_friction_per_fs_positive_finite(bad_val) -> None:
    """friction_per_fs must be positive finite."""
    protocol = _base_protocol("langevin")
    protocol["integrator_parameters"]["friction_per_fs"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "friction_per_fs" in msg


@pytest.mark.parametrize("bad_val", [True, False, 0.0, -1.0, float("nan"), float("inf")])
def test_validate_protocol_taut_fs_positive_finite(bad_val) -> None:
    """taut_fs must be positive finite."""
    protocol = _base_protocol("bussi")
    protocol["integrator_parameters"]["taut_fs"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "taut_fs" in msg


@pytest.mark.parametrize("bad_val", [True, False, 0.0, -1.0, float("nan"), float("inf")])
def test_validate_protocol_tdamp_fs_positive_finite(bad_val) -> None:
    """tdamp_fs must be positive finite."""
    protocol = _base_protocol("nose_hoover_chain")
    protocol["integrator_parameters"]["tdamp_fs"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "tdamp_fs" in msg


@pytest.mark.parametrize("bad_val", [True, False, -1, 1.5])
def test_validate_protocol_seed_nonnegative_int(bad_val) -> None:
    """seed must be a non-negative integer (not bool, not float, not negative)."""
    protocol = _base_protocol("velocity_verlet")
    protocol["initialization"]["seed"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "seed" in msg


@pytest.mark.parametrize("bad_val", [True, False, -1.0, float("nan"), float("inf")])
def test_validate_protocol_initial_temperature_nonnegative_finite(bad_val) -> None:
    """initial_temperature_K must be non-negative finite."""
    protocol = _base_protocol("velocity_verlet")
    protocol["initialization"]["initial_temperature_K"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "initial_temperature" in msg


def test_validate_protocol_valid_chain_loop_values() -> None:
    """Positive integer chain/loop values pass validation."""
    protocol = _base_protocol("mtk")
    protocol["integrator_parameters"]["tchain"] = 5
    protocol["integrator_parameters"]["pchain"] = 3
    protocol["integrator_parameters"]["tloop"] = 2
    protocol["integrator_parameters"]["ploop"] = 1
    assert validate_protocol(protocol) is None


def test_validate_protocol_valid_seed_zero() -> None:
    """Seed 0 (valid non-negative integer) passes validation."""
    protocol = _base_protocol("velocity_verlet")
    protocol["initialization"]["seed"] = 0
    assert validate_protocol(protocol) is None


@pytest.mark.parametrize("bad_val", ["true", "false", 1, 0, "yes"])
def test_validate_protocol_fixcm_must_be_bool(bad_val) -> None:
    """fixcm must be a boolean, not string or int."""
    protocol = _base_protocol("langevin")
    protocol["integrator_parameters"]["fixcm"] = bad_val
    msg = validate_protocol(protocol)
    assert msg is not None and "fixcm" in msg


# ---------------------------------------------------------------------------
# Finding 3: Summary provenance fields
# ---------------------------------------------------------------------------

from aiida_mace.md_protocol import build_summary, validate_summary


def test_build_summary_with_provenance() -> None:
    """build_summary accepts optional provenance fields."""
    summary = build_summary(
        status="completed",
        integrator="langevin",
        ensemble="nvt",
        seed=42,
        model_hash="abc123",
    )
    assert summary["integrator"] == "langevin"
    assert summary["ensemble"] == "nvt"
    assert summary["seed"] == 42
    assert summary["model_hash"] == "abc123"
    assert validate_summary(summary) is None


def test_build_summary_without_provenance() -> None:
    """build_summary works without provenance fields (backward compat)."""
    summary = build_summary(status="completed")
    assert "integrator" not in summary
    assert "model_hash" not in summary
    assert validate_summary(summary) is None


def test_validate_summary_accepts_provenance() -> None:
    """validate_summary accepts valid provenance fields."""
    summary = build_summary(status="completed")
    summary["integrator"] = "langevin"
    summary["ensemble"] = "nvt"
    summary["seed"] = 42
    summary["model_hash"] = "sha256:abc123"
    assert validate_summary(summary) is None


def test_validate_summary_rejects_bad_integrator_type() -> None:
    """validate_summary rejects non-string integrator."""
    summary = build_summary(status="completed")
    summary["integrator"] = 123
    assert validate_summary(summary) is not None


def test_validate_summary_rejects_bad_seed_type() -> None:
    """validate_summary rejects non-integer seed."""
    summary = build_summary(status="completed")
    summary["seed"] = "42"
    assert validate_summary(summary) is not None


def test_validate_summary_rejects_bad_model_hash_type() -> None:
    """validate_summary rejects non-string model_hash."""
    summary = build_summary(status="completed")
    summary["model_hash"] = 123
    assert validate_summary(summary) is not None


def test_validate_summary_accepts_continuation_none() -> None:
    """validate_summary accepts continuation=None."""
    summary = build_summary(status="completed")
    summary["continuation"] = None
    assert validate_summary(summary) is None


def test_validate_summary_accepts_continuation_dict() -> None:
    """validate_summary accepts continuation dict with source and index."""
    summary = build_summary(status="completed")
    summary["continuation"] = {"source": "uuid-string", "index": -1}
    assert validate_summary(summary) is None


def test_validate_summary_rejects_bad_continuation_type() -> None:
    """validate_summary rejects non-dict/non-None continuation."""
    summary = build_summary(status="completed")
    summary["continuation"] = "bad"
    assert validate_summary(summary) is not None


def test_validate_summary_rejects_unknown_provenance_key() -> None:
    """validate_summary rejects unknown keys in summary."""
    summary = build_summary(status="completed")
    summary["bogus_key"] = "value"
    assert validate_summary(summary) is not None


# ---------------------------------------------------------------------------
# Finding 14: Effective protocol in summary
# ---------------------------------------------------------------------------

def test_build_summary_with_protocol() -> None:
    """build_summary accepts optional protocol dict."""
    proto = {"timestep_fs": 1.0, "temperature_K": 300.0}
    summary = build_summary(status="completed", protocol=proto)
    assert summary.get("protocol") == proto
    assert validate_summary(summary) is None


def test_validate_summary_rejects_bad_protocol_type() -> None:
    """validate_summary rejects non-dict protocol."""
    from aiida_mace.md_protocol import _SUMMARY_COMMON_KEYS
    summary = {k: 0 for k in _SUMMARY_COMMON_KEYS}
    summary["schema_version"] = 1
    summary["status"] = "completed"
    summary["failure_kind"] = None
    summary["message"] = None
    summary["protocol"] = "not a dict"
    assert validate_summary(summary) is not None