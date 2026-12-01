"""Tests for the relax protocol schema and defaults."""

from __future__ import annotations

import pytest

from aiida_mace.relax_protocol import (
    DEFAULT_CELL_FILTER,
    DEFAULT_FMAX,
    DEFAULT_MAX_STEPS,
    DEFAULT_OPTIMIZER,
    DEFAULT_OPTIMIZER_KWARGS,
    PROTOCOL_SCHEMA_VERSION,
    build_cell_filter_kwargs,
    build_protocol,
    build_summary,
    clean_optimizer_kwargs,
    validate_protocol,
    validate_summary,
)


def test_protocol_defaults() -> None:
    protocol = build_protocol()
    assert protocol["schema_version"] == PROTOCOL_SCHEMA_VERSION
    assert protocol["cell_filter"] == DEFAULT_CELL_FILTER == "frechet"
    assert protocol["optimizer"] == DEFAULT_OPTIMIZER == "lbfgs"
    assert protocol["optimizer_kwargs"] == DEFAULT_OPTIMIZER_KWARGS
    assert DEFAULT_OPTIMIZER_KWARGS == {
        "maxstep": 0.04,
        "memory": 100,
        "damping": 1.0,
        "alpha": 70.0,
        "use_line_search": False,
    }
    assert protocol["fmax"] == DEFAULT_FMAX == 0.01
    assert protocol["max_steps"] == DEFAULT_MAX_STEPS == 500
    assert protocol["positions"] is True
    assert protocol["cell_lengths"] is True
    assert protocol["cell_shape"] is True
    assert protocol["hydrostatic_strain"] is False
    assert protocol["constant_volume"] is False
    assert protocol["scalar_pressure"] == 0.0
    assert protocol["calculator"]["default_dtype"] == "float64"
    assert validate_protocol(protocol) is None
    assert build_cell_filter_kwargs(protocol) == {
        "hydrostatic_strain": False,
        "constant_volume": False,
        "scalar_pressure": 0.0,
    }


def test_protocol_identity_via_public_ports() -> None:
    protocol = build_protocol(
        cell_filter="frechet",
        optimizer="lbfgs",
        optimizer_kwargs=dict(DEFAULT_OPTIMIZER_KWARGS),
        fmax=0.01,
        max_steps=500,
        hydrostatic_strain=False,
        constant_volume=False,
        scalar_pressure=0.0,
        calculator={"device": "cuda", "default_dtype": "float64", "head": None},
    )
    assert validate_protocol(protocol) is None
    assert protocol["cell_filter"] == "frechet"
    assert protocol["optimizer"] == "lbfgs"
    assert protocol["optimizer_kwargs"]["maxstep"] == 0.04
    assert protocol["optimizer_kwargs"]["memory"] == 100
    assert protocol["optimizer_kwargs"]["damping"] == 1.0
    assert protocol["optimizer_kwargs"]["alpha"] == 70.0
    assert protocol["optimizer_kwargs"]["use_line_search"] is False
    assert protocol["fmax"] == 0.01
    assert protocol["calculator"]["device"] == "cuda"
    assert protocol["calculator"]["default_dtype"] == "float64"


def test_validate_protocol_rejects_forbidden_kwargs() -> None:
    protocol = build_protocol(optimizer_kwargs={"logfile": "relax.log"})
    assert "optimizer_kwargs" in (validate_protocol(protocol) or "")
    with pytest.raises(ValueError, match="optimizer_kwargs"):
        clean_optimizer_kwargs({"trajectory": "path.traj"})


def test_validate_protocol_rejects_unknown_filter_and_optimizer() -> None:
    protocol = build_protocol()
    protocol["cell_filter"] = "exp"
    assert "cell_filter" in (validate_protocol(protocol) or "")
    protocol = build_protocol()
    protocol["optimizer"] = "fire"
    assert "optimizer" in (validate_protocol(protocol) or "")


def test_validate_protocol_rejects_nothing_to_relax() -> None:
    protocol = build_protocol(
        positions=False,
        cell_lengths=False,
        cell_shape=False,
    )
    assert "at least one" in (validate_protocol(protocol) or "")


def test_validate_protocol_rejects_cell_flags_without_cell() -> None:
    protocol = build_protocol(
        cell_lengths=False,
        cell_shape=False,
        hydrostatic_strain=True,
    )
    assert "hydrostatic_strain" in (validate_protocol(protocol) or "")
    protocol = build_protocol(
        cell_lengths=False,
        cell_shape=False,
        scalar_pressure=0.1,
    )
    assert "scalar_pressure" in (validate_protocol(protocol) or "")


def test_cell_lengths_only_sets_voigt_mask() -> None:
    protocol = build_protocol(cell_lengths=True, cell_shape=False)
    assert validate_protocol(protocol) is None
    assert build_cell_filter_kwargs(protocol)["mask"] == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]


def test_build_summary_completed_and_not_converged() -> None:
    completed = build_summary(
        status="completed",
        converged=True,
        n_steps=12,
        steps_requested=500,
        energy=-10.0,
        max_force=0.005,
        stress=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        selected_head="matpes_r2scan",
        r_max=6.0,
    )
    assert validate_summary(completed) is None
    failed = build_summary(
        status="failed",
        failure_kind="ERROR_RELAX_NOT_CONVERGED",
        message="still above fmax",
        converged=False,
        n_steps=500,
        steps_requested=500,
        energy=-9.5,
        max_force=0.2,
        stress=None,
    )
    assert validate_summary(failed) is None
