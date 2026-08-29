"""Tests for the foundation model registry — Task 1 TDD contracts."""
from __future__ import annotations

import dataclasses

import pytest

from aiida_mace.enums import FoundationFamily
from aiida_mace.foundations import (
    FOUNDATION_MODEL_SPECS,
    FoundationModelSpec,
    get_foundation_model_spec,
    list_foundation_model_specs,
    requires_license_acceptance,
)


# ---------------------------------------------------------------------------
# Complete expected registry: (family, key, URL, license, requires_license_acceptance)
# URLs sourced verbatim from upstream mace/calculators/foundations_models.py
# ---------------------------------------------------------------------------
EXPECTED_SPECS: list[tuple[FoundationFamily, str, str, str, bool]] = [
    # --- MACE-MP (MIT) ---
    (FoundationFamily.MACE_MP, "small", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model", "MIT", False),
    (FoundationFamily.MACE_MP, "medium", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model", "MIT", False),
    (FoundationFamily.MACE_MP, "large", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/MACE_MPtrj_2022.9.model", "MIT", False),
    (FoundationFamily.MACE_MP, "small-0b", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b/mace_agnesi_small.model", "MIT", False),
    (FoundationFamily.MACE_MP, "medium-0b", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b/mace_agnesi_medium.model", "MIT", False),
    (FoundationFamily.MACE_MP, "small-0b2", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b2/mace-small-density-agnesi-stress.model", "MIT", False),
    (FoundationFamily.MACE_MP, "medium-0b2", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b2/mace-medium-density-agnesi-stress.model", "MIT", False),
    (FoundationFamily.MACE_MP, "large-0b2", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b2/mace-large-density-agnesi-stress.model", "MIT", False),
    (FoundationFamily.MACE_MP, "medium-0b3", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b3/mace-mp-0b3-medium.model", "MIT", False),
    # --- MACE-MPA (MIT) ---
    (FoundationFamily.MACE_MPA, "medium-mpa-0", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model", "MIT", False),
    # --- MACE-OMAT (ASL) ---
    (FoundationFamily.MACE_OMAT, "small-omat-0", "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-small.model", "ASL", True),
    (FoundationFamily.MACE_OMAT, "medium-omat-0", "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-medium.model", "ASL", True),
    # --- MACE-MATPES (ASL) ---
    (FoundationFamily.MACE_MATPES, "mace-matpes-pbe-0", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-pbe-omat-ft.model", "ASL", True),
    (FoundationFamily.MACE_MATPES, "mace-matpes-r2scan-0", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-r2scan-omat-ft.model", "ASL", True),
    # --- MACE-MH (ASL) ---
    (FoundationFamily.MACE_MH, "mh-0", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-0.model", "ASL", True),
    (FoundationFamily.MACE_MH, "mh-1", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model", "ASL", True),
    # --- MACE-OFF (ASL) ---
    (FoundationFamily.MACE_OFF, "small", "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_small.model", "ASL", True),
    (FoundationFamily.MACE_OFF, "medium", "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_medium.model", "ASL", True),
    (FoundationFamily.MACE_OFF, "large", "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_large.model", "ASL", True),
    # --- MACE-Polar (review-required) ---
    (FoundationFamily.MACE_POLAR, "polar-1-s", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-S.model", "review-required", True),
    (FoundationFamily.MACE_POLAR, "polar-1-m", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-M.model", "review-required", True),
    (FoundationFamily.MACE_POLAR, "polar-1-l", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-L.model", "review-required", True),
    # --- MACE-OMOL (ASL) ---
    (FoundationFamily.MACE_OMOL, "extra_large", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_omol_0/MACE-omol-0-extra-large-1024.model", "ASL", True),
]

# Row IDs for readable pytest output (family/key)
_EXPECTED_IDS = [f"{f.value}/{k}" for f, k, *_ in EXPECTED_SPECS]


# ---------------------------------------------------------------------------
# Table-driven: every expected row must exist with exact field values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "family, key, url, license_name, requires_acceptance",
    EXPECTED_SPECS,
    ids=_EXPECTED_IDS,
)
def test_registry_row(
    family: FoundationFamily,
    key: str,
    url: str,
    license_name: str,
    requires_acceptance: bool,
) -> None:
    """Each expected (family, key) pair must resolve to a spec with the exact
    upstream URL, license string, and license-acceptance flag."""
    spec = get_foundation_model_spec(family, key)
    assert spec.family is family
    assert spec.key == key
    assert spec.url == url
    assert spec.license == license_name
    assert spec.requires_license_acceptance is requires_acceptance


# ---------------------------------------------------------------------------
# Structural integrity: coverage, uniqueness, count
# ---------------------------------------------------------------------------
def test_registry_covers_every_foundation_family() -> None:
    """Every FoundationFamily enum member must have at least one spec,
    there must be exactly 23 specs, and (family, key) pairs must be unique."""
    specs = list_foundation_model_specs()
    assert {spec.family for spec in specs} == set(FoundationFamily)
    assert len(specs) == 23
    assert len({(spec.family, spec.key) for spec in specs}) == len(specs)


# ---------------------------------------------------------------------------
# Immutability: frozen dataclass must reject field assignment
# ---------------------------------------------------------------------------
def test_foundation_model_spec_is_frozen() -> None:
    """Assigning to any field of a FoundationModelSpec must raise
    FrozenInstanceError, ensuring the registry is immutable at runtime."""
    spec = get_foundation_model_spec("mace_mp", "small")
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.key = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Diagnostic: family-scoped duplicate key coverage
# ---------------------------------------------------------------------------
def test_family_scopes_overlapping_model_keys() -> None:
    """The same key string (e.g. 'small') must resolve to distinct specs
    per family, with different download URLs."""
    mp = get_foundation_model_spec("mace_mp", "small")
    off = get_foundation_model_spec("mace_off", "small")
    assert mp.family is FoundationFamily.MACE_MP
    assert off.family is FoundationFamily.MACE_OFF
    assert mp.url != off.url


# ---------------------------------------------------------------------------
# Diagnostic: license policy
# ---------------------------------------------------------------------------
def test_license_policy_distinguishes_mit_asl_and_polar() -> None:
    """MIT models require no acceptance, ASL models require acceptance,
    and Polar models use a 'review-required' license that also requires acceptance."""
    assert not requires_license_acceptance(
        get_foundation_model_spec("mace_mpa", "medium-mpa-0")
    )
    assert requires_license_acceptance(
        get_foundation_model_spec("mace_omat", "medium-omat-0")
    )
    polar = get_foundation_model_spec("mace_polar", "polar-1-s")
    assert polar.license == "review-required"
    assert requires_license_acceptance(polar)


# ---------------------------------------------------------------------------
# Diagnostic: KeyError includes available choices
# ---------------------------------------------------------------------------
def test_unknown_key_lists_available_choices() -> None:
    """A missing key must raise KeyError whose message contains at least one
    valid key for that family, so the caller can self-diagnose."""
    with pytest.raises(KeyError, match="medium-mpa-0"):
        get_foundation_model_spec("mace_mpa", "missing")
