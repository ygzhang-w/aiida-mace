from __future__ import annotations

import pytest

from aiida_mace.enums import (
    CommandFamily,
    Device,
    DType,
    FoundationFamily,
    ModelType,
    StringEnum,
    SubselectType,
    coerce_enum,
)


def test_string_enum_behaves_like_string() -> None:
    assert issubclass(Device, StringEnum)
    assert Device.CUDA == "cuda"
    assert str(Device.CUDA) == "cuda"


def test_coerce_enum_accepts_enum_instance() -> None:
    assert coerce_enum(Device, Device.CPU) is Device.CPU


def test_coerce_enum_accepts_string_value() -> None:
    assert coerce_enum(Device, "cuda") is Device.CUDA


def test_coerce_enum_reports_allowed_values() -> None:
    with pytest.raises(ValueError, match="Allowed values: cpu, cuda, mps, xpu"):
        coerce_enum(Device, "gpu")


def test_core_choice_values_match_mace_cli_spellings() -> None:
    assert ModelType.SCALE_SHIFT_MACE.value == "ScaleShiftMACE"
    assert DType.FLOAT64.value == "float64"
    assert SubselectType.FPS.value == "fps"
    assert CommandFamily.TRAINING.value == "training"


def test_foundation_family_covers_all_spec_families() -> None:
    """FoundationFamily must expose every family listed in the approved spec."""
    expected = {
        "mace_mp",
        "mace_mpa",
        "mace_omat",
        "mace_matpes",
        "mace_mh",
        "mace_off",
        "mace_polar",
        "mace_omol",
    }
    actual = {member.value for member in FoundationFamily}
    assert actual == expected, (
        f"Missing: {expected - actual}, Extra: {actual - expected}"
    )
    assert len(FoundationFamily) == 8

