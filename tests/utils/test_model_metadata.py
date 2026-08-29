"""Tests for extract_metadata — no real torch models, only mock objects."""

from __future__ import annotations

from typing import Any


from types import SimpleNamespace

def _make_mock_model(
    *,
    class_name: str = "ScaleShiftMACE",
    r_max: Any = 5.0,
    atomic_numbers: Any = (8, 1),
    heads: Any | None = None,
    num_interactions: Any | None = None,
):
    """Build a minimal object that behaves like a MACE model."""
    attrs: dict[str, Any] = {
        "r_max": r_max,
        "atomic_numbers": atomic_numbers,
    }
    if heads is not None:
        attrs["heads"] = heads
    if num_interactions is not None:
        attrs["num_interactions"] = num_interactions

    def _parameters(self):
        return iter([SimpleNamespace(dtype="torch.float32")])

    attrs["parameters"] = _parameters
    cls = type(class_name, (), attrs)
    return cls()


def test_extract_metadata_full_model() -> None:
    """Model with all optional attributes → complete dict."""
    from aiida_mace.utils.extract_metadata import extract_metadata

    model = _make_mock_model(
        class_name="ScaleShiftMACE",
        r_max=6.0,
        atomic_numbers=[6, 8, 1],
        heads=["pt_head", "default"],
        num_interactions=3,
    )
    result = extract_metadata(model)

    assert result["model_type"] == "ScaleShiftMACE"
    assert result["r_max"] == 6.0
    assert result["atomic_numbers"] == [6, 8, 1]
    assert result["species"] == ["C", "O", "H"]
    assert result["heads"] == ["pt_head", "default"]
    assert result["num_interactions"] == 3
    assert result["dtype"] == "float32"


def test_extract_metadata_defaults_missing_optionals() -> None:
    """Model without heads/num_interactions → None defaults."""
    from aiida_mace.utils.extract_metadata import extract_metadata

    model = _make_mock_model(
        class_name="MACE",
        r_max=5.0,
        atomic_numbers=(8, 1),
    )
    result = extract_metadata(model)

    assert result["model_type"] == "MACE"
    assert result["r_max"] == 5.0
    assert result["heads"] is None
    assert result["num_interactions"] is None
    assert result["species"] == ["O", "H"]



def test_resolve_declared_model_type_sources() -> None:
    from types import SimpleNamespace

    from aiida_mace.utils.model_metadata import (
        resolve_declared_model_type,
        validate_declared_mace_model_type,
    )

    assert resolve_declared_model_type(SimpleNamespace()) is None
    assert (
        resolve_declared_model_type(
            SimpleNamespace(mace_metadata={"model_type": "DipoleMACE"})
        )
        == "DipoleMACE"
    )
    assert (
        resolve_declared_model_type(
            SimpleNamespace(model_type="MACE", mace_metadata={"model_type": "MACE"})
        )
        == "MACE"
    )
    try:
        resolve_declared_model_type(
            SimpleNamespace(
                model_type="MACE", mace_metadata={"model_type": "DipoleMACE"}
            )
        )
    except ValueError as exc:
        assert "conflicting" in str(exc)
    else:
        raise AssertionError("expected conflicting declared model_type")

    message = "model.model_type must be MACE"
    assert (
        validate_declared_mace_model_type(SimpleNamespace(), present_message=message)
        is None
    )
    assert (
        validate_declared_mace_model_type(
            SimpleNamespace(mace_metadata={"model_type": "MACE"}),
            present_message=message,
        )
        is None
    )
    assert (
        validate_declared_mace_model_type(
            SimpleNamespace(mace_metadata={"model_type": "DipoleMACE"}),
            present_message=message,
        )
        == message
    )
    assert (
        validate_declared_mace_model_type(
            SimpleNamespace(
                model_type="MACE", mace_metadata={"model_type": "DipoleMACE"}
            ),
            present_message=message,
        )
        == message
    )


def test_validate_accepts_package_trained_scaleshift_metadata() -> None:
    """TrainParser stores extract_metadata class names such as ScaleShiftMACE.

    Upstream ``model='MACE'`` builds ``modules.ScaleShiftMACE``; staged
    ``extract_metadata`` records that class name and TrainParser promotes it
    via ``update_metadata``. Pre-submission gates must accept that package
    energy-MACE metadata while still rejecting DipoleMACE.
    """
    from types import SimpleNamespace

    from aiida_mace.utils.model_metadata import validate_declared_mace_model_type

    message = "model.model_type must be MACE"
    package_model = SimpleNamespace(
        model_type="ScaleShiftMACE",
        mace_metadata={"model_type": "ScaleShiftMACE"},
    )
    assert (
        validate_declared_mace_model_type(package_model, present_message=message)
        is None
    )
    assert (
        validate_declared_mace_model_type(
            SimpleNamespace(mace_metadata={"model_type": "ScaleShiftMACE"}),
            present_message=message,
        )
        is None
    )
    assert (
        validate_declared_mace_model_type(
            SimpleNamespace(model_type="MACE"),
            present_message=message,
        )
        is None
    )
    assert (
        validate_declared_mace_model_type(
            SimpleNamespace(mace_metadata={"model_type": "DipoleMACE"}),
            present_message=message,
        )
        == message
    )
    assert (
        validate_declared_mace_model_type(
            SimpleNamespace(mace_metadata={"model_type": "AtomicDipolesMACE"}),
            present_message=message,
        )
        == message
    )