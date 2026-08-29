"""Helpers for reading declared MACE model metadata without loading weights."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Pre-submission gates inspect declared *module* class names stored by
# ``extract_metadata`` / TrainParser (e.g. ``ScaleShiftMACE`` for upstream
# ``model='MACE'`` training). These are compatible energy-descriptor models.
# The runner still requires ``calculator.model_type == "MACE"`` after load.
COMPATIBLE_DECLARED_ENERGY_MACE_TYPES: frozenset[str] = frozenset(
    {
        "MACE",
        "ScaleShiftMACE",
    }
)


def resolve_declared_model_type(model: Any) -> str | None:
    """Return the effective declared model type, or ``None`` if undeclared.

    Considers both the typed ``model.model_type`` attribute and an explicit
    ``model.mace_metadata["model_type"]`` entry (as set by
    :meth:`MaceModelData.from_local`). Only concrete string declarations are
    used so duck-typed test doubles without metadata stay compatible.

    :raises ValueError: when multiple explicit declarations disagree.
    """
    declarations: list[str] = []

    typed = getattr(model, "model_type", None)
    if isinstance(typed, str):
        declarations.append(typed)

    metadata = getattr(model, "mace_metadata", None)
    if isinstance(metadata, Mapping):
        meta_type = metadata.get("model_type")
        if isinstance(meta_type, str):
            declarations.append(meta_type)

    if not declarations:
        return None

    unique = set(declarations)
    if len(unique) > 1:
        raise ValueError("conflicting declared model_type values")
    return declarations[0]


def is_compatible_declared_energy_mace_type(declared: str | None) -> bool:
    """Return whether *declared* is an accepted energy-MACE class declaration."""
    if declared is None:
        return True
    return declared in COMPATIBLE_DECLARED_ENERGY_MACE_TYPES


def validate_declared_mace_model_type(
    model: Any, *, present_message: str
) -> str | None:
    """Reject incompatible or conflicting declared model types.

    Nodes with no declared type remain accepted. Consistent explicit energy-MACE
    class names (``MACE``, ``ScaleShiftMACE``) are accepted so package-trained
    models pass pre-submission gates. Dipole and other non-energy families are
    rejected with ``present_message`` to preserve each caller's wording.
    """
    try:
        declared = resolve_declared_model_type(model)
    except ValueError:
        return present_message
    if not is_compatible_declared_energy_mace_type(declared):
        return present_message
    return None
