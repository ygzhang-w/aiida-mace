"""Command-line construction for upstream MACE commands."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aiida_mace.enums import StringEnum, coerce_enum
from aiida_mace.registry import MACECommandSpec


def normalize_flag(name: str) -> str:
    """Convert a Pythonic parameter name to a MACE CLI flag.

    MACE's argparse uses underscores in flag names (``--train_file``),
    not hyphens. This function preserves underscores.
    """
    return "--" + name


def _stringify(value: Any) -> str:
    if isinstance(value, StringEnum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _serialize_flag(name: str, value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, bool):
        return [normalize_flag(name)] if value else []
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [normalize_flag(name), *[_stringify(item) for item in value]]
    return [normalize_flag(name), _stringify(value)]


def build_command(
    spec: MACECommandSpec,
    *,
    positional: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build an argv list for one MACE command spec."""
    positional = dict(positional or {})
    parameters = dict(parameters or {})

    missing_positionals = [name for name in spec.positional_args if name not in positional]
    if missing_positionals:
        raise ValueError(f"Missing positional arguments: {', '.join(missing_positionals)}")

    missing_flags = [name for name in spec.required_flags if name not in parameters]
    if missing_flags:
        raise ValueError(f"Missing required flags: {', '.join(missing_flags)}")

    allowed_positionals = set(spec.positional_args)
    unknown_positionals = sorted(set(positional) - allowed_positionals)
    if unknown_positionals:
        raise ValueError(f"Unknown positional arguments for {spec.name}: {', '.join(unknown_positionals)}")

    unknown_parameters = sorted(set(parameters) - spec.all_flags)
    if unknown_parameters:
        allowed = ", ".join(sorted(spec.all_flags))
        raise ValueError(f"Unknown parameter(s) for {spec.name}: {', '.join(unknown_parameters)}. Allowed parameters: {allowed}")

    argv = [spec.executable or spec.name]
    for name in spec.positional_args:
        argv.append(_stringify(positional[name]))

    for name, value in parameters.items():
        if name in spec.choices and value is not None:
            value = coerce_enum(spec.choices[name], value)
        argv.extend(_serialize_flag(name, value))

    return argv
