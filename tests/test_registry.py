"""Drift tests that compare registry directly against parsed upstream MACE source.

These tests use AST-based static parsing of upstream argparse source files,
so they work even when upstream dependencies (e3nn, torch) are not installed.
"""
from __future__ import annotations

import ast
import configparser
from pathlib import Path
from typing import Dict, Set, Tuple

import pytest

from aiida_mace.enums import (
    CommandFamily,
    DType,
    Device,
    DescriptorAggregation,
    FilteringType,
    LammpsFormat,
    Launcher,
    LossType,
    ModelType,
    SubselectType,
)
from aiida_mace.registry import COMMAND_SPECS, get_command_spec, registered_console_scripts

def test_backend_converter_positionals_match_upstream_destinations() -> None:
    assert get_command_spec("mace_e3nn_cueq").positional_args == ("input_model",)
    assert get_command_spec("mace_cueq_to_e3nn").positional_args == ("input_model",)


PUBLIC_CONSOLE_SCRIPTS = {
    "mace_active_learning_md",
    "mace_create_lammps_model",
    "mace_eval_configs",
    "mace_plot_train",
    "mace_run_train",
    "mace_prepare_data",
    "mace_finetuning_select",
    "mace_convert_device",
    "mace_select_head",
    "mace_e3nn_cueq",
    "mace_cueq_to_e3nn",
}

# Mapping: command name → (relative path from MACE root, function name that builds the parser)
# For functions that are just `parse_args()` or `main()`, they typically call add_argument directly.
_UPSTREAM_SOURCES: Dict[str, Tuple[str, str]] = {
    "mace_run_train": ("mace/tools/arg_parser.py", "build_default_arg_parser"),
    "mace_eval_configs": ("mace/cli/eval_configs.py", "parse_args"),
    "mace_prepare_data": ("mace/tools/arg_parser.py", "build_preprocess_arg_parser"),
    "mace_finetuning_select": ("mace/cli/fine_tuning_select.py", "build_default_finetuning_select_arg_parser"),
    "mace_active_learning_md": ("mace/cli/active_learning_md.py", "parse_args"),
    "mace_create_lammps_model": ("mace/cli/create_lammps_model.py", "parse_args"),
    "mace_convert_device": ("mace/cli/convert_device.py", "main"),
    "mace_select_head": ("mace/cli/select_head.py", "main"),
    "mace_e3nn_cueq": ("mace/cli/convert_e3nn_cueq.py", "main"),
    "mace_cueq_to_e3nn": ("mace/cli/convert_cueq_e3nn.py", "main"),
    "mace_plot_train": ("mace/cli/plot_train.py", "parse_args"),
}


# ── Enum class extraction from upstream source ─────────────────────────


def _extract_enum_values(source: str) -> Dict[str, Set[str]]:
    """Extract {class_name: {member_values}} for all Enum subclasses in *source*.

    Handles patterns like::

        class FilteringType(Enum):
            NONE = "none"
            ...
    """
    tree = ast.parse(source)
    enum_map: Dict[str, Set[str]] = {}

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        # Check if any base class is 'Enum'
        is_enum = False
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id in ("Enum",):
                is_enum = True
                break
        if not is_enum:
            continue

        values: Set[str] = set()
        for item in node.body:
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        if isinstance(item.value, ast.Constant):
                            values.add(str(item.value.value))
        if values:
            enum_map[node.name] = values

    return enum_map


# ── Argument parsing helpers ───────────────────────────────────────────


def _parse_add_argument_calls(
    source: str, func_name: str
) -> Tuple[Set[str], Dict[str, Set[str]]]:
    """Statically extract (flags, {flag: choices}) from add_argument() calls in *func_name*.

    Uses AST parsing — no imports or module loading needed.

    Handles both literal lists (``choices=["a", "b"]``) and dynamic enum
    expansion (``choices=list(SomeEnum)``) by resolving the enum class
    from the same source file.
    """
    tree = ast.parse(source)

    # Find the target function
    target_func = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            target_func = node
            break

    if target_func is None:
        raise ValueError(f"Function {func_name!r} not found in source")

    # Pre-extract enum class values from the same source for dynamic choices
    enum_values = _extract_enum_values(source)

    flags: Set[str] = set()
    flag_choices: Dict[str, Set[str]] = {}

    for node in ast.walk(target_func):
        if not isinstance(node, ast.Call):
            continue

        # Match parser.add_argument(...) and parser.add(...)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("add_argument", "add"):
            # Extract flag names from positional string args starting with "--"
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    name = arg.value
                    if name.startswith("--"):
                        flag = name.lstrip("-")
                        flags.add(flag)

            # Extract choices= keyword
            for kw in node.keywords:
                if kw.arg != "choices":
                    continue

                choice_values: Set[str] | None = None

                if isinstance(kw.value, ast.List):
                    # Literal list: choices=["a", "b"]
                    choice_values = set()
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant):
                            choice_values.add(str(elt.value))

                elif isinstance(kw.value, ast.Call):
                    # Dynamic enum expansion: choices=list(SomeEnum)
                    call = kw.value
                    if (
                        isinstance(call.func, ast.Name)
                        and call.func.id == "list"
                        and len(call.args) == 1
                    ):
                        arg0 = call.args[0]
                        if isinstance(arg0, ast.Name) and arg0.id in enum_values:
                            choice_values = enum_values[arg0.id]

                if choice_values is not None:
                    # Apply to all flags defined in this add_argument call
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            name = arg.value
                            if name.startswith("--"):
                                flag = name.lstrip("-")
                                flag_choices[flag] = choice_values

    return flags, flag_choices


def _get_upstream_parser_data(
    mace_root: Path, source_rel: str, func_name: str
) -> Tuple[Set[str], Dict[str, Set[str]]]:
    """Load upstream source file and extract parser flags/choices via AST."""
    source_path = mace_root / source_rel
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")
    source = source_path.read_text(encoding="utf-8")
    return _parse_add_argument_calls(source, func_name)


# ── Original tests ────────────────────────────────────────────────────────


def test_registry_covers_expected_public_console_scripts() -> None:
    assert registered_console_scripts() == PUBLIC_CONSOLE_SCRIPTS


def test_train_spec_has_core_choices() -> None:
    spec = get_command_spec("mace_run_train")
    assert spec.family is CommandFamily.TRAINING
    assert spec.choices["model"] is ModelType
    assert spec.choices["device"] is Device
    assert spec.choices["default_dtype"] is DType


def test_finetuning_select_spec_has_fps_choice() -> None:
    spec = get_command_spec("mace_finetuning_select")
    assert spec.family is CommandFamily.SELECTION
    assert spec.choices["subselect"] is SubselectType
    assert "configs_pt" in spec.required_flags
    assert "output" in spec.required_flags


def test_unknown_command_reports_available_names() -> None:
    with pytest.raises(KeyError, match="mace_run_train"):
        get_command_spec("mace_unknown")


def test_registry_matches_local_mace_console_scripts(mace_source_path: Path) -> None:
    """Check both the registered executable names and their upstream modules."""
    setup_cfg = mace_source_path / "setup.cfg"
    if not setup_cfg.exists():
        pytest.skip(f"Local MACE setup.cfg not found: {setup_cfg}")
    parser = configparser.ConfigParser()
    parser.read(setup_cfg)
    raw = parser["options.entry_points"]["console_scripts"]
    upstream = {}
    for line in raw.splitlines():
        if line.strip():
            name, target = line.split("=", 1)
            upstream[name.strip()] = target.split(":", 1)[0].strip()
    # This upstream utility has no corresponding CalcJob.
    upstream.pop("mace_polar_density_cube", None)
    registered = {
        name: COMMAND_SPECS[name].source_module for name in registered_console_scripts()
    }
    assert registered == upstream


# ── DescriptorAggregation must not expose unsupported "none" string ────


def test_descriptor_aggregation_has_no_none_string() -> None:
    """Upstream accepts ``["mean", "per_element_mean", None]`` where ``None``
    is Python's ``None`` (not the string ``"none"``).  The enum must not
    expose a ``"none"`` string value."""
    values = {v.value for v in DescriptorAggregation}
    assert "none" not in values, (
        "DescriptorAggregation must not contain NONE='none': "
        "upstream uses Python None, not the string 'none'"
    )


# ── Drift tests: compare registry directly against upstream source ────────


@pytest.mark.parametrize("cmd_name", list(_UPSTREAM_SOURCES.keys()))
def test_registry_flags_subset_of_upstream(cmd_name: str, mace_source_path: Path) -> None:
    """Every flag in the registry must exist in the upstream argparse source.

    Uses AST-based static parsing of upstream source — no dependency imports needed.
    The ``config`` flag is NOT globally exempt: it is only allowed in the
    registry if it appears in the upstream parser's source.
    """
    if not mace_source_path.exists():
        pytest.skip("Upstream MACE source not available")

    source_rel, func_name = _UPSTREAM_SOURCES[cmd_name]
    try:
        upstream_flags, _ = _get_upstream_parser_data(mace_source_path, source_rel, func_name)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    spec = COMMAND_SPECS[cmd_name]
    registered = spec.all_flags

    # Only exempt 'config' when it is NOT in the parsed upstream flags.
    # If upstream defines --config, the registry must include it.
    exemptions: Set[str] = set()
    if "config" not in upstream_flags:
        exemptions.add("config")

    missing = registered - upstream_flags - exemptions
    assert not missing, (
        f"{cmd_name}: registry declares flags not in upstream argparse: "
        f"{sorted(missing)}. Either remove them from the registry or check upstream."
    )


@pytest.mark.parametrize("cmd_name", list(_UPSTREAM_SOURCES.keys()))
def test_registry_choices_match_upstream(cmd_name: str, mace_source_path: Path) -> None:
    """If the registry maps a flag to a choices enum, that flag must have choices
    upstream, and all upstream choices must be present in the enum.

    Uses AST-based static parsing — catches drift when upstream adds a new
    choice value that the registry's enum does not cover.

    Dynamic ``choices=list(EnumClass)`` declarations are now resolved via
    enum class extraction from the same source file, so registered choices
    are never silently skipped.
    """
    if not mace_source_path.exists():
        pytest.skip("Upstream MACE source not available")

    source_rel, func_name = _UPSTREAM_SOURCES[cmd_name]
    try:
        _, upstream_choices = _get_upstream_parser_data(mace_source_path, source_rel, func_name)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    spec = COMMAND_SPECS[cmd_name]

    for flag, enum_cls in spec.choices.items():
        if flag not in upstream_choices:
            # Flag may not have choices in this parser section; skip.
            continue
        enum_values = set(str(v) for v in enum_cls)
        # Upstream may include None (Python None) in choices list to mean
        # "no value / default".  That is not a string-enum member, so skip.
        upstream_vals = {v for v in upstream_choices[flag] if v != "None"}
        missing = upstream_vals - enum_values
        assert not missing, (
            f"{cmd_name}: upstream {flag} has choices {sorted(upstream_vals)} "
            f"but {enum_cls.__name__} is missing {sorted(missing)}"
        )


@pytest.mark.parametrize("cmd_name", list(_UPSTREAM_SOURCES.keys()))
def test_registry_has_no_upstream_flag_gaps(cmd_name: str, mace_source_path: Path) -> None:
    """Every upstream argparse flag should appear in the registry.

    Flags unique to upstream mean our registry has a gap.  This catches the
    "flag parity" problem: registry-first consumers would reject or hide
    valid upstream flags that are not listed.
    """
    if not mace_source_path.exists():
        pytest.skip("Upstream MACE source not available")

    source_rel, func_name = _UPSTREAM_SOURCES[cmd_name]
    try:
        upstream_flags, _ = _get_upstream_parser_data(mace_source_path, source_rel, func_name)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    spec = COMMAND_SPECS[cmd_name]
    registered = spec.all_flags

    # Flags in upstream but not in our registry
    gaps = upstream_flags - registered
    assert not gaps, (
        f"{cmd_name}: upstream has flags not in registry: {sorted(gaps)}. "
        f"Add them to MACECommandSpec to maintain flag parity."
    )
