"""Tests for ModelConvertParser — artifact mode, list-heads, and error codes."""

from __future__ import annotations

import io
import json

import pytest
from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import Bool, CalcJobNode, FolderData, Str

from aiida_mace.data.model import MaceModelData
from aiida_mace.parsers.model_convert import ModelConvertParser


def _run_parser(
    operation: str,
    files: dict[str, bytes],
    aiida_localhost,
    tmp_path,
    *,
    list_heads: bool = False,
    output_filename: str = "mace-stdout.txt",
) -> tuple[ModelConvertParser, ExitCode]:
    """Build a CalcJobNode, attach inputs/retrieved, and invoke the parser."""
    from pathlib import Path

    model_file = tmp_path / "parent.model"
    model_file.write_bytes(b"parent-model-bytes")

    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.model_convert",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", output_filename)

    model = MaceModelData.from_local(model_file, filename="parent.model")
    model.store()
    node.base.links.add_incoming(model, link_type=LinkType.INPUT_CALC, link_label="model")

    op = Str(operation)
    op.store()
    node.base.links.add_incoming(op, link_type=LinkType.INPUT_CALC, link_label="operation")

    if list_heads:
        lh = Bool(True)
        lh.store()
        node.base.links.add_incoming(lh, link_type=LinkType.INPUT_CALC, link_label="list_heads")

    node.store()

    retrieved = FolderData()
    for name, content in files.items():
        retrieved.base.repository.put_object_from_filelike(io.BytesIO(content), name)
    retrieved.store()
    retrieved.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")

    parser = ModelConvertParser(node)
    exit_code = parser.parse()
    return parser, exit_code


# --- Artifact-mode success ---

def test_model_convert_parser_artifact_success(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Artifact mode publishes converted_model and model_metadata with precedence."""
    parent_file = tmp_path / "parent.model"
    parent_file.write_bytes(b"parent-model-bytes")

    parent = MaceModelData.from_local(parent_file, filename="parent.model")
    # Give parent stale heads and dtype to prove precedence.
    parent.update_metadata(
        {"heads": ["old_head"], "dtype": "float64", "foundation_family": "mace_mpa"}
    )
    parent.store()

    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.model_convert",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")

    node.base.links.add_incoming(parent, link_type=LinkType.INPUT_CALC, link_label="model")

    op = Str("e3nn_to_cueq")
    op.store()
    node.base.links.add_incoming(op, link_type=LinkType.INPUT_CALC, link_label="operation")

    device = Str("cuda")
    device.store()
    node.base.links.add_incoming(device, link_type=LinkType.INPUT_CALC, link_label="device")

    node.store()

    # Extracted metadata has current dtype and heads (overrides parent stale values).
    extracted = {
        "heads": ["Default"],
        "dtype": "float32",
        "foundation_family": "mace_mpa",
    }
    converted_bytes = b"converted-model-bytes"

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(converted_bytes), "input.converted.model"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(json.dumps(extracted)), "model_metadata.json"
    )
    retrieved.store()
    retrieved.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")

    parser = ModelConvertParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)
    converted = parser._outputs["converted_model"]
    metadata = parser._outputs["model_metadata"].get_dict()
    assert converted.parent_model_uuid == parent.uuid
    assert converted.parent_model_hash == parent.model_hash
    assert converted.conversion_node_uuid == node.uuid
    assert converted.conversion_operation == "e3nn_to_cueq"
    assert converted.source_backend == "e3nn"
    assert converted.target_backend == "cueq"
    assert converted.dtype == "float32"
    assert metadata["foundation_family"] == "mace_mpa"
    assert metadata["heads"] == ["Default"]


def test_backend_conversion_without_device_records_cpu(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Regression: backend conversion without device input records effective 'cpu' default."""
    parent_file = tmp_path / "parent.model"
    parent_file.write_bytes(b"parent-model-bytes")

    parent = MaceModelData.from_local(parent_file, filename="parent.model")
    parent.update_metadata({"target_device": "cuda"})
    parent.store()

    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.model_convert",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")

    node.base.links.add_incoming(parent, link_type=LinkType.INPUT_CALC, link_label="model")

    op = Str("e3nn_to_cueq")
    op.store()
    node.base.links.add_incoming(op, link_type=LinkType.INPUT_CALC, link_label="operation")
    # No device or target_device link — backend CalcJob defaults to cpu.

    node.store()

    extracted = {"heads": ["Default"], "dtype": "float32"}
    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(b"converted"), "input.converted.model"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(json.dumps(extracted)), "model_metadata.json"
    )
    retrieved.store()
    retrieved.base.links.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")

    parser = ModelConvertParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)
    metadata = parser._outputs["model_metadata"].get_dict()
    # Must record "cpu", not the parent's "cuda".
    assert metadata["target_device"] == "cpu"


# --- List-heads success ---

def test_model_convert_parser_list_heads_success(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Head listing parses Available heads: stdout into an ordered List."""
    stdout = b"Available heads:\n  pretraining\n  Default\n"
    parser, exit_code = _run_parser(
        "head", {"mace-stdout.txt": stdout}, aiida_localhost, tmp_path, list_heads=True,
    )

    assert exit_code == ExitCode(0)
    assert parser._outputs["heads"].get_list() == ["pretraining", "Default"]


def test_list_heads_uses_configured_stdout_filename(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Regression: head listing reads the configured output_filename, not the hardcoded default."""
    stdout = b"Available heads:\n  pretraining\n  Default\n"
    parser, exit_code = _run_parser(
        "head",
        {"custom.out": stdout},
        aiida_localhost,
        tmp_path,
        list_heads=True,
        output_filename="custom.out",
    )
    assert exit_code == ExitCode(0)
    assert parser._outputs["heads"].get_list() == ["pretraining", "Default"]
    assert "converted_model" not in parser._outputs


# --- Parametrised error tests ---

@pytest.mark.parametrize(
    ("operation", "files", "list_heads", "exit_name"),
    [
        (
            "device",
            {"model_metadata.json": b"{}"},
            False,
            "ERROR_MISSING_CONVERTED_MODEL",
        ),
        (
            "device",
            {"converted.model": b"converted-bytes"},
            False,
            "ERROR_MISSING_MODEL_METADATA",
        ),
        (
            "device",
            {
                "converted.model": b"converted-bytes",
                "model_metadata.json": b"[]",
            },
            False,
            "ERROR_INVALID_MODEL_METADATA",
        ),
        (
            "head",
            {},
            True,
            "ERROR_MISSING_HEAD_LISTING",
        ),
        (
            "head",
            {"mace-stdout.txt": b"Heads: none\n"},
            True,
            "ERROR_PARSING_HEAD_LISTING",
        ),
    ],
)
def test_model_convert_parser_errors(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path,
    operation: str,
    files: dict[str, bytes],
    list_heads: bool,
    exit_name: str,
) -> None:
    parser, exit_code = _run_parser(
        operation,
        files,
        aiida_localhost,
        tmp_path,
        list_heads=list_heads,
    )
    assert exit_code == getattr(parser.exit_codes, exit_name)
    assert not parser._outputs
