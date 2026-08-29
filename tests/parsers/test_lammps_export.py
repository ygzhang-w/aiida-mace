"""Tests for LammpsExportParser — exact-format artifact selection and metadata."""

from __future__ import annotations

import io

import pytest
from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import CalcJobNode, Dict, FolderData, Str

from aiida_mace.data.model import MaceModelData
from aiida_mace.parsers.lammps_export import LammpsExportParser


def _run_export_parser(
    output_format: str, retrieved_files: dict[str, bytes]
) -> tuple[LammpsExportParser, CalcJobNode, MaceModelData, ExitCode]:
    """Build a CalcJobNode with stored inputs and invoke the parser."""
    import os
    import tempfile
    from pathlib import Path

    # Create a temporary model file and store MaceModelData.
    with tempfile.NamedTemporaryFile(suffix=".model", delete=False) as tmp:
        tmp.write(b"parser-test-model")
        model_path = tmp.name
    try:
        model = MaceModelData.from_local(model_path, filename="parent.model")
        model.store()
    finally:
        Path(model_path).unlink(missing_ok=True)

    # Create a CalcJobNode with required inputs.
    node = CalcJobNode(
        process_type="aiida.calculations:mace.lammps_export"
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")

    model_stored = model
    node.base.links.add_incoming(
        model_stored, link_type=LinkType.INPUT_CALC, link_label="model"
    )

    fmt = Str(output_format)
    fmt.store()
    node.base.links.add_incoming(fmt, link_type=LinkType.INPUT_CALC, link_label="format")

    dtype = Str("float32")
    dtype.store()
    node.base.links.add_incoming(dtype, link_type=LinkType.INPUT_CALC, link_label="dtype")

    head = Str("Default")
    head.store()
    node.base.links.add_incoming(head, link_type=LinkType.INPUT_CALC, link_label="head")

    node.store()

    retrieved = FolderData()
    for name, content in retrieved_files.items():
        retrieved.base.repository.put_object_from_filelike(io.BytesIO(content), name)
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )

    parser = LammpsExportParser(node)
    exit_code = parser.parse()
    return parser, node, model_stored, exit_code


@pytest.mark.parametrize(
    ("output_format", "filename"),
    [
        ("libtorch", "model.model-lammps.pt"),
        ("mliap", "model.model-mliap_lammps.pt"),
    ],
)
def test_lammps_export_parser_success(
    output_format: str,
    filename: str,
) -> None:
    parser, node, model, exit_code = _run_export_parser(
        output_format,
        {filename: b"lammps-artifact"},
    )
    assert exit_code == ExitCode(0)
    assert parser._outputs["lammps_model"].filename == filename
    metadata = parser._outputs["export_metadata"].get_dict()
    assert metadata["source_model_uuid"] == model.uuid
    assert metadata["source_model_hash"] == model.model_hash
    assert metadata["export_node_uuid"] == node.uuid
    assert metadata["format"] == output_format
    assert metadata["dtype"] == "float32"
    assert metadata["head"] == "Default"


def test_mliap_metadata_records_internal_conversion() -> None:
    parser, _node, _model, exit_code = _run_export_parser(
        "mliap",
        {"model.model-mliap_lammps.pt": b"mliap"},
    )
    assert exit_code == ExitCode(0)
    metadata = parser._outputs["export_metadata"].get_dict()
    assert metadata["internal_conversion"] == "e3nn_to_cueq"


def test_libtorch_metadata_omits_internal_conversion() -> None:
    parser, _node, _model, exit_code = _run_export_parser(
        "libtorch",
        {"model.model-lammps.pt": b"libtorch"},
    )
    assert exit_code == ExitCode(0)
    assert "internal_conversion" not in parser._outputs[
        "export_metadata"
    ].get_dict()


def test_wrong_format_artifact_is_not_a_fallback() -> None:
    parser, _node, _model, exit_code = _run_export_parser(
        "mliap",
        {"model.model-lammps.pt": b"wrong-format"},
    )
    assert exit_code == parser.exit_codes.ERROR_MISSING_LAMMPS_MODEL
    assert not parser._outputs

def test_export_metadata_accepted_through_parse_from_node() -> None:
    """Regression: export_metadata passes AiiDA output validation via parse_from_node.

    Exercises the CalcJob → parser → Process.out() validation path, not just the
    port declaration.  ``parse_from_node`` wraps parsing in a ``calcfunction`` whose
    output spec is replaced with the original CalcJob's, so ``self.out()`` calls
    inside the parser are validated against ``LammpsExportCalculation.spec().outputs``.
    """
    parser, node, _model, exit_code = _run_export_parser(
        "libtorch",
        {"model.model-lammps.pt": b"lammps-artifact"},
    )
    assert exit_code == ExitCode(0)

    # Re-parse through the AiiDA calcfunction wrapper (validates against CalcJob spec).
    results, calc_node = LammpsExportParser.parse_from_node(node)
    assert "export_metadata" in results
    assert isinstance(results["export_metadata"], Dict)
    metadata = results["export_metadata"].get_dict()
    assert metadata["format"] == "libtorch"
    assert "source_model_uuid" in metadata
