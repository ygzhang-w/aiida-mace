"""Tests for MaceDescriptorsParser."""

from __future__ import annotations

import io
import json
from pathlib import Path

from aiida.common import LinkType
from aiida.orm import Bool, CalcJobNode, FolderData, Int, Str, StructureData
from ase.build import molecule
import numpy as np
import pytest

from aiida_mace.data.model import MaceModelData
from aiida_mace.parsers.descriptors import MaceDescriptorsParser


_BASE_SUMMARY = {
    "schema_version": 1,
    "status": "completed",
    "failure_kind": None,
    "message": None,
    "completed_frames": 1,
    "failing_frame_index": None,
    "n_frames": 1,
    "n_atoms": 3,
    "n_features": 4,
    "descriptor_dtype": "float64",
    "num_layers_requested": -1,
    "num_layers_effective": 2,
    "invariants_only": True,
    "protocol_version": 1,
    "numpy_version": np.__version__,
    "elapsed_time_seconds": 0.01,
    "source_uuid": "PLACEHOLDER",
    "source_type": "structure",
    "model_uuid": "PLACEHOLDER",
    "model_hash": "PLACEHOLDER",
    "model_type": "MACE",
    "head_requested": None,
    "head_effective": "Default",
    "device": "cpu",
    "default_dtype": "float64",
    "mace_version": "0.3-test",
}


def make_parser_node(
    aiida_localhost,
    tmp_path: Path,
    summary_overrides: dict | None = None,
    *,
    write_summary: bool = True,
    summary_writer=None,
):
    model_path = tmp_path / "model.model"
    model_path.write_bytes(b"descriptor-parser-model")
    model = MaceModelData.from_local(model_path, model_type="MACE")
    model.store()
    source = StructureData(ase=molecule("H2O")).store()
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.descriptors",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("parser_name", "mace.descriptors_parser")
    node.set_option("output_filename", "mace-stdout.txt")
    node.base.links.add_incoming(model, LinkType.INPUT_CALC, "model")
    node.base.links.add_incoming(source, LinkType.INPUT_CALC, "configurations")
    for label, value in (
        ("invariants_only", Bool(True)),
        ("num_layers", Int(-1)),
        ("device", Str("cpu")),
        ("default_dtype", Str("float64")),
    ):
        value.store()
        node.base.links.add_incoming(value, LinkType.INPUT_CALC, label)
    node.store()
    if write_summary:
        retrieved = FolderData()
        if summary_writer is not None:
            summary_writer(retrieved, source, model)
        else:
            summary = dict(_BASE_SUMMARY)
            summary["source_uuid"] = str(source.uuid)
            summary["source_type"] = "structure"
            summary["model_uuid"] = str(model.uuid)
            summary["model_hash"] = model.model_hash
            summary.update(summary_overrides or {})
            retrieved.base.repository.put_object_from_filelike(
                io.BytesIO(json.dumps(summary).encode()), "run_summary.json"
            )
        retrieved.store()
        retrieved.base.links.add_incoming(node, LinkType.CREATE, "retrieved")
    return node, source, model


def write_temporary_arrays(path: Path) -> None:
    np.save(path / "descriptors.npy", np.arange(12, dtype=float).reshape(1, 3, 4))
    np.save(path / "atomic_numbers.npy", np.array([8, 1, 1], dtype=np.int64))
    np.save(path / "frame_indices.npy", np.array([0], dtype=np.int64))
    np.save(path / "source_stepids.npy", np.array([0], dtype=np.int64))


def _truncated_npy(path: Path) -> None:
    arr = np.arange(12, dtype=float).reshape(1, 3, 4)
    np.save(path, arr)
    with open(path, "r+b") as handle:
        handle.truncate(max(1, len(arr.tobytes()) // 4))


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


def test_parser_emits_typed_raw_data(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, source, model = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    exit_code = parser.parse(retrieved_temporary_folder=str(tmp_path))
    assert exit_code.status == 0
    raw = parser.outputs.descriptors_raw
    assert raw.get_array("descriptors").shape == (1, 3, 4)
    assert raw.source_uuid == str(source.uuid)
    assert raw.model_uuid == str(model.uuid)
    assert raw.head_effective == "Default"
    assert "results" in parser.outputs


# ---------------------------------------------------------------------------
# Summary-level failures
# ---------------------------------------------------------------------------


def test_parser_rejects_missing_summary(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path, write_summary=False)
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 350
    assert parser.outputs == {}


def test_parser_rejects_invalid_utf8_summary(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    def writer(retrieved, source, model):
        retrieved.base.repository.put_object_from_filelike(
            io.BytesIO(b"\xff\xfe\xfd not utf-8"), "run_summary.json"
        )

    node, _, _ = make_parser_node(aiida_localhost, tmp_path, summary_writer=writer)
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_malformed_json_summary(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    def writer(retrieved, source, model):
        retrieved.base.repository.put_object_from_filelike(
            io.BytesIO(b"{this is not json"), "run_summary.json"
        )

    node, _, _ = make_parser_node(aiida_localhost, tmp_path, summary_writer=writer)
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


# ---------------------------------------------------------------------------
# Remote-failure mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failure_kind", "status"),
    [
        ("ERROR_INPUT_READ_FAILED", 310),
        ("ERROR_MODEL_LOAD_FAILED", 320),
        ("ERROR_DESCRIPTOR_FAILED", 330),
        ("ERROR_INCOMPLETE_RUN", 340),
    ],
)
def test_parser_maps_known_remote_failures(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    failure_kind: str,
    status: int,
) -> None:
    summary_overrides = {
        "status": "failed",
        "failure_kind": failure_kind,
        "message": f"remote {failure_kind}",
        "completed_frames": 0,
        "failing_frame_index": 0,
    }
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == status
    assert parser.outputs == {}


@pytest.mark.parametrize(
    "failure_kind",
    ["ERROR_TOTALLY_UNKNOWN", "", "OTHER_BUG", "descriptive string not in enum"],
)
def test_parser_maps_unknown_remote_failure_to_360(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    failure_kind: str,
) -> None:
    summary_overrides = {
        "status": "failed",
        "failure_kind": failure_kind,
        "message": "what",
        "completed_frames": 0,
        "failing_frame_index": 0,
    }
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


@pytest.mark.parametrize(
    "failure_kind",
    [["ERROR_DESCRIPTOR_FAILED"], {"value": "ERROR_DESCRIPTOR_FAILED"}, 42, None, True],
)
def test_parser_rejects_non_string_failure_kind(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    failure_kind,
) -> None:
    summary_overrides = {
        "status": "failed",
        "failure_kind": failure_kind,
        "message": "bad kind",
        "completed_frames": 0,
        "failing_frame_index": 0,
    }
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


@pytest.mark.parametrize(
    "completed_frames",
    ["1", -1, True, None, 1.5, [0]],
)
def test_parser_rejects_malformed_completed_frames(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    completed_frames,
) -> None:
    summary_overrides = {
        "status": "failed",
        "failure_kind": "ERROR_DESCRIPTOR_FAILED",
        "message": "x",
        "completed_frames": completed_frames,
        "failing_frame_index": 0,
    }
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


# ---------------------------------------------------------------------------
# Incomplete-but-valid-completion mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "completed_frames",
    [0, 2],
)
def test_parser_maps_completed_count_mismatch_to_340(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    completed_frames: int,
) -> None:
    summary_overrides = {
        "status": "completed",
        "completed_frames": completed_frames,
        "n_frames": 1,
    }
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 340
    assert parser.outputs == {}


def test_parser_rejects_malformed_completed_count_when_status_completed(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {
        "status": "completed",
        "completed_frames": "1",
        "n_frames": 1,
    }
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


# ---------------------------------------------------------------------------
# Per-file / per-array failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_file",
    ["descriptors.npy", "atomic_numbers.npy", "frame_indices.npy", "source_stepids.npy"],
)
def test_parser_rejects_missing_array(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    missing_file: str,
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    (tmp_path / missing_file).unlink()
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 350
    assert parser.outputs == {}


def test_parser_rejects_truncated_npy(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    _truncated_npy(tmp_path / "descriptors.npy")
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_wrong_descriptor_rank(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    np.save(tmp_path / "descriptors.npy", np.arange(12, dtype=float))
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_non_floating_descriptors(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    np.save(tmp_path / "descriptors.npy", np.arange(12, dtype=np.int64).reshape(1, 3, 4))
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_nonfinite_descriptors(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    arr = np.load(tmp_path / "descriptors.npy")
    arr[0, 0, 0] = np.nan
    np.save(tmp_path / "descriptors.npy", arr)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_atomic_number_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    np.save(tmp_path / "atomic_numbers.npy", np.array([1, 1, 1]))
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_source_step_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    np.save(tmp_path / "source_stepids.npy", np.array([7]))
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_frame_index_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    np.save(tmp_path / "frame_indices.npy", np.array([1]))
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


# ---------------------------------------------------------------------------
# Completed summary schema: missing nullable keys must be malformed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_key",
    ["failure_kind", "message", "failing_frame_index"],
)
def test_parser_rejects_completed_summary_missing_nullable_keys(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    missing_key: str,
) -> None:
    """Omitted nullable base keys are not equivalent to explicit JSON null."""

    def writer(retrieved, source, model):
        summary = dict(_BASE_SUMMARY)
        summary["source_uuid"] = str(source.uuid)
        summary["source_type"] = "structure"
        summary["model_uuid"] = str(model.uuid)
        summary["model_hash"] = model.model_hash
        del summary[missing_key]
        retrieved.base.repository.put_object_from_filelike(
            io.BytesIO(json.dumps(summary).encode()), "run_summary.json"
        )

    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_writer=writer
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}
    assert "descriptors_raw" not in parser.outputs
    assert "results" not in parser.outputs

# ---------------------------------------------------------------------------
# Identity mismatches inside the summary
# ---------------------------------------------------------------------------


def test_parser_rejects_source_uuid_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {"source_uuid": "0" * 32}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_source_type_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {"source_type": "trajectory"}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_model_type_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {"model_type": "NOT_MACE"}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_model_hash_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {"model_hash": "f" * 64}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_model_uuid_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {"model_uuid": "0" * 32}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_requested_head_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {"head_requested": "Other"}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


def test_parser_rejects_effective_layer_mismatch(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    summary_overrides = {"num_layers_effective": 0}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("schema_version", 99),
        ("protocol_version", 99),
        ("mace_version", ""),
        ("mace_version", 7),
        ("numpy_version", ""),
    ],
)
def test_parser_rejects_invalid_protocol_or_version(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    key: str,
    bad_value,
) -> None:
    summary_overrides = {key: bad_value}
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=summary_overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


# ---------------------------------------------------------------------------
# Dict construction failure must not leave partial output behind
# ---------------------------------------------------------------------------


def test_parser_rejects_malformed_dict_payload(
    aiida_profile_clean, aiida_localhost, tmp_path: Path, monkeypatch
) -> None:
    """If Dict(summary) construction raises, no output may be registered."""
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)

    from aiida_mace.parsers import descriptors as parser_module

    class _BoomDict:
        def __init__(self, *args, **kwargs):
            raise TypeError("simulated unhashable key")

    monkeypatch.setattr(parser_module, "Dict", _BoomDict)

    assert parser.parse(retrieved_temporary_folder=str(tmp_path)).status == 360
    assert parser.outputs == {}


# ---------------------------------------------------------------------------
# Sweep: every override path emits no partial output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_uuid": "0" * 32},
        {"num_layers_effective": 0},
        {"model_type": "NOT_MACE"},
        {"head_requested": "Other"},
        {"completed_frames": 0, "n_frames": 1},
    ],
)
def test_parser_emits_no_outputs_on_failure(
    aiida_profile_clean,
    aiida_localhost,
    tmp_path: Path,
    overrides: dict,
) -> None:
    node, _, _ = make_parser_node(
        aiida_localhost, tmp_path, summary_overrides=overrides
    )
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    parser.parse(retrieved_temporary_folder=str(tmp_path))
    assert parser.outputs == {}, f"unexpected outputs {parser.outputs} for {overrides}"


def test_parser_requires_temporary_folder_kwarg(
    aiida_profile_clean, aiida_localhost, tmp_path: Path
) -> None:
    node, _, _ = make_parser_node(aiida_localhost, tmp_path)
    write_temporary_arrays(tmp_path)
    parser = MaceDescriptorsParser(node)
    assert parser.parse().status == 350
    assert parser.outputs == {}
