"""Unit tests for parse_metrics_jsonl helper."""

from __future__ import annotations

import json

from aiida_mace.data.model import MaceModelData
from aiida_mace.parsers.train import parse_metrics_jsonl


def _make_jsonl(entries: list[dict]) -> str:
    """Build a JSONL string from a list of dicts."""
    return "\n".join(json.dumps(e) for e in entries)


def test_parse_metrics_jsonl_basic() -> None:
    """parse_metrics_jsonl extracts train/val losses and RMSE metrics."""
    lines = [
        {"mode": "opt", "epoch": 0, "loss": 0.5, "time": 1.0},
        {
            "mode": "eval",
            "epoch": 0,
            "head": "default",
            "loss": 0.4,
            "time": 0.5,
            "rmse_e_per_atom": 0.01,
            "rmse_f": 0.05,
        },
        {"mode": "opt", "epoch": 1, "loss": 0.3, "time": 1.1},
        {
            "mode": "eval",
            "epoch": 1,
            "head": "default",
            "loss": 0.25,
            "time": 0.4,
            "rmse_e_per_atom": 0.008,
            "rmse_f": 0.04,
        },
    ]
    result = parse_metrics_jsonl(_make_jsonl(lines))

    assert result["num_epochs"] == 2
    assert result["epochs"] == [0, 1]
    assert result["train_losses"] == [0.5, 0.3]
    assert result["valid_losses"] == [0.4, 0.25]
    assert result["rmse_e_per_atom"] == [0.01, 0.008]
    assert result["rmse_f"] == [0.05, 0.04]


def test_parse_metrics_jsonl_blank_lines() -> None:
    """Blank lines in JSONL content are skipped."""
    lines = [
        {"mode": "opt", "epoch": 0, "loss": 0.5, "time": 1.0},
        "",
        {
            "mode": "eval",
            "epoch": 0,
            "head": "default",
            "loss": 0.4,
            "time": 0.5,
            "rmse_e_per_atom": 0.01,
            "rmse_f": 0.05,
        },
        "   ",
        {"mode": "opt", "epoch": 1, "loss": 0.3, "time": 1.1},
        {
            "mode": "eval",
            "epoch": 1,
            "head": "default",
            "loss": 0.25,
            "time": 0.4,
            "rmse_e_per_atom": 0.008,
            "rmse_f": 0.04,
        },
    ]
    content = "\n".join(json.dumps(line) if isinstance(line, dict) else line for line in lines)
    result = parse_metrics_jsonl(content)

    assert result["num_epochs"] == 2
    assert result["train_losses"] == [0.5, 0.3]
    assert result["valid_losses"] == [0.4, 0.25]


def test_parse_metrics_jsonl_empty() -> None:
    """Empty content returns zeroed structure."""
    result = parse_metrics_jsonl("")

    assert result["num_epochs"] == 0
    assert result["epochs"] == []
    assert result["train_losses"] == []
    assert result["valid_losses"] == []
    assert result["rmse_e_per_atom"] == []
    assert result["rmse_f"] == []
    assert result["learning_rates"] == []


def test_parse_metrics_jsonl_learning_rates() -> None:
    """parse_metrics_jsonl extracts learning rates from opt entries with lr key."""
    lines = [
        {"mode": "opt", "epoch": 0, "loss": 0.5, "lr": 0.001, "time": 1.0},
        {
            "mode": "eval",
            "epoch": 0,
            "head": "default",
            "loss": 0.4,
            "time": 0.5,
            "rmse_e_per_atom": 0.01,
            "rmse_f": 0.05,
        },
        {"mode": "opt", "epoch": 1, "loss": 0.3, "lr": 0.0005, "time": 1.1},
    ]
    result = parse_metrics_jsonl(_make_jsonl(lines))

    assert result["learning_rates"] == [0.001, 0.0005]
    assert len(result["train_losses"]) == 2


def test_parse_metrics_jsonl_no_lr() -> None:
    """parse_metrics_jsonl returns empty learning_rates when no lr key present."""
    lines = [
        {"mode": "opt", "epoch": 0, "loss": 0.5, "time": 1.0},
        {"mode": "opt", "epoch": 1, "loss": 0.3, "time": 1.1},
    ]
    result = parse_metrics_jsonl(_make_jsonl(lines))

    assert result["learning_rates"] == []

# --- Parser fixture tests ---

import io

from aiida.common import LinkType
from aiida.engine import ExitCode
from aiida.orm import CalcJobNode, FolderData

from aiida_mace.parsers.train import TrainParser


def _make_train_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    """Create a stored CalcJobNode with the given retrieved folder."""
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.train",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )
    return node


def _make_metrics_jsonl() -> str:
    """Return a minimal JSONL training metrics string."""
    lines = [
        {"mode": "opt", "epoch": 0, "loss": 0.5, "time": 1.0},
        {
            "mode": "eval",
            "epoch": 0,
            "head": "default",
            "loss": 0.4,
            "time": 0.5,
            "rmse_e_per_atom": 0.01,
            "rmse_f": 0.05,
        },
    ]
    return "\n".join(json.dumps(e) for e in lines)


def test_train_parser_success(aiida_profile_clean, aiida_localhost, tmp_path) -> None:
    """TrainParser produces model, metrics, log_output, and model_metadata."""
    model_content = b"fake model bytes"
    metrics_content = _make_metrics_jsonl()
    log_content = b"training log output"
    metadata = {
        "model_type": "MACE",
        "heads": ["Default"],
        "atomic_numbers": [1],
        "species": ["H"],
        "r_max": 5.0,
        "num_interactions": 2,
    }

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(model_content), "test_model.model"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(metrics_content), "test_model_run-123_train.txt"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(log_content), "test_model_run-123.log"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(json.dumps(metadata)), "model_metadata.json"
    )

    node = _make_train_node(aiida_localhost, retrieved)
    parser = TrainParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)
    assert "model" in parser._outputs
    assert "metrics" in parser._outputs
    assert "log_output" in parser._outputs
    assert "model_metadata" in parser._outputs

    metrics = parser._outputs["metrics"].get_dict()
    assert metrics["num_epochs"] == 1
    assert metrics["train_losses"] == [0.5]
    assert metrics["valid_losses"] == [0.4]

    meta = parser._outputs["model_metadata"].get_dict()
    assert meta["model_type"] == "MACE"

    assert "training_results" in parser._outputs
    training_results = parser._outputs["training_results"]
    assert training_results.filename == "test_model_run-123_train.txt"
    with training_results.open(mode="r") as handle:
        assert '"mode"' in handle.read()


def test_train_parser_missing_model(aiida_profile_clean, aiida_localhost) -> None:
    """Missing model file returns ERROR_MISSING_MODEL."""
    retrieved = FolderData()
    node = _make_train_node(aiida_localhost, retrieved)
    parser = TrainParser(node)
    exit_code = parser.parse()

    assert exit_code == parser.exit_codes.ERROR_MISSING_MODEL


def test_train_parser_missing_metrics(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Missing metrics file returns ERROR_MISSING_METRICS."""
    model_content = b"fake model bytes"

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(model_content), "test_model.model"
    )

    node = _make_train_node(aiida_localhost, retrieved)
    parser = TrainParser(node)
    exit_code = parser.parse()

    assert exit_code == parser.exit_codes.ERROR_MISSING_METRICS
    assert "training_results" not in parser._outputs


def test_train_parser_lineage_metadata(
    aiida_profile_clean, aiida_localhost, tmp_path, tiny_model_file
) -> None:
    """TrainParser records foundation model and fine-tuning lineage metadata."""
    from aiida.orm import Bool, Float, Int, SinglefileData, Str

    foundation = MaceModelData.from_local(tiny_model_file, filename="foundation.model")
    foundation.store()

    model_content = b"trained model bytes"
    metrics_content = _make_metrics_jsonl()

    retrieved = FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(model_content), "finetune_model.model"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.StringIO(metrics_content), "finetune_model_run-123_train.txt"
    )
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(b"log"), "finetune_model_run-123.log"
    )

    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.train",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 1800)
    node.set_option("output_filename", "mace-stdout.txt")

    # Link inputs BEFORE storing the node
    node.base.links.add_incoming(
        foundation, link_type=LinkType.INPUT_CALC, link_label="foundation_model"
    )
    for label, value in [
        ("foundation_head", Str("Default")),
        ("multiheads_finetuning", Bool(True)),
        ("lora", Bool(True)),
        ("lora_rank", Int(8)),
        ("lora_alpha", Float(2.0)),
    ]:
        value.store()
        node.base.links.add_incoming(
            value, link_type=LinkType.INPUT_CALC, link_label=label
        )

    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )

    parser = TrainParser(node)
    exit_code = parser.parse()

    assert exit_code == ExitCode(0)
    assert "model_metadata" in parser._outputs
    metadata = parser._outputs["model_metadata"].get_dict()
    assert metadata["foundation_model_uuid"] == foundation.uuid
    assert metadata["foundation_model_hash"] == foundation.model_hash
    assert metadata["parent_model_uuid"] == foundation.uuid
    assert metadata["training_node_uuid"] == node.uuid
    assert metadata["foundation_head"] == "Default"
    assert metadata["multiheads_finetuning"] is True
    assert metadata["lora"] is True
    assert metadata["lora_rank"] == 8
    assert metadata["lora_alpha"] == 2.0
