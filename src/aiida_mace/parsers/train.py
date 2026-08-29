"""Parser for TrainCalculation."""

from __future__ import annotations

import json
from typing import Any

from aiida_mace.parsers.base import MaceParser


def parse_metrics_jsonl(content: str) -> dict[str, Any]:
    """Parse MACE training JSONL output into structured metrics.

    Parameters
    ----------
    content:
        Raw text of the ``metrics.jsonl`` file.  Each non-blank line is a
        JSON object.  Training (``mode="opt"``) lines carry ``loss``;
        evaluation (``mode="eval"``) lines carry ``loss``, ``rmse_e_per_atom``
        and ``rmse_f`` among other fields.

    Returns
    -------
    dict[str, Any]
        Keys: ``num_epochs``, ``epochs``, ``train_losses``, ``valid_losses``,
        ``rmse_e_per_atom``, ``rmse_f``, ``learning_rates``.
    """
    train_losses: list[float] = []
    valid_losses: list[float] = []
    rmse_e: list[float] = []
    rmse_f: list[float] = []
    learning_rates: list[float] = []
    eval_epochs: set[int] = set()

    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        mode = entry.get("mode")
        if mode == "opt":
            train_losses.append(entry["loss"])
            if entry.get("lr") is not None:
                learning_rates.append(entry["lr"])
        elif mode == "eval":
            valid_losses.append(entry["loss"])
            epoch = entry.get("epoch")
            if epoch is not None:
                eval_epochs.add(epoch)
            if entry.get("rmse_e_per_atom") is not None:
                rmse_e.append(entry["rmse_e_per_atom"])
            if entry.get("rmse_f") is not None:
                rmse_f.append(entry["rmse_f"])

    epochs = sorted(eval_epochs)
    return {
        "num_epochs": len(epochs),
        "epochs": epochs,
        "train_losses": train_losses,
        "valid_losses": valid_losses,
        "rmse_e_per_atom": rmse_e,
        "rmse_f": rmse_f,
        "learning_rates": learning_rates,
    }


class TrainParser(MaceParser):
    """Parser for ``TrainCalculation``.

    Reads the trained model file, parses training metrics from JSONL output,
    and optionally reads model metadata and log files.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        import tempfile
        from pathlib import Path

        from aiida.engine import ExitCode
        from aiida.orm import Dict, SinglefileData

        from aiida_mace.data.model import MaceModelData

        # --- Find and store the model file ---
        all_files = self._get_retrieved_files()
        model_path = None
        for name in all_files:
            if name.endswith(".model") and "stagetwo" not in name and "compiled" not in name:
                model_path = name
                break

        if model_path is None:
            self.logger.error("No .model file found in retrieved files")
            return self.exit_codes.ERROR_MISSING_MODEL

        # Save model to temp file so MaceModelData can hash it
        model_filename = Path(model_path).name
        with tempfile.NamedTemporaryFile(suffix=".model", delete=False) as tmp:
            with self.retrieved.open(model_path, "rb") as handle:
                tmp.write(handle.read())
            tmp_path = tmp.name
        try:
            model_node = MaceModelData.from_local(tmp_path, filename=model_filename)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        self.out("model", model_node)

        # --- Parse metrics ---
        metrics_path = None
        for name in all_files:
            if name.endswith("_train.txt"):
                metrics_path = name
                break

        if metrics_path is None:
            self.logger.error("No metrics file found in retrieved files")
            return self.exit_codes.ERROR_MISSING_METRICS

        try:
            content = self.retrieved.get_object_content(metrics_path, mode="r")
            metrics = parse_metrics_jsonl(content)
        except Exception as exc:
            self.logger.error("Failed to parse metrics: %s", exc)
            return self.exit_codes.ERROR_PARSING_METRICS

        with self.retrieved.open(metrics_path, "rb") as handle:
            training_results = SinglefileData(
                file=handle,
                filename=Path(metrics_path).name,
            )
        self.out("training_results", training_results)

        self.out("metrics", Dict(metrics))

        # --- Store log file (optional) ---
        log_path = None
        for name in all_files:
            if name.endswith(".log"):
                log_path = name
                break

        if log_path is not None:
            with self.retrieved.open(log_path, "rb") as handle:
                log_node = SinglefileData(file=handle, filename=Path(log_path).name)
            self.out("log_output", log_node)
        else:
            self.logger.warning("No log file found in retrieved files")

        # --- Read model metadata if present (optional) ---
        extracted: dict[str, Any] = {}
        try:
            metadata_content = self.retrieved.get_object_content(
                "model_metadata.json", mode="r"
            )
            extracted = json.loads(metadata_content) or {}
        except (json.JSONDecodeError, KeyError, TypeError, FileNotFoundError):
            self.logger.warning(
                "model_metadata.json not found or failed to parse"
            )

        # --- Add lineage metadata ---
        lineage: dict[str, Any] = {}
        lineage["training_node_uuid"] = self.node.uuid
        if "foundation_model" in self.node.inputs:
            foundation = self.node.inputs.foundation_model
            lineage["foundation_model_uuid"] = foundation.uuid
            lineage["foundation_model_hash"] = foundation.model_hash
            lineage["parent_model_uuid"] = foundation.uuid
        for key, attr in [
            ("foundation_head", "foundation_head"),
            ("multiheads_finetuning", "multiheads_finetuning"),
            ("lora", "lora"),
            ("lora_rank", "lora_rank"),
            ("lora_alpha", "lora_alpha"),
        ]:
            if key in self.node.inputs:
                lineage[attr] = self.node.inputs[key].value

        if extracted or lineage:
            combined = {**extracted, **lineage}
            model_node.update_metadata(combined)
            self.out("model_metadata", Dict(combined))

        return ExitCode(0)
