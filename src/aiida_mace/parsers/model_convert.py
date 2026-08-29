"""Parser for ModelConvertCalculation.

Handles two modes:
- **artifact** (device/head with model output, e3nn_to_cueq, cueq_to_e3nn): reads the
  converted model and ``model_metadata.json``, merges parent → extracted → lineage
  metadata, and publishes ``converted_model`` + ``model_metadata``.
- **list-heads** (head with ``list_heads=True``): parses ``mace-stdout.txt`` for
  ``Available heads:`` and publishes ``heads``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from aiida.engine import ExitCode
from aiida.orm import Dict, List

from aiida_mace.parsers.base import MaceParser


def parse_head_listing(content: str) -> list[str]:
    """Parse the exact stdout format emitted by mace_select_head --list_heads."""
    lines = content.splitlines()
    try:
        marker = lines.index("Available heads:")
    except ValueError as exc:
        raise ValueError("missing Available heads marker") from exc
    heads = [line.strip() for line in lines[marker + 1 :] if line.startswith("  ")]
    if not heads or any(not head for head in heads):
        raise ValueError("head listing is empty or malformed")
    return heads


class ModelConvertParser(MaceParser):
    """Parser for ``ModelConvertCalculation``.

    Publishes ``converted_model`` (MaceModelData) and ``model_metadata`` (Dict)
    for artifact mode, or ``heads`` (List) for list-heads mode.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        from aiida_mace.data.model import MaceModelData

        operation = self.node.inputs.operation.value
        list_heads = bool(
            getattr(self.node.inputs, "list_heads", None) is not None
            and self.node.inputs.list_heads.value
        )

        # --- list-heads mode ---
        if list_heads:
            return self._parse_head_listing()

        # --- artifact mode ---
        return self._parse_artifact(operation)

    # ------------------------------------------------------------------
    # list-heads
    # ------------------------------------------------------------------

    def _parse_head_listing(self) -> int:
        retrieved_files = self._get_retrieved_files()
        output_filename = self.node.get_option("output_filename")
        if not output_filename:
            output_filename = self.DEFAULT_OUTPUT_FILE
        if output_filename not in retrieved_files:
            return self.exit_codes.ERROR_MISSING_HEAD_LISTING

        try:
            content = self.retrieved.get_object_content(output_filename, mode="r")
            heads = parse_head_listing(content)
        except (ValueError, KeyError):
            return self.exit_codes.ERROR_PARSING_HEAD_LISTING

        self.out("heads", List(heads))
        return ExitCode(0)

    # ------------------------------------------------------------------
    # artifact mode
    # ------------------------------------------------------------------

    def _parse_artifact(self, operation: str) -> int:
        from aiida_mace.data.model import MaceModelData

        # Constants match ModelConvertCalculation to avoid importing the CalcJob.
        DIRECT_OUTPUT = "converted.model"
        BACKEND_OUTPUT = "input.converted.model"
        METADATA_FILE = "model_metadata.json"

        retrieved_files = self._get_retrieved_files()

        # Determine which converted-model filename to expect.
        if operation in {"e3nn_to_cueq", "cueq_to_e3nn"}:
            model_filename = BACKEND_OUTPUT  # "input.converted.model"
        else:
            model_filename = DIRECT_OUTPUT  # "converted.model"

        if model_filename not in retrieved_files:
            return self.exit_codes.ERROR_MISSING_CONVERTED_MODEL

        # Read and validate metadata JSON.
        if METADATA_FILE not in retrieved_files:
            return self.exit_codes.ERROR_MISSING_MODEL_METADATA

        try:
            metadata_text = self.retrieved.get_object_content(METADATA_FILE, mode="r")
            extracted: dict[str, Any] = json.loads(metadata_text)
            if not isinstance(extracted, dict):
                return self.exit_codes.ERROR_INVALID_MODEL_METADATA
        except (json.JSONDecodeError, KeyError, TypeError):
            return self.exit_codes.ERROR_INVALID_MODEL_METADATA

        # Build lineage metadata with precedence: parent < extracted < lineage.
        parent = self.node.inputs.model
        current_backend = parent.target_backend
        source_backend = current_backend
        target_backend = current_backend
        if operation == "e3nn_to_cueq":
            source_backend, target_backend = "e3nn", "cueq"
        elif operation == "cueq_to_e3nn":
            source_backend, target_backend = "cueq", "e3nn"

        lineage: dict[str, Any] = {
            "parent_model_uuid": parent.uuid,
            "parent_model_hash": parent.model_hash,
            "conversion_node_uuid": self.node.uuid,
            "conversion_operation": operation,
            "source_backend": source_backend,
            "target_backend": target_backend,
            "target_device": (
                self.node.inputs.target_device.value
                if "target_device" in self.node.inputs
                else (
                    self.node.inputs.device.value
                    if "device" in self.node.inputs
                    else (
                        "cpu"
                        if operation in {"e3nn_to_cueq", "cueq_to_e3nn"}
                        else parent.target_device
                    )
                )
            ),
            "selected_head": (
                self.node.inputs.head_name.value
                if "head_name" in self.node.inputs
                else parent.selected_head
            ),
        }

        merged = {**parent.mace_metadata, **extracted, **lineage}

        # Store the converted model via a temporary file so MaceModelData can hash it.
        with tempfile.NamedTemporaryFile(suffix=".model", delete=False) as tmp:
            with self.retrieved.open(model_filename, "rb") as handle:
                tmp.write(handle.read())
            tmp_path = tmp.name
        try:
            converted = MaceModelData.from_local(tmp_path, filename=model_filename)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        converted.update_metadata(merged)
        self.out("converted_model", converted)
        self.out("model_metadata", Dict(merged))

        return ExitCode(0)
