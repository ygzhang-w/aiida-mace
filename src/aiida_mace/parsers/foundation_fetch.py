"""Parser for FoundationModelFetchCalculation."""

from __future__ import annotations

import json
import tempfile

from aiida.engine import ExitCode
from aiida.orm import Dict

from aiida_mace.data.model import MaceModelData
from aiida_mace.parsers.base import MaceParser

MODEL_FILE = "foundation.model"
METADATA_FILE = "foundation_metadata.json"


class FoundationModelFetchParser(MaceParser):
    """Parser for ``FoundationModelFetchCalculation``.

    Validates the downloaded model and metadata, checks the SHA-256 hash,
    and produces a ``MaceModelData`` node together with a ``Dict`` of
    foundation provenance metadata.
    """

    def parse(self, **kwargs) -> int:
        """Parse retrieved files into structured outputs."""
        retrieved_files = self._get_retrieved_files()

        # --- Check required files -----------------------------------------
        if MODEL_FILE not in retrieved_files:
            self.logger.error("%s not found in retrieved files", MODEL_FILE)
            return self.exit_codes.ERROR_MISSING_MODEL

        if METADATA_FILE not in retrieved_files:
            self.logger.error("%s not found in retrieved files", METADATA_FILE)
            return self.exit_codes.ERROR_MISSING_METADATA

        # --- Decode metadata JSON -----------------------------------------
        try:
            metadata_content = self.retrieved.get_object_content(
                METADATA_FILE, mode="r"
            )
            metadata_raw = json.loads(metadata_content)
        except (json.JSONDecodeError, ValueError) as exc:
            self.logger.error("Failed to parse %s: %s", METADATA_FILE, exc)
            return self.exit_codes.ERROR_INVALID_METADATA

        # --- Validate metadata schema ------------------------------------
        if not isinstance(metadata_raw, dict):
            self.logger.error(
                "Metadata is not a mapping: %s", type(metadata_raw).__name__
            )
            return self.exit_codes.ERROR_INVALID_METADATA

        _REQUIRED_STRING_FIELDS = (
            "foundation_family",
            "foundation_key",
            "foundation_url",
            "foundation_license",
            "foundation_source",
            "model_hash",
        )
        for field in _REQUIRED_STRING_FIELDS:
            if field not in metadata_raw:
                self.logger.error("Metadata missing required field: %s", field)
                return self.exit_codes.ERROR_INVALID_METADATA
            if not isinstance(metadata_raw[field], str):
                self.logger.error(
                    "Metadata field %s has wrong type: %s (expected str)",
                    field,
                    type(metadata_raw[field]).__name__,
                )
                return self.exit_codes.ERROR_INVALID_METADATA

        expected_hash: str = metadata_raw["model_hash"]
        if not (
            len(expected_hash) == 64
            and all(c in "0123456789abcdef" for c in expected_hash)
        ):
            self.logger.error(
                "Metadata model_hash is not a valid SHA-256 hex string: %s",
                expected_hash,
            )
            return self.exit_codes.ERROR_INVALID_METADATA

        # --- Hash verification --------------------------------------------
        model_bytes = self.retrieved.get_object_content(MODEL_FILE, mode="rb")
        with tempfile.NamedTemporaryFile(suffix=".model") as tmp:
            tmp.write(model_bytes)
            tmp.flush()
            computed_hash = MaceModelData.calculate_hash(tmp.name)

        if computed_hash != expected_hash:
            self.logger.error(
                "Hash mismatch: computed %s, expected %s",
                computed_hash,
                expected_hash,
            )
            return self.exit_codes.ERROR_HASH_MISMATCH

        metadata: dict[str, object] = metadata_raw

        # --- Create MaceModelData node ------------------------------------
        with tempfile.NamedTemporaryFile(suffix=".model") as tmp:
            tmp.write(model_bytes)
            tmp.flush()
            model = MaceModelData(
                file=tmp.name,
                filename=MODEL_FILE,
            )

        model.update_metadata(metadata)
        self.out("model", model)

        # --- Emit metadata Dict -------------------------------------------
        self.out("foundation_metadata", Dict(dict(metadata)))

        return ExitCode(0)
