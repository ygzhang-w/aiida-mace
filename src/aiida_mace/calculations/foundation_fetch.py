"""FoundationModelFetchCalculation: download a MACE foundation model via a helper script."""

from __future__ import annotations

import io
import json
from pathlib import Path

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJob, CalcJobProcessSpec
from aiida.orm import Bool, Dict, Str

from aiida_mace.foundations import get_foundation_model_spec
from aiida_mace.data.model import MaceModelData

MODEL_OUTPUT = "foundation.model"
METADATA_OUTPUT = "foundation_metadata.json"
REQUEST_FILE = "foundation_request.json"
HELPER_SCRIPT = "fetch_foundation_model.py"
DEFAULT_TIMEOUT = 300


class FoundationModelFetchCalculation(CalcJob):
    """CalcJob that downloads a MACE foundation model.

    Resolves the model URL from the Task 1 foundation registry (or an
    explicit ``source_url`` override), stages a stdlib download helper,
    and retrieves the model file together with its provenance metadata.
    """

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        spec.input(
            "family",
            valid_type=Str,
            help="Foundation model family, e.g. 'mace_mp', 'mace_mpa'.",
        )
        spec.input(
            "model_key",
            valid_type=Str,
            help="Model key within the family, e.g. 'medium-mpa-0'.",
        )
        spec.input(
            "source_url",
            valid_type=Str,
            required=False,
            help="Override URL; when set the registry URL is ignored.",
        )
        spec.input(
            "accept_license",
            valid_type=Bool,
            required=False,
            help="Must be True for models whose license is not MIT.",
        )

        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.foundation_fetch_parser"
        )

        spec.inputs["metadata"]["options"]["output_filename"].default = (
            "mace-stdout.txt"
        )

        spec.output("model", required=True, valid_type=MaceModelData, help="Downloaded foundation model.")
        spec.output(
            "foundation_metadata",
            required=True,
            valid_type=Dict,
            help="Provenance metadata dict.",
        )

        spec.exit_code(
            310,
            "ERROR_MISSING_MODEL",
            "foundation.model not found in retrieved files.",
        )
        spec.exit_code(
            320,
            "ERROR_MISSING_METADATA",
            "foundation_metadata.json missing or malformed.",
        )
        spec.exit_code(
            330,
            "ERROR_HASH_MISMATCH",
            "Model hash does not match the metadata.",
        )
        spec.exit_code(
            330,
            "ERROR_INVALID_METADATA",
            "Metadata content or schema is invalid.",
        )

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage the helper script and request manifest, return CalcInfo."""
        family = self.inputs.family.value
        model_key = self.inputs.model_key.value
        spec = get_foundation_model_spec(family, model_key)

        # --- License gate -------------------------------------------------
        if spec.requires_license_acceptance:
            accepted = (
                "accept_license" in self.inputs
                and self.inputs.accept_license.value is True
            )
            if not accepted:
                raise ValueError(
                    f"Foundation model {family}/{model_key} requires "
                    f"license acceptance ({spec.license}). "
                    f"Pass accept_license=True to proceed."
                )

        # --- URL resolution -----------------------------------------------
        if "source_url" in self.inputs:
            url = self.inputs.source_url.value
            source = "source_url_override"
        else:
            url = spec.url
            source = "foundation_registry"

        # --- Stage helper script ------------------------------------------
        script_path = (
            Path(__file__).resolve().parent.parent / "utils" / HELPER_SCRIPT
        )
        with open(script_path, "rb") as handle:
            folder.create_file_from_filelike(handle, HELPER_SCRIPT)

        # --- Stage request manifest ---------------------------------------
        request = {
            "foundation_family": family,
            "foundation_key": model_key,
            "foundation_url": url,
            "foundation_license": spec.license,
            "foundation_source": source,
            "timeout_seconds": DEFAULT_TIMEOUT,
        }
        folder.create_file_from_filelike(
            io.BytesIO(json.dumps(request, sort_keys=True).encode("utf-8")),
            REQUEST_FILE,
        )

        # --- CalcInfo -----------------------------------------------------
        cmdline = [
            HELPER_SCRIPT,
            "--request", REQUEST_FILE,
            "--output", MODEL_OUTPUT,
            "--metadata-output", METADATA_OUTPUT,
        ]
        retrieve_list = [MODEL_OUTPUT, METADATA_OUTPUT]

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.cmdline_params = cmdline
        codeinfo.stdout_name = self.inputs.metadata.options.output_filename
        codeinfo.withmpi = self.inputs.metadata.options.get("withmpi", False)

        calcinfo = datastructures.CalcInfo()
        calcinfo.codes_info = [codeinfo]
        calcinfo.retrieve_list = list(retrieve_list)
        calcinfo.retrieve_list.append(self.inputs.metadata.options.output_filename)
        return calcinfo
