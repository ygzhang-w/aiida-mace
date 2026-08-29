"""Dry-run tests for FoundationModelFetchCalculation.

Verifies staged files, command line, retrieve list, registry URL resolution,
source_url override, and license-gating refusal — all without running a job.
"""
from __future__ import annotations

import pytest

from aiida.orm import Str


def test_foundation_fetch_dry_run(
    fixture_sandbox,
    generate_calc_job,
    foundation_fetch_code,
) -> None:
    """FoundationModelFetchCalculation stages the helper script and request JSON,
    produces the correct command line, and includes model + metadata in retrieve."""
    inputs = {
        "code": foundation_fetch_code,
        "family": Str("mace_mpa"),
        "model_key": Str("medium-mpa-0"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.foundation_fetch", inputs)

    # Staged files
    assert {"fetch_foundation_model.py", "foundation_request.json"} <= set(
        fixture_sandbox.get_content_list()
    )

    # Command line
    assert calc_info.codes_info[0].cmdline_params == [
        "fetch_foundation_model.py",
        "--request",
        "foundation_request.json",
        "--output",
        "foundation.model",
        "--metadata-output",
        "foundation_metadata.json",
    ]

    # Retrieve list includes model and metadata
    assert "foundation.model" in calc_info.retrieve_list
    assert "foundation_metadata.json" in calc_info.retrieve_list


def test_foundation_fetch_source_url_override(
    fixture_sandbox,
    generate_calc_job,
    foundation_fetch_code,
) -> None:
    """When source_url is set, the staged request JSON uses that URL
    instead of the registry URL, and foundation_source is source_url_override."""
    inputs = {
        "code": foundation_fetch_code,
        "family": Str("mace_mpa"),
        "model_key": Str("medium-mpa-0"),
        "source_url": Str("file:///tmp/custom.model"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    calc_info = generate_calc_job(fixture_sandbox, "mace.foundation_fetch", inputs)
    assert calc_info.codes_info[0].cmdline_params == [
        "fetch_foundation_model.py",
        "--request",
        "foundation_request.json",
        "--output",
        "foundation.model",
        "--metadata-output",
        "foundation_metadata.json",
    ]


def test_foundation_fetch_license_refusal_raises(
    fixture_sandbox,
    generate_calc_job,
    foundation_fetch_code,
) -> None:
    """A model that requires license acceptance (e.g. mace_omat) must raise
    ValueError when accept_license is not set to True."""
    inputs = {
        "code": foundation_fetch_code,
        "family": Str("mace_omat"),
        "model_key": Str("medium-omat-0"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with pytest.raises(ValueError, match="accept_license"):
        generate_calc_job(fixture_sandbox, "mace.foundation_fetch", inputs)

def test_foundation_fetch_output_types(aiida_profile_clean) -> None:
    """CalcJob declares MaceModelData and Dict as valid output types."""
    from aiida.orm import Dict
    from aiida.plugins import CalculationFactory

    from aiida_mace.data.model import MaceModelData

    process_class = CalculationFactory("mace.foundation_fetch")
    spec = process_class.spec()
    assert spec.outputs["model"].valid_type is MaceModelData
    assert spec.outputs["foundation_metadata"].valid_type is Dict


def test_foundation_fetch_staged_request_registry_fields(
    fixture_sandbox,
    generate_calc_job,
    foundation_fetch_code,
) -> None:
    """The staged foundation_request.json for a registry model contains
    the correct family, key, URL, license, and source fields."""
    import json
    from pathlib import Path

    from aiida_mace.foundations import get_foundation_model_spec

    inputs = {
        "code": foundation_fetch_code,
        "family": Str("mace_mpa"),
        "model_key": Str("medium-mpa-0"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    generate_calc_job(fixture_sandbox, "mace.foundation_fetch", inputs)

    request = json.loads(
        (Path(fixture_sandbox.abspath) / "foundation_request.json").read_text(
            encoding="utf-8"
        )
    )
    model_spec = get_foundation_model_spec("mace_mpa", "medium-mpa-0")
    assert request["foundation_family"] == "mace_mpa"
    assert request["foundation_key"] == "medium-mpa-0"
    assert request["foundation_url"] == model_spec.url
    assert request["foundation_license"] == model_spec.license
    assert request["foundation_source"] == "foundation_registry"


def test_foundation_fetch_staged_request_override_fields(
    fixture_sandbox,
    generate_calc_job,
    foundation_fetch_code,
) -> None:
    """When source_url is set, the staged request uses that URL and
    foundation_source is source_url_override."""
    import json
    from pathlib import Path

    inputs = {
        "code": foundation_fetch_code,
        "family": Str("mace_mpa"),
        "model_key": Str("medium-mpa-0"),
        "source_url": Str("file:///tmp/custom.model"),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    generate_calc_job(fixture_sandbox, "mace.foundation_fetch", inputs)

    request = json.loads(
        (Path(fixture_sandbox.abspath) / "foundation_request.json").read_text(
            encoding="utf-8"
        )
    )
    assert request["foundation_url"] == "file:///tmp/custom.model"
    assert request["foundation_source"] == "source_url_override"
    assert request["foundation_family"] == "mace_mpa"
    assert request["foundation_key"] == "medium-mpa-0"
