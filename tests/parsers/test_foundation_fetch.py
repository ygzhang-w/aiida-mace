"""Tests for FoundationModelFetchParser.

Covers: success with MaceModelData + typed foundation metadata,
missing model (310), missing metadata (320), malformed metadata (320),
and hash mismatch (330). All fixtures use local FolderData — no network.
"""
from __future__ import annotations

import hashlib
import io
import json

from aiida.common import LinkType
from aiida.orm import CalcJobNode, FolderData

from aiida_mace.parsers.foundation_fetch import FoundationModelFetchParser


# ---- helpers ----------------------------------------------------------------

_MODEL_BYTES = b"fake-foundation-model-bytes-for-testing"


def _expected_hash(data: bytes = _MODEL_BYTES) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_metadata_json(**overrides: object) -> str:
    base = {
        "foundation_family": "mace_mpa",
        "foundation_key": "medium-mpa-0",
        "foundation_url": "https://example.com/model.model",
        "foundation_license": "MIT",
        "foundation_source": "foundation_registry",
        "model_hash": _expected_hash(),
    }
    base.update(overrides)
    return json.dumps(base)


def _make_fetch_node(aiida_localhost, retrieved: FolderData) -> CalcJobNode:
    """Create a stored CalcJobNode linked to the given retrieved folder."""
    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.foundation_fetch",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("max_wallclock_seconds", 600)
    node.set_option("output_filename", "mace-stdout.txt")
    node.store()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )
    return node


def _retrieved_with_model_and_metadata(
    model_bytes: bytes = _MODEL_BYTES,
    metadata_json: str | None = None,
) -> FolderData:
    """Build a FolderData containing a model file and matching metadata."""
    if metadata_json is None:
        metadata_json = _make_metadata_json()
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(model_bytes), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO(metadata_json), "foundation_metadata.json"
    )
    return folder


# ---- success ----------------------------------------------------------------

def test_foundation_fetch_parser_success(
    aiida_profile_clean, aiida_localhost, tmp_path
) -> None:
    """Parser produces a MaceModelData node with typed foundation fields
    and a foundation_metadata Dict matching the metadata JSON."""
    retrieved = _retrieved_with_model_and_metadata()
    node = _make_fetch_node(aiida_localhost, retrieved)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    from aiida.engine import ExitCode

    assert exit_code == ExitCode(0)

    # model output is MaceModelData
    from aiida_mace.data.model import MaceModelData

    model = parser._outputs["model"]
    assert isinstance(model, MaceModelData)

    # Typed foundation attributes on the model node
    assert model.foundation_family == "mace_mpa"
    assert model.foundation_key == "medium-mpa-0"
    assert model.foundation_license == "MIT"
    assert model.foundation_source == "foundation_registry"
    assert model.model_hash == _expected_hash()

    # foundation_metadata Dict matches the JSON
    from aiida.orm import Dict

    meta = parser._outputs["foundation_metadata"]
    assert isinstance(meta, Dict)
    meta_dict = meta.get_dict()
    assert meta_dict["foundation_family"] == "mace_mpa"
    assert meta_dict["foundation_key"] == "medium-mpa-0"
    assert meta_dict["model_hash"] == _expected_hash()


# ---- error: missing model file ---------------------------------------------

def test_foundation_fetch_parser_missing_model(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Missing foundation.model returns ERROR_MISSING_MODEL (310)."""
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.StringIO(_make_metadata_json()), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code == parser.exit_codes.ERROR_MISSING_MODEL


# ---- error: missing metadata ------------------------------------------------

def test_foundation_fetch_parser_missing_metadata(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Missing foundation_metadata.json returns ERROR_MISSING_METADATA (320)."""
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code == parser.exit_codes.ERROR_MISSING_METADATA


# ---- error: malformed metadata (not valid JSON → 330) ----------------------

def test_foundation_fetch_parser_malformed_metadata(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Malformed (non-JSON) metadata returns invalid-metadata code 330."""
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO("NOT VALID JSON {{{"), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 330


# ---- error: hash mismatch ---------------------------------------------------

def test_foundation_fetch_parser_hash_mismatch(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Model hash not matching the metadata hash returns ERROR_HASH_MISMATCH (330)."""
    metadata_json = _make_metadata_json(model_hash="0" * 64)  # wrong hash
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO(metadata_json), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code == parser.exit_codes.ERROR_HASH_MISMATCH

# ---- error: metadata schema validation (all → 330) -------------------------

def test_foundation_fetch_parser_metadata_null(
    aiida_profile_clean, aiida_localhost
) -> None:
    """JSON ``null`` metadata returns invalid-metadata code 330."""
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO("null"), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 330


def test_foundation_fetch_parser_metadata_list(
    aiida_profile_clean, aiida_localhost
) -> None:
    """JSON array metadata returns invalid-metadata code 330."""
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO("[]"), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 330


def test_foundation_fetch_parser_metadata_missing_required_fields(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Metadata with a valid hash but missing required provenance fields
    (e.g. foundation_family) returns invalid-metadata code 330."""
    metadata_json = json.dumps(
        {
            "foundation_key": "medium-mpa-0",
            "foundation_url": "https://example.com/model.model",
            "foundation_license": "MIT",
            "foundation_source": "foundation_registry",
            "model_hash": _expected_hash(),
        }
    )
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO(metadata_json), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 330


def test_foundation_fetch_parser_metadata_wrong_field_types(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Metadata with wrong-typed provenance fields (int instead of str)
    returns invalid-metadata code 330."""
    metadata_json = json.dumps(
        {
            "foundation_family": 123,
            "foundation_key": "medium-mpa-0",
            "foundation_url": "https://example.com/model.model",
            "foundation_license": "MIT",
            "foundation_source": "foundation_registry",
            "model_hash": _expected_hash(),
        }
    )
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO(metadata_json), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 330


def test_foundation_fetch_parser_metadata_invalid_hash_format(
    aiida_profile_clean, aiida_localhost
) -> None:
    """Metadata with a model_hash that is not a valid SHA-256 hex string
    returns invalid-metadata code 330."""
    metadata_json = _make_metadata_json(model_hash="not-a-valid-sha256-hash")
    folder = FolderData()
    folder.base.repository.put_object_from_filelike(
        io.BytesIO(_MODEL_BYTES), "foundation.model"
    )
    folder.base.repository.put_object_from_filelike(
        io.StringIO(metadata_json), "foundation_metadata.json"
    )
    node = _make_fetch_node(aiida_localhost, folder)
    parser = FoundationModelFetchParser(node)
    exit_code = parser.parse()

    assert exit_code.status == 330
