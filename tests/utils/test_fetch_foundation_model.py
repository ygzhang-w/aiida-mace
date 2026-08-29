"""Tests for download_foundation_model — local file:// streaming, hash, and atomic cleanup.

Every test here uses a local ``file://`` URL so no network traffic occurs.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

from aiida_mace.utils.fetch_foundation_model import download_foundation_model


def test_download_foundation_model_from_file_url(tmp_path) -> None:
    """download_foundation_model streams a local file:// URL, computes
    SHA-256, writes metadata JSON, and removes the .part temp file."""
    source = tmp_path / "source.model"
    source.write_bytes(b"foundation-model-bytes")
    request = tmp_path / "foundation_request.json"
    request.write_text(
        json.dumps(
            {
                "foundation_family": "mace_mpa",
                "foundation_key": "medium-mpa-0",
                "foundation_url": source.as_uri(),
                "foundation_license": "MIT",
                "foundation_source": "source_url_override",
                "timeout_seconds": 5,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "foundation.model"
    metadata_path = tmp_path / "foundation_metadata.json"

    metadata = download_foundation_model(request, output, metadata_path)

    assert output.read_bytes() == source.read_bytes()
    assert metadata["model_hash"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads(metadata_path.read_text()) == metadata
    assert not (tmp_path / "foundation.model.part").exists()


def test_download_foundation_model_metadata_fields(tmp_path) -> None:
    """download_foundation_model copies all request fields into the metadata dict."""
    source = tmp_path / "source.model"
    source.write_bytes(b"model-data")
    request = tmp_path / "req.json"
    request.write_text(
        json.dumps(
            {
                "foundation_family": "mace_mp",
                "foundation_key": "medium",
                "foundation_url": source.as_uri(),
                "foundation_license": "MIT",
                "foundation_source": "foundation_registry",
                "timeout_seconds": 5,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out.model"
    metadata_path = tmp_path / "meta.json"

    metadata = download_foundation_model(request, output, metadata_path)

    assert metadata["foundation_family"] == "mace_mp"
    assert metadata["foundation_key"] == "medium"
    assert metadata["foundation_license"] == "MIT"
    assert metadata["foundation_source"] == "foundation_registry"
    assert metadata["foundation_url"] == source.as_uri()
    assert "model_hash" in metadata


def test_download_foundation_model_cleans_up_part_file_on_failure(tmp_path) -> None:
    """On download failure the .part temp file is removed, not left behind."""
    request = tmp_path / "req.json"
    request.write_text(
        json.dumps(
            {
                "foundation_family": "mace_mp",
                "foundation_key": "medium",
                "foundation_url": "file:///nonexistent/path/model.bin",
                "foundation_license": "MIT",
                "foundation_source": "foundation_registry",
                "timeout_seconds": 5,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out.model"
    metadata_path = tmp_path / "meta.json"



    with pytest.raises(Exception):
        download_foundation_model(request, output, metadata_path)

    assert not (tmp_path / "out.model.part").exists()
    assert not output.exists()

def _make_request_json(
    tmp_path, *, url: str, extra: dict[str, object] | None = None
) -> pathlib.Path:
    """Write a minimal foundation request JSON and return its path."""
    body: dict[str, object] = {
        "foundation_family": "mace_mp",
        "foundation_key": "medium",
        "foundation_url": url,
        "foundation_license": "MIT",
        "foundation_source": "foundation_registry",
        "timeout_seconds": 5,
    }
    if extra:
        body.update(extra)
    request = tmp_path / "req.json"
    request.write_text(json.dumps(body), encoding="utf-8")
    return request


def test_download_foundation_model_cleans_up_both_artifacts_on_metadata_failure(
    tmp_path,
) -> None:
    """When the metadata write fails, BOTH the finalized model AND the .part
    temp file must be removed — not just the .part."""
    source = tmp_path / "source.model"
    source.write_bytes(b"model-data")
    request = _make_request_json(tmp_path, url=source.as_uri())
    output = tmp_path / "out.model"
    # metadata_path points to an existing directory so write_text fails
    metadata_path = tmp_path / "metadata_dir"
    metadata_path.mkdir()

    with pytest.raises(IsADirectoryError):
        download_foundation_model(request, output, metadata_path)

    assert not output.exists(), "finalized model left behind after metadata failure"
    assert not (tmp_path / "out.model.part").exists()


def test_download_foundation_model_rejects_html_body_bytes(tmp_path) -> None:
    """A file containing HTML is rejected even when the Content-Type header
    does not say text/html (e.g. file:// URLs get text/plain)."""
    source = tmp_path / "source.model"
    source.write_bytes(b"<html><body>Error 404</body></html>")
    request = _make_request_json(tmp_path, url=source.as_uri())
    output = tmp_path / "out.model"
    metadata_path = tmp_path / "meta.json"

    with pytest.raises(RuntimeError, match="HTML"):
        download_foundation_model(request, output, metadata_path)

    assert not output.exists()
    assert not (tmp_path / "out.model.part").exists()


def test_download_foundation_model_rejects_oversized_response(tmp_path) -> None:
    """A response exceeding ``max_size_bytes`` is aborted and cleaned up."""
    source = tmp_path / "source.model"
    source.write_bytes(b"x" * 2000)
    request = _make_request_json(
        tmp_path, url=source.as_uri(), extra={"max_size_bytes": 1000}
    )
    output = tmp_path / "out.model"
    metadata_path = tmp_path / "meta.json"

    with pytest.raises(Exception):
        download_foundation_model(request, output, metadata_path)

    assert not output.exists()
    assert not (tmp_path / "out.model.part").exists()
