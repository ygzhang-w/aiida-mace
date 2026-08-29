"""Download a MACE foundation model from a URL with streaming and integrity checks.

This helper runs on the compute node.  It uses only the standard library
(``urllib.request``) so it works without extra dependencies.  The download is
streamed to a ``.part`` temporary file and atomically renamed on success; on
failure the partial file is cleaned up.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request


def download_foundation_model(
    request_path: str | Path,
    output_path: str | Path,
    metadata_path: str | Path,
) -> dict[str, object]:
    """Download a foundation model following a request manifest.

    Parameters
    ----------
    request_path:
        JSON file with keys ``foundation_family``, ``foundation_key``,
        ``foundation_url``, ``foundation_license``, ``foundation_source``,
        and ``timeout_seconds``.
    output_path:
        Destination for the downloaded model file.
    metadata_path:
        Destination for the metadata JSON that records provenance and hash.

    Returns
    -------
    dict
        The metadata written to *metadata_path*.
    """
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    output = Path(output_path)
    temporary = output.with_suffix(output.suffix + ".part")
    metadata_out = Path(metadata_path)
    digest = hashlib.sha256()
    max_size = int(request.get("max_size_bytes", 2 * 1024 * 1024 * 1024))
    success = False
    try:
        with urllib.request.urlopen(
            request["foundation_url"], timeout=int(request["timeout_seconds"])
        ) as response, temporary.open("wb") as handle:
            content_type = response.headers.get("Content-Type", "")
            if "text/html" in content_type.lower():
                raise RuntimeError("Foundation model URL returned HTML")
            total_bytes = 0
            first_chunk = True
            while block := response.read(256 * 1024):
                if first_chunk:
                    first_chunk = False
                    stripped = block.lstrip()
                    low = stripped[:15].lower()
                    if low.startswith(b"<html") or low.startswith(b"<!doctype html"):
                        raise RuntimeError("Foundation model body contains HTML")
                total_bytes += len(block)
                if total_bytes > max_size:
                    raise RuntimeError(
                        f"Downloaded size {total_bytes} exceeds max_size_bytes={max_size}"
                    )
                handle.write(block)
                digest.update(block)
        os.replace(temporary, output)
        success = True
    finally:
        if not success:
            temporary.unlink(missing_ok=True)

    metadata: dict[str, object] = {
        "foundation_family": request["foundation_family"],
        "foundation_key": request["foundation_key"],
        "foundation_url": request["foundation_url"],
        "foundation_license": request["foundation_license"],
        "foundation_source": request["foundation_source"],
        "model_hash": digest.hexdigest(),
    }
    metadata_temp = metadata_out.with_suffix(metadata_out.suffix + ".part")
    try:
        metadata_temp.write_text(
            json.dumps(metadata, sort_keys=True), encoding="utf-8"
        )
        os.replace(metadata_temp, metadata_out)
    except BaseException:
        output.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
        metadata_out.unlink(missing_ok=True)
        raise
    return metadata


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the foundation-model download helper.

    Usage::

        python fetch_foundation_model.py \\
            --request foundation_request.json \\
            --output foundation.model \\
            --metadata-output foundation_metadata.json
    """
    parser = argparse.ArgumentParser(
        description="Download a MACE foundation model and write provenance metadata.",
    )
    parser.add_argument(
        "--request",
        required=True,
        help="Path to the JSON request manifest.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination path for the downloaded model.",
    )
    parser.add_argument(
        "--metadata-output",
        required=True,
        help="Destination path for the metadata JSON.",
    )
    args = parser.parse_args(argv)
    download_foundation_model(args.request, args.output, args.metadata_output)


if __name__ == "__main__":
    main()
