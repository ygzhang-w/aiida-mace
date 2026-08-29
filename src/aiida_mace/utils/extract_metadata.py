"""Extract model metadata on the compute node before runtime.

Designed to run without importing heavy dependencies (torch, mace)
unless actually loading a model file via the CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ase.data import chemical_symbols


def _to_list(value: Any) -> list:
    """Best-effort conversion of tensors / tuples / lists to a plain list."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _extract_dtype(model: Any) -> str | None:
    """Return the first parameter dtype without importing torch."""
    try:
        parameter = next(model.parameters())
    except (AttributeError, StopIteration, TypeError):
        return None
    return str(parameter.dtype).removeprefix("torch.")


def extract_metadata(model: Any) -> dict[str, Any]:
    """Pull the key physics parameters out of a MACE model object.

    Parameters
    ----------
    model:
        A loaded MACE model (torch Module or equivalent duck-type).

    Returns
    -------
    dict with keys: model_type, heads, atomic_numbers, species, r_max,
    num_interactions, dtype.
    """
    atomic_numbers = _to_list(model.atomic_numbers)
    species = [chemical_symbols[int(z)] for z in atomic_numbers]

    return {
        "model_type": type(model).__name__,
        "heads": getattr(model, "heads", None),
        "atomic_numbers": atomic_numbers,
        "species": species,
        "r_max": float(model.r_max),
        "num_interactions": getattr(model, "num_interactions", None),
        "dtype": _extract_dtype(model),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI: load a torch model and write its metadata as JSON.

    Usage: python -m aiida_mace.utils.extract_metadata --model MODEL_PATH --output OUT_PATH
    """
    import argparse

    import torch  # lazy import: torch is heavy

    parser = argparse.ArgumentParser(
        description="Extract MACE model metadata to JSON.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the .model file to load.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for the JSON output file.",
    )
    args = parser.parse_args(argv)

    model = torch.load(args.model, map_location="cpu", weights_only=False)
    if hasattr(model, "eval"):
        model.eval()

    metadata = extract_metadata(model)

    payload = json.dumps(metadata, indent=2)
    Path(args.output).write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
