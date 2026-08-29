# tests/test_descriptor_protocol.py
from __future__ import annotations

import copy

import pytest

from aiida_mace.descriptor_protocol import (
    PROTOCOL_SCHEMA_VERSION,
    build_descriptor_protocol,
    validate_descriptor_protocol,
)


def valid_protocol() -> dict:
    return build_descriptor_protocol(
        source_uuid="11111111-1111-1111-1111-111111111111",
        source_type="trajectory",
        source_stepids=[0, 10],
        atomic_numbers=[8, 1, 1],
        model_uuid="22222222-2222-2222-2222-222222222222",
        model_hash="a" * 64,
        invariants_only=True,
        num_layers=-1,
        device="cpu",
        default_dtype="float64",
        head="Default",
    )


def test_valid_protocol_is_deterministic() -> None:
    first = valid_protocol()
    second = valid_protocol()
    assert first == second
    assert first["schema_version"] == PROTOCOL_SCHEMA_VERSION == 1
    assert validate_descriptor_protocol(first) is None


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schema_version",), 2, "schema_version"),
        (("schema_version",), True, "schema_version"),
        (("source", "source_type"), "dataset", "source_type"),
        (("source", "source_type"), "structure", "exactly one frame"),
        (("source", "source_uuid"), "", "source_uuid"),
        (("source", "n_frames"), 3, "stepids"),
        (("model", "model_hash"), "bad", "model_hash"),
        (("model", "model_type"), "DipoleMACE", "model_type"),
        (("model", "model_uuid"), "", "model_uuid"),
        (("model", "model_hash"), "g" * 64, "model_hash"),
        (("calculator", "num_layers"), 0, "num_layers"),
        (("calculator", "invariants_only"), 1, "invariants_only"),
        (("calculator", "default_dtype"), "float16", "default_dtype"),
        (("calculator", "device"), "", "device"),
        (("calculator", "head"), "", "head"),
        (("output", "descriptors"), "other.npy", "output"),
    ],
)
def test_invalid_protocol_is_rejected(path, value, message) -> None:
    protocol = copy.deepcopy(valid_protocol())
    target = protocol
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    error = validate_descriptor_protocol(protocol)
    assert error is not None
    assert message in error
