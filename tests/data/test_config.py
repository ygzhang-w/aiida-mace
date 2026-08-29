from __future__ import annotations

import json
from unittest import mock

import pytest

from aiida_mace.data.config import MaceConfigData


def test_yaml_config_parses_to_dict(yaml_config_file) -> None:
    node = MaceConfigData(yaml_config_file)
    assert node.as_dict == {
        "name": "tiny",
        "model": "MACE",
        "r_max": 4.5,
        "compute_stress": True,
    }
    assert node.normalized_dict["model"] == "MACE"


def test_json_config_parses_to_dict(tmp_path) -> None:
    config = tmp_path / "eval.json"
    config.write_text(json.dumps({"configs": "input.xyz", "batch_size": 4}), encoding="utf-8")
    node = MaceConfigData(config)
    assert node.as_dict == {"configs": "input.xyz", "batch_size": 4}


def test_non_mapping_yaml_raises_value_error(tmp_path) -> None:
    """A YAML file that parses to a list (not a mapping) must raise ValueError."""
    config = tmp_path / "bad.yaml"
    config.write_text("- item1\n- item2\n", encoding="utf-8")
    node = MaceConfigData(config)
    with pytest.raises(ValueError, match="must parse to a mapping"):
        node.as_dict


def test_non_mapping_json_raises_value_error(tmp_path) -> None:
    """A JSON file that parses to a list (not a mapping) must raise ValueError."""
    config = tmp_path / "bad.json"
    config.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    node = MaceConfigData(config)
    with pytest.raises(ValueError, match="must parse to a mapping"):
        node.as_dict


def test_normalized_dict_deep_copy(tmp_path) -> None:
    """normalized_dict must return a deep copy: mutating nested values must not corrupt the node.

    Simulates a cached as_dict (future-proofing) to prove the copy is deep.
    """
    config = tmp_path / "nested.yaml"
    config.write_text(
        "name: test\n"
        "options:\n"
        "  learning_rate: 0.01\n",
        encoding="utf-8",
    )
    node = MaceConfigData(config)
    # Parse once and pin — simulates a cached as_dict
    cached = node.as_dict
    with mock.patch.object(type(node), "as_dict", new_callable=lambda: property(lambda self: cached)):
        norm = node.normalized_dict
        norm["options"]["learning_rate"] = 999.0
        # With a shallow copy, mutating norm corrupts cached.
        # With deepcopy, cached is safe.
        assert cached["options"]["learning_rate"] == 0.01
