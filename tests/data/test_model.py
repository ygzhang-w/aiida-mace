from __future__ import annotations

import hashlib

from aiida_mace.data.model import MaceModelData


def test_model_data_hashes_file(tiny_model_file) -> None:
    node = MaceModelData.from_local(tiny_model_file, model_type="MACE", mace_version="0.3-test")
    expected = hashlib.sha256(tiny_model_file.read_bytes()).hexdigest()
    assert node.model_hash == expected
    assert node.mace_metadata["model_type"] == "MACE"
    assert node.mace_metadata["mace_version"] == "0.3-test"


def test_model_data_uses_requested_filename(tiny_model_file) -> None:
    node = MaceModelData.from_local(tiny_model_file, filename="stored.model")
    assert node.filename == "stored.model"


def test_typed_properties_default_to_none(tiny_model_file) -> None:
    node = MaceModelData.from_local(tiny_model_file)
    assert node.model_type is None
    assert node.heads is None
    assert node.atomic_numbers is None
    assert node.species is None
    assert node.r_max is None


def test_update_metadata_sets_typed_and_raw(tiny_model_file) -> None:
    node = MaceModelData.from_local(tiny_model_file)
    meta = {
        "model_type": "MACE",
        "heads": ["default"],
        "atomic_numbers": [8, 1],
        "species": ["O", "H"],
        "r_max": 5.0,
        "extra_key": "kept",
    }
    node.update_metadata(meta)
    assert node.model_type == "MACE"
    assert node.heads == ["default"]
    assert node.atomic_numbers == [8, 1]
    assert node.species == ["O", "H"]
    assert node.r_max == 5.0
    assert node.mace_metadata == meta
    assert node.mace_metadata["extra_key"] == "kept"


def test_foundation_and_lineage_metadata_are_typed(tiny_model_file) -> None:
    """Foundation and training-lineage keys set via update_metadata must be
    readable as first-class typed properties (not only through mace_metadata)."""
    node = MaceModelData.from_local(tiny_model_file)
    metadata = {
        "foundation_family": "mace_mpa",
        "foundation_key": "medium-mpa-0",
        "foundation_url": "https://example.invalid/model",
        "foundation_license": "MIT",
        "foundation_source": "foundation_registry",
        "parent_model_uuid": "parent-uuid",
        "training_node_uuid": "training-uuid",
    }
    node.update_metadata(metadata)
    assert node.foundation_family == "mace_mpa"
    assert node.foundation_key == "medium-mpa-0"
    assert node.foundation_url == "https://example.invalid/model"
    assert node.foundation_license == "MIT"
    assert node.foundation_source == "foundation_registry"
    assert node.parent_model_uuid == "parent-uuid"
    assert node.training_node_uuid == "training-uuid"

def test_conversion_metadata_properties_are_typed(tiny_model_file) -> None:
    node = MaceModelData.from_local(tiny_model_file)
    metadata = {
        "parent_model_hash": "parent-hash",
        "conversion_node_uuid": "conversion-uuid",
        "conversion_operation": "e3nn_to_cueq",
        "source_backend": "e3nn",
        "target_backend": "cueq",
        "target_device": "cpu",
        "selected_head": "Default",
        "dtype": "float32",
    }
    node.update_metadata(metadata)
    for key, value in metadata.items():
        assert getattr(node, key) == value
