from __future__ import annotations

from aiida.common.exceptions import ValidationError
from aiida.plugins import DataFactory
import numpy as np
import pytest

from aiida_mace.data.descriptor import MaceDescriptorData


def descriptor_metadata(**overrides) -> dict:
    metadata = {
        "schema_version": 1,
        "source_uuid": "11111111-1111-1111-1111-111111111111",
        "source_type": "trajectory",
        "model_uuid": "22222222-2222-2222-2222-222222222222",
        "model_hash": "a" * 64,
        "model_type": "MACE",
        "head_requested": "Default",
        "head_effective": "Default",
        "device": "cpu",
        "default_dtype": "float64",
        "invariants_only": True,
        "num_layers_requested": -1,
        "num_layers_effective": 2,
        "n_frames": 2,
        "n_atoms": 3,
        "n_features": 4,
        "descriptor_dtype": "float64",
        "mace_version": "0.3-test",
    }
    metadata.update(overrides)
    return metadata


def make_descriptor_data(
    *,
    descriptors=None,
    atomic_numbers=None,
    frame_indices=None,
    source_stepids=None,
    **metadata_overrides,
) -> MaceDescriptorData:
    if descriptors is None:
        descriptors = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    if atomic_numbers is None:
        atomic_numbers = np.array([8, 1, 1], dtype=np.int64)
    if frame_indices is None:
        frame_indices = np.array([0, 1], dtype=np.int64)
    if source_stepids is None:
        source_stepids = np.array([0, 10], dtype=np.int64)
    return MaceDescriptorData.from_arrays(
        descriptors=descriptors,
        atomic_numbers=atomic_numbers,
        frame_indices=frame_indices,
        source_stepids=source_stepids,
        metadata=descriptor_metadata(**metadata_overrides),
    )


def test_valid_descriptor_data_stores_contract(aiida_profile_clean) -> None:
    node = make_descriptor_data().store()
    assert node.get_array("descriptors").shape == (2, 3, 4)
    assert node.get_array("atomic_numbers").tolist() == [8, 1, 1]
    assert node.get_array("frame_indices").tolist() == [0, 1]
    assert node.get_array("source_stepids").tolist() == [0, 10]
    assert node.source_uuid == "11111111-1111-1111-1111-111111111111"
    assert node.model_type == "MACE"
    assert node.head_effective == "Default"
    assert node.invariants_only is True


def test_descriptor_data_entry_point() -> None:
    assert DataFactory("mace.descriptor") is MaceDescriptorData


def test_nonfinite_descriptors_are_rejected(aiida_profile_clean) -> None:
    node = make_descriptor_data()
    values = node.get_array("descriptors")
    values[0, 0, 0] = np.nan
    node.set_array("descriptors", values)
    with pytest.raises(ValidationError, match="finite"):
        node.store()


def test_frame_indices_must_be_source_ordinals(aiida_profile_clean) -> None:
    node = make_descriptor_data()
    node.set_array("frame_indices", np.array([1, 0], dtype=np.int64))
    with pytest.raises(ValidationError, match="0..N-1"):
        node.store()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("model_type", "DipoleMACE", "model_type"),
        ("head_effective", "Other", "heads differ"),
        ("default_dtype", "float16", "default_dtype"),
        ("n_frames", 3, "n_frames"),
    ],
)
def test_invalid_metadata_is_rejected(
    aiida_profile_clean, key: str, value: object, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        make_descriptor_data(**{key: value})


def test_single_frame_structure_source_is_valid(aiida_profile_clean) -> None:
    descriptors = np.arange(12, dtype=np.float64).reshape(1, 3, 4)
    node = make_descriptor_data(
        descriptors=descriptors,
        frame_indices=np.array([0], dtype=np.int64),
        source_stepids=np.array([0], dtype=np.int64),
        source_type="structure",
        n_frames=1,
    ).store()
    assert node.source_type == "structure"
    assert node.get_array("descriptors").shape == (1, 3, 4)


def test_multiple_frames_trajectory_source_is_valid(aiida_profile_clean) -> None:
    descriptors = np.arange(36, dtype=np.float64).reshape(3, 3, 4)
    node = make_descriptor_data(
        descriptors=descriptors,
        frame_indices=np.array([0, 1, 2], dtype=np.int64),
        source_stepids=np.array([0, 5, 10], dtype=np.int64),
        n_frames=3,
    ).store()
    assert node.get_array("frame_indices").tolist() == [0, 1, 2]


def test_unsorted_atomic_numbers_are_preserved(aiida_profile_clean) -> None:
    atomic_numbers = np.array([1, 8, 1], dtype=np.int64)
    node = make_descriptor_data(atomic_numbers=atomic_numbers).store()
    assert node.get_array("atomic_numbers").tolist() == [1, 8, 1]


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((2, 3), "non-empty shape"),
        ((0, 3, 4), "non-empty shape"),
        ((2, 0, 4), "non-empty shape"),
        ((2, 3, 0), "non-empty shape"),
    ],
)
def test_invalid_descriptor_shapes_are_rejected(
    aiida_profile_clean, shape: tuple[int, ...], message: str
) -> None:
    descriptors = np.zeros(shape, dtype=np.float64)
    n_frames = shape[0] if len(shape) > 0 else 0
    n_atoms = shape[1] if len(shape) > 1 else 3
    n_features = shape[2] if len(shape) > 2 else 4
    with pytest.raises(ValidationError, match=message):
        make_descriptor_data(
            descriptors=descriptors,
            atomic_numbers=np.ones(max(n_atoms, 1), dtype=np.int64)[:n_atoms]
            if n_atoms > 0
            else np.array([], dtype=np.int64),
            frame_indices=np.arange(n_frames, dtype=np.int64)
            if n_frames > 0
            else np.array([], dtype=np.int64),
            source_stepids=np.arange(n_frames, dtype=np.int64)
            if n_frames > 0
            else np.array([], dtype=np.int64),
            n_frames=n_frames if n_frames > 0 else 0,
            n_atoms=n_atoms if n_atoms > 0 else 0,
            n_features=n_features if n_features > 0 else 0,
        )


def test_non_floating_descriptors_are_rejected(aiida_profile_clean) -> None:
    descriptors = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
    with pytest.raises(ValidationError, match="floating"):
        make_descriptor_data(
            descriptors=descriptors,
            descriptor_dtype="int64",
        )


@pytest.mark.parametrize(
    ("atomic_numbers", "message"),
    [
        (np.array([8.0, 1.0, 1.0], dtype=np.float64), "integers"),
        (np.array([8, 1], dtype=np.int64), r"shape \(A,\)"),
        (np.array([8, 1, 0], dtype=np.int64), "positive"),
        (np.array([True, False, True]), "integers"),
    ],
)
def test_invalid_atomic_numbers_are_rejected(
    aiida_profile_clean, atomic_numbers: np.ndarray, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        make_descriptor_data(atomic_numbers=atomic_numbers)


@pytest.mark.parametrize(
    ("source_stepids", "message"),
    [
        (np.array([0.0, 10.0], dtype=np.float64), "integers"),
        (np.array([0], dtype=np.int64), r"shape \(N,\)"),
        (np.array([True, False]), "integers"),
    ],
)
def test_invalid_source_stepids_are_rejected(
    aiida_profile_clean, source_stepids: np.ndarray, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        make_descriptor_data(source_stepids=source_stepids)


def test_structure_source_requires_single_frame(aiida_profile_clean) -> None:
    with pytest.raises(ValidationError, match="one frame"):
        make_descriptor_data(source_type="structure")


def test_structure_source_stepids_must_be_zero(aiida_profile_clean) -> None:
    descriptors = np.arange(12, dtype=np.float64).reshape(1, 3, 4)
    with pytest.raises(ValidationError, match="source_stepids"):
        make_descriptor_data(
            descriptors=descriptors,
            frame_indices=np.array([0], dtype=np.int64),
            source_stepids=np.array([5], dtype=np.int64),
            source_type="structure",
            n_frames=1,
        )


def test_missing_required_attribute_is_rejected(aiida_profile_clean) -> None:
    metadata = descriptor_metadata()
    del metadata["mace_version"]
    with pytest.raises(ValidationError, match="missing descriptor attributes"):
        MaceDescriptorData.from_arrays(
            descriptors=np.arange(24, dtype=np.float64).reshape(2, 3, 4),
            atomic_numbers=np.array([8, 1, 1], dtype=np.int64),
            frame_indices=np.array([0, 1], dtype=np.int64),
            source_stepids=np.array([0, 10], dtype=np.int64),
            metadata=metadata,
        )


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("n_atoms", True, "n_atoms"),
        ("n_features", 4.0, "n_features"),
        ("schema_version", True, "schema_version"),
        ("num_layers_requested", True, "num_layers_requested"),
        ("num_layers_effective", True, "num_layers_effective"),
        ("num_layers_requested", 0, "num_layers_requested"),
        ("num_layers_effective", 0, "num_layers_effective"),
        ("num_layers_requested", -2, "num_layers_requested"),
        ("model_hash", "g" * 64, "model_hash"),
        ("model_hash", "a" * 63, "model_hash"),
        ("descriptor_dtype", "float32", "descriptor_dtype"),
        ("source_type", "ensemble", "source_type"),
        ("device", "", "device"),
        ("invariants_only", "yes", "invariants_only"),
        ("head_effective", "", "head_effective"),
        ("source_uuid", "", "source_uuid"),
    ],
)
def test_additional_invalid_metadata_is_rejected(
    aiida_profile_clean, key: str, value: object, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        make_descriptor_data(**{key: value})


def test_typed_properties_expose_identity_fields(aiida_profile_clean) -> None:
    node = make_descriptor_data(
        head_requested=None,
        num_layers_requested=1,
        num_layers_effective=1,
    )
    assert node.source_type == "trajectory"
    assert node.model_uuid == "22222222-2222-2222-2222-222222222222"
    assert node.model_hash == "a" * 64
    assert node.head_requested is None
    assert node.num_layers_requested == 1
    assert node.num_layers_effective == 1
