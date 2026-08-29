from __future__ import annotations

from aiida.orm import ArrayData, Int, List, Str, StructureData, TrajectoryData
from ase.build import molecule
import numpy as np
import pytest

from aiida_mace.data.descriptor import MaceDescriptorData
from aiida_mace.functions.selection import (
    aggregate_mace_descriptors,
    fps_select,
    materialize_frames,
)
from aiida_mace.utils.descriptor_ops import aggregate_descriptor_array, ordered_fps



def test_global_mean_matches_hand_computation() -> None:
    raw = np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 8.0]]])
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([8, 1, 1]), "global_mean"
    )
    np.testing.assert_allclose(features, [[3.0, 14.0 / 3.0]])
    assert component_shape == (2,)
    assert species == ()


def test_per_element_mean_uses_ascending_atomic_number() -> None:
    raw = np.array([[[10.0, 20.0], [1.0, 2.0], [3.0, 6.0]]])
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([8, 1, 1]), "per_element_mean"
    )
    assert species == (1, 8)
    assert component_shape == (2, 2)
    np.testing.assert_allclose(features, [[2.0, 4.0, 10.0, 20.0]])
    np.testing.assert_allclose(
        features.reshape((1, *component_shape), order="C"),
        [[[2.0, 4.0], [10.0, 20.0]]],
    )


def test_global_mean_preserves_large_finite_float64_values() -> None:
    raw = np.full((2, 3, 2), 1e308, dtype=np.float64)
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([8, 1, 1]), "global_mean"
    )
    assert features.dtype == np.float64
    assert component_shape == (2,)
    assert species == ()
    assert np.all(np.isfinite(features))
    np.testing.assert_allclose(features, np.full((2, 2), 1e308))


def test_per_element_mean_preserves_large_finite_float64_values() -> None:
    raw = np.full((1, 4, 1), 1e308, dtype=np.float64)
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([1, 1, 8, 8]), "per_element_mean"
    )
    assert species == (1, 8)
    assert component_shape == (2, 1)
    assert np.all(np.isfinite(features))
    np.testing.assert_allclose(features, [[1e308, 1e308]])


def test_global_mean_preserves_large_finite_float32_values() -> None:
    large = np.float32(np.finfo(np.float32).max / 2.0)
    raw = np.full((1, 3, 2), large, dtype=np.float32)
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([8, 1, 1]), "global_mean"
    )
    assert np.all(np.isfinite(features))
    assert component_shape == (2,)
    assert species == ()
    np.testing.assert_allclose(features, np.full((1, 2), float(large)))


def test_global_mean_preserves_cancellation_residuals() -> None:
    raw = np.array([[[1.0e200], [-1.0e200], [1.0e-200]]], dtype=np.float64)
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([8, 1, 1]), "global_mean"
    )
    assert component_shape == (1,)
    assert species == ()
    assert np.all(np.isfinite(features))
    np.testing.assert_allclose(features, [[1.0e-200 / 3.0]], rtol=0.0, atol=0.0)


def test_per_element_mean_preserves_cancellation_residuals() -> None:
    raw = np.array(
        [[[1.0e200], [-1.0e200], [1.0e-200], [5.0]]],
        dtype=np.float64,
    )
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([1, 1, 1, 8]), "per_element_mean"
    )
    assert species == (1, 8)
    assert component_shape == (2, 1)
    assert np.all(np.isfinite(features))
    np.testing.assert_allclose(
        features, [[1.0e-200 / 3.0, 5.0]], rtol=0.0, atol=0.0
    )



def test_global_mean_preserves_float64_max_values() -> None:
    limit = np.finfo(np.float64).max
    raw = np.full((1, 3, 2), limit, dtype=np.float64)
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([8, 1, 1]), "global_mean"
    )
    assert component_shape == (2,)
    assert species == ()
    assert np.all(np.isfinite(features))
    np.testing.assert_array_equal(features, np.full((1, 2), limit))


def test_per_element_mean_preserves_float64_max_on_three_atom_species() -> None:
    limit = np.finfo(np.float64).max
    raw = np.full((1, 3, 1), limit, dtype=np.float64)
    features, component_shape, species = aggregate_descriptor_array(
        raw, np.array([1, 1, 1]), "per_element_mean"
    )
    assert species == (1,)
    assert component_shape == (1, 1)
    assert np.all(np.isfinite(features))
    np.testing.assert_array_equal(features, [[limit]])



def test_aggregation_calcfunction_records_source_metadata(
    aiida_profile_clean,
) -> None:
    raw = MaceDescriptorData.from_arrays(
        descriptors=np.arange(24, dtype=float).reshape(2, 3, 4),
        atomic_numbers=np.array([8, 1, 1]),
        frame_indices=np.array([0, 1]),
        source_stepids=np.array([0, 10]),
        metadata={
            "schema_version": 1,
            "source_uuid": "11111111-1111-1111-1111-111111111111",
            "source_type": "trajectory",
            "model_uuid": "22222222-2222-2222-2222-222222222222",
            "model_hash": "a" * 64,
            "model_type": "MACE",
            "head_requested": None,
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
        },
    ).store()
    features = aggregate_mace_descriptors(raw, Str("per_element_mean"))
    assert features.get_array("features").shape == (2, 8)
    assert features.base.attributes.get("component_shape") == [2, 4]
    assert features.base.attributes.get("species_order") == [1, 8]
    assert features.base.attributes.get("source_raw_uuid") == str(raw.uuid)


def test_ordered_fps_is_nested_and_deterministic() -> None:
    features = np.array([[0.0], [1.0], [3.0], [10.0]])
    indices, sizes, radii, start = ordered_fps(
        features, np.arange(4), [3, 1, 2, 3], seed=1
    )
    assert start == 1
    assert sizes.tolist() == [1, 2, 3]
    assert indices.tolist() == [1, 3, 2]
    assert np.all(np.diff(radii) <= 0)
    repeated, _, _, _ = ordered_fps(
        features, np.arange(4), [3, 1, 2, 3], seed=1
    )
    np.testing.assert_array_equal(repeated, indices)


def test_explicit_start_overrides_seed_and_ties_use_smallest_frame() -> None:
    features = np.array([[0.0], [-1.0], [1.0]])
    indices, _, _, start = ordered_fps(
        features, np.array([0, 1, 2]), [2], seed=99, start_index=0
    )
    assert start == 0
    assert indices.tolist() == [0, 1]


def test_duplicate_features_are_not_selected_twice() -> None:
    indices, _, radii, _ = ordered_fps(
        np.zeros((3, 2)), np.arange(3), [3], seed=0
    )
    assert indices.tolist() == [0, 1, 2]
    assert radii.tolist() == [0.0, 0.0, 0.0]


def test_ordered_fps_handles_large_finite_coordinates() -> None:
    indices, _, radii, _ = ordered_fps(
        np.array([[0.0], [1.0e200], [2.0e200]]), np.arange(3), [2], seed=0
    )
    assert indices.tolist() == [0, 2]
    assert np.all(np.isfinite(radii))
    assert radii.tolist() == [2.0e200, 1.0e200]


def test_ordered_fps_preserves_tiny_nonzero_distances() -> None:
    indices, _, radii, _ = ordered_fps(
        np.array([[0.0], [1.0e-200], [2.0e-200]]), np.arange(3), [2], seed=0
    )
    assert indices.tolist() == [0, 2]
    assert np.all(radii > 0.0)
    assert radii.tolist() == [2.0e-200, 1.0e-200]


def test_ordered_fps_preserves_mixed_tiny_and_large_distances() -> None:
    features = np.array([[0.0], [1.0e-200], [2.0e-200], [1.0e200]], dtype=np.float64)
    indices, _, radii, _ = ordered_fps(
        features, np.arange(4), [3], seed=0, start_index=0
    )
    assert indices.tolist() == [0, 3, 2]
    assert np.all(np.isfinite(radii))
    assert radii.tolist() == [1.0e200, 2.0e-200, 1.0e-200]



def test_ordered_fps_handles_opposite_sign_near_float64_limits() -> None:
    hi = float(np.finfo(np.float64).max / 2.0)
    features = np.array([[-hi], [0.0], [hi]], dtype=np.float64)
    indices, _, radii, _ = ordered_fps(
        features, np.arange(3), [3], seed=0, start_index=0
    )
    assert indices.tolist() == [0, 2, 1]
    assert np.all(np.isfinite(radii))
    np.testing.assert_allclose(radii, [2.0 * hi, hi, 0.0])



def test_ordered_fps_handles_large_representable_multi_dim_distances() -> None:
    hi = 1.0e200
    features = np.array(
        [
            [hi, 0.0],
            [-hi, 0.0],
            [0.0, hi],
        ],
        dtype=np.float64,
    )
    indices, _, radii, _ = ordered_fps(
        features, np.arange(3), [3], seed=0, start_index=0
    )
    assert indices.tolist() == [0, 1, 2]
    assert np.all(np.isfinite(radii))
    np.testing.assert_allclose(radii, [2.0e200, np.sqrt(2.0) * hi, 0.0])


def test_ordered_fps_rejects_unrepresentable_covering_radius() -> None:
    limit = np.finfo(np.float64).max
    features = np.array([[-limit], [limit], [0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="covering radius"):
        ordered_fps(features, np.arange(3), [2], seed=0, start_index=0)



@pytest.mark.parametrize("size", [1, 4])
def test_ordered_fps_boundary_sizes_have_valid_radii(size: int) -> None:
    _, sizes, radii, _ = ordered_fps(
        np.arange(4, dtype=float)[:, None], np.arange(4), [size], seed=0
    )
    assert sizes.tolist() == [size]
    assert np.all(np.isfinite(radii))
    assert np.all(radii >= 0)
    assert np.all(np.diff(radii) <= 0)


@pytest.mark.parametrize(
    ("features", "sizes", "seed", "start"),
    [
        (np.empty((0, 1), dtype=float), [1], 0, None),
        (np.empty((1, 0), dtype=float), [1], 0, None),
        (np.array([[1]], dtype=int), [1], 0, None),
        (np.array([[np.nan]]), [1], 0, None),
        (np.array([[np.inf]]), [1], 0, None),
        (np.array([[0.0]]), [], 0, None),
        (np.array([[0.0]]), [True], 0, None),
        (np.array([[0.0]]), [0], 0, None),
        (np.array([[0.0]]), [2], 0, None),
        (np.array([[0.0]]), [1], True, None),
        (np.array([[0.0]]), [1], 1.0, None),
        (np.array([[0.0]]), [1], 0, -1),
        (np.array([[0.0]]), [1], 0, 1),
    ],
)
def test_ordered_fps_rejects_invalid_inputs(features, sizes, seed, start) -> None:
    with pytest.raises(ValueError):
        ordered_fps(features, np.arange(len(features)), sizes, seed=seed, start_index=start)


def test_ordered_fps_rejects_bad_frame_indices_and_block_size() -> None:
    features = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="frame_indices"):
        ordered_fps(features, np.array([0]), [1], seed=0)
    with pytest.raises(ValueError, match="block_size"):
        ordered_fps(features, np.arange(2), [1], seed=0, block_size=0)


def test_ordered_fps_never_allocates_pairwise_matrix(monkeypatch) -> None:
    features = np.arange(5, dtype=float)[:, None]
    original_empty = np.empty
    original_full = np.full
    original_ones = np.ones

    def guard(factory):
        def checked(shape, *args, **kwargs):
            assert shape != (len(features), len(features))
            return factory(shape, *args, **kwargs)
        return checked

    monkeypatch.setattr(np, "empty", guard(original_empty))
    monkeypatch.setattr(np, "full", guard(original_full))
    monkeypatch.setattr(np, "ones", guard(original_ones))
    ordered_fps(features, np.arange(5), [5], seed=0, block_size=2)


def test_fps_calcfunction_records_effective_contract(aiida_profile_clean) -> None:
    features = ArrayData()
    features.set_array("features", np.array([[0.0], [1.0], [3.0], [10.0]]))
    features.set_array("frame_indices", np.arange(4, dtype=np.int64))
    features.base.attributes.set("source_raw_uuid", "raw-uuid")
    features.base.attributes.set("source_configurations_uuid", "source-uuid")
    features.store()
    selection = fps_select(features, List(list=[1, 3]), Int(2), Int(0))
    assert selection.get_array("indices").tolist() == [0, 3, 2]
    assert selection.get_array("sample_sizes").tolist() == [1, 3]
    assert selection.base.attributes.get("effective_start_index") == 0
    assert selection.base.attributes.get("source_raw_uuid") == "raw-uuid"
    assert selection.base.attributes.get("source_configurations_uuid") == "source-uuid"
    assert selection.base.attributes.get("source_features_uuid") == str(features.uuid)


def test_fps_calcfunction_uses_omitted_seed(aiida_profile_clean) -> None:
    features = ArrayData()
    features.set_array("features", np.array([[0.0], [2.0]]))
    features.set_array("frame_indices", np.arange(2, dtype=np.int64))
    features.base.attributes.set("source_raw_uuid", "raw-uuid")
    features.base.attributes.set("source_configurations_uuid", "source-uuid")
    selection = fps_select(features, List(list=[1]))
    assert selection.get_array("indices").tolist() == [0]
    assert selection.base.attributes.get("seed") == 0


def make_trajectory() -> TrajectoryData:
    atoms = molecule("H2O")
    trajectory = TrajectoryData()
    trajectory.set_trajectory(
        symbols=atoms.get_chemical_symbols(),
        positions=np.stack(
            [atoms.positions, atoms.positions + 0.1, atoms.positions + 0.2]
        ).astype(float),
        stepids=np.array([0, 10, 20], dtype=int),
        cells=np.stack([atoms.cell.array] * 3).astype(float),
        times=np.array([0.0, 1.0, 2.0]),
        velocities=np.ones((3, len(atoms), 3), dtype=float),
        pbc=(False, False, False),
    )
    trajectory.set_array("potential_energy", np.array([0.0, 1.0, 2.0]))
    trajectory.set_array("forces", np.arange(27, dtype=float).reshape(3, 3, 3))
    trajectory.base.attributes.set("units", {"potential_energy": "eV"})
    return trajectory


def make_selection(source_uuid: str) -> ArrayData:
    selection = ArrayData()
    selection.set_array("indices", np.array([2, 0, 1], dtype=np.int64))
    selection.set_array("sample_sizes", np.array([1, 2, 3], dtype=np.int64))
    selection.set_array("covering_radii", np.array([2.0, 1.0, 0.0]))
    selection.base.attributes.set("source_configurations_uuid", source_uuid)
    return selection


def test_materialize_trajectory_preserves_arrays_in_fps_order(
    aiida_profile_clean,
) -> None:
    trajectory = make_trajectory().store()
    selection = make_selection(str(trajectory.uuid)).store()
    outputs = materialize_frames(trajectory, selection, Int(2))
    selected = outputs["selected_trajectory"]
    assert selected.get_stepids().tolist() == [20, 0]
    assert selected.get_array("potential_energy").tolist() == [2.0, 0.0]
    np.testing.assert_array_equal(
        selected.get_array("forces"), trajectory.get_array("forces")[[2, 0]]
    )
    assert selected.base.attributes.get("units") == {"potential_energy": "eV"}
    assert selected.base.attributes.get("selection_order") == "fps"
    np.testing.assert_array_equal(
        selected.get_positions(), trajectory.get_positions()[[2, 0]]
    )
    np.testing.assert_array_equal(
        selected.get_cells(), trajectory.get_cells()[[2, 0]]
    )
    np.testing.assert_array_equal(
        selected.get_times(), trajectory.get_times()[[2, 0]]
    )
    np.testing.assert_array_equal(
        selected.get_velocities(), trajectory.get_velocities()[[2, 0]]
    )
    assert selected.pbc == trajectory.pbc
    assert selected.get_array("source_frame_indices").tolist() == [2, 0]
    assert selected.base.attributes.get("source_trajectory_uuid") == str(
        trajectory.uuid
    )


def test_materialize_rejects_different_source(aiida_profile_clean) -> None:
    trajectory = make_trajectory().store()
    selection = make_selection("different-uuid").store()
    with pytest.raises(ValueError, match="source UUID"):
        materialize_frames(trajectory, selection, Int(1))


def test_materialize_structure_returns_typed_clone(aiida_profile_clean) -> None:
    structure = StructureData(ase=molecule("H2O")).store()
    selection = make_selection(str(structure.uuid))
    selection.set_array("indices", np.array([0], dtype=np.int64))
    selection.set_array("sample_sizes", np.array([1], dtype=np.int64))
    selection.set_array("covering_radii", np.array([0.0]))
    selection.store()
    outputs = materialize_frames(structure, selection, Int(1))
    selected = outputs["selected_structure"]
    assert selected.get_formula() == structure.get_formula()
    assert selected.uuid != structure.uuid
    assert selected.base.attributes.get("source_frame_index") == 0


def test_materialize_trajectory_preserves_legacy_absent_pbc(
    aiida_profile_clean,
) -> None:
    atoms = molecule("H2O")
    trajectory = TrajectoryData()
    trajectory.set_trajectory(
        symbols=atoms.get_chemical_symbols(),
        positions=np.stack(
            [atoms.positions, atoms.positions + 0.1, atoms.positions + 0.2]
        ).astype(float),
        stepids=np.array([0, 10, 20], dtype=int),
        cells=np.stack([atoms.cell.array] * 3).astype(float),
        times=np.array([0.0, 1.0, 2.0]),
        pbc=(False, False, False),
    )
    # Simulate legacy trajectory without a pbc attribute.
    trajectory.base.attributes.delete("pbc")
    assert trajectory.pbc is None
    trajectory.store()
    selection = make_selection(str(trajectory.uuid)).store()
    outputs = materialize_frames(trajectory, selection, Int(2))
    selected = outputs["selected_trajectory"]
    assert selected.pbc is None
    assert selected.get_stepids().tolist() == [20, 0]
    assert selected.base.attributes.get("selection_order") == "fps"
    np.testing.assert_array_equal(
        selected.get_positions(), trajectory.get_positions()[[2, 0]]
    )
    assert selected.uuid != trajectory.uuid
    assert trajectory.pbc is None