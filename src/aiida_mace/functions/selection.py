"""AiiDA calcfunctions for MACE descriptor selection."""

from __future__ import annotations

from aiida.engine import calcfunction
from aiida.orm import ArrayData, Data, Int, List, Str, StructureData, TrajectoryData

import numpy as np

from aiida_mace.data.descriptor import MaceDescriptorData
from aiida_mace.utils.descriptor_ops import aggregate_descriptor_array, ordered_fps


@calcfunction
def aggregate_mace_descriptors(
    descriptors_raw: MaceDescriptorData,
    mode: Str = "global_mean",
) -> ArrayData:
    features, component_shape, species_order = aggregate_descriptor_array(
        descriptors_raw.get_array("descriptors"),
        descriptors_raw.get_array("atomic_numbers"),
        mode.value,
    )
    output = ArrayData()
    output.set_array("features", features)
    output.set_array(
        "frame_indices", descriptors_raw.get_array("frame_indices").copy()
    )
    output.base.attributes.set("schema_version", 1)
    output.base.attributes.set("mode", mode.value)
    output.base.attributes.set("component_shape", list(component_shape))
    output.base.attributes.set("species_order", list(species_order))
    output.base.attributes.set("flatten_order", "C")
    output.base.attributes.set("source_raw_uuid", str(descriptors_raw.uuid))
    output.base.attributes.set(
        "source_configurations_uuid", descriptors_raw.source_uuid
    )
    output.base.attributes.set(
        "invariants_only", descriptors_raw.invariants_only
    )
    return output


@calcfunction
def fps_select(
    features: ArrayData,
    sample_sizes: List,
    seed: Int = 0,
    start_index: Int | None = None,
) -> ArrayData:
    indices, effective_sizes, radii, effective_start = ordered_fps(
        features.get_array("features"),
        features.get_array("frame_indices"),
        sample_sizes.get_list(),
        seed=seed.value,
        start_index=start_index.value if start_index is not None else None,
    )
    output = ArrayData()
    output.set_array("indices", indices)
    output.set_array("sample_sizes", effective_sizes)
    output.set_array("covering_radii", radii)
    output.base.attributes.set("schema_version", 1)
    output.base.attributes.set("metric", "euclidean")
    output.base.attributes.set("seed", seed.value)
    output.base.attributes.set("effective_start_index", effective_start)
    output.base.attributes.set("source_features_uuid", str(features.uuid))
    for key in ("source_raw_uuid", "source_configurations_uuid"):
        output.base.attributes.set(key, features.base.attributes.get(key))
    return output


@calcfunction
def materialize_frames(
    configurations: Data,
    selection: ArrayData,
    materialize_size: Int,
) -> dict[str, Data]:
    source_uuid = selection.base.attributes.get("source_configurations_uuid")
    if source_uuid != str(configurations.uuid):
        raise ValueError("selection source UUID does not match configurations")
    sizes = selection.get_array("sample_sizes")
    size = materialize_size.value
    if size not in sizes.tolist():
        raise ValueError("materialize_size is not an effective sample size")
    indices = selection.get_array("indices")[:size]
    if isinstance(configurations, StructureData):
        if size != 1 or indices.tolist() != [0]:
            raise ValueError("StructureData materialization only supports index 0")
        selected = configurations.clone()
        selected.base.attributes.set("source_frame_index", 0)
        selected.base.attributes.set("selection_order", "fps")
        return {"selected_structure": selected}
    if not isinstance(configurations, TrajectoryData):
        raise TypeError("configurations must be StructureData or TrajectoryData")

    source_pbc = configurations.base.attributes.get("pbc", None)
    selected = TrajectoryData()
    cells = configurations.get_cells()
    times = configurations.get_times()
    velocities = configurations.get_velocities()
    selected.set_trajectory(
        symbols=list(configurations.symbols),
        positions=configurations.get_positions()[indices].copy(),
        stepids=configurations.get_stepids()[indices].copy(),
        cells=None if cells is None else cells[indices].copy(),
        times=None if times is None else times[indices].copy(),
        velocities=None if velocities is None else velocities[indices].copy(),
        pbc=(False, False, False) if source_pbc is None else source_pbc,
    )
    if source_pbc is None:
        selected.base.attributes.delete("pbc")
    standard = {"positions", "steps", "cells", "times", "velocities"}
    n_frames = len(configurations.get_stepids())
    for name in configurations.get_arraynames():
        if name in standard:
            continue
        array = configurations.get_array(name)
        if array.ndim > 0 and array.shape[0] == n_frames:
            selected.set_array(name, array[indices].copy())
        else:
            selected.set_array(name, array.copy())
    internal = {key for key in configurations.base.attributes.all if key.startswith("array|")}
    for key, value in configurations.base.attributes.all.items():
        if key not in internal and key not in {"symbols", "pbc"}:
            selected.base.attributes.set(key, value)
    selected.set_array("source_frame_indices", indices.astype(np.int64))
    selected.base.attributes.set("selection_order", "fps")
    selected.base.attributes.set("source_trajectory_uuid", str(configurations.uuid))
    return {"selected_trajectory": selected}