"""Real CPU smoke test for the complete MD-to-FPS selection path."""

from __future__ import annotations

import tempfile
from pathlib import Path

from aiida.engine import run_get_node
from aiida.orm import Dict, Float, Int, List, SinglefileData, Str, StructureData
from ase import Atoms
import numpy as np
import pytest

from aiida_mace.calculations.train import TrainCalculation
from aiida_mace.workflows.md_fps_select import MaceMdFpsSelectWorkChain


def write_training_set(path: Path) -> Path:
    records = []
    for index in range(8):
        distance = 0.7 + 0.02 * index
        energy = -31.0 - 0.1 * index
        records.append(
            f'2\nLattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0" '
            f'energy={energy} forces="0.0 0.0 0.0 0.0 0.0 0.0" '
            f'config_type=isolated pbc="T T T"\n'
            f'H 0.0 0.0 0.0\nH 0.0 0.0 {distance}\n'
        )
    path.write_text("".join(records), encoding="utf-8")
    return path


@pytest.mark.slow
def test_real_mace_md_descriptor_fps_pipeline(
    aiida_profile_clean,
    mace_train_code,
    md_python_code,
    descriptor_python_code,
    tmp_path: Path,
) -> None:
    training_file = SinglefileData(file=write_training_set(tmp_path / "train.xyz"))
    train_outputs, train_node = run_get_node(
        TrainCalculation,
        {
            "code": mace_train_code,
            "name": Str("selection_smoke"),
            "train_file": training_file,
            "device": Str("cpu"),
            "r_max": Float(5.0),
            "max_num_epochs": Int(1),
            "batch_size": Int(4),
            "parameters": Dict(
                dict={
                    "num_channels": 8,
                    "max_L": 0,
                    "save_cpu": True,
                    "compute_stress": False,
                    "model": "MACE",
                    "loss": "ef",
                    "energy_key": "energy",
                    "forces_key": "forces",
                    "E0s": "average",
                    "valid_fraction": 0.25,
                }
            ),
            "metadata": {
                "options": {
                    "resources": {
                        "num_machines": 1,
                        "num_mpiprocs_per_machine": 1,
                    },
                    "max_wallclock_seconds": 600,
                    "withmpi": False,
                }
            },
        },
    )
    assert train_node.is_finished_ok
    model = train_outputs["model"]
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    outputs, node = run_get_node(
        MaceMdFpsSelectWorkChain,
        {
            "model": model,
            "head": Str("Default"),
            "md": {
                "code": md_python_code,
                "structure": StructureData(ase=atoms),
                "integrator": Str("velocity_verlet"),
                "steps": Int(2),
                "timestep_fs": Float(0.2),
                "integrator_parameters": Dict(dict={}),
                "initial_temperature_K": Float(50.0),
                "trajectory_interval": Int(1),
                "statistics_interval": Int(1),
                "device": Str("cpu"),
                "default_dtype": Str("float64"),
                "metadata": {
                    "options": {
                        "resources": {
                            "num_machines": 1,
                            "num_mpiprocs_per_machine": 1,
                        },
                        "max_wallclock_seconds": 300,
                        "withmpi": False,
                    }
                },
            },
            "select": {
                "descriptors": {
                    "code": descriptor_python_code,
                    "num_layers": Int(-1),
                    "device": Str("cpu"),
                    "default_dtype": Str("float64"),
                    "metadata": {
                        "options": {
                            "resources": {
                                "num_machines": 1,
                                "num_mpiprocs_per_machine": 1,
                            },
                            "max_wallclock_seconds": 240,
                            "withmpi": False,
                        }
                    },
                },
                "aggregation": {"mode": Str("global_mean")},
                "fps": {
                    "sample_sizes": List(list=[1, 2]),
                    "seed": Int(0),
                },
                "materialize_size": Int(2),
            },
        },
    )
    assert node.is_finished_ok
    from mace.calculators import MACECalculator

    raw = outputs["select"]["descriptors_raw"]
    trajectory = outputs["md"]["trajectory"]
    selection = outputs["select"]["selection"]
    features = outputs["select"]["features"]
    selected = outputs["select"]["selected_trajectory"]
    assert raw.get_array("descriptors").shape[0] >= 2
    assert selection.get_array("sample_sizes").tolist() == [1, 2]
    assert len(set(selection.get_array("indices").tolist())) == 2
    assert len(selected.get_stepids()) == 2
    assert selected.base.attributes.get("selection_order") == "fps"
    assert raw.source_uuid == str(trajectory.uuid)
    np.testing.assert_array_equal(
        raw.get_array("atomic_numbers"),
        trajectory.get_step_structure(0).get_ase().get_atomic_numbers(),
    )
    descendants = node.called_descendants
    descriptor_processes = [
        child
        for child in descendants
        if child.process_type == "aiida.calculations:mace.descriptors"
    ]
    md_processes = [
        child
        for child in descendants
        if child.process_type == "aiida.calculations:mace.md"
    ]
    l1_processes = [
        child
        for child in descendants
        if child.process_type == "aiida.workflows:mace.fps_select"
    ]
    assert len(descriptor_processes) == 1
    descriptor_process = descriptor_processes[0]
    assert len(md_processes) == 1
    assert len(l1_processes) == 1
    md_process = md_processes[0]
    assert md_processes[0].caller.uuid == node.uuid
    assert l1_processes[0].caller.uuid == node.uuid
    assert descriptor_process.caller.uuid == l1_processes[0].uuid
    assert md_process.inputs.model.uuid == model.uuid
    assert descriptor_process.inputs.model.uuid == model.uuid
    assert md_process.inputs.head.value == "Default"
    assert descriptor_process.inputs.head.value == "Default"
    assert md_process.inputs.code.uuid != descriptor_process.inputs.code.uuid
    assert md_process.get_option("max_wallclock_seconds") == 300
    assert descriptor_process.get_option("max_wallclock_seconds") == 240
    assert raw.creator.uuid == descriptor_process.uuid
    retrieved_names = set(
        descriptor_process.outputs.retrieved.base.repository.list_object_names()
    )
    assert retrieved_names.isdisjoint(
        {
            "descriptors.npy",
            "atomic_numbers.npy",
            "frame_indices.npy",
            "source_stepids.npy",
        }
    )
    with tempfile.NamedTemporaryFile(suffix=".model") as local_model:
        with model.open(mode="rb") as source:
            local_model.write(source.read())
        local_model.flush()
        calculator = MACECalculator(
            model_paths=local_model.name,
            device="cpu",
            default_dtype="float64",
            model_type="MACE",
            head="Default",
        )
        reference = np.stack(
            [
                calculator.get_descriptors(
                    trajectory.get_step_structure(index).get_ase(),
                    invariants_only=True,
                    num_layers=-1,
                )
                for index in range(len(trajectory.get_stepids()))
            ]
        )
    np.testing.assert_allclose(
        raw.get_array("descriptors"),
        reference,
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        features.get_array("features"),
        reference.mean(axis=1),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    chosen = selection.get_array("indices")[:2]
    np.testing.assert_allclose(
        selected.get_positions(),
        trajectory.get_positions()[chosen],
    )
