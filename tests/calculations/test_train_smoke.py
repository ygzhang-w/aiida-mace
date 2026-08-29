"""Smoke test for TrainCalculation.

Runs a minimal 1-epoch MACE training end-to-end. Requires torch + mace-torch.
Marked ``slow`` — skip with ``pytest -m "not slow"``.

Uses CPU device to avoid Triton/CUDA JIT compilation issues on ARM64.
"""

from __future__ import annotations

from pathlib import Path

from aiida.engine import run_get_node
from aiida.orm import Dict, Float, Int, SinglefileData, Str
from aiida.plugins import CalculationFactory
import pytest

TrainCalculation = CalculationFactory("mace.train")


@pytest.fixture
def smoke_xyz_file(tmp_path: Path) -> Path:
    """Create an XYZ file with enough configs for batch_size=4 training."""
    xyz = tmp_path / "smoke_train.xyz"
    configs = []
    for i in range(8):
        d = 0.7 + 0.02 * i
        e = -31.0 - 0.1 * i
        configs.append(
            f'2\nLattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0" '
            f'energy={e} forces="0.0 0.0 0.0 0.0 0.0 0.0" '
            f'config_type=isolated pbc="T T T"\n'
            f"H 0.0 0.0 0.0\n"
            f"H 0.0 0.0 {d}\n"
        )
    xyz.write_text("".join(configs), encoding="utf-8")
    return xyz


@pytest.mark.slow
def test_train_smoke(
    aiida_profile_clean,
    mace_train_code,
    smoke_xyz_file,
) -> None:
    """Run a 1-epoch MACE training and verify outputs."""
    from aiida_mace.data.model import MaceModelData

    inputs = {
        "code": mace_train_code,
        "name": Str("smoke"),
        "train_file": SinglefileData(file=smoke_xyz_file),
        "device": Str("cpu"),
        "r_max": Float(5.0),
        "max_num_epochs": Int(1),
        "batch_size": Int(4),
        "parameters": Dict({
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
        }),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
                "max_wallclock_seconds": 600,
                "withmpi": False,
            },
        },
    }

    results, node = run_get_node(TrainCalculation, inputs)

    assert node.exit_status == 0, f"Training failed with exit status {node.exit_status}"
    assert "model" in results
    assert isinstance(results["model"], MaceModelData)
    assert "metrics" in results
    metrics = results["metrics"].get_dict()
    assert metrics["num_epochs"] >= 1
