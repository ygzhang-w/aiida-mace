from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest_plugins = ["aiida.tools.pytest_fixtures"]


def require_mace_source_path() -> Path:
    """Return the configured local MACE checkout, or skip the calling test."""
    configured = os.environ.get("MACE_SOURCE_PATH")
    if not configured:
        pytest.skip("Set MACE_SOURCE_PATH to a local MACE checkout for drift tests")
    path = Path(configured)
    if not path.exists():
        pytest.skip(f"MACE_SOURCE_PATH does not exist: {path}")
    return path


@pytest.fixture
def mace_source_path() -> Path:
    """Return the local upstream MACE checkout used for drift tests."""
    return require_mace_source_path()


@pytest.fixture
def tiny_model_file(tmp_path: Path) -> Path:
    """Create a small deterministic file that stands in for a model artifact."""
    model = tmp_path / "tiny.model"
    model.write_bytes(b"aiida-mace-model-fixture\n")
    return model


@pytest.fixture
def yaml_config_file(tmp_path: Path) -> Path:
    """Create a small MACE-style YAML config fixture."""
    config = tmp_path / "train.yaml"
    config.write_text(
        "name: tiny\n"
        "model: MACE\n"
        "r_max: 4.5\n"
        "compute_stress: true\n",
        encoding="utf-8",
    )
    return config


@pytest.fixture(scope="session")
def aiida_profile(aiida_config, aiida_profile_factory):
    """Session-scoped AiiDA profile for tests that need it."""
    with aiida_profile_factory(aiida_config) as profile:
        yield profile


@pytest.fixture(scope="function")
def fixture_sandbox():
    """Return a SandboxFolder for dry-run CalcJob tests."""
    from aiida.common.folders import SandboxFolder

    with SandboxFolder() as folder:
        yield folder


@pytest.fixture
def generate_calc_job(aiida_profile_clean):
    """Construct a CalcJob and call ``prepare_for_submission``."""

    def _generate(folder, entry_point_name, inputs=None):
        from aiida.engine.utils import instantiate_process
        from aiida.manage import get_manager
        from aiida.plugins import CalculationFactory

        manager = get_manager()
        runner = manager.get_runner()
        process_class = CalculationFactory(entry_point_name)
        process = instantiate_process(runner, process_class, **(inputs or {}))
        return process.prepare_for_submission(folder)

    return _generate


@pytest.fixture
def mace_code(aiida_code_installed):
    """Return an InstalledCode for MACE CalcJob dry-run tests."""
    import shutil

    return aiida_code_installed(
        label="mace-eval",
        default_calc_job_plugin="mace.evaluate",
        filepath_executable=shutil.which("mace_eval_configs") or "mace_eval_configs",
    )


@pytest.fixture
def mace_prepare_code(aiida_code_installed):
    """Return an InstalledCode for PrepareDataCalculation dry-run tests."""
    import shutil

    return aiida_code_installed(
        label="mace-prepare",
        default_calc_job_plugin="mace.prepare_data",
        filepath_executable=shutil.which("mace_prepare_data") or "mace_prepare_data",
    )


@pytest.fixture
def mace_train_code(aiida_code_installed):
    """Return an InstalledCode for TrainCalculation dry-run tests."""
    import shutil

    return aiida_code_installed(
        label="mace-train",
        default_calc_job_plugin="mace.train",
        filepath_executable=shutil.which("mace_run_train") or "mace_run_train",
    )


@pytest.fixture
def foundation_fetch_code(aiida_code_installed):
    """Return an InstalledCode for FoundationModelFetchCalculation dry-run tests."""
    import sys

    return aiida_code_installed(
        label="mace-foundation-fetch",
        default_calc_job_plugin="mace.foundation_fetch",
        filepath_executable=sys.executable,
    )


@pytest.fixture
def mace_select_code(aiida_code_installed):
    """Return an InstalledCode for FineTuningSelectCalculation dry-run tests."""
    import shutil

    return aiida_code_installed(
        label="mace-select",
        default_calc_job_plugin="mace.finetuning_select",
        filepath_executable=shutil.which("mace_finetuning_select") or "mace_finetuning_select",
    )


@pytest.fixture
def pretrain_xyz_file(tmp_path: Path) -> Path:
    """Create a minimal XYZ pretraining data fixture."""
    xyz = tmp_path / "pretrain.xyz"
    xyz.write_text(
        "1\nO 0.0 0.0 0.0 0.0 0.0 0.0\n"
        "2\nH 0.0 0.0 0.0 0.0 0.0 0.0\nO 1.0 0.0 0.0 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    return xyz


@pytest.fixture
def train_xyz_file(tmp_path: Path) -> Path:
    """Create a minimal XYZ training data fixture."""
    xyz = tmp_path / "train.xyz"
    xyz.write_text(
        "1\nH 0.0 0.0 0.0 0.0 0.0 0.0\n"
        "1\nH 1.0 0.0 0.0 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    return xyz


@pytest.fixture
def labeled_extxyz_file(tmp_path: Path) -> Path:
    """Create a one-frame labeled extxyz with energy and forces."""
    from ase import Atoms
    from ase.io import write
    import numpy as np

    path = tmp_path / "labeled.xyz"
    atoms = Atoms(
        "H",
        positions=[[0.0, 0.0, 0.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    atoms.info["energy"] = -1.25
    atoms.arrays["forces"] = np.zeros((1, 3), dtype=np.float64)
    write(path, atoms, format="extxyz")
    return path


@pytest.fixture
def phase_e_code_factory(aiida_code_installed):
    """Create an InstalledCode for one Phase E executable and CalcJob plugin."""
    import shutil

    def _factory(executable: str, plugin: str):
        label = f"{plugin}-{executable}".replace(".", "-").replace("_", "-")
        return aiida_code_installed(
            label=label,
            default_calc_job_plugin=plugin,
            filepath_executable=shutil.which(executable) or executable,
        )

    return _factory

@pytest.fixture
def md_python_code(aiida_code_installed):
    """Return an InstalledCode for MaceMdCalculation dry-run tests."""
    import sys

    return aiida_code_installed(
        label="mace-md",
        default_calc_job_plugin="mace.md",
        filepath_executable=sys.executable,
    )

@pytest.fixture
def neb_python_code(aiida_code_installed):
    """Return an InstalledCode for MaceNebCalculation dry-run tests."""
    import sys

    return aiida_code_installed(
        label="mace-neb",
        default_calc_job_plugin="mace.neb",
        filepath_executable=sys.executable,
    )


@pytest.fixture
def relax_python_code(aiida_code_installed):
    """Return an InstalledCode for MaceRelaxCalculation dry-run tests."""
    import sys

    return aiida_code_installed(
        label="mace-relax",
        default_calc_job_plugin="mace.relax",
        filepath_executable=sys.executable,
    )


@pytest.fixture
def descriptor_python_code(aiida_code_installed):
    """Return a Python InstalledCode for MaceDescriptorsCalculation."""
    import sys

    return aiida_code_installed(
        label="mace-descriptors",
        default_calc_job_plugin="mace.descriptors",
        filepath_executable=sys.executable,
    )