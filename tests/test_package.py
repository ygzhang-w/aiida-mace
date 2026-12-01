"""Focused tests for Task 1: package skeleton and importable module."""

from __future__ import annotations

import pytest


def test_package_imports():
    """aiida_mace must be importable and expose __version__."""
    import aiida_mace

    assert hasattr(aiida_mace, "__version__")


def test_version_string():
    """__version__ must be a PEP-440-ish string starting with 0.1."""
    import aiida_mace

    assert isinstance(aiida_mace.__version__, str)
    assert aiida_mace.__version__.startswith("0.1")


def test_require_mace_source_path_skips_when_unset(monkeypatch):
    """Drift tests skip unless the caller configured a checkout."""
    from tests.conftest import require_mace_source_path

    monkeypatch.delenv("MACE_SOURCE_PATH", raising=False)
    with pytest.raises(pytest.skip.Exception, match="MACE_SOURCE_PATH"):
        require_mace_source_path()


def test_require_mace_source_path_skips_when_missing(monkeypatch, tmp_path):
    """A configured checkout that is not on disk is a skip, not a fake path."""
    from tests.conftest import require_mace_source_path

    monkeypatch.setenv("MACE_SOURCE_PATH", str(tmp_path / "missing-mace"))
    with pytest.raises(pytest.skip.Exception, match="does not exist"):
        require_mace_source_path()


def test_require_mace_source_path_returns_existing_checkout(monkeypatch, tmp_path):
    """An existing MACE_SOURCE_PATH is the checkout used by drift tests."""
    from tests.conftest import require_mace_source_path

    checkout = tmp_path / "mace"
    checkout.mkdir()
    monkeypatch.setenv("MACE_SOURCE_PATH", str(checkout))
    assert require_mace_source_path() == checkout


def test_tiny_model_file_fixture(tiny_model_file):
    """The tiny_model_file fixture must create a file with expected content."""
    assert tiny_model_file.exists()
    assert tiny_model_file.read_bytes() == b"aiida-mace-model-fixture\n"


def test_yaml_config_file_fixture(yaml_config_file):
    """The yaml_config_file fixture must create a valid YAML config."""
    import yaml

    data = yaml.safe_load(yaml_config_file.read_text())
    assert data["name"] == "tiny"
    assert data["model"] == "MACE"


@pytest.mark.parametrize(
    "group",
    ["aiida.data", "aiida.calculations", "aiida.parsers", "aiida.workflows"],
)
def test_advertised_entry_points_are_importable(group: str) -> None:
    """Every aiida-mace entry point in the given group must resolve to an importable class."""
    from importlib.metadata import entry_points

    eps = entry_points(group=group)
    aiida_mace_eps = [ep for ep in eps if ep.value.startswith("aiida_mace.")]
    assert aiida_mace_eps, f"No aiida-mace entry points found in group {group!r}"
    for ep in aiida_mace_eps:
        module_path, _, attr = ep.value.partition(":")
        mod = __import__(module_path, fromlist=[attr])
        assert hasattr(mod, attr), (
            f"Entry point {ep.name}={ep.value} is advertised but "
            f"attribute {attr!r} not found in {module_path}"
        )


EXPECTED_PHASE_E_ENTRY_POINTS = {
    "aiida.calculations": {
        "mace.model_convert": (
            "aiida_mace.calculations.model_convert:ModelConvertCalculation"
        ),
        "mace.lammps_export": (
            "aiida_mace.calculations.lammps_export:LammpsExportCalculation"
        ),
        "mace.active_learning_md": (
            "aiida_mace.calculations.active_learning_md:"
            "ActiveLearningMDCalculation"
        ),
        "mace.plot_train": (
            "aiida_mace.calculations.plot_train:PlotTrainCalculation"
        ),
    },
    "aiida.parsers": {
        "mace.model_convert_parser": (
            "aiida_mace.parsers.model_convert:ModelConvertParser"
        ),
        "mace.lammps_export_parser": (
            "aiida_mace.parsers.lammps_export:LammpsExportParser"
        ),
        "mace.active_learning_md_parser": (
            "aiida_mace.parsers.active_learning_md:ActiveLearningMDParser"
        ),
        "mace.plot_train_parser": (
            "aiida_mace.parsers.plot_train:PlotTrainParser"
        ),
    },
    "aiida.workflows": {
        "mace.model_prepare": (
            "aiida_mace.workflows.model_prepare:MaceModelPrepareWorkChain"
        ),
    },
}


@pytest.mark.parametrize(
    ("group", "expected"),
    EXPECTED_PHASE_E_ENTRY_POINTS.items(),
)
def test_phase_e_entry_points_have_exact_targets(group, expected) -> None:
    from importlib.metadata import entry_points

    installed = {entry.name: entry for entry in entry_points(group=group)}
    for name, target in expected.items():
        assert name in installed
        assert installed[name].value == target
        loaded = installed[name].load()
        module_name, _, attribute = target.partition(":")
        module = __import__(module_name, fromlist=[attribute])
        assert loaded is getattr(module, attribute)


def test_descriptor_data_factory_target() -> None:
    from aiida.plugins import DataFactory
    from aiida_mace.data.descriptor import MaceDescriptorData

    assert DataFactory("mace.descriptor") is MaceDescriptorData


def test_dataset_data_factory_target() -> None:
    from aiida.plugins import DataFactory
    from aiida_mace.data.dataset import MaceDatasetData

    assert DataFactory("mace.dataset") is MaceDatasetData


EXPECTED_SELECTION_ENTRY_POINTS = {
    "aiida.data": {
        "mace.descriptor": "aiida_mace.data.descriptor:MaceDescriptorData",
    },
    "aiida.calculations": {
        "mace.descriptors": (
            "aiida_mace.calculations.descriptors:MaceDescriptorsCalculation"
        ),
    },
    "aiida.parsers": {
        "mace.descriptors_parser": (
            "aiida_mace.parsers.descriptors:MaceDescriptorsParser"
        ),
    },
    "aiida.workflows": {
        "mace.fps_select": (
            "aiida_mace.workflows.fps_select:MaceFpsSelectWorkChain"
        ),
        "mace.md_fps_select": (
            "aiida_mace.workflows.md_fps_select:MaceMdFpsSelectWorkChain"
        ),
    },
}


@pytest.mark.parametrize(
    ("group", "expected"), EXPECTED_SELECTION_ENTRY_POINTS.items()
)
def test_selection_entry_points_have_exact_targets(group, expected) -> None:
    from importlib.metadata import entry_points

    installed = {entry.name: entry for entry in entry_points(group=group)}
    for name, target in expected.items():
        assert installed[name].value == target
        assert installed[name].load().__module__ == target.partition(":")[0]


def test_selection_factories_resolve_public_contract() -> None:
    from aiida.plugins import (
        CalculationFactory,
        DataFactory,
        ParserFactory,
        WorkflowFactory,
    )

    assert DataFactory("mace.descriptor").__name__ == "MaceDescriptorData"
    assert (
        CalculationFactory("mace.descriptors").__name__
        == "MaceDescriptorsCalculation"
    )
    assert (
        ParserFactory("mace.descriptors_parser").__name__
        == "MaceDescriptorsParser"
    )
    assert WorkflowFactory("mace.fps_select").__name__ == "MaceFpsSelectWorkChain"
    assert (
        WorkflowFactory("mace.md_fps_select").__name__
        == "MaceMdFpsSelectWorkChain"
    )


EXPECTED_NEB_ENTRY_POINTS = {
    "aiida.calculations": {
        "mace.neb": "aiida_mace.calculations.neb:MaceNebCalculation",
    },
    "aiida.parsers": {
        "mace.neb_parser": "aiida_mace.parsers.neb:NebParser",
    },
    "aiida.workflows": {
        "mace.neb": "aiida_mace.workflows.neb:MaceNebWorkChain",
    },
}


@pytest.mark.parametrize(
    ("group", "expected"), EXPECTED_NEB_ENTRY_POINTS.items()
)
def test_neb_entry_points_have_exact_targets(group, expected) -> None:
    from importlib.metadata import entry_points

    installed = {entry.name: entry for entry in entry_points(group=group)}
    for name, target in expected.items():
        assert installed[name].value == target
        assert installed[name].load().__module__ == target.partition(":")[0]


def test_neb_factories_resolve_public_contract() -> None:
    from aiida.plugins import CalculationFactory, ParserFactory, WorkflowFactory

    assert CalculationFactory("mace.neb").__name__ == "MaceNebCalculation"
    assert ParserFactory("mace.neb_parser").__name__ == "NebParser"
    assert WorkflowFactory("mace.neb").__name__ == "MaceNebWorkChain"


EXPECTED_RELAX_ENTRY_POINTS = {
    "aiida.calculations": {
        "mace.relax": "aiida_mace.calculations.relax:MaceRelaxCalculation",
    },
    "aiida.parsers": {
        "mace.relax_parser": "aiida_mace.parsers.relax:RelaxParser",
    },
}


@pytest.mark.parametrize(
    ("group", "expected"), EXPECTED_RELAX_ENTRY_POINTS.items()
)
def test_relax_entry_points_have_exact_targets(group, expected) -> None:
    from importlib.metadata import entry_points

    installed = {entry.name: entry for entry in entry_points(group=group)}
    for name, target in expected.items():
        assert installed[name].value == target
        assert installed[name].load().__module__ == target.partition(":")[0]


def test_relax_factories_resolve_public_contract() -> None:
    from aiida.plugins import CalculationFactory, ParserFactory

    assert CalculationFactory("mace.relax").__name__ == "MaceRelaxCalculation"
    assert ParserFactory("mace.relax_parser").__name__ == "RelaxParser"
