"""Spec and data-flow tests for MaceFineTuneWorkChain.

No remote MACE execution: tests cover port declarations, exit codes,
outline structure, cross-input validation, and child input wiring.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from aiida.common import AttributeDict
from aiida.orm import Dict, Str


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


def test_workchain_spec_has_required_ports():
    """MaceFineTuneWorkChain declares required and optional ports."""
    from aiida_mace.workflows.finetune import MaceFineTuneWorkChain

    spec = MaceFineTuneWorkChain.spec()
    assert "code_train" in spec.inputs
    assert "train_file" in spec.inputs
    assert "name" in spec.inputs
    assert "foundation_model" in spec.inputs
    assert "foundation" in spec.inputs
    assert "code_select" in spec.inputs
    assert "code_evaluate" in spec.inputs
    assert "pretraining_file" in spec.inputs
    assert "model" in spec.outputs
    assert "metrics" in spec.outputs


def test_workchain_spec_has_exit_codes():
    """WorkChain declares distinct exit codes for each child failure."""
    from aiida_mace.workflows.finetune import MaceFineTuneWorkChain

    spec = MaceFineTuneWorkChain.spec()
    assert "ERROR_NO_FOUNDATION_SOURCE" in spec.exit_codes
    assert "ERROR_FOUNDATION_FETCH_FAILED" in spec.exit_codes
    assert "ERROR_SELECTION_FAILED" in spec.exit_codes
    assert "ERROR_TRAINING_FAILED" in spec.exit_codes
    assert "ERROR_EVALUATION_FAILED" in spec.exit_codes


def test_workchain_has_outline_methods():
    """WorkChain class has all expected outline step methods."""
    from aiida_mace.workflows.finetune import MaceFineTuneWorkChain

    for method in (
        "setup",
        "should_fetch_foundation",
        "run_foundation_fetch",
        "inspect_foundation_fetch",
        "should_select",
        "run_selection",
        "inspect_selection",
        "run_training",
        "inspect_training",
        "should_evaluate",
        "run_evaluation",
        "inspect_evaluation",
        "results",
    ):
        assert hasattr(MaceFineTuneWorkChain, method), f"Missing method: {method}"


# ---------------------------------------------------------------------------
# Validation logic tests
# ---------------------------------------------------------------------------


def _make_workchain(**inputs):
    """Instantiate a MaceFineTuneWorkChain with mocked internals."""
    from aiida_mace.workflows.finetune import MaceFineTuneWorkChain

    wc = MaceFineTuneWorkChain.__new__(MaceFineTuneWorkChain)
    wc._context = AttributeDict()
    node_mock = MagicMock()
    node_mock.base.extras.get.return_value = []
    wc._node = node_mock
    wc._logger = MagicMock()
    # Use a frozendict-like dict for inputs; self.inputs is a property
    # that reads _parsed_inputs in real AiiDA. For tests we set it directly.
    wc._parsed_inputs = AttributeDict(inputs)
    return wc



def test_should_not_fetch_foundation_when_model_supplied(aiida_profile):
    """should_fetch_foundation returns False when foundation_model is supplied."""
    wc = _make_workchain(
        foundation_model=MagicMock(),
    )
    wc.setup()
    assert wc.should_fetch_foundation() is False


def test_should_select_when_code_and_file(aiida_profile):
    """should_select returns True when code_select and pretraining_file are present."""
    wc = _make_workchain(
        code_select=MagicMock(),
        pretraining_file=MagicMock(),
    )
    assert wc.should_select() is True


def test_should_not_select_without_code(aiida_profile):
    """should_select returns False when code_select is absent."""
    wc = _make_workchain(
        pretraining_file=MagicMock(),
    )
    assert wc.should_select() is False


def test_should_evaluate_when_code_provided(aiida_profile):
    """should_evaluate returns True when code_evaluate and evaluation.configs are present."""
    wc = _make_workchain(
        code_evaluate=MagicMock(),
        evaluation={"configs": MagicMock()},
    )
    assert wc.should_evaluate() is True


def test_should_not_evaluate_without_code(aiida_profile):
    """should_evaluate returns False when code_evaluate is absent."""
    wc = _make_workchain()
    assert wc.should_evaluate() is False

# ---------------------------------------------------------------------------
# Engine-level integration tests
# ---------------------------------------------------------------------------


def test_finetune_workchain_training_failure_propagates_exit_330(
    aiida_profile_clean, mace_train_code, tiny_model_file, train_xyz_file
):
    """Engine-level: training failure propagates ERROR_TRAINING_FAILED (exit 330).

    With the validator and options forwarding bugs fixed, this test runs
    clean—no monkey-patches or namespace workarounds required.
    """
    from aiida.common import LinkType
    from aiida.engine import run_get_node
    from aiida.orm import SinglefileData
    from aiida_mace.data.model import MaceModelData
    from aiida_mace.workflows.finetune import MaceFineTuneWorkChain

    options = Dict({"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}})
    options.store()
    inputs = {
        "code_train": mace_train_code,
        "train_file": SinglefileData(file=train_xyz_file),
        "name": Str("finetune_test"),
        "foundation_model": MaceModelData(file=tiny_model_file),
        "options": options,
    }
    _, node = run_get_node(MaceFineTuneWorkChain, inputs)

    assert node.is_finished
    assert not node.is_finished_ok
    assert node.exit_status == 330
    # Exactly one child CalcJob was submitted (training).
    call_links = node.base.links.get_outgoing(
        link_type=(LinkType.CALL_CALC, LinkType.CALL_WORK)
    ).all()
    assert len(call_links) == 1


def test_finetune_builder_accepts_mace_dataset_data(
    aiida_profile_clean, labeled_extxyz_file
) -> None:
    from aiida.plugins import WorkflowFactory
    from aiida_mace.data.dataset import MaceDatasetData

    dataset = MaceDatasetData.from_local(labeled_extxyz_file)
    builder = WorkflowFactory("mace.finetune").get_builder()
    builder.train_file = dataset
    builder.evaluation.configs = dataset
    assert isinstance(builder.train_file, MaceDatasetData)
    assert isinstance(builder.evaluation.configs, MaceDatasetData)
