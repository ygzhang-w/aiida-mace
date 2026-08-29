"""Spec, validation, and data-flow tests for MaceModelPrepareWorkChain."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from aiida.common import AttributeDict
from aiida.orm import Str


# ---------------------------------------------------------------------------
# Spec tests
# ---------------------------------------------------------------------------


def test_model_prepare_spec_contract() -> None:
    from aiida_mace.workflows.model_prepare import MaceModelPrepareWorkChain

    spec = MaceModelPrepareWorkChain.spec()
    for name in ("model", "head", "device", "backend", "lammps", "options"):
        assert name in spec.inputs
    for name in (
        "prepared_model",
        "model_metadata",
        "lammps_model",
        "export_metadata",
    ):
        assert name in spec.outputs
    assert spec.exit_codes.ERROR_HEAD_SELECTION_FAILED.status == 401
    assert spec.exit_codes.ERROR_DEVICE_CONVERSION_FAILED.status == 402
    assert spec.exit_codes.ERROR_BACKEND_CONVERSION_FAILED.status == 403
    assert spec.exit_codes.ERROR_LAMMPS_EXPORT_FAILED.status == 404


# ---------------------------------------------------------------------------
# Validation logic tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("namespace", "value", "message"),
    [
        ("head", {"code": MagicMock()}, "head namespace is missing: head_name"),
        (
            "device",
            {"code": MagicMock()},
            "device namespace is missing: target_device",
        ),
        (
            "backend",
            {"code": MagicMock()},
            "backend namespace is missing: operation",
        ),
        ("lammps", {"some_extra": "value"}, "lammps namespace is missing: code"),
    ],
)
def test_partial_namespace_is_rejected(namespace, value, message) -> None:
    from aiida_mace.workflows.model_prepare import validate_model_prepare_inputs

    assert validate_model_prepare_inputs({namespace: value}) == message


def test_unsupported_backend_operation_is_rejected() -> None:
    from aiida_mace.workflows.model_prepare import validate_model_prepare_inputs

    message = validate_model_prepare_inputs(
        {
            "backend": {
                "code": MagicMock(),
                "operation": Str("e3nn_to_oeq"),
            }
        }
    )
    assert message == "unsupported backend operation: e3nn_to_oeq"


def test_e3nn_to_cueq_with_mliap_is_rejected() -> None:
    from aiida_mace.workflows.model_prepare import validate_model_prepare_inputs

    message = validate_model_prepare_inputs(
        {
            "model": MagicMock(),
            "backend": {
                "code": MagicMock(),
                "operation": Str("e3nn_to_cueq"),
            },
            "lammps": {
                "code": MagicMock(),
                "format": Str("mliap"),
            },
        }
    )
    assert "e3nn_to_cueq" in message
    assert "mliap" in message

@pytest.mark.parametrize(
    "namespace_kwargs",
    [
        pytest.param(
            {"head": {"code": MagicMock(), "head_name": "H"}},
            id="head",
        ),
        pytest.param(
            {"device": {"code": MagicMock(), "target_device": "cpu"}},
            id="device",
        ),
        pytest.param(
            {"backend": {"code": MagicMock(), "operation": MagicMock(value="e3nn_to_cueq")}},
            id="backend",
        ),
        pytest.param(
            {"lammps": {"code": MagicMock()}},
            id="lammps",
        ),
    ],
)
def test_child_namespace_requires_options_resources(namespace_kwargs) -> None:
    """Regression: any requested child step requires options.resources."""
    from aiida_mace.workflows.model_prepare import validate_model_prepare_inputs

    result = validate_model_prepare_inputs(namespace_kwargs)
    assert result is not None
    assert "options" in result and "resources" in result


def test_pure_passthrough_without_options_is_accepted() -> None:
    """A model-only input (no child steps) needs no options."""
    from aiida_mace.workflows.model_prepare import validate_model_prepare_inputs

    result = validate_model_prepare_inputs({"model": MagicMock()})
    assert result is None


def test_child_namespace_with_valid_options_resources_is_accepted() -> None:
    from aiida_mace.workflows.model_prepare import validate_model_prepare_inputs

    options = {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}}
    result = validate_model_prepare_inputs({
        "lammps": {"code": MagicMock()},
        "options": options,
    })
    assert result is None


# ---------------------------------------------------------------------------
# Predicate and outline tests
# ---------------------------------------------------------------------------


def test_workchain_has_outline_methods() -> None:
    from aiida_mace.workflows.model_prepare import MaceModelPrepareWorkChain

    expected = [
        "setup",
        "should_select_head",
        "run_head_selection",
        "inspect_head_selection",
        "should_convert_device",
        "run_device_conversion",
        "inspect_device_conversion",
        "should_convert_backend",
        "run_backend_conversion",
        "inspect_backend_conversion",
        "should_export_lammps",
        "run_lammps_export",
        "inspect_lammps_export",
        "results",
    ]
    for method in expected:
        assert hasattr(MaceModelPrepareWorkChain, method), f"Missing method: {method}"


def _create_workchain(**inputs):
    """Instantiate a MaceModelPrepareWorkChain with mocked internals."""
    from aiida_mace.workflows.model_prepare import MaceModelPrepareWorkChain

    wc = MaceModelPrepareWorkChain.__new__(MaceModelPrepareWorkChain)
    wc._context = AttributeDict()
    node_mock = MagicMock()
    node_mock.base.extras.get.return_value = []
    wc._node = node_mock
    wc._logger = MagicMock()
    wc._parsed_inputs = AttributeDict(inputs)
    return wc


def test_should_select_head_when_namespace_present() -> None:
    wc = _create_workchain(
        head=AttributeDict({"code": MagicMock(), "head_name": Str("Default")}),
    )
    assert wc.should_select_head() is True


def test_should_not_select_head_without_namespace() -> None:
    wc = _create_workchain()
    assert wc.should_select_head() is False


def test_should_convert_device_when_namespace_present() -> None:
    wc = _create_workchain(
        device=AttributeDict({"code": MagicMock(), "target_device": Str("cuda")}),
    )
    assert wc.should_convert_device() is True


def test_should_not_convert_device_without_namespace() -> None:
    wc = _create_workchain()
    assert wc.should_convert_device() is False


def test_should_convert_backend_when_namespace_present() -> None:
    wc = _create_workchain(
        backend=AttributeDict({
            "code": MagicMock(), "operation": Str("e3nn_to_cueq"),
        }),
    )
    assert wc.should_convert_backend() is True


def test_should_not_convert_backend_without_namespace() -> None:
    wc = _create_workchain()
    assert wc.should_convert_backend() is False


def test_should_export_lammps_when_namespace_present() -> None:
    wc = _create_workchain(
        lammps=AttributeDict({"code": MagicMock()}),
    )
    assert wc.should_export_lammps() is True


def test_should_not_export_lammps_without_namespace() -> None:
    wc = _create_workchain()
    assert wc.should_export_lammps() is False


# ---------------------------------------------------------------------------
# Child submission tests
# ---------------------------------------------------------------------------

current_model = MagicMock()
future = MagicMock()

head_code = MagicMock()
backend_code = MagicMock()
device_code = MagicMock()
lammps_code = MagicMock()


@pytest.fixture
def _make_workchain():
    """Return a factory that instantiates MaceModelPrepareWorkChain with mocked internals."""

    def factory(**inputs):
        from aiida_mace.workflows.model_prepare import MaceModelPrepareWorkChain

        wc = MaceModelPrepareWorkChain.__new__(MaceModelPrepareWorkChain)
        wc._context = AttributeDict()
        node_mock = MagicMock()
        node_mock.base.extras.get.return_value = []
        wc._node = node_mock
        wc._logger = MagicMock()
        wc._parsed_inputs = AttributeDict(inputs)
        return wc

    return factory


def test_head_submission_uses_current_model(_make_workchain) -> None:
    wc = _make_workchain(
        head=AttributeDict({
            "code": head_code,
            "head_name": Str("Default"),
            "target_device": Str("cpu"),
        })
    )
    wc.ctx.current_model = current_model
    wc.submit = MagicMock(return_value=future)
    result = wc.run_head_selection()
    submitted = wc.submit.call_args.kwargs
    assert submitted["model"] is current_model
    assert submitted["operation"].value == "head"
    assert submitted["head_name"].value == "Default"
    assert submitted["target_device"].value == "cpu"
    assert result["head_selection"] is future


def test_device_submission_uses_current_model(_make_workchain) -> None:
    wc = _make_workchain(
        device=AttributeDict({
            "code": device_code,
            "target_device": Str("cuda"),
        })
    )
    wc.ctx.current_model = current_model
    wc.submit = MagicMock(return_value=future)
    result = wc.run_device_conversion()
    submitted = wc.submit.call_args.kwargs
    assert submitted["model"] is current_model
    assert submitted["operation"].value == "device"
    assert submitted["target_device"].value == "cuda"
    assert result["device_conversion"] is future


def test_backend_submission_details(_make_workchain) -> None:
    from aiida_mace.calculations.model_convert import ModelConvertCalculation

    wc = _make_workchain(
        backend=AttributeDict({
            "code": backend_code,
            "operation": Str("e3nn_to_cueq"),
            "device": Str("cpu"),
        })
    )
    wc.ctx.current_model = current_model
    wc.submit = MagicMock(return_value=future)
    result = wc.run_backend_conversion()
    submitted_class = wc.submit.call_args[0][0]
    submitted_inputs = wc.submit.call_args[1]
    assert submitted_class is ModelConvertCalculation
    assert submitted_inputs["model"] is current_model
    assert submitted_inputs["operation"].value == "e3nn_to_cueq"
    assert submitted_inputs["device"].value == "cpu"
    assert result["backend_conversion"] is future


def test_lammps_submission_does_not_replace_model(_make_workchain) -> None:
    from aiida_mace.calculations.lammps_export import LammpsExportCalculation

    model = MagicMock()
    model.heads = ["Default"]
    wc = _make_workchain(
        lammps=AttributeDict({
            "code": lammps_code,
            "format": Str("libtorch"),
            "dtype": Str("float64"),
        })
    )
    wc.ctx.current_model = model
    wc.submit = MagicMock(return_value=future)
    result = wc.run_lammps_export()
    submitted_class = wc.submit.call_args[0][0]
    submitted_inputs = wc.submit.call_args[1]
    assert submitted_class is LammpsExportCalculation
    assert submitted_inputs["model"] is model
    assert submitted_inputs["format"].value == "libtorch"
    assert submitted_inputs["dtype"].value == "float64"
    assert result["lammps_export"] is future
    assert wc.ctx.current_model is model


# ---------------------------------------------------------------------------
# Inspect tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method_name", "context_key", "exit_name"),
    [
        (
            "inspect_head_selection",
            "head_selection",
            "ERROR_HEAD_SELECTION_FAILED",
        ),
        (
            "inspect_device_conversion",
            "device_conversion",
            "ERROR_DEVICE_CONVERSION_FAILED",
        ),
        (
            "inspect_backend_conversion",
            "backend_conversion",
            "ERROR_BACKEND_CONVERSION_FAILED",
        ),
        (
            "inspect_lammps_export",
            "lammps_export",
            "ERROR_LAMMPS_EXPORT_FAILED",
        ),
    ],
)
def test_failed_child_maps_to_exact_exit(
    _make_workchain,
    method_name,
    context_key,
    exit_name,
) -> None:
    wc = _make_workchain()
    setattr(wc.ctx, context_key, MagicMock(is_finished_ok=False))
    assert getattr(wc, method_name)() == getattr(wc.exit_codes, exit_name)


def test_successful_model_child_replaces_current_outputs(_make_workchain) -> None:
    wc = _make_workchain()
    converted_model = MagicMock()
    model_metadata = MagicMock()
    wc.ctx.head_selection = MagicMock(
        is_finished_ok=True,
        outputs=AttributeDict({
            "converted_model": converted_model,
            "model_metadata": model_metadata,
        }),
    )
    assert wc.inspect_head_selection() is None
    assert wc.ctx.current_model is converted_model
    assert wc.ctx.model_metadata is model_metadata


def test_successful_lammps_child_preserves_current_model(_make_workchain) -> None:
    wc = _make_workchain()
    current = MagicMock()
    lammps_model = MagicMock()
    export_metadata = MagicMock()
    wc.ctx.current_model = current
    wc.ctx.lammps_export = MagicMock(
        is_finished_ok=True,
        outputs=AttributeDict({
            "lammps_model": lammps_model,
            "export_metadata": export_metadata,
        }),
    )
    assert wc.inspect_lammps_export() is None
    assert wc.ctx.current_model is current
    assert wc.ctx.lammps_model is lammps_model
    assert wc.ctx.export_metadata is export_metadata


# ---------------------------------------------------------------------------
# Results passthrough test
# ---------------------------------------------------------------------------


def test_results_passthrough_without_requested_steps(_make_workchain) -> None:
    input_model = MagicMock()
    wc = _make_workchain(model=input_model)
    wc.ctx.current_model = input_model
    wc.out = MagicMock()
    wc.results()
    wc.out.assert_called_once_with("prepared_model", input_model)


# ---------------------------------------------------------------------------
# Options forwarding tests
# ---------------------------------------------------------------------------


def test_child_metadata_includes_options_when_present(_make_workchain) -> None:
    from aiida.orm import Dict

    options = Dict({"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 2}})
    options.store()
    wc = _make_workchain(model=MagicMock(), options=options)
    meta = wc._child_metadata("test_step")
    assert meta["call_link_label"] == "test_step"
    assert meta["options"] == {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 2}}


def test_child_metadata_omits_options_when_absent(_make_workchain) -> None:
    wc = _make_workchain(model=MagicMock())
    meta = wc._child_metadata("test_step")
    assert meta == {"call_link_label": "test_step"}


def test_head_submission_forwards_options(_make_workchain) -> None:
    from aiida.orm import Dict

    options = Dict({"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 2}})
    options.store()
    wc = _make_workchain(
        head=AttributeDict({
            "code": head_code,
            "head_name": Str("Default"),
        }),
        options=options,
    )
    wc.ctx.current_model = current_model
    wc.submit = MagicMock(return_value=future)
    wc.run_head_selection()
    submitted = wc.submit.call_args.kwargs
    assert submitted["metadata"]["options"] == options.get_dict()


def test_unresolved_lammps_head_returns_exit_code(_make_workchain) -> None:
    """Regression: multihead model without explicit head returns ERROR_LAMMPS_EXPORT_FAILED."""
    model = MagicMock()
    model.heads = ["head_a", "head_b"]  # multihead, no explicit head requested
    wc = _make_workchain(
        lammps=AttributeDict({"code": lammps_code}),
    )
    wc.ctx.current_model = model
    wc.submit = MagicMock(return_value=future)
    result = wc.run_lammps_export()
    assert result == wc.exit_codes.ERROR_LAMMPS_EXPORT_FAILED
    wc.submit.assert_not_called()

# ---------------------------------------------------------------------------
# Engine-level unresolved-head tests (Finding 4)
# ---------------------------------------------------------------------------


@pytest.fixture
def _stored_model_with_heads(tmp_path):
    """Create a stored MaceModelData with multihead metadata."""
    from aiida_mace.data.model import MaceModelData

    model_file = tmp_path / "multi.model"
    model_file.write_bytes(b"multihead-model")
    model = MaceModelData.from_local(model_file)
    model.update_metadata({"heads": ["head_a", "head_b"]})
    model.store()
    return model


@pytest.fixture
def _stored_model_no_heads(tmp_path):
    """Create a stored MaceModelData with no heads metadata."""
    from aiida_mace.data.model import MaceModelData

    model_file = tmp_path / "unknown.model"
    model_file.write_bytes(b"unknown-head-model")
    model = MaceModelData.from_local(model_file)
    model.store()
    return model


def test_multihead_without_explicit_head_exits_404(
    aiida_profile_clean,
    phase_e_code_factory,
    _stored_model_with_heads,
) -> None:
    """Regression: multihead model with no head input returns exit 404 via engine."""
    from aiida.common import LinkType
    from aiida.engine import run_get_node
    from aiida.orm import Dict

    from aiida_mace.workflows.model_prepare import MaceModelPrepareWorkChain

    code = phase_e_code_factory("mace_create_lammps_model", "mace.lammps_export")
    options = Dict({"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}})
    options.store()

    _, node = run_get_node(
        MaceModelPrepareWorkChain,
        model=_stored_model_with_heads,
        lammps={"code": code},
        options=options,
    )

    assert node.is_finished
    assert not node.is_finished_ok
    assert node.exit_status == 404
    # No child CalcJob/WorkChain was submitted.
    call_links = node.base.links.get_outgoing(
        link_type=(LinkType.CALL_CALC, LinkType.CALL_WORK)
    ).all()
    assert len(call_links) == 0


def test_unknown_heads_without_explicit_head_exits_404(
    aiida_profile_clean,
    phase_e_code_factory,
    _stored_model_no_heads,
) -> None:
    """Regression: metadata-unknown model with no head input returns exit 404 via engine."""
    from aiida.common import LinkType
    from aiida.engine import run_get_node
    from aiida.orm import Dict

    from aiida_mace.workflows.model_prepare import MaceModelPrepareWorkChain

    code = phase_e_code_factory("mace_create_lammps_model", "mace.lammps_export")
    options = Dict({"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}})
    options.store()

    _, node = run_get_node(
        MaceModelPrepareWorkChain,
        model=_stored_model_no_heads,
        lammps={"code": code},
        options=options,
    )

    assert node.is_finished
    assert not node.is_finished_ok
    assert node.exit_status == 404
    call_links = node.base.links.get_outgoing(
        link_type=(LinkType.CALL_CALC, LinkType.CALL_WORK)
    ).all()
    assert len(call_links) == 0

# ---------------------------------------------------------------------------
# Engine-level integration tests
# ---------------------------------------------------------------------------


def test_model_prepare_device_conversion_failure_propagates_exit_402(
    aiida_profile_clean, phase_e_code_factory, _stored_model_no_heads
):
    """Engine-level: device conversion failure propagates ERROR_DEVICE_CONVERSION_FAILED (exit 402)."""
    from aiida.common import LinkType
    from aiida.engine import run_get_node
    from aiida.orm import Dict
    from aiida_mace.workflows.model_prepare import MaceModelPrepareWorkChain

    code = phase_e_code_factory("mace_convert_device", "mace.model_convert")
    options = Dict({"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1}})
    options.store()

    _, node = run_get_node(
        MaceModelPrepareWorkChain,
        model=_stored_model_no_heads,
        device={"code": code, "target_device": Str("cpu")},
        options=options,
    )
    assert node.is_finished
    assert not node.is_finished_ok
    assert node.exit_status == 402
    call_links = node.base.links.get_outgoing(
        link_type=(LinkType.CALL_CALC, LinkType.CALL_WORK)
    ).all()
    assert len(call_links) == 1
