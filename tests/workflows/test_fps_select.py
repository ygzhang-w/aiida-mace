"""Spec, validator, method-level, and engine-level tests for ``MaceFpsSelectWorkChain``.

Step 4 of the L1 brief enumerates every edge to cover. This file
covers:

* spec ports and exit codes (401–404);
* entry-point registration under ``mace.fps_select``;
* cross-input validator rules (one-source rule, raw+execution
  conflict, missing configurations for materialization, non-MACE
  model, bad model hash, unknown aggregation mode, non-invariant
  raw, source-UUID mismatch, sample sizes above N, start outside
  ``[0, N)``, materialize size not in effective sizes,
  StructureData materialization requires size 1);
* method-level flow:
  - ``run_descriptors`` forwards configurations/model/code/head and
    forces ``invariants_only=True``;
  - ``run_aggregation`` reaches the calcfunction with the requested
    mode;
  - ``run_fps`` receives normalized sample sizes, seed, and an
    explicit start_index;
  - ``run_materialization`` receives the exact source UUID and the
    effective materialize size;
  - failed descriptor / aggregation / FPS / materialization children
    map to 401 / 402 / 403 / 404 respectively.
* engine-level existing-raw shortcut (no descriptor CalcJob runs).

The existing tests in this file are also kept verbatim from the
brief (Steps 1 and 4) so the spec contract stays under test.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from aiida import orm
from aiida.common import AttributeDict
from aiida.engine import run_get_node
from aiida.orm import ArrayData, CalcJobNode, Int, List, Str
from aiida.plugins import WorkflowFactory
from ase.build import molecule
import numpy as np

from aiida_mace.data.descriptor import MaceDescriptorData
from aiida_mace.data.model import MaceModelData
from aiida_mace.workflows.fps_select import (
    MaceFpsSelectWorkChain,
    validate_fps_select_inputs,
)


# ---------------------------------------------------------------------------
# Spec contract
# ---------------------------------------------------------------------------


def test_fps_select_spec_contract() -> None:
    spec = MaceFpsSelectWorkChain.spec()
    for name in (
        "configurations",
        "descriptors_raw",
        "model",
        "descriptors",
        "aggregation",
        "fps",
        "materialize_size",
    ):
        assert name in spec.inputs
    assert spec.exit_codes.ERROR_DESCRIPTORS_FAILED.status == 401
    assert spec.exit_codes.ERROR_AGGREGATION_FAILED.status == 402
    assert spec.exit_codes.ERROR_FPS_FAILED.status == 403
    assert spec.exit_codes.ERROR_MATERIALIZATION_FAILED.status == 404


def test_fps_select_factory_target() -> None:
    assert WorkflowFactory("mace.fps_select") is MaceFpsSelectWorkChain


# ---------------------------------------------------------------------------
# Validator: spec-level required cases (verbatim from brief Step 1)
# ---------------------------------------------------------------------------


def test_validator_requires_one_descriptor_source() -> None:
    error = validate_fps_select_inputs({"fps": {"sample_sizes": List(list=[1])}})
    assert error == "provide descriptors_raw or configurations + model + descriptors.code"


def test_validator_rejects_execution_inputs_with_raw() -> None:
    raw = MagicMock(invariants_only=True, source_uuid="source")
    raw.base.attributes.get.return_value = 2
    inputs = {
        "descriptors_raw": raw,
        "model": MagicMock(),
        "fps": {"sample_sizes": List(list=[1])},
    }
    assert "must not provide model" in validate_fps_select_inputs(inputs)


def test_validator_rejects_descriptors_code_with_raw_without_model() -> None:
    """``descriptors_raw`` + ``descriptors.code`` (without ``model``) must
    be rejected: any non-empty ``descriptors`` namespace counts as an
    execution input.
    """
    raw = MagicMock(invariants_only=True, source_uuid="source")
    raw.base.attributes.get.return_value = 2
    inputs = {
        "descriptors_raw": raw,
        "descriptors": {"code": MagicMock()},
        "fps": {"sample_sizes": List(list=[1])},
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "descriptor execution" in error


def test_validator_requires_configurations_for_materialization() -> None:
    raw = MagicMock(invariants_only=True, source_uuid="source")
    raw.base.attributes.get.return_value = 2
    inputs = {
        "descriptors_raw": raw,
        "fps": {"sample_sizes": List(list=[1])},
        "materialize_size": Int(1),
    }
    assert "configurations" in validate_fps_select_inputs(inputs)


def test_validator_rejects_non_mace_model() -> None:
    inputs = {
        "configurations": MagicMock(),
        "model": MagicMock(model_type="DipoleMACE", model_hash="a" * 64),
        "descriptors": {"code": MagicMock()},
        "fps": {"sample_sizes": List(list=[1])},
    }
    assert "model_type must be MACE" in validate_fps_select_inputs(inputs)
    inputs["model"].model_type = "MACE"
    inputs["model"].model_hash = "bad"
    assert "model_hash" in validate_fps_select_inputs(inputs)


def test_validator_rejects_metadata_only_dipole_mace(tiny_model_file) -> None:
    """``from_local(..., model_type=...)`` must be honored before submission."""
    model = MaceModelData.from_local(tiny_model_file, model_type="DipoleMACE")
    assert model.model_type is None
    assert model.mace_metadata.get("model_type") == "DipoleMACE"
    inputs = {
        "configurations": orm.StructureData(ase=molecule("H2O")),
        "model": model,
        "descriptors": {"code": MagicMock()},
        "fps": {"sample_sizes": List(list=[1])},
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "model_type must be MACE" in error


def test_validator_rejects_conflicting_declared_model_type(tiny_model_file) -> None:
    model = MaceModelData.from_local(tiny_model_file, model_type="MACE")
    model.base.attributes.set("model_type", "DipoleMACE")
    inputs = {
        "configurations": orm.StructureData(ase=molecule("H2O")),
        "model": model,
        "descriptors": {"code": MagicMock()},
        "fps": {"sample_sizes": List(list=[1])},
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "model_type must be MACE" in error


def test_validator_accepts_metadata_only_and_undeclared_mace(tiny_model_file) -> None:
    configs = orm.StructureData(ase=molecule("H2O"))
    for model in (
        MaceModelData.from_local(tiny_model_file, model_type="MACE"),
        MaceModelData.from_local(tiny_model_file),
    ):
        inputs = {
            "configurations": configs,
            "model": model,
            "descriptors": {"code": MagicMock()},
            "fps": {"sample_sizes": List(list=[1])},
        }
        assert validate_fps_select_inputs(inputs) is None


def test_validator_accepts_package_scaleshift_metadata(tiny_model_file) -> None:
    model = MaceModelData.from_local(tiny_model_file)
    model.update_metadata({"model_type": "ScaleShiftMACE"})
    inputs = {
        "configurations": orm.StructureData(ase=molecule("H2O")),
        "model": model,
        "descriptors": {"code": MagicMock()},
        "fps": {"sample_sizes": List(list=[1])},
    }
    assert validate_fps_select_inputs(inputs) is None


def test_validator_rejects_unknown_aggregation_mode() -> None:
    raw = MagicMock(invariants_only=True, source_uuid="source")
    raw.base.attributes.get.return_value = 2
    inputs = {
        "descriptors_raw": raw,
        "aggregation": {"mode": Str("unknown")},
        "fps": {"sample_sizes": List(list=[1])},
    }
    assert "unsupported aggregation mode" in validate_fps_select_inputs(inputs)


# ---------------------------------------------------------------------------
# Validator: enumerated edges from Step 4 prose
# ---------------------------------------------------------------------------


def test_validator_accepts_invariants_only_raw_without_configurations() -> None:
    """The raw shortcut accepts any invariant raw with valid sample sizes."""
    raw = MagicMock(invariants_only=True, source_uuid="source")
    raw.base.attributes.get.return_value = 3
    inputs = {
        "descriptors_raw": raw,
        "fps": {"sample_sizes": List(list=[1, 2])},
    }
    assert validate_fps_select_inputs(inputs) is None


def test_validator_rejects_non_invariant_raw() -> None:
    """Raw with invariants_only=False must be rejected as non-reusable."""
    raw = MagicMock(invariants_only=False, source_uuid="source")
    raw.base.attributes.get.return_value = 2
    inputs = {
        "descriptors_raw": raw,
        "fps": {"sample_sizes": List(list=[1])},
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "invariant" in error


def test_validator_rejects_source_uuid_mismatch() -> None:
    """Raw + configurations: their source UUIDs must match exactly."""
    raw_uuid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    configs_uuid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    raw = MagicMock(invariants_only=True, source_uuid=raw_uuid)
    raw.base.attributes.get.return_value = 3
    configurations = MagicMock()
    configurations.uuid = configs_uuid
    inputs = {
        "descriptors_raw": raw,
        "configurations": configurations,
        "fps": {"sample_sizes": List(list=[1, 2])},
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "source_uuid" in error or "match" in error


def test_validator_rejects_sample_sizes_above_frame_count() -> None:
    """Sample sizes above N must be rejected before any FPS submission."""
    raw = MagicMock(invariants_only=True, source_uuid="source")
    raw.base.attributes.get.return_value = 2
    inputs = {
        "descriptors_raw": raw,
        "fps": {"sample_sizes": List(list=[1, 3])},
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "fps.sample_sizes" in error or "frame" in error


def test_validator_rejects_start_index_out_of_range() -> None:
    """start_index must satisfy 0 <= start_index < n_frames."""
    raw = MagicMock(invariants_only=True, source_uuid="source")
    raw.base.attributes.get.return_value = 2
    inputs_too_low = {
        "descriptors_raw": raw,
        "fps": {"sample_sizes": List(list=[1, 2]), "start_index": Int(-1)},
    }
    error_too_low = validate_fps_select_inputs(inputs_too_low)
    assert error_too_low is not None
    assert "start_index" in error_too_low

    inputs_too_high = {
        "descriptors_raw": raw,
        "fps": {"sample_sizes": List(list=[1, 2]), "start_index": Int(2)},
    }
    error_too_high = validate_fps_select_inputs(inputs_too_high)
    assert error_too_high is not None
    assert "start_index" in error_too_high


def test_validator_rejects_materialize_size_not_in_effective_sizes() -> None:
    """materialize_size must be an effective FPS output size."""
    source_uuid = "cccccccc-cccc-cccc-cccc-cccccccccccc"
    raw = MagicMock(invariants_only=True, source_uuid=source_uuid)
    raw.base.attributes.get.return_value = 3
    configurations = MagicMock()
    configurations.uuid = source_uuid
    inputs = {
        "descriptors_raw": raw,
        "configurations": configurations,
        "fps": {"sample_sizes": List(list=[1, 2])},
        "materialize_size": Int(3),
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "materialize_size" in error


def test_validator_rejects_materialize_size_for_structure_with_multi_size(
    aiida_profile_clean,
) -> None:
    """StructureData materialization only supports sample size 1."""
    structure = orm.StructureData(ase=molecule("H2O")).store()
    source_uuid = str(structure.uuid)
    raw = MagicMock(invariants_only=True, source_uuid=source_uuid)
    raw.base.attributes.get.return_value = 2
    configurations = structure
    inputs = {
        "descriptors_raw": raw,
        "configurations": configurations,
        "fps": {"sample_sizes": List(list=[1, 2])},
        "materialize_size": Int(2),
    }
    error = validate_fps_select_inputs(inputs)
    assert error is not None
    assert "StructureData" in error


# ---------------------------------------------------------------------------
# Workchain instance helpers for method-level testing
# ---------------------------------------------------------------------------


def _make_workchain(parsed_inputs=None, context=None):
    """Build a bare ``MaceFpsSelectWorkChain`` instance with mocked internals.

    WorkChain exposes ``inputs`` and ``ctx`` as read-only properties backed
    by ``_parsed_inputs`` and ``_context``. Tests poke values onto these
    backing attributes so the production code sees them through the
    property interface.
    """
    wc = MaceFpsSelectWorkChain.__new__(MaceFpsSelectWorkChain)
    wc._context = context or AttributeDict()
    node_mock = MagicMock()
    node_mock.base.extras.get.return_value = []
    wc._node = node_mock
    wc._logger = MagicMock()
    wc._parsed_inputs = parsed_inputs or AttributeDict()
    return wc


# ---------------------------------------------------------------------------
# Computed-path method-level tests
# ---------------------------------------------------------------------------


def test_run_descriptors_forces_invariants_only_and_forwards_inputs() -> None:
    """``run_descriptors`` must submit a ``MaceDescriptorsCalculation`` whose
    ``invariants_only`` is forced to True and whose configurations, model,
    code, and head come from the inputs namespace.
    """
    from aiida_mace.calculations.descriptors import MaceDescriptorsCalculation

    configurations = orm.StructureData(ase=molecule("H2O")).store()
    model = MagicMock()
    model.uuid = "model-uuid"
    model.model_hash = "a" * 64
    model.model_type = "MACE"
    descriptors_code = MagicMock()
    descriptors_head = Str("Default")

    input_dict = {
        "code": descriptors_code,
        "head": descriptors_head,
        "num_layers": Int(-1),
        "device": Str("cpu"),
        "default_dtype": Str("float64"),
    }

    parsed = AttributeDict({
        "configurations": configurations,
        "model": model,
        "descriptors": AttributeDict(input_dict),
        "metadata": {},
    })
    wc = _make_workchain(parsed_inputs=parsed)

    exposed = AttributeDict(dict(input_dict))

    submit_mock = MagicMock(return_value=MagicMock())

    with patch.object(wc, "exposed_inputs", return_value=exposed), patch.object(
        wc, "submit", submit_mock
    ):
        result = wc.run_descriptors()

    submit_mock.assert_called_once()
    positional = submit_mock.call_args[0]
    forwarded = submit_mock.call_args[1]
    assert positional[0] is MaceDescriptorsCalculation
    assert forwarded["configurations"] is configurations
    assert forwarded["model"] is model
    assert forwarded["code"] is descriptors_code
    assert forwarded["head"] is descriptors_head
    assert forwarded["invariants_only"] == orm.Bool(True)
    assert forwarded["metadata"]["call_link_label"] == "descriptors"
    assert "descriptors_process" in result


def test_run_descriptors_forwards_head_when_provided() -> None:
    """``run_descriptors`` must forward ``descriptors.head`` verbatim."""
    from aiida_mace.calculations.descriptors import MaceDescriptorsCalculation

    configurations = orm.StructureData(ase=molecule("H2O")).store()
    model = MagicMock()
    descriptors_code = MagicMock()
    descriptors_head = Str("Default")

    input_dict = {
        "code": descriptors_code,
        "head": descriptors_head,
        "num_layers": Int(-1),
        "device": Str("cpu"),
        "default_dtype": Str("float64"),
    }

    parsed = AttributeDict({
        "configurations": configurations,
        "model": model,
        "descriptors": AttributeDict(input_dict),
        "metadata": {},
    })
    wc = _make_workchain(parsed_inputs=parsed)

    submit_mock = MagicMock(return_value=MagicMock())
    with patch.object(
        wc, "exposed_inputs", return_value=AttributeDict(dict(input_dict))
    ), patch.object(wc, "submit", submit_mock):
        wc.run_descriptors()

    positional = submit_mock.call_args[0]
    forwarded = submit_mock.call_args[1]
    assert positional[0] is MaceDescriptorsCalculation
    assert forwarded["head"] is descriptors_head
    assert forwarded["invariants_only"] == orm.Bool(True)


def test_run_aggregation_reaches_calcfunction_with_mode() -> None:
    """``run_aggregation`` must call ``aggregate_mace_descriptors`` exactly
    once with the requested ``MaceDescriptorData`` and ``mode`` AiiDA node.
    """
    raw = MagicMock()
    mode = Str("per_element_mean")
    parsed = AttributeDict({"aggregation": AttributeDict({"mode": mode})})
    context = AttributeDict({"descriptors_raw": raw})
    wc = _make_workchain(parsed_inputs=parsed, context=context)

    aggregate = MagicMock(return_value=MagicMock())
    with patch(
        "aiida_mace.workflows.fps_select.aggregate_mace_descriptors",
        aggregate,
    ):
        wc.run_aggregation()

    aggregate.assert_called_once_with(descriptors_raw=raw, mode=mode)
def test_run_fps_forwards_seed_and_start() -> None:
    """``run_fps`` must call ``fps_select`` with sorted-unique
    ``sample_sizes``, the ``seed`` AiiDA node, and pass ``start_index``
    only when provided.
    """
    sample_sizes = List(list=[2, 1, 3])
    seed = Int(42)
    start = Int(1)
    features = MagicMock()

    # With start_index
    parsed = AttributeDict({
        "fps": AttributeDict({
            "sample_sizes": sample_sizes,
            "seed": seed,
            "start_index": start,
        })
    })
    context = AttributeDict({"features": features})
    wc = _make_workchain(parsed_inputs=parsed, context=context)

    fps_mock = MagicMock(return_value=MagicMock())
    with patch("aiida_mace.workflows.fps_select.fps_select", fps_mock):
        wc.run_fps()

    fps_mock.assert_called_once()
    forwarded = fps_mock.call_args[1]
    assert forwarded["features"] is features
    assert forwarded["sample_sizes"].get_list() == [1, 2, 3]
    assert forwarded["seed"] is seed
    assert forwarded["start_index"] is start

    # Without start_index
    fps_mock.reset_mock()
    parsed2 = AttributeDict({
        "fps": AttributeDict({"sample_sizes": sample_sizes, "seed": seed})
    })
    wc2 = _make_workchain(parsed_inputs=parsed2, context=AttributeDict({"features": features}))
    with patch("aiida_mace.workflows.fps_select.fps_select", fps_mock):
        wc2.run_fps()

    fps_mock.assert_called_once()
    forwarded2 = fps_mock.call_args[1]
    assert forwarded2["features"] is features
    assert forwarded2["sample_sizes"].get_list() == [1, 2, 3]
    assert forwarded2["seed"] is seed
    assert "start_index" not in forwarded2


def test_run_fps_normalizes_sample_sizes_before_forwarding() -> None:
    """``run_fps`` must forward a NEW ``List`` with sorted unique sizes to
    the calcfunction while keeping the original (possibly unsorted and
    duplicate-bearing) list available for the ``results`` summary.
    """
    original_sizes = List(list=[2, 1, 2])
    seed = Int(0)
    features = MagicMock()

    parsed = AttributeDict({
        "fps": AttributeDict({"sample_sizes": original_sizes, "seed": seed})
    })
    context = AttributeDict({"features": features})
    wc = _make_workchain(parsed_inputs=parsed, context=context)

    fps_mock = MagicMock(return_value=MagicMock())
    with patch("aiida_mace.workflows.fps_select.fps_select", fps_mock):
        wc.run_fps()

    fps_mock.assert_called_once()
    forwarded = fps_mock.call_args[1]
    forwarded_sizes = forwarded["sample_sizes"]
    assert isinstance(forwarded_sizes, orm.List)
    assert forwarded_sizes.get_list() == [1, 2]
    assert forwarded_sizes is not original_sizes


def test_run_materialization_receives_exact_source_and_size() -> None:
    """``run_materialization`` must call ``materialize_frames`` exactly once
    with the supplied ``configurations`` (same identity), the
    ``selection`` ArrayData, and the requested ``materialize_size`` AiiDA
    node.
    """
    trajectory = MagicMock()
    selection = MagicMock()
    materialize_size = Int(2)
    parsed = AttributeDict({
        "configurations": trajectory,
        "materialize_size": materialize_size,
    })
    context = AttributeDict({"selection": selection})
    wc = _make_workchain(parsed_inputs=parsed, context=context)

    materialize = MagicMock(return_value={})
    with patch(
        "aiida_mace.workflows.fps_select.materialize_frames",
        materialize,
    ):
        wc.run_materialization()

    materialize.assert_called_once_with(
        configurations=trajectory,
        selection=selection,
        materialize_size=materialize_size,
    )


# ---------------------------------------------------------------------------
# Failure-path exit code mapping
# ---------------------------------------------------------------------------


def _make_inspect_wc(context):
    wc = _make_workchain(context=context)
    wc.exit_codes = AttributeDict({
        "ERROR_DESCRIPTORS_FAILED": MagicMock(name="ERROR_DESCRIPTORS_FAILED"),
        "ERROR_AGGREGATION_FAILED": MagicMock(name="ERROR_AGGREGATION_FAILED"),
        "ERROR_FPS_FAILED": MagicMock(name="ERROR_FPS_FAILED"),
        "ERROR_MATERIALIZATION_FAILED": MagicMock(
            name="ERROR_MATERIALIZATION_FAILED",
        ),
    })
    return wc


def test_inspect_descriptors_failure_maps_to_401() -> None:
    failed_node = MagicMock(is_finished_ok=False)
    wc = _make_inspect_wc(AttributeDict({"descriptors_process": failed_node}))
    assert wc.inspect_descriptors() is wc.exit_codes.ERROR_DESCRIPTORS_FAILED


def test_inspect_descriptors_success_stores_descriptors_raw() -> None:
    raw_output = MagicMock()
    finished = MagicMock(
        is_finished_ok=True,
        outputs=MagicMock(descriptors_raw=raw_output),
    )
    wc = _make_inspect_wc(AttributeDict({"descriptors_process": finished}))
    assert wc.inspect_descriptors() is None
    assert wc._context["descriptors_raw"] is raw_output


def test_run_aggregation_failure_then_inspect_maps_to_402() -> None:
    """When ``aggregate_mace_descriptors`` raises, ``run_aggregation`` must
    record the failure in ``self.ctx`` and ``inspect_aggregation`` must
    return ``ERROR_AGGREGATION_FAILED``.
    """
    raw = MagicMock()
    mode = Str("global_mean")
    parsed = AttributeDict({"aggregation": AttributeDict({"mode": mode})})
    context = AttributeDict({"descriptors_raw": raw})
    wc = _make_workchain(parsed_inputs=parsed, context=context)
    wc.exit_codes = AttributeDict({
        "ERROR_AGGREGATION_FAILED": MagicMock(name="ERROR_AGGREGATION_FAILED"),
    })

    boom = MagicMock(side_effect=ValueError("aggregate failed"))
    with patch(
        "aiida_mace.workflows.fps_select.aggregate_mace_descriptors", boom
    ):
        wc.run_aggregation()

    assert wc._context["aggregation_failed"] is True
    assert "aggregation_result" not in wc._context
    assert wc.inspect_aggregation() is wc.exit_codes.ERROR_AGGREGATION_FAILED


def test_run_fps_failure_then_inspect_maps_to_403() -> None:
    """When ``fps_select`` raises, ``run_fps`` must record the failure and
    ``inspect_fps`` must return ``ERROR_FPS_FAILED``.
    """
    sample_sizes = List(list=[1, 2])
    seed = Int(0)
    features = MagicMock()
    parsed = AttributeDict({
        "fps": AttributeDict({"sample_sizes": sample_sizes, "seed": seed})
    })
    context = AttributeDict({"features": features})
    wc = _make_workchain(parsed_inputs=parsed, context=context)
    wc.exit_codes = AttributeDict({
        "ERROR_FPS_FAILED": MagicMock(name="ERROR_FPS_FAILED"),
    })

    boom = MagicMock(side_effect=ValueError("fps failed"))
    with patch("aiida_mace.workflows.fps_select.fps_select", boom):
        wc.run_fps()

    assert wc._context["fps_failed"] is True
    assert "fps_result" not in wc._context
    assert wc.inspect_fps() is wc.exit_codes.ERROR_FPS_FAILED


def test_run_materialization_failure_then_inspect_maps_to_404() -> None:
    """When ``materialize_frames`` raises, ``run_materialization`` must
    record the failure and ``inspect_materialization`` must return
    ``ERROR_MATERIALIZATION_FAILED``.
    """
    trajectory = MagicMock()
    selection = MagicMock()
    materialize_size = Int(2)
    parsed = AttributeDict({
        "configurations": trajectory,
        "materialize_size": materialize_size,
    })
    context = AttributeDict({"selection": selection})
    wc = _make_workchain(parsed_inputs=parsed, context=context)
    wc.exit_codes = AttributeDict({
        "ERROR_MATERIALIZATION_FAILED": MagicMock(
            name="ERROR_MATERIALIZATION_FAILED",
        ),
    })

    boom = MagicMock(side_effect=ValueError("materialize failed"))
    with patch(
        "aiida_mace.workflows.fps_select.materialize_frames", boom
    ):
        wc.run_materialization()

    assert wc._context["materialization_failed"] is True
    assert "materialization_result" not in wc._context
    assert (
        wc.inspect_materialization()
        is wc.exit_codes.ERROR_MATERIALIZATION_FAILED
    )


# ---------------------------------------------------------------------------
# Results dict
# ---------------------------------------------------------------------------


def _stored_raw_node() -> MaceDescriptorData:
    return MaceDescriptorData.from_arrays(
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


def test_results_keeps_requested_with_duplicates_and_effective_unique(
    aiida_profile_clean,
) -> None:
    """Engine-level: requested ``[2, 1, 2]`` and the effective FPS sizes
    ``[1, 2]`` must both be retained on the ``results`` Dict exactly as
    supplied by the user and computed by the calcfunction respectively.
    """
    raw = _stored_raw_node()
    outputs, node = run_get_node(
        MaceFpsSelectWorkChain,
        {
            "descriptors_raw": raw,
            "aggregation": {"mode": Str("global_mean")},
            "fps": {"sample_sizes": List(list=[2, 1, 2]), "seed": Int(0)},
        },
    )
    assert node.is_finished_ok
    results = outputs["results"].get_dict()
    assert results["descriptor_source"] == "reused"
    assert results["aggregation_mode"] == "global_mean"
    assert results["requested_sample_sizes"] == [2, 1, 2]
    assert results["sample_sizes"] == [1, 2]
    assert results["requested_sample_sizes"] != results["sample_sizes"]
    assert results["materialized"] is False
    assert "effective_start_index" in results
    assert "n_effective_sample_sizes" not in results


# ---------------------------------------------------------------------------
# Engine-level existing-raw shortcut (verbatim from brief Step 4)
# ---------------------------------------------------------------------------


def test_raw_shortcut_runs_only_local_calcfunctions(aiida_profile_clean) -> None:
    raw = _stored_raw_node()
    for mode, expected_width in (("global_mean", 4), ("per_element_mean", 8)):
        outputs, node = run_get_node(
            MaceFpsSelectWorkChain,
            {
                "descriptors_raw": raw,
                "aggregation": {"mode": Str(mode)},
                "fps": {"sample_sizes": List(list=[1, 2]), "seed": Int(0)},
            },
        )
        assert node.is_finished_ok
        assert outputs["descriptors_raw"].uuid == raw.uuid
        assert outputs["features"].get_array("features").shape == (
            2,
            expected_width,
        )
        assert outputs["selection"].get_array("sample_sizes").tolist() == [1, 2]
        descendants = node.called_descendants
        assert descendants
        assert not any(isinstance(child, CalcJobNode) for child in descendants)
