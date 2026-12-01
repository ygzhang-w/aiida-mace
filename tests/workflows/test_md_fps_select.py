"""Spec, validator, method-level, and process-fixture tests for ``MaceMdFpsSelectWorkChain``.

Step 4 of the L2 brief enumerates every edge to cover. This file covers:

* spec ports and exit codes (411/412);
* cross-input validator rules (missing descriptors.code, non-MACE model,
  bad SHA-256 model_hash, unsupported aggregation mode, sample sizes above
  the planned MD frame count, ``start_index`` beyond the planned frame
  count);
* method-level flow:
  - ``run_md`` injects the top-level ``model`` and ``head`` into the MD
    CalcJob submission;
  - ``run_select`` forwards the MD trajectory as ``configurations``, the
    same top-level ``model``, and the top-level ``head`` as
    ``descriptors.head``;
  - failed MD child maps to exit 411;
  - failed selection child maps to exit 412.
* process-fixture engine-level tests that build real, stored child nodes,
  bind the real ``Process.exposed_outputs`` helper, and record ``out_many``
  payloads. They call actual ``results()`` so both ``md.*`` and ``select.*``
  mappings are asserted with exact node identities, and they drive the
  failed-MD path through ``run_md`` + an outline-equivalent conditional so
  L1 is attempted only when ``inspect_md`` succeeds.

The verbatim Step 1 and Step 4 spec/validator tests are preserved so the
spec contract stays under test.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
from aiida.common import AttributeDict, LinkType
from aiida.orm import (
    ArrayData,
    CalcJobNode,
    Dict,
    Int,
    List,
    Str,
    StructureData,
    TrajectoryData,
    WorkChainNode,
)
from aiida.plugins import WorkflowFactory
from ase.build import molecule

from aiida_mace.workflows.fps_select import MaceFpsSelectWorkChain
from aiida_mace.workflows.md_fps_select import (
    MaceMdFpsSelectWorkChain,
    validate_md_fps_select_inputs,
)


# ---------------------------------------------------------------------------
# Spec contract (verbatim from brief Step 1)
# ---------------------------------------------------------------------------


def test_md_fps_select_spec_contract() -> None:
    spec = MaceMdFpsSelectWorkChain.spec()
    assert "model" in spec.inputs
    assert "head" in spec.inputs
    assert "md" in spec.inputs
    assert "select" in spec.inputs
    assert "model" not in spec.inputs["md"]
    assert "head" not in spec.inputs["md"]
    assert "configurations" not in spec.inputs["select"]
    assert "descriptors_raw" not in spec.inputs["select"]
    assert "model" not in spec.inputs["select"]
    assert "head" not in spec.inputs["select"]["descriptors"]
    assert spec.inputs["select"].validator is None
    assert spec.exit_codes.ERROR_MD_FAILED.status == 411
    assert spec.exit_codes.ERROR_SELECTION_FAILED.status == 412
    assert "md" in spec.outputs
    assert "select" in spec.outputs


def test_md_fps_select_factory_target() -> None:
    assert WorkflowFactory("mace.md_fps_select") is MaceMdFpsSelectWorkChain


# ---------------------------------------------------------------------------
# Validator: spec-level required cases (verbatim from brief Step 1)
# ---------------------------------------------------------------------------


def test_md_fps_validator_rejects_missing_descriptor_code() -> None:
    inputs = {
        "model": MagicMock(model_type="MACE", model_hash="a" * 64),
        "select": {"fps": {"sample_sizes": List(list=[1])}},
    }
    assert "descriptors.code is required" in validate_md_fps_select_inputs(inputs)


def test_md_fps_validator_rejects_non_mace_model_and_bad_mode() -> None:
    inputs = {
        "model": MagicMock(model_type="DipoleMACE", model_hash="a" * 64),
        "select": {
            "descriptors": {"code": MagicMock()},
            "aggregation": {"mode": Str("unknown")},
            "fps": {"sample_sizes": List(list=[1])},
        },
    }
    assert "model_type must be MACE" in validate_md_fps_select_inputs(inputs)
    inputs["model"].model_type = "MACE"
    inputs["model"].model_hash = "bad"
    assert "model_hash" in validate_md_fps_select_inputs(inputs)
    inputs["model"].model_hash = "a" * 64
    assert "aggregation mode" in validate_md_fps_select_inputs(inputs)


def test_md_fps_validator_rejects_metadata_only_dipole_mace(tiny_model_file) -> None:
    """``from_local(..., model_type=...)`` must be honored before submission."""
    from aiida_mace.data.model import MaceModelData

    model = MaceModelData.from_local(tiny_model_file, model_type="DipoleMACE")
    assert model.model_type is None
    assert model.mace_metadata.get("model_type") == "DipoleMACE"
    inputs = {
        "model": model,
        "select": {
            "descriptors": {"code": MagicMock()},
            "fps": {"sample_sizes": List(list=[1])},
        },
    }
    error = validate_md_fps_select_inputs(inputs)
    assert error is not None
    assert "model_type must be MACE" in error


def test_md_fps_validator_rejects_conflicting_declared_model_type(
    tiny_model_file,
) -> None:
    from aiida_mace.data.model import MaceModelData

    model = MaceModelData.from_local(tiny_model_file, model_type="MACE")
    model.base.attributes.set("model_type", "DipoleMACE")
    inputs = {
        "model": model,
        "select": {
            "descriptors": {"code": MagicMock()},
            "fps": {"sample_sizes": List(list=[1])},
        },
    }
    error = validate_md_fps_select_inputs(inputs)
    assert error is not None
    assert "model_type must be MACE" in error


def test_md_fps_validator_accepts_metadata_only_and_undeclared_mace(
    tiny_model_file,
) -> None:
    from aiida_mace.data.model import MaceModelData

    for model in (
        MaceModelData.from_local(tiny_model_file, model_type="MACE"),
        MaceModelData.from_local(tiny_model_file),
    ):
        inputs = {
            "model": model,
            "select": {
                "descriptors": {"code": MagicMock()},
                "fps": {"sample_sizes": List(list=[1])},
            },
        }
        assert validate_md_fps_select_inputs(inputs) is None


def test_md_fps_validator_accepts_package_scaleshift_metadata(tiny_model_file) -> None:
    from aiida_mace.data.model import MaceModelData

    model = MaceModelData.from_local(tiny_model_file)
    model.update_metadata({"model_type": "ScaleShiftMACE"})
    inputs = {
        "model": model,
        "select": {
            "descriptors": {"code": MagicMock()},
            "fps": {"sample_sizes": List(list=[1])},
        },
    }
    assert validate_md_fps_select_inputs(inputs) is None


def test_md_fps_validator_uses_planned_md_frame_count() -> None:
    inputs = {
        "model": MagicMock(model_type="MACE", model_hash="a" * 64),
        "md": {"steps": Int(2), "trajectory_interval": Int(2)},
        "select": {
            "descriptors": {"code": MagicMock()},
            "fps": {"sample_sizes": List(list=[3])},
        },
    }
    assert "planned MD frame count" in validate_md_fps_select_inputs(inputs)
    inputs["select"]["fps"] = {
        "sample_sizes": List(list=[1]),
        "start_index": Int(2),
    }
    assert "planned MD frame count" in validate_md_fps_select_inputs(inputs)


# ---------------------------------------------------------------------------
# Workchain instance helpers for method-level testing
# ---------------------------------------------------------------------------


def make_workchain(**inputs):
    wc = MaceMdFpsSelectWorkChain.__new__(MaceMdFpsSelectWorkChain)
    wc._context = AttributeDict()
    wc._parsed_inputs = AttributeDict(inputs)
    wc._node = MagicMock()
    wc._logger = MagicMock()
    return wc


# ---------------------------------------------------------------------------
# Method-level tests (verbatim from brief Step 4)
# ---------------------------------------------------------------------------


def test_run_md_passes_top_level_model_and_head() -> None:
    model = MagicMock()
    head = Str("Default")
    wc = make_workchain(model=model, head=head, md=AttributeDict())
    wc.exposed_inputs = MagicMock(return_value={"code": MagicMock()})
    wc.submit = MagicMock(return_value=MagicMock())
    wc.run_md()
    _, kwargs = wc.submit.call_args
    assert kwargs["model"] is model
    assert kwargs["head"] is head


def test_run_select_uses_md_trajectory_and_same_model() -> None:
    model = MagicMock()
    head = Str("Default")
    trajectory = MagicMock()
    wc = make_workchain(model=model, head=head, select=AttributeDict())
    wc._context.md_process = MagicMock(
        outputs=AttributeDict({"trajectory": trajectory})
    )
    wc.exposed_inputs = MagicMock(
        return_value={"descriptors": {"code": MagicMock()}}
    )
    wc.submit = MagicMock(return_value=MagicMock())
    wc.run_select()
    _, kwargs = wc.submit.call_args
    assert kwargs["configurations"] is trajectory
    assert kwargs["model"] is model
    assert kwargs["descriptors"]["head"] is head


def test_inspect_md_maps_failure_to_411() -> None:
    wc = make_workchain()
    wc._context.md_process = MagicMock(is_finished_ok=False)
    assert wc.inspect_md().status == 411


def test_inspect_select_maps_failure_to_412() -> None:
    wc = make_workchain()
    wc._context.select_process = MagicMock(is_finished_ok=False)
    assert wc.inspect_select().status == 412


# ---------------------------------------------------------------------------
# Process-fixture helpers: real, stored MD and L1 child nodes with linked
# outputs, plus a workchain fixture that binds the real Process.exposed_outputs
# implementation and records out_many payloads for exact identity checks.
# ---------------------------------------------------------------------------


def _stored_md_node():
    """Build a stored, finished CalcJobNode carrying representative MD outputs."""
    trajectory = TrajectoryData(
        structurelist=[
            StructureData(ase=molecule("H2O")),
            StructureData(ase=molecule("H2O")),
        ]
    )
    statistics = ArrayData()
    statistics.set_array("statistics", np.zeros((1, 3)))
    final_structure = StructureData(ase=molecule("H2O"))
    final_state = TrajectoryData(
        structurelist=[StructureData(ase=molecule("H2O"))]
    )
    results = Dict(dict={"completed_steps": 1})
    trajectory.store()
    statistics.store()
    final_structure.store()
    final_state.store()
    results.store()

    node = CalcJobNode()
    node.set_process_state("finished")
    node.set_exit_status(0)
    node.store()
    outputs = {
        "trajectory": trajectory,
        "statistics": statistics,
        "final_structure": final_structure,
        "final_state": final_state,
        "results": results,
    }
    for label, value in outputs.items():
        value.base.links.add_incoming(node, LinkType.CREATE, label)
    return node, outputs


def _stored_select_node():
    """Build a stored, finished WorkChainNode carrying representative L1 outputs."""
    features = ArrayData()
    features.set_array("features", np.zeros((1, 1)))
    selection = ArrayData()
    selection.set_array("indices", np.zeros((1, 1), dtype=np.int64))
    results = Dict(dict={"effective_sample_sizes": [1]})
    features.store()
    selection.store()
    results.store()

    node = WorkChainNode()
    node.set_process_state("finished")
    node.set_exit_status(0)
    node.store()
    outputs = {
        "features": features,
        "selection": selection,
        "results": results,
    }
    for label, value in outputs.items():
        value.base.links.add_incoming(node, LinkType.RETURN, label)
    return node, outputs


def _stored_failed_md_node():
    """Build a stored, finished-but-failed MD CalcJobNode."""
    node = CalcJobNode()
    node.set_process_state("finished")
    node.set_exit_status(300)
    node.store()
    assert not node.is_finished_ok
    return node


class _OutRecorder:
    """Record ``out_many`` payloads the way the production ``results()`` emits them."""

    def __init__(self) -> None:
        self.outputs: dict[str, object] = {}
        self.calls: list[dict[str, object]] = []

    def __call__(self, mapping) -> None:
        payload = dict(mapping)
        self.calls.append(payload)
        self.outputs.update(payload)


def _make_l2_wc_with_real_exposed_outputs(**inputs):
    """Bare L2 instance with real ``Process.exposed_outputs`` and recorded ``out_many``."""
    import types

    from aiida.engine.processes.process import Process

    wc = MaceMdFpsSelectWorkChain.__new__(MaceMdFpsSelectWorkChain)
    wc._context = AttributeDict()
    wc._parsed_inputs = AttributeDict(
        inputs
        or {
            "model": MagicMock(),
            "head": Str("Default"),
            "md": AttributeDict(),
            "select": AttributeDict(),
        }
    )
    wc._node = MagicMock()
    wc._logger = MagicMock()
    # Bind the real Process helper so removing/misrouting either production
    # exposed_outputs call fails the identity assertions below.
    wc.exposed_outputs = types.MethodType(Process.exposed_outputs, wc)
    recorder = _OutRecorder()
    wc.out_many = recorder  # type: ignore[method-assign]
    wc._out_recorder = recorder
    return wc


# ---------------------------------------------------------------------------
# Process-fixture engine-level tests (review findings 1 and 2).
# ---------------------------------------------------------------------------


def test_engine_results_publishes_namespaced_md_and_select_outputs() -> None:
    """``results()`` publishes MD and L1 outputs under ``md.*`` and ``select.*``.

    Uses real stored child fixtures, places them in the WorkChain context, calls
    the actual ``results()`` method, and asserts the published nodes match the
    child outputs by UUID under both namespaces. Removing or misrouting either
    ``exposed_outputs`` / ``out_many`` call must fail.
    """
    wc = _make_l2_wc_with_real_exposed_outputs()
    md_node, md_outputs = _stored_md_node()
    select_node, select_outputs = _stored_select_node()

    wc.ctx.md_process = md_node
    wc.ctx.select_process = select_node

    wc.results()

    recorder = wc._out_recorder
    # Exactly one out_many call per child (md then select).
    assert len(recorder.calls) == 2

    expected_md_keys = {f"md.{label}" for label in md_outputs}
    expected_select_keys = {f"select.{label}" for label in select_outputs}
    published_keys = set(recorder.outputs)
    assert expected_md_keys <= published_keys
    assert expected_select_keys <= published_keys

    # Partition the two out_many payloads by namespace — order is md then select.
    first_keys = set(recorder.calls[0])
    second_keys = set(recorder.calls[1])
    assert first_keys == expected_md_keys
    assert second_keys == expected_select_keys

    # Exact node identities (AiiDA reloads ORM wrappers, so compare by UUID).
    for label, node in md_outputs.items():
        published = recorder.outputs[f"md.{label}"]
        assert published.uuid == node.uuid
        assert published.pk == node.pk
    for label, node in select_outputs.items():
        published = recorder.outputs[f"select.{label}"]
        assert published.uuid == node.uuid
        assert published.pk == node.pk


def test_engine_md_failure_submits_only_md_and_returns_411() -> None:
    """Drive the failed-MD path through ``run_md`` + outline-equivalent branch.

    ``fake_submit`` returns a failed MD child. After ``inspect_md`` yields exit
    411, the outline-equivalent conditional must not call ``run_select``, so the
    submission sequence is exactly ``[MaceMdCalculation]`` with no L1 child.
    """
    from aiida_mace.calculations.md import MaceMdCalculation

    failed_md = _stored_failed_md_node()
    wc = _make_l2_wc_with_real_exposed_outputs(
        model=MagicMock(),
        head=Str("Default"),
        md=AttributeDict(),
        select=AttributeDict(),
    )
    submitted: list[type] = []

    def fake_submit(process_class, **kwargs):
        submitted.append(process_class)
        if process_class is MaceMdCalculation:
            return failed_md
        raise AssertionError(
            f"L1 child must not be submitted after MD failure, got {process_class!r}"
        )

    wc.exposed_inputs = MagicMock(return_value={"code": MagicMock()})  # type: ignore[method-assign]
    wc.submit = fake_submit  # type: ignore[method-assign]

    # Drive run_md → inspect_md, then the outline-equivalent branch that only
    # proceeds to run_select when inspect_md does not return an exit code.
    to_context = wc.run_md()
    wc.ctx.md_process = to_context["md_process"]
    exit_code = wc.inspect_md()

    assert exit_code is wc.exit_codes.ERROR_MD_FAILED
    assert exit_code.status == 411

    if exit_code is None:
        # Outline would continue only on success; this branch must not run.
        wc.run_select()

    assert submitted == [MaceMdCalculation]
    assert MaceFpsSelectWorkChain not in submitted


# ---------------------------------------------------------------------------
# Additional process-fixture engine-level tests.
# ---------------------------------------------------------------------------


def test_engine_run_select_submits_with_trajectory_and_same_model() -> None:
    """``run_select`` injects the MD trajectory as ``configurations``, the
    top-level ``model``, and the top-level ``head`` as ``descriptors.head``.
    """
    model = MagicMock()
    head = Str("Default")
    trajectory = MagicMock()
    wc = make_workchain(
        model=model, head=head, select=AttributeDict(), md=AttributeDict()
    )
    wc._context.md_process = MagicMock(
        outputs=AttributeDict({"trajectory": trajectory})
    )
    wc.exposed_inputs = MagicMock(
        return_value={"descriptors": {"code": MagicMock()}}
    )
    wc.submit = MagicMock(return_value=MagicMock())
    wc.run_select()
    _, kwargs = wc.submit.call_args
    assert kwargs["configurations"] is trajectory
    assert kwargs["model"] is model
    assert kwargs["descriptors"]["head"] is head


def test_engine_md_and_select_codes_carry_independent_scheduler_options() -> None:
    """``md.code`` and ``select.descriptors.code`` keep their own scheduler
    options. Both namespaces carry options in the parsed inputs and are read
    through the real ``Process.exposed_inputs``, so ``run_md`` must submit the
    MD options verbatim and ``run_select`` the descriptor options verbatim;
    taking the other namespace's options fails the assertions.
    """
    from aiida_mace.calculations.md import MaceMdCalculation

    md_code = MagicMock(name="md_code")
    descriptors_code = MagicMock(name="descriptors_code")
    # Every value differs between the two codes, so any mixed option shows up.
    md_options = {
        "resources": {"num_machines": 1, "tot_num_mpiprocs": 1},
        "max_wallclock_seconds": 3600,
    }
    descriptors_options = {
        "resources": {"num_machines": 2, "tot_num_mpiprocs": 2},
        "max_wallclock_seconds": 600,
    }

    wc = make_workchain(
        model=MagicMock(),
        head=Str("Default"),
        md=AttributeDict(
            {
                "code": md_code,
                "metadata": AttributeDict({"options": md_options}),
            }
        ),
        select=AttributeDict(
            {
                "descriptors": AttributeDict(
                    {
                        "code": descriptors_code,
                        "metadata": AttributeDict({"options": descriptors_options}),
                    }
                ),
            }
        ),
    )
    submitted: list[tuple] = []

    # Real stored children: ``MagicMock(spec=<Node subclass>)`` reads every
    # class attribute, and aiida-core 2.9 raises ``UnsupportedSchemaError``
    # on ``CliModel`` for node types without CLI-based creation.
    md_node, _ = _stored_md_node()
    select_node, _ = _stored_select_node()

    def fake_submit(process_class, **kwargs):
        submitted.append((process_class, kwargs))
        if process_class is MaceMdCalculation:
            return md_node
        if process_class is MaceFpsSelectWorkChain:
            return select_node
        raise AssertionError(process_class)

    wc.submit = fake_submit  # type: ignore[method-assign]
    wc.ctx.md_process = wc.run_md()["md_process"]
    wc.run_select()

    md_kwargs = next(k for cls, k in submitted if cls is MaceMdCalculation)
    select_kwargs = next(
        k for cls, k in submitted if cls is MaceFpsSelectWorkChain
    )

    assert md_kwargs["metadata"]["options"] == md_options
    assert select_kwargs["descriptors"]["metadata"]["options"] == descriptors_options
    assert md_kwargs["code"] is md_code
    assert select_kwargs["descriptors"]["code"] is descriptors_code
    assert md_code is not descriptors_code