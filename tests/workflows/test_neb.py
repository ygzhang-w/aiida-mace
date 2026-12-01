"""Spec, validator, and method-level tests for MaceNebWorkChain."""

from __future__ import annotations

from unittest.mock import MagicMock

from aiida.common import AttributeDict
from aiida.orm import Bool, Dict, Float, Int, Str, StructureData
from aiida.plugins import WorkflowFactory
from ase.build import bulk

from aiida_mace.calculations.neb import MaceNebCalculation, validate_neb_inputs
from aiida_mace.workflows.neb import MaceNebWorkChain, validate_neb_workchain_inputs


_NEB_INPUT_NAMES = (
    "model",
    "initial",
    "final",
    "n_images",
    "intermediates",
    "fmax",
    "max_steps",
    "climb",
    "method",
    "optimizer",
    "code",
)
_NEB_OUTPUT_NAMES = (
    "trajectory",
    "output_images",
    "output_energies",
    "output_parameters",
    "output_history",
)


def test_neb_workchain_spec_contract() -> None:
    spec = MaceNebWorkChain.spec()
    assert "neb" in spec.inputs
    for name in _NEB_INPUT_NAMES:
        assert name in spec.inputs["neb"]
        assert name not in spec.inputs
    assert "options" not in spec.inputs["metadata"]
    assert "options" in spec.inputs["neb"]["metadata"]
    for name in _NEB_OUTPUT_NAMES:
        assert name in spec.outputs
    assert spec.exit_codes.ERROR_NEB_CALCULATION_FAILED.status == 401
    assert spec.exit_codes.ERROR_NEB_NOT_CONVERGED.status == 402


def test_neb_workchain_factory_target() -> None:
    assert WorkflowFactory("mace.neb") is MaceNebWorkChain


def test_interpolate_neb_images_calcfunction() -> None:
    from aiida_mace.functions.neb import interpolate_neb_images

    initial_atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    final_atoms = initial_atoms.copy()
    final_atoms.positions[0] += [0.3, 0.0, 0.0]
    outputs = interpolate_neb_images(
        StructureData(ase=initial_atoms),
        StructureData(ase=final_atoms),
        Int(2),
        Str("linear"),
    )
    assert set(outputs) == {"image_01", "image_02"}
    assert len(outputs["image_01"].sites) == 4


def test_workchain_validator_requires_path() -> None:
    message = validate_neb_workchain_inputs(
        {
            "neb": {
                "initial": MagicMock(),
                "final": MagicMock(),
            }
        }
    )
    assert message == "either intermediates or n_images is required"


def test_workchain_validator_rejects_withmpi() -> None:
    initial = StructureData(ase=bulk("Cu", "fcc", a=3.6, cubic=True))
    message = validate_neb_inputs(
        {
            "initial": initial,
            "final": initial,
            "n_images": Int(2),
            "metadata": {"options": {"withmpi": True}},
        }
    )
    assert message is not None and "withmpi" in message
    wrapped = validate_neb_workchain_inputs(
        {
            "neb": {
                "initial": initial,
                "final": initial,
                "n_images": Int(2),
                "metadata": {"options": {"withmpi": True}},
            }
        }
    )
    assert wrapped is not None and "withmpi" in wrapped


def _make_workchain(**inputs):
    workchain = MaceNebWorkChain.__new__(MaceNebWorkChain)
    workchain._context = AttributeDict()
    workchain._parsed_inputs = AttributeDict(inputs)
    workchain._node = MagicMock()
    workchain._logger = MagicMock()
    return workchain


def test_needs_interpolate_without_intermediates() -> None:
    workchain = _make_workchain(neb=AttributeDict({"n_images": Int(2)}))
    assert workchain.needs_interpolate() is True
    workchain = _make_workchain(
        neb=AttributeDict({"intermediates": {"image_01": MagicMock()}})
    )
    assert workchain.needs_interpolate() is False


def test_run_neb_injects_interpolated_intermediates() -> None:
    initial = StructureData(ase=bulk("Cu", "fcc", a=3.6, cubic=True))
    final = initial.clone()
    inputs = {
        "initial": initial,
        "final": final,
        "n_images": Int(2),
        "model": MagicMock(),
        "code": MagicMock(),
        "fmax": Float(0.05),
        "max_steps": Int(10),
        "climb": Bool(True),
        "method": Str("improvedtangent"),
        "optimizer": Str("fire"),
        "optimizer_kwargs": Dict({}),
        "k": Float(0.1),
        "interpolate": Str("linear"),
        "device": Str("cpu"),
        "default_dtype": Str("float64"),
        "history_interval": Int(1),
        "metadata": {},
    }
    workchain = _make_workchain(neb=AttributeDict(inputs))
    mid = {"image_01": MagicMock(), "image_02": MagicMock()}
    workchain.ctx.intermediates = mid
    submitted = {}

    def _submit(process_class, **kwargs):
        submitted["process_class"] = process_class
        submitted["inputs"] = kwargs
        return MagicMock()

    workchain.submit = _submit
    workchain.exposed_inputs = MagicMock(return_value=dict(inputs))
    workchain.run_neb()
    assert submitted["process_class"] is MaceNebCalculation
    assert submitted["inputs"]["intermediates"] == mid
    assert "n_images" not in submitted["inputs"]
    assert submitted["inputs"]["metadata"]["call_link_label"] == "neb"


def test_inspect_neb_maps_not_converged() -> None:
    workchain = _make_workchain()
    node = MagicMock()
    node.is_finished_ok = False
    node.exit_status = 340
    workchain.ctx.neb_process = node
    workchain.exposed_outputs = MagicMock(return_value={"trajectory": MagicMock()})
    workchain.out_many = MagicMock()
    workchain.exit_codes = MaceNebWorkChain.spec().exit_codes
    result = workchain.inspect_neb()
    workchain.out_many.assert_called_once()
    assert result.status == 402


def test_inspect_neb_maps_other_failure() -> None:
    workchain = _make_workchain()
    node = MagicMock()
    node.is_finished_ok = False
    node.exit_status = 310
    workchain.ctx.neb_process = node
    workchain.exposed_outputs = MagicMock(return_value={})
    workchain.out_many = MagicMock()
    workchain.exit_codes = MaceNebWorkChain.spec().exit_codes
    result = workchain.inspect_neb()
    assert result.status == 401


def test_inspect_neb_success_exposes_outputs() -> None:
    workchain = _make_workchain()
    node = MagicMock()
    node.is_finished_ok = True
    workchain.ctx.neb_process = node
    outputs = {"trajectory": MagicMock()}
    workchain.exposed_outputs = MagicMock(return_value=outputs)
    workchain.out_many = MagicMock()
    assert workchain.inspect_neb() is None
    workchain.out_many.assert_called_once_with(outputs)


def test_workchain_instantiate_forwards_child_options(
    aiida_profile_clean, neb_python_code, tiny_model_file
) -> None:
    """Builder options live under neb; instantiate no longer rejects options."""
    from aiida.engine.utils import instantiate_process
    from aiida.manage import get_manager
    from aiida_mace.data.model import MaceModelData

    initial_atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    final_atoms = initial_atoms.copy()
    final_atoms.positions[0] += [0.2, 0.0, 0.0]
    resources = {"num_machines": 1, "num_mpiprocs_per_machine": 1}

    builder = WorkflowFactory("mace.neb").get_builder()
    builder.neb.code = neb_python_code
    builder.neb.model = MaceModelData(file=tiny_model_file)
    builder.neb.initial = StructureData(ase=initial_atoms)
    builder.neb.final = StructureData(ase=final_atoms)
    builder.neb.n_images = Int(2)
    builder.neb.metadata.options.resources = resources
    builder.neb.metadata.options.queue_name = "normal"
    builder.neb.metadata.options.withmpi = False
    builder.metadata.label = "workchain-label"

    process = instantiate_process(get_manager().get_runner(), builder)
    assert "options" not in process.metadata
    assert process.metadata["label"] == "workchain-label"

    submitted = {}

    def _submit(process_class, **kwargs):
        submitted["process_class"] = process_class
        submitted["inputs"] = kwargs
        return MagicMock()

    process.submit = _submit
    process.setup()
    process.run_neb()

    assert submitted["process_class"] is MaceNebCalculation
    child_metadata = submitted["inputs"]["metadata"]
    child_options = child_metadata["options"]
    assert child_options["withmpi"] is False
    assert child_options["resources"] == resources
    assert child_options["queue_name"] == "normal"
    assert child_metadata["call_link_label"] == "neb"
    assert child_metadata.get("label") != "workchain-label"
