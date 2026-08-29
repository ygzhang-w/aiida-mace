"""MACE MD followed by one nested FPS selection WorkChain."""

from __future__ import annotations

from typing import Any

from aiida import orm
from aiida.engine import ToContext, WorkChain

from aiida_mace.calculations.md import MaceMdCalculation
from aiida_mace.data.model import MaceModelData
from aiida_mace.utils.descriptor_ops import AGGREGATION_MODES
from aiida_mace.utils.model_metadata import validate_declared_mace_model_type
from aiida_mace.workflows.fps_select import MaceFpsSelectWorkChain


def validate_md_fps_select_inputs(
    inputs: dict[str, Any], _ctx: Any = None
) -> str | None:
    """Cross-input validator for :class:`MaceMdFpsSelectWorkChain`."""
    model = inputs.get("model")
    if model is not None:
        model_hash = model.model_hash
        if (
            not isinstance(model_hash, str)
            or len(model_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in model_hash
            )
        ):
            return "model must carry a SHA-256 model_hash"
        type_error = validate_declared_mace_model_type(
            model, present_message="model.model_type must be MACE"
        )
        if type_error is not None:
            return type_error
    head = inputs.get("head")
    if head is not None and not head.value:
        return "head must be non-empty"
    select = inputs.get("select", {})
    descriptors = select.get("descriptors", {})
    if not descriptors.get("code"):
        return "select.descriptors.code is required"
    fps = select.get("fps", {})
    sizes_node = fps.get("sample_sizes")
    sizes: list[Any] = [] if sizes_node is None else list(sizes_node.get_list())
    if not sizes or any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0
        for size in sizes
    ):
        return "select.fps.sample_sizes must contain positive integers"
    mode = select.get("aggregation", {}).get("mode")
    if mode is not None and mode.value not in AGGREGATION_MODES:
        return f"unsupported aggregation mode: {mode.value}"
    start_index = fps.get("start_index")
    if start_index is not None and start_index.value < 0:
        return "select.fps.start_index must be non-negative"
    md = inputs.get("md", {})
    steps = md.get("steps")
    interval = md.get("trajectory_interval")
    if (
        steps is not None
        and interval is not None
        and steps.value >= 0
        and interval.value > 0
    ):
        n_frames = 1 + (steps.value + interval.value - 1) // interval.value
        if max(set(sizes)) > n_frames:
            return (
                "select.fps.sample_sizes exceed the planned MD frame count"
            )
        if start_index is not None and start_index.value >= n_frames:
            return (
                "select.fps.start_index exceeds the planned MD frame count"
            )
    materialize_size = select.get("materialize_size")
    if materialize_size is not None and materialize_size.value not in set(sizes):
        return "select.materialize_size must be an effective sample size"
    return None


class MaceMdFpsSelectWorkChain(WorkChain):
    """Run one fixed-condition MD segment and one nested L1 selection."""

    @classmethod
    def define(cls, spec) -> None:
        super().define(spec)
        spec.input("model", valid_type=MaceModelData)
        spec.input("head", valid_type=orm.Str, required=False)
        spec.expose_inputs(
            MaceMdCalculation,
            namespace="md",
            exclude=("model", "head"),
        )
        spec.expose_inputs(
            MaceFpsSelectWorkChain,
            namespace="select",
            exclude=(
                "configurations",
                "descriptors_raw",
                "model",
                "descriptors.head",
            ),
            namespace_options={"validator": None},
        )
        spec.expose_outputs(MaceMdCalculation, namespace="md")
        spec.expose_outputs(MaceFpsSelectWorkChain, namespace="select")
        spec.inputs.validator = validate_md_fps_select_inputs
        spec.exit_code(411, "ERROR_MD_FAILED", message="MD CalcJob failed.")
        spec.exit_code(412, "ERROR_SELECTION_FAILED", message="Selection WorkChain failed.")
        spec.outline(
            cls.run_md,
            cls.inspect_md,
            cls.run_select,
            cls.inspect_select,
            cls.results,
        )

    def run_md(self) -> ToContext:
        inputs = self.exposed_inputs(MaceMdCalculation, namespace="md")
        inputs["model"] = self.inputs.model
        if "head" in self.inputs:
            inputs["head"] = self.inputs.head
        metadata = dict(inputs.get("metadata", {}))
        metadata["call_link_label"] = "md"
        inputs["metadata"] = metadata
        return ToContext(md_process=self.submit(MaceMdCalculation, **inputs))

    def inspect_md(self):
        if not self.ctx.md_process.is_finished_ok:
            return self.exit_codes.ERROR_MD_FAILED

    def run_select(self) -> ToContext:
        inputs = self.exposed_inputs(MaceFpsSelectWorkChain, namespace="select")
        inputs["configurations"] = self.ctx.md_process.outputs.trajectory
        inputs["model"] = self.inputs.model
        descriptors = dict(inputs.get("descriptors", {}))
        if "head" in self.inputs:
            descriptors["head"] = self.inputs.head
        inputs["descriptors"] = descriptors
        metadata = dict(inputs.get("metadata", {}))
        metadata["call_link_label"] = "select"
        inputs["metadata"] = metadata
        return ToContext(
            select_process=self.submit(MaceFpsSelectWorkChain, **inputs)
        )

    def inspect_select(self):
        if not self.ctx.select_process.is_finished_ok:
            return self.exit_codes.ERROR_SELECTION_FAILED

    def results(self) -> None:
        self.out_many(
            self.exposed_outputs(
                self.ctx.md_process,
                MaceMdCalculation,
                namespace="md",
            )
        )
        self.out_many(
            self.exposed_outputs(
                self.ctx.select_process,
                MaceFpsSelectWorkChain,
                namespace="select",
            )
        )