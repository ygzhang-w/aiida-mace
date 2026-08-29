"""Reusable descriptor aggregation and FPS frame selection WorkChain."""

from __future__ import annotations

from typing import Any

from aiida import orm
from aiida.engine import ToContext, WorkChain, if_

from aiida_mace.calculations.descriptors import MaceDescriptorsCalculation
from aiida_mace.data.descriptor import MaceDescriptorData
from aiida_mace.data.model import MaceModelData
from aiida_mace.functions.selection import (
    aggregate_mace_descriptors,
    fps_select,
    materialize_frames,
)
from aiida_mace.utils.descriptor_ops import AGGREGATION_MODES
from aiida_mace.utils.model_metadata import validate_declared_mace_model_type


def _requested_sample_sizes(inputs: dict[str, Any]) -> list[Any]:
    namespace = inputs.get("fps", {})
    node = namespace.get("sample_sizes")
    return [] if node is None else list(node.get_list())


def _frame_count(raw, configurations) -> int:
    if raw is not None:
        return int(raw.base.attributes.get("n_frames"))
    if isinstance(configurations, orm.StructureData):
        return 1
    return len(configurations.get_stepids())


def validate_fps_select_inputs(inputs: dict[str, Any], _ctx=None) -> str | None:
    raw = inputs.get("descriptors_raw")
    configurations = inputs.get("configurations")
    model = inputs.get("model")
    descriptors = inputs.get("descriptors", {})
    has_descriptor_code = bool(descriptors and descriptors.get("code"))
    if raw is None:
        if configurations is None or model is None or not has_descriptor_code:
            return "provide descriptors_raw or configurations + model + descriptors.code"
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
    else:
        if model is not None:
            return "must not provide model when descriptors_raw is supplied"
        if descriptors:
            return "must not provide descriptor execution inputs with descriptors_raw"
        if not raw.invariants_only:
            return "descriptors_raw must contain invariant descriptors"
        if configurations is not None and raw.source_uuid != str(configurations.uuid):
            return "configurations UUID does not match descriptors_raw source_uuid"
    aggregation = inputs.get("aggregation", {})
    mode = aggregation.get("mode")
    if mode is not None and mode.value not in AGGREGATION_MODES:
        return f"unsupported aggregation mode: {mode.value}"
    requested_sizes = _requested_sample_sizes(inputs)
    if not requested_sizes or any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0
        for size in requested_sizes
    ):
        return "fps.sample_sizes must contain positive integers"
    sizes = sorted(set(requested_sizes))
    n_frames = _frame_count(raw, configurations)
    if sizes[-1] > n_frames:
        return "fps.sample_sizes cannot exceed the source frame count"
    start_index = inputs.get("fps", {}).get("start_index")
    if start_index is not None and not 0 <= start_index.value < n_frames:
        return "fps.start_index must be in [0, n_frames)"
    materialize_size = inputs.get("materialize_size")
    if materialize_size is not None:
        if configurations is None:
            return "configurations is required for materialization"
        if materialize_size.value not in sizes:
            return "materialize_size must be an effective sample size"
        if isinstance(configurations, orm.StructureData) and sizes != [1]:
            return "StructureData selection only supports sample size 1"
    return None


class MaceFpsSelectWorkChain(WorkChain):
    """Compute or reuse descriptors, aggregate, FPS-select, and materialize."""

    @classmethod
    def define(cls, spec) -> None:
        super().define(spec)
        spec.input(
            "configurations",
            valid_type=(orm.StructureData, orm.TrajectoryData),
            required=False,
        )
        spec.input("descriptors_raw", valid_type=MaceDescriptorData, required=False)
        spec.input("model", valid_type=MaceModelData, required=False)
        spec.expose_inputs(
            MaceDescriptorsCalculation,
            namespace="descriptors",
            exclude=("configurations", "model", "invariants_only"),
            namespace_options={"required": False, "populate_defaults": False},
        )
        spec.input_namespace(
            "aggregation", required=False, populate_defaults=True
        )
        spec.input(
            "aggregation.mode",
            valid_type=orm.Str,
            default=lambda: orm.Str("global_mean"),
        )
        spec.input_namespace("fps")
        spec.input("fps.sample_sizes", valid_type=orm.List)
        spec.input("fps.seed", valid_type=orm.Int, default=lambda: orm.Int(0))
        spec.input("fps.start_index", valid_type=orm.Int, required=False)
        spec.input("materialize_size", valid_type=orm.Int, required=False)
        spec.inputs.validator = validate_fps_select_inputs
        spec.output("descriptors_raw", valid_type=MaceDescriptorData)
        spec.output("features", valid_type=orm.ArrayData)
        spec.output("selection", valid_type=orm.ArrayData)
        spec.output("selected_structure", valid_type=orm.StructureData, required=False)
        spec.output("selected_trajectory", valid_type=orm.TrajectoryData, required=False)
        spec.output("results", valid_type=orm.Dict)
        spec.exit_code(401, "ERROR_DESCRIPTORS_FAILED", message="Descriptor CalcJob failed.")
        spec.exit_code(402, "ERROR_AGGREGATION_FAILED", message="Descriptor aggregation calcfunction failed.")
        spec.exit_code(403, "ERROR_FPS_FAILED", message="FPS selection calcfunction failed.")
        spec.exit_code(404, "ERROR_MATERIALIZATION_FAILED", message="Frame materialization calcfunction failed.")
        spec.outline(
            cls.setup,
            if_(cls.should_run_descriptors)(
                cls.run_descriptors,
                cls.inspect_descriptors,
            ),
            cls.run_aggregation,
            cls.inspect_aggregation,
            cls.run_fps,
            cls.inspect_fps,
            if_(cls.should_materialize)(
                cls.run_materialization,
                cls.inspect_materialization,
            ),
            cls.results,
        )

    def setup(self) -> None:
        self.ctx.descriptors_raw = self.inputs.get("descriptors_raw")

    def should_run_descriptors(self) -> bool:
        return self.ctx.descriptors_raw is None

    def should_materialize(self) -> bool:
        return "materialize_size" in self.inputs

    def run_descriptors(self) -> ToContext:
        inputs = self.exposed_inputs(
            MaceDescriptorsCalculation, namespace="descriptors"
        )
        inputs["configurations"] = self.inputs.configurations
        inputs["model"] = self.inputs.model
        inputs["invariants_only"] = orm.Bool(True)
        metadata = dict(inputs.get("metadata", {}))
        metadata["call_link_label"] = "descriptors"
        inputs["metadata"] = metadata
        return ToContext(
            descriptors_process=self.submit(MaceDescriptorsCalculation, **inputs)
        )

    def inspect_descriptors(self):
        node = self.ctx.descriptors_process
        if not node.is_finished_ok:
            return self.exit_codes.ERROR_DESCRIPTORS_FAILED
        self.ctx.descriptors_raw = node.outputs.descriptors_raw

    def run_aggregation(self) -> None:
        try:
            self.ctx.aggregation_result = aggregate_mace_descriptors(
                descriptors_raw=self.ctx.descriptors_raw,
                mode=self.inputs.aggregation.mode,
            )
        except Exception:
            self.ctx.aggregation_failed = True

    def inspect_aggregation(self):
        if getattr(self.ctx, "aggregation_failed", False):
            return self.exit_codes.ERROR_AGGREGATION_FAILED
        self.ctx.features = self.ctx.aggregation_result

    def run_fps(self) -> None:
        normalized_sizes = orm.List(
            list=sorted(set(self.inputs.fps.sample_sizes.get_list()))
        )
        inputs = {
            "features": self.ctx.features,
            "sample_sizes": normalized_sizes,
            "seed": self.inputs.fps.seed,
        }
        if "start_index" in self.inputs.fps:
            inputs["start_index"] = self.inputs.fps.start_index
        try:
            self.ctx.fps_result = fps_select(**inputs)
        except Exception:
            self.ctx.fps_failed = True

    def inspect_fps(self):
        if getattr(self.ctx, "fps_failed", False):
            return self.exit_codes.ERROR_FPS_FAILED
        self.ctx.selection = self.ctx.fps_result

    def run_materialization(self) -> None:
        try:
            self.ctx.materialization_result = materialize_frames(
                configurations=self.inputs.configurations,
                selection=self.ctx.selection,
                materialize_size=self.inputs.materialize_size,
            )
        except Exception:
            self.ctx.materialization_failed = True

    def inspect_materialization(self):
        if getattr(self.ctx, "materialization_failed", False):
            return self.exit_codes.ERROR_MATERIALIZATION_FAILED
        result = self.ctx.materialization_result
        if "selected_structure" in result:
            self.ctx.selected_structure = result["selected_structure"]
        if "selected_trajectory" in result:
            self.ctx.selected_trajectory = result["selected_trajectory"]

    def results(self) -> None:
        self.out("descriptors_raw", self.ctx.descriptors_raw)
        self.out("features", self.ctx.features)
        self.out("selection", self.ctx.selection)
        if "selected_structure" in self.ctx:
            self.out("selected_structure", self.ctx.selected_structure)
        if "selected_trajectory" in self.ctx:
            self.out("selected_trajectory", self.ctx.selected_trajectory)
        results_node = orm.Dict(
            dict={
                "descriptor_source": (
                    "computed" if "descriptors_process" in self.ctx else "reused"
                ),
                "aggregation_mode": self.inputs.aggregation.mode.value,
                "requested_sample_sizes": (
                    self.inputs.fps.sample_sizes.get_list()
                ),
                "sample_sizes": self.ctx.selection.get_array("sample_sizes").tolist(),
                "effective_start_index": self.ctx.selection.base.attributes.get(
                    "effective_start_index"
                ),
                "materialized": "materialization_result" in self.ctx,
            }
        )
        results_node.store()
        self.out("results", results_node)
