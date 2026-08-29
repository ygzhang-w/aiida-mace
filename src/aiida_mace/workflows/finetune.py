"""MaceFineTuneWorkChain: compose foundation fetch, selection, training, evaluation."""

from __future__ import annotations

from typing import Any

from aiida import orm
from aiida.engine import WorkChain, if_, ToContext
from aiida.orm import Bool, Dict, SinglefileData, Str

from aiida_mace.calculations.evaluate import EvaluateCalculation
from aiida_mace.calculations.finetuning_select import FineTuningSelectCalculation
from aiida_mace.calculations.foundation_fetch import FoundationModelFetchCalculation
from aiida_mace.calculations.train import TrainCalculation
from aiida_mace.data.model import MaceModelData


def _validate_inputs(inputs: dict[str, Any], _ctx=None) -> str | None:
    """Validate cross-input consistency for MaceFineTuneWorkChain."""
    has_model = "foundation_model" in inputs
    has_registry = bool(inputs.get("foundation"))

    if not has_model and not has_registry:
        return (
            "No foundation source provided. Supply either 'foundation_model' "
            "or the 'foundation' namespace (family + model_key)."
        )
    if has_model and has_registry:
        return (
            "Both 'foundation_model' and 'foundation' namespace provided. "
            "Supply exactly one."
        )

    has_select_code = "code_select" in inputs
    has_pretrain = "pretraining_file" in inputs
    if has_select_code and not has_pretrain:
        return (
            "'code_select' provided without 'pretraining_file'. "
            "Selection requires both."
        )
    if has_pretrain and not has_select_code:
        return (
            "'pretraining_file' provided without 'code_select'. "
            "Selection requires both."
        )

    has_eval_code = "code_evaluate" in inputs
    has_eval_configs = "evaluation" in inputs and "configs" in inputs.get("evaluation", {})
    if has_eval_code and not has_eval_configs:
        return (
            "'code_evaluate' provided without 'evaluation.configs'. "
            "Evaluation requires both."
        )
    if has_eval_configs and not has_eval_code:
        return (
            "'evaluation.configs' provided without 'code_evaluate'. "
            "Evaluation requires both."
        )

    # Any child CalcJob requires shared scheduler options with resources.
    child_steps = any(
        inputs.get(k) for k in ("code_train", "code_select", "code_evaluate")
    )
    if not child_steps and has_registry:
        child_steps = bool(inputs.get("foundation", {}).get("code"))
    if child_steps:
        options = inputs.get("options")
        if options is None:
            return "options (with resources) is required when a child step is requested"
        resources = options.get("resources") if isinstance(options, dict) else options.get_dict().get("resources")
        if not resources:
            return "options.resources is required when a child step is requested"

    return None


class MaceFineTuneWorkChain(WorkChain):
    """Compose foundation fetch, optional selection, training, and optional evaluation.

    Data flow:

    - Foundation: supplied ``foundation_model`` OR fetched via registry inputs.
    - Selection: optional ``pretraining_file`` + ``code_select`` →
      ``FineTuningSelectCalculation`` → ``selected_configs`` feeds training
      ``pt_train_file``.
    - Training: ``train_file`` is always the fine-tuning dataset;
      ``selected_configs`` (not ``combined_configs``) becomes ``pt_train_file``.
    - Evaluation: optional, runs on the trained model.
    """

    @classmethod
    def define(cls, spec) -> None:
        super().define(spec)

        # Required
        spec.input("code_train", valid_type=orm.AbstractCode)
        spec.input("train_file", valid_type=SinglefileData)
        spec.input("name", valid_type=Str)

        # Foundation — exactly one path
        spec.input(
            "foundation_model",
            valid_type=MaceModelData,
            required=False,
            help="Existing foundation model for fine-tuning.",
        )
        spec.input_namespace(
            "foundation",
            required=False,
            help="Registry foundation fetch inputs.",
        )
        spec.input(
            "foundation.code",
            valid_type=orm.AbstractCode,
            required=False,
            help="Code for FoundationModelFetchCalculation.",
        )
        spec.input(
            "foundation.family",
            valid_type=Str,
            required=False,
            help="Foundation model family.",
        )
        spec.input(
            "foundation.model_key",
            valid_type=Str,
            required=False,
            help="Foundation model key within the family.",
        )
        spec.input(
            "foundation.accept_license",
            valid_type=Bool,
            required=False,
            help="Accept non-MIT license.",
        )

        # Optional selection
        spec.input(
            "code_select",
            valid_type=orm.AbstractCode,
            required=False,
            help="Code for FineTuningSelectCalculation.",
        )
        spec.input(
            "pretraining_file",
            valid_type=SinglefileData,
            required=False,
            help="Pretraining configurations for selection.",
        )
        spec.input_namespace(
            "selection",
            required=False,
            help="Additional FineTuningSelectCalculation options.",
        )

        # Optional training overrides
        spec.input_namespace(
            "training",
            required=False,
            help="Additional TrainCalculation fine-tuning options.",
        )

        # Optional evaluation
        spec.input(
            "code_evaluate",
            valid_type=orm.AbstractCode,
            required=False,
            help="Code for EvaluateCalculation.",
        )
        spec.input_namespace(
            "evaluation",
            required=False,
            help="EvaluateCalculation options.",
        )
        spec.input(
            "evaluation.configs",
            valid_type=SinglefileData,
            required=False,
            help="Configurations for evaluation.",
        )
        spec.input(
            "options",
            valid_type=orm.Dict,
            required=False,
            help="Scheduler options (resources, max_wallclock_seconds, …) forwarded to every child.",
        )


        spec.inputs.validator = _validate_inputs

        spec.outline(
            cls.setup,
            if_(cls.should_fetch_foundation)(
                cls.run_foundation_fetch,
                cls.inspect_foundation_fetch,
            ),
            if_(cls.should_select)(
                cls.run_selection,
                cls.inspect_selection,
            ),
            cls.run_training,
            cls.inspect_training,
            if_(cls.should_evaluate)(
                cls.run_evaluation,
                cls.inspect_evaluation,
            ),
            cls.results,
        )

        spec.output("model", valid_type=MaceModelData)
        spec.output("metrics", valid_type=Dict)
        spec.output("foundation_metadata", valid_type=Dict, required=False)
        spec.output("selection_summary", valid_type=Dict, required=False)
        spec.output("selected_configs", valid_type=SinglefileData, required=False)
        spec.output("combined_configs", valid_type=SinglefileData, required=False)
        spec.output("evaluation_results", valid_type=Dict, required=False)
        spec.output("evaluation_output", valid_type=SinglefileData, required=False)

        spec.exit_code(
            301,
            "ERROR_NO_FOUNDATION_SOURCE",
            message="No foundation model or registry inputs provided.",
        )
        spec.exit_code(
            310,
            "ERROR_FOUNDATION_FETCH_FAILED",
            message="Foundation model fetch sub-process failed.",
        )
        spec.exit_code(
            320,
            "ERROR_SELECTION_FAILED",
            message="Selection sub-process failed.",
        )
        spec.exit_code(
            330,
            "ERROR_TRAINING_FAILED",
            message="Training sub-process failed.",
        )
        spec.exit_code(
            340,
            "ERROR_EVALUATION_FAILED",
            message="Evaluation sub-process failed.",
        )

    def _child_metadata(self, call_link_label: str) -> dict:
        """Build child metadata dict, forwarding scheduler options if present."""
        metadata: dict = {"call_link_label": call_link_label}
        if "options" in self.inputs:
            metadata["options"] = self.inputs.options.get_dict()
        return metadata

    def setup(self) -> None:
        """Initialize context with foundation model if supplied."""
        if "foundation_model" in self.inputs:
            self.ctx.foundation_model = self.inputs.foundation_model
        else:
            self.ctx.foundation_model = None

    def should_fetch_foundation(self) -> bool:
        """Return True if the registry foundation path should run."""
        return self.ctx.foundation_model is None and bool(self.inputs.get("foundation"))

    def run_foundation_fetch(self) -> ToContext:
        """Submit FoundationModelFetchCalculation."""
        inputs = {
            "code": self.inputs.foundation.code,
            "family": self.inputs.foundation.family,
            "model_key": self.inputs.foundation.model_key,
        }
        if "accept_license" in self.inputs.foundation:
            inputs["accept_license"] = self.inputs.foundation.accept_license
        inputs["metadata"] = self._child_metadata("foundation_fetch")
        node = self.submit(FoundationModelFetchCalculation, **inputs)
        self.report(f"Submitting foundation fetch <{node.pk}>")
        return ToContext(foundation_fetch=node)

    def inspect_foundation_fetch(self) -> None:
        """Check foundation fetch result."""
        node = self.ctx.foundation_fetch
        if not node.is_finished_ok:
            self.report(f"Foundation fetch failed (exit {node.exit_status})")
            return self.exit_codes.ERROR_FOUNDATION_FETCH_FAILED
        self.ctx.foundation_model = node.outputs.model
        self.ctx.foundation_metadata = node.outputs.foundation_metadata

    def should_select(self) -> bool:
        """Return True if selection should run."""
        return "code_select" in self.inputs and "pretraining_file" in self.inputs

    def run_selection(self) -> ToContext:
        """Submit FineTuningSelectCalculation."""
        inputs = {
            "code": self.inputs.code_select,
            "configs_pt": self.inputs.pretraining_file,
            "configs_ft": self.inputs.train_file,
        }
        if self.ctx.foundation_model is not None:
            inputs["model_file"] = self.ctx.foundation_model
        # Pass through any extra selection namespace options
        if "selection" in self.inputs:
            for key, value in self.inputs.selection.items():
                inputs[key] = value
        inputs["metadata"] = self._child_metadata("selection")
        node = self.submit(FineTuningSelectCalculation, **inputs)
        self.report(f"Submitting selection <{node.pk}>")
        return ToContext(selection=node)

    def inspect_selection(self) -> None:
        """Check selection result and store selected configs."""
        node = self.ctx.selection
        if not node.is_finished_ok:
            self.report(f"Selection failed (exit {node.exit_status})")
            return self.exit_codes.ERROR_SELECTION_FAILED
        self.ctx.selected_configs = node.outputs.selected_configs
        self.ctx.combined_configs = node.outputs.combined_configs
        self.ctx.selection_summary = node.outputs.selection_summary

    def run_training(self) -> ToContext:
        """Submit TrainCalculation with fine-tuning inputs."""
        inputs = {
            "code": self.inputs.code_train,
            "train_file": self.inputs.train_file,
            "name": self.inputs.name,
            "foundation_model": self.ctx.foundation_model,
        }
        # selected_configs (not combined_configs) becomes pt_train_file
        if hasattr(self.ctx, "selected_configs"):
            inputs["pt_train_file"] = self.ctx.selected_configs
        # Pass through training namespace options
        if "training" in self.inputs:
            for key, value in self.inputs.training.items():
                inputs[key] = value
        inputs["metadata"] = self._child_metadata("training")
        node = self.submit(TrainCalculation, **inputs)
        self.report(f"Submitting training <{node.pk}>")
        return ToContext(training=node)

    def inspect_training(self) -> None:
        """Check training result."""
        node = self.ctx.training
        if not node.is_finished_ok:
            self.report(f"Training failed (exit {node.exit_status})")
            return self.exit_codes.ERROR_TRAINING_FAILED
        self.ctx.model = node.outputs.model
        self.ctx.metrics = node.outputs.metrics

    def should_evaluate(self) -> bool:
        """Return True if evaluation should run."""
        return "code_evaluate" in self.inputs

    def run_evaluation(self) -> ToContext:
        """Submit EvaluateCalculation on the trained model."""
        inputs = {
            "code": self.inputs.code_evaluate,
            "model": self.ctx.model,
            "configs": self.inputs.evaluation.configs,
        }
        # Pass through any extra evaluation namespace options
        if "evaluation" in self.inputs:
            for key, value in self.inputs.evaluation.items():
                if key != "configs":
                    inputs[key] = value
        inputs["metadata"] = self._child_metadata("evaluation")
        node = self.submit(EvaluateCalculation, **inputs)
        self.report(f"Submitting evaluation <{node.pk}>")
        return ToContext(evaluation=node)

    def inspect_evaluation(self) -> None:
        """Check evaluation result."""
        node = self.ctx.evaluation
        if not node.is_finished_ok:
            self.report(f"Evaluation failed (exit {node.exit_status})")
            return self.exit_codes.ERROR_EVALUATION_FAILED
        self.ctx.evaluation_results = node.outputs.results_dict
        self.ctx.evaluation_output = node.outputs.extxyz_output

    def results(self) -> None:
        """Expose all outputs."""
        self.out("model", self.ctx.model)
        self.out("metrics", self.ctx.metrics)
        if hasattr(self.ctx, "foundation_metadata"):
            self.out("foundation_metadata", self.ctx.foundation_metadata)
        if hasattr(self.ctx, "selection_summary"):
            self.out("selection_summary", self.ctx.selection_summary)
            self.out("selected_configs", self.ctx.selected_configs)
            self.out("combined_configs", self.ctx.combined_configs)
        if hasattr(self.ctx, "evaluation_results"):
            self.out("evaluation_results", self.ctx.evaluation_results)
            self.out("evaluation_output", self.ctx.evaluation_output)
