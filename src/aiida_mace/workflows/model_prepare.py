"""MaceModelPrepareWorkChain: compose head selection, device/backend conversion, and LAMMPS export."""

from __future__ import annotations

from typing import Any

from aiida import orm
from aiida.engine import ToContext, WorkChain, if_
from aiida.orm import SinglefileData, Str

from aiida_mace.calculations.lammps_export import LammpsExportCalculation, resolve_export_head
from aiida_mace.calculations.model_convert import ModelConvertCalculation
from aiida_mace.data.model import MaceModelData


REQUIRED_NAMESPACE_INPUTS: dict[str, set[str]] = {
    "head": {"code", "head_name"},
    "device": {"code", "target_device"},
    "backend": {"code", "operation"},
    "lammps": {"code"},
}


def validate_model_prepare_inputs(inputs: dict[str, Any], _ctx: Any = None) -> str | None:
    """Validate cross-input consistency for MaceModelPrepareWorkChain."""
    for namespace, required in REQUIRED_NAMESPACE_INPUTS.items():
        if namespace not in inputs:
            continue
        ns = inputs[namespace]
        if not ns:  # skip empty pre_process placeholders for optional namespaces
            continue
        missing = sorted(required - set(ns))
        if missing:
            return f"{namespace} namespace is missing: {', '.join(missing)}"
    if "backend" in inputs and inputs["backend"]:
        operation = inputs["backend"]["operation"].value
        if operation not in {"e3nn_to_cueq", "cueq_to_e3nn"}:
            return f"unsupported backend operation: {operation}"
    if "backend" in inputs and inputs["backend"] and "lammps" in inputs and inputs["lammps"]:
        operation = inputs["backend"]["operation"].value
        output_format = (
            inputs["lammps"]["format"].value
            if "format" in inputs["lammps"]
            else "libtorch"
        )
        if operation == "e3nn_to_cueq" and output_format == "mliap":
            return "e3nn_to_cueq cannot be followed by mliap export"
    # Any child CalcJob requires shared scheduler options with resources.
    child_namespaces = {"head", "device", "backend", "lammps"}
    requested_children = {ns for ns in child_namespaces if ns in inputs and inputs[ns]}
    if requested_children:
        options = inputs.get("options")
        if options is None:
            return "options (with resources) is required when a child step is requested"
        resources = options.get("resources") if isinstance(options, dict) else options.get_dict().get("resources")
        if not resources:
            return "options.resources is required when a child step is requested"
    return None


class MaceModelPrepareWorkChain(WorkChain):
    """Compose head selection, device/backend conversion, and LAMMPS export.

    Data flow:

    - ``ctx.current_model`` starts as the input ``model``.
    - Each model child (head, device, backend) receives ``ctx.current_model``
      and, on success, replaces it with ``converted_model``.
    - LAMMPS export receives ``ctx.current_model`` but never replaces it.
    - ``results()`` links ``prepared_model`` (always) and optional outputs.
    """

    @classmethod
    def define(cls, spec) -> None:
        super().define(spec)

        # Required
        spec.input("model", valid_type=MaceModelData)

        # Optional namespaces
        for namespace in ("head", "device", "backend", "lammps"):
            spec.input_namespace(namespace, required=False)
            spec.input(
                f"{namespace}.code",
                valid_type=orm.AbstractCode,
                required=False,
            )

        spec.input("head.head_name", valid_type=Str, required=False)
        spec.input("head.target_device", valid_type=Str, required=False)
        spec.input("device.target_device", valid_type=Str, required=False)
        spec.input("backend.operation", valid_type=Str, required=False)
        spec.input("backend.device", valid_type=Str, required=False)
        spec.input("lammps.format", valid_type=Str, required=False)
        spec.input("lammps.dtype", valid_type=Str, required=False)
        spec.input("lammps.head", valid_type=Str, required=False)

        # Shared scheduler options forwarded to every child CalcJob.
        spec.input(
            "options",
            valid_type=orm.Dict,
            required=False,
            help="Scheduler options (resources, max_wallclock_seconds, …) forwarded to every child.",
        )

        spec.inputs.validator = validate_model_prepare_inputs

        # Outputs
        spec.output("prepared_model", valid_type=MaceModelData)
        spec.output("model_metadata", valid_type=orm.Dict, required=False)
        spec.output("lammps_model", valid_type=SinglefileData, required=False)
        spec.output("export_metadata", valid_type=orm.Dict, required=False)

        # Exit codes
        spec.exit_code(
            401,
            "ERROR_HEAD_SELECTION_FAILED",
            message="Head selection sub-process failed.",
        )
        spec.exit_code(
            402,
            "ERROR_DEVICE_CONVERSION_FAILED",
            message="Device conversion sub-process failed.",
        )
        spec.exit_code(
            403,
            "ERROR_BACKEND_CONVERSION_FAILED",
            message="Backend conversion sub-process failed.",
        )
        spec.exit_code(
            404,
            "ERROR_LAMMPS_EXPORT_FAILED",
            message="LAMMPS export sub-process failed.",
        )

        # Outline
        spec.outline(
            cls.setup,
            if_(cls.should_select_head)(
                cls.run_head_selection,
                cls.inspect_head_selection,
            ),
            if_(cls.should_convert_device)(
                cls.run_device_conversion,
                cls.inspect_device_conversion,
            ),
            if_(cls.should_convert_backend)(
                cls.run_backend_conversion,
                cls.inspect_backend_conversion,
            ),
            if_(cls.should_export_lammps)(
                cls.run_lammps_export,
                cls.inspect_lammps_export,
            ),
            cls.results,
        )

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Initialize ``ctx.current_model`` from the required input."""
        self.ctx.current_model = self.inputs.model

    def _child_metadata(self, call_link_label: str) -> dict:
        """Build child metadata dict, forwarding scheduler options if present."""
        metadata: dict = {"call_link_label": call_link_label}
        if "options" in self.inputs:
            metadata["options"] = self.inputs.options.get_dict()
        return metadata

    # ------------------------------------------------------------------
    # Predicates
    # ------------------------------------------------------------------

    def should_select_head(self) -> bool:
        return bool(self.inputs.get("head"))

    def should_convert_device(self) -> bool:
        return bool(self.inputs.get("device"))

    def should_convert_backend(self) -> bool:
        return bool(self.inputs.get("backend"))

    def should_export_lammps(self) -> bool:
        return bool(self.inputs.get("lammps"))

    # ------------------------------------------------------------------
    # Run steps
    # ------------------------------------------------------------------

    def run_head_selection(self) -> ToContext:
        """Submit ModelConvertCalculation for head selection."""
        namespace = self.inputs.head
        child = {
            "code": namespace.code,
            "model": self.ctx.current_model,
            "operation": Str("head"),
            "head_name": namespace.head_name,
            "metadata": self._child_metadata("head_selection"),
        }
        if "target_device" in namespace:
            child["target_device"] = namespace.target_device
        return ToContext(head_selection=self.submit(ModelConvertCalculation, **child))

    def run_device_conversion(self) -> ToContext:
        """Submit ModelConvertCalculation for device conversion."""
        namespace = self.inputs.device
        return ToContext(
            device_conversion=self.submit(
                ModelConvertCalculation,
                code=namespace.code,
                model=self.ctx.current_model,
                operation=Str("device"),
                target_device=namespace.target_device,
                metadata=self._child_metadata("device_conversion"),
            )
        )

    def run_backend_conversion(self) -> ToContext:
        """Submit ModelConvertCalculation for backend conversion."""
        namespace = self.inputs.backend
        child = {
            "code": namespace.code,
            "model": self.ctx.current_model,
            "operation": namespace.operation,
            "metadata": self._child_metadata("backend_conversion"),
        }
        if "device" in namespace:
            child["device"] = namespace.device
        return ToContext(
            backend_conversion=self.submit(ModelConvertCalculation, **child)
        )

    def run_lammps_export(self) -> ToContext:
        """Submit LammpsExportCalculation."""
        namespace = self.inputs.lammps
        requested_head = namespace.head.value if "head" in namespace else None
        try:
            effective_head = resolve_export_head(self.ctx.current_model, requested_head)
        except ValueError:
            return self.exit_codes.ERROR_LAMMPS_EXPORT_FAILED
        child = {
            "code": namespace.code,
            "model": self.ctx.current_model,
            "head": Str(effective_head),
            "metadata": self._child_metadata("lammps_export"),
        }
        for key in ("format", "dtype"):
            if key in namespace:
                child[key] = namespace[key]
        return ToContext(
            lammps_export=self.submit(LammpsExportCalculation, **child)
        )

    # ------------------------------------------------------------------
    # Inspect steps
    # ------------------------------------------------------------------

    def inspect_head_selection(self) -> None:
        """Check head selection result; replace ``ctx.current_model``."""
        node = self.ctx.head_selection
        if not node.is_finished_ok:
            return self.exit_codes.ERROR_HEAD_SELECTION_FAILED
        self.ctx.current_model = node.outputs.converted_model
        if "model_metadata" in node.outputs:
            self.ctx.model_metadata = node.outputs.model_metadata

    def inspect_device_conversion(self) -> None:
        """Check device conversion result; replace ``ctx.current_model``."""
        node = self.ctx.device_conversion
        if not node.is_finished_ok:
            return self.exit_codes.ERROR_DEVICE_CONVERSION_FAILED
        self.ctx.current_model = node.outputs.converted_model
        if "model_metadata" in node.outputs:
            self.ctx.model_metadata = node.outputs.model_metadata

    def inspect_backend_conversion(self) -> None:
        """Check backend conversion result; replace ``ctx.current_model``."""
        node = self.ctx.backend_conversion
        if not node.is_finished_ok:
            return self.exit_codes.ERROR_BACKEND_CONVERSION_FAILED
        self.ctx.current_model = node.outputs.converted_model
        if "model_metadata" in node.outputs:
            self.ctx.model_metadata = node.outputs.model_metadata

    def inspect_lammps_export(self) -> None:
        """Check LAMMPS export result; preserve ``ctx.current_model``."""
        node = self.ctx.lammps_export
        if not node.is_finished_ok:
            return self.exit_codes.ERROR_LAMMPS_EXPORT_FAILED
        self.ctx.lammps_model = node.outputs.lammps_model
        self.ctx.export_metadata = node.outputs.export_metadata

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def results(self) -> None:
        """Link all collected outputs."""
        self.out("prepared_model", self.ctx.current_model)
        if "model_metadata" in self.ctx:
            self.out("model_metadata", self.ctx.model_metadata)
        if "lammps_model" in self.ctx:
            self.out("lammps_model", self.ctx.lammps_model)
            self.out("export_metadata", self.ctx.export_metadata)
