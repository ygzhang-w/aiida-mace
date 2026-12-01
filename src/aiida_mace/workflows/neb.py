"""Thin WorkChain around ``MaceNebCalculation`` with optional interpolation.

CalcJob ports live under the ``neb`` namespace. Set scheduler options on
``builder.neb.metadata.options`` (resources, queue, ``withmpi``). WorkChain
``metadata`` only accepts process keys such as ``label`` and ``description``.
"""

from __future__ import annotations

from typing import Any

from aiida.engine import ToContext, WorkChain, if_

from aiida_mace.calculations.neb import MaceNebCalculation, validate_neb_inputs
from aiida_mace.functions.neb import interpolate_neb_images


def validate_neb_workchain_inputs(
    inputs: dict[str, Any], ctx: Any = None
) -> str | None:
    """Reuse the CalcJob path/NEB validator on the ``neb`` namespace."""
    return validate_neb_inputs(inputs.get("neb") or {}, ctx)


class MaceNebWorkChain(WorkChain):
    """Validate a band, optionally interpolate, then run one NEB CalcJob.

    Public builder ports for the child CalcJob are under ``neb``::

        builder = WorkflowFactory("mace.neb").get_builder()
        builder.neb.model = model
        builder.neb.initial = initial
        builder.neb.final = final
        builder.neb.n_images = Int(3)
        builder.neb.code = code
        builder.neb.metadata.options.resources = {
            "num_machines": 1,
            "num_mpiprocs_per_machine": 1,
        }
        builder.neb.metadata.options.queue_name = "normal"
        builder.neb.metadata.options.withmpi = False

    Do not set ``builder.metadata.options``. WorkChain metadata has no
    ``options`` port; AiiDA rejects it at instantiate/submit.
    """

    _interpolate_process = interpolate_neb_images
    _neb_process_class = MaceNebCalculation

    @classmethod
    def define(cls, spec) -> None:
        super().define(spec)
        spec.expose_inputs(MaceNebCalculation, namespace="neb")
        spec.expose_outputs(MaceNebCalculation)
        spec.inputs.validator = validate_neb_workchain_inputs
        spec.exit_code(
            401,
            "ERROR_NEB_CALCULATION_FAILED",
            message="The NEB CalcJob failed.",
        )
        spec.exit_code(
            402,
            "ERROR_NEB_NOT_CONVERGED",
            message="The NEB did not converge within max_steps.",
        )
        spec.outline(
            cls.setup,
            if_(cls.needs_interpolate)(cls.interpolate),
            cls.run_neb,
            cls.inspect_neb,
        )

    def setup(self) -> None:
        """Initialise interpolation state."""
        self.ctx.intermediates = None

    def needs_interpolate(self) -> bool:
        """Return whether the WorkChain should materialise intermediates."""
        intermediates = self.inputs.neb.get("intermediates")
        return not bool(intermediates)

    def interpolate(self) -> None:
        """Interpolate the initial guess under provenance."""
        neb = self.inputs.neb
        kwargs = {
            "initial": neb.initial,
            "final": neb.final,
            "n_images": neb.n_images,
        }
        if "interpolate" in neb:
            kwargs["method"] = neb.interpolate
        self.ctx.intermediates = dict(type(self)._interpolate_process(**kwargs))

    def run_neb(self) -> ToContext:
        """Submit ``MaceNebCalculation`` with child metadata.options intact."""
        inputs = dict(self.exposed_inputs(MaceNebCalculation, namespace="neb"))
        if self.ctx.intermediates is not None:
            inputs["intermediates"] = self.ctx.intermediates
            inputs.pop("n_images", None)
        metadata = dict(inputs.get("metadata") or {})
        options = metadata.get("options")
        if options is not None:
            metadata["options"] = dict(options)
        # Keep WorkChain metadata.label/description off the child job.
        metadata["call_link_label"] = "neb"
        inputs["metadata"] = metadata
        return ToContext(
            neb_process=self.submit(type(self)._neb_process_class, **inputs)
        )

    def inspect_neb(self):
        """Expose child outputs and map CalcJob exit codes."""
        node = self.ctx.neb_process
        self.out_many(self.exposed_outputs(node, MaceNebCalculation))
        if node.is_finished_ok:
            return None
        if getattr(node, "exit_status", None) == 340:
            return self.exit_codes.ERROR_NEB_NOT_CONVERGED
        return self.exit_codes.ERROR_NEB_CALCULATION_FAILED
