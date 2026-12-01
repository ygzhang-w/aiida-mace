"""AiiDA calcfunctions for NEB path interpolation."""

from __future__ import annotations

import numpy as np
from aiida.engine import calcfunction
from aiida.orm import Int, Str, StructureData

from aiida_mace.neb_protocol import (
    DEFAULT_INTERPOLATE,
    canonical_image_label,
    interpolate_neb_path,
)


def _scalar(node):
    if hasattr(node, "value"):
        return node.value
    return node


@calcfunction
def interpolate_neb_images(
    initial: StructureData,
    final: StructureData,
    n_images: Int,
    method: Str = DEFAULT_INTERPOLATE,
) -> dict[str, StructureData]:
    """Interpolate intermediate images between the endpoints.

    Cell, PBC, and species are locked to ``initial``. Returns canonical
    ``image_01`` … ``image_n`` labels.
    """
    n = int(_scalar(n_images))
    interpolate = str(_scalar(method))
    initial_atoms = initial.get_ase()
    final_atoms = final.get_ase()
    positions = interpolate_neb_path(
        cell=np.asarray(initial_atoms.cell.array, dtype=float),
        numbers=initial_atoms.get_atomic_numbers(),
        initial_positions=initial_atoms.get_positions(),
        final_positions=final_atoms.get_positions(),
        n_images=n,
        pbc=tuple(bool(value) for value in initial_atoms.pbc),
        method=interpolate,
    )
    outputs: dict[str, StructureData] = {}
    for index, position in zip(range(1, n + 1), positions, strict=True):
        atoms = initial_atoms.copy()
        atoms.set_positions(position)
        outputs[canonical_image_label(index)] = StructureData(ase=atoms)
    return outputs
