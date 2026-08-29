"""Pure NumPy descriptor aggregation and selection algorithms."""

from __future__ import annotations

import numpy as np


AGGREGATION_MODES = {"global_mean", "per_element_mean"}


def _neumaier_mean_of_terms(terms: np.ndarray) -> np.ndarray:
    """Neumaier compensated sum of pre-shaped trailing-axis terms."""
    count = terms.shape[-1]
    total = np.zeros(terms.shape[:-1], dtype=np.float64)
    compensation = np.zeros_like(total)
    for index in range(count):
        term = terms[..., index]
        candidate = total + term
        larger = np.abs(total) >= np.abs(term)
        compensation = np.where(
            larger,
            compensation + ((total - candidate) + term),
            compensation + ((term - candidate) + total),
        )
        total = candidate
    return total + compensation


def _compensated_mean(values: np.ndarray, axis: int) -> np.ndarray:
    """Mean along ``axis`` in float64 with overflow-safe accumulation.

    Primary path: Neumaier sum of ``x_i / n``. Divided terms avoid the usual
    sum overflow on repeated large finites and preserve representable
    cancellation residuals that a single max-scale ratio maps to zero.

    Guard path: when a lane still overflows (e.g. three ``float64.max`` values,
    where ``max/3`` rounds up so the third add hits the overflow midpoint),
    recompute that lane via a max-abs scale ratio. The fallback is only applied
    to non-finite lanes so residual-preserving primary results stay intact.
    """
    work = np.asarray(values, dtype=np.float64)
    if work.ndim == 0:
        raise ValueError("values must be at least one-dimensional")
    axis = axis if axis >= 0 else work.ndim + axis
    if axis < 0 or axis >= work.ndim:
        raise ValueError("axis is out of bounds")
    work = np.moveaxis(work, axis, -1)
    count = work.shape[-1]
    if count == 0:
        raise ValueError("cannot average over an empty axis")

    with np.errstate(over="ignore", invalid="ignore"):
        mean = _neumaier_mean_of_terms(work / count)
        bad = ~np.isfinite(mean)
        if not np.any(bad):
            return mean

        scale = np.max(np.abs(work), axis=-1)
        scale_safe = np.where(scale == 0.0, 1.0, scale)
        normalized = work / scale_safe[..., None]
        scaled_mean = _neumaier_mean_of_terms(normalized / count) * scale
        return np.where(bad, scaled_mean, mean)




def aggregate_descriptor_array(
    descriptors: np.ndarray,
    atomic_numbers: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    values = np.asarray(descriptors)
    numbers = np.asarray(atomic_numbers)
    if values.ndim != 3:
        raise ValueError("descriptors must have shape (N,A,F)")
    if numbers.shape != (values.shape[1],):
        raise ValueError("atomic_numbers must have shape (A,)")
    if not np.all(np.isfinite(values)):
        raise ValueError("descriptors must be finite")
    if mode == "global_mean":
        features = _compensated_mean(values, axis=1)
        if not np.all(np.isfinite(features)):
            raise ValueError("aggregated features must be finite")
        return features, (values.shape[2],), ()
    if mode != "per_element_mean":
        raise ValueError(f"unsupported aggregation mode: {mode}")
    species = tuple(int(value) for value in np.unique(numbers))
    per_species = [
        _compensated_mean(values[:, numbers == atomic_number, :], axis=1)
        for atomic_number in species
    ]
    logical = np.stack(per_species, axis=1)
    flattened = logical.reshape(values.shape[0], -1, order="C")
    if not np.all(np.isfinite(flattened)):
        raise ValueError("aggregated features must be finite")
    return flattened, (len(species), values.shape[2]), species


def _update_min_distances(
    features: np.ndarray,
    point: np.ndarray,
    minimum: np.ndarray,
    block_size: int,
) -> None:
    """Update minimum Euclidean distances with per-pair overflow-safe norms."""
    for start in range(0, len(features), block_size):
        stop = min(start + block_size, len(features))
        with np.errstate(over="ignore"):
            # Finite opposite-sign extremes may overflow subtraction to inf.
            # That is a true unrepresentable gap; never form inf/inf NaNs.
            delta = np.abs(features[start:stop] - point)
        scale = np.max(delta, axis=1)
        distances = np.zeros(stop - start, dtype=np.float64)
        finite = np.isfinite(scale) & (scale > 0.0)
        if np.any(finite):
            scaled = delta[finite] / scale[finite, None]
            distances[finite] = scale[finite] * np.sqrt(
                np.einsum("ij,ij->i", scaled, scaled, dtype=np.float64)
            )
        unrepresentable = ~np.isfinite(scale)
        if np.any(unrepresentable):
            distances[unrepresentable] = np.inf
        np.minimum(minimum[start:stop], distances, out=minimum[start:stop])


def ordered_fps(
    features: np.ndarray,
    frame_indices: np.ndarray,
    sample_sizes: list[int] | tuple[int, ...],
    *,
    seed: int,
    start_index: int | None = None,
    block_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    values = np.asarray(features)
    source_indices = np.asarray(frame_indices)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("features must have non-empty shape (N,D)")
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError("features must have floating dtype")
    if not np.all(np.isfinite(values)):
        raise ValueError("features must be finite")
    if source_indices.shape != (values.shape[0],):
        raise ValueError("frame_indices must have shape (N,)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    normalized = []
    for size in sample_sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError("sample sizes must be positive integers")
        normalized.append(size)
    sizes = np.asarray(sorted(set(normalized)), dtype=np.int64)
    if sizes.size == 0 or sizes[-1] > values.shape[0]:
        raise ValueError("sample sizes must be non-empty and no larger than N")
    effective_start = seed % values.shape[0] if start_index is None else start_index
    if isinstance(effective_start, bool) or not isinstance(effective_start, int):
        raise ValueError("start_index must be an integer")
    if effective_start < 0 or effective_start >= values.shape[0]:
        raise ValueError("start_index is outside [0,N)")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be positive")

    work = values.astype(np.float64, copy=False)
    selected = np.empty(int(sizes[-1]), dtype=np.int64)
    radii = np.empty(int(sizes[-1]), dtype=np.float64)
    minimum = np.full(values.shape[0], np.inf, dtype=np.float64)
    available = np.ones(values.shape[0], dtype=bool)
    current = effective_start
    for rank in range(len(selected)):
        selected[rank] = current
        available[current] = False
        _update_min_distances(work, work[current], minimum, block_size)
        minimum[current] = 0.0
        if np.any(available):
            radius = float(np.max(minimum[available]))
            if not np.isfinite(radius):
                raise ValueError("covering radius is not representable as float64")
            radii[rank] = radius
        else:
            radii[rank] = 0.0
        if rank + 1 == len(selected):
            break
        farthest = float(np.max(minimum[available]))
        if not np.isfinite(farthest):
            raise ValueError("covering radius is not representable as float64")
        tied = np.flatnonzero(available & (minimum == farthest))
        current = int(tied[np.argmin(source_indices[tied])])
    return selected, sizes, radii, effective_start

