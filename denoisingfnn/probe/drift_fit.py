"""Fit a clean-family response while profiling out readout drift."""

import numpy as np


def _profiled_features(inverse, offset_kind, common_drift="constant"):
    """Remove the selected real readout offset subspace from inverse responses."""
    average = inverse.real.mean(axis=-3, keepdims=True)
    if offset_kind == "scalar":
        offset = (np.trace(average, axis1=-2, axis2=-1) / 2)[..., None, None] * np.eye(2)
    else:
        offset = (average + average.swapaxes(-1, -2)) / 2
    residual = inverse - offset
    frequencies = residual.shape[-3]
    if common_drift != "constant" and frequencies > 1:
        trace = np.trace(residual.real, axis1=-2, axis2=-1) / 2
        if common_drift == "linear":
            scan_times = np.linspace(-0.5, 0.5, frequencies)
            trace = (trace @ scan_times / (scan_times @ scan_times))[:, None] * scan_times
        residual -= trace[..., None, None] * np.eye(2)
    profiled = residual.reshape(len(inverse), -1)
    return np.concatenate((profiled.real, profiled.imag), axis=1)


def fit_clean_response(measured, grid_kappas, grid_response, offset_kind, *, common_drift="constant"):
    """Return fitted clean G and κ for each device and observation.

    The last three axes of measured are [frequency, 2, 2]. Its leading axes
    index observations only. The fit sees no ground-truth κ labels. The
    nominal table is [grid κ, frequency, 2, 2], and inverse G varies linearly
    between adjacent grid entries. Each fit minimizes squared error in inverse
    G after profiling out a real scalar or real-symmetric constant offset.
    In addition, the real common shift may vary linearly in equally spaced
    scan time or independently at every measured frequency.
    """
    measured = np.asarray(measured)
    grid = np.asarray(grid_kappas, dtype=float)
    nominal = np.asarray(grid_response)
    if measured.ndim != 6 or measured.shape[-2:] != (2, 2) or not measured.shape[-3]:
        raise ValueError("measured response must have shape [device, input, kappa, frequency, 2, 2]")
    if grid.ndim != 1 or len(grid) < 2 or not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0):
        raise ValueError("grid_kappas must contain at least two ascending finite values")
    if nominal.shape != (len(grid), *measured.shape[-3:]):
        raise ValueError("nominal table must have shape [grid kappa, frequency, 2, 2]")
    if offset_kind not in ("scalar", "real_symmetric"):
        raise ValueError("offset_kind must be scalar or real_symmetric")
    if common_drift not in ("constant", "linear", "per_frequency"):
        raise ValueError("common_drift must be constant, linear, or per_frequency")

    inverse = np.linalg.inv(nominal)
    templates = _profiled_features(inverse, offset_kind, common_drift)
    # Center the feature space to avoid subtracting large common terms in the loss.
    origin = templates[0].copy()
    templates -= origin
    changes = np.diff(templates, axis=0)
    length_squared = np.sum(changes**2, axis=1)
    start_squared = np.sum(templates[:-1]**2, axis=1)
    start_along_segment = np.sum(templates[:-1] * changes, axis=1)

    flat = measured.reshape(-1, *measured.shape[-3:])
    prediction = np.empty_like(flat, dtype=np.result_type(inverse, measured, np.complex128))
    kappas = np.empty(len(flat))
    # Keep the observation-by-grid regression arrays bounded.
    chunk_size = max(1, (1 << 18) // len(grid))
    for start in range(0, len(flat), chunk_size):
        chunk = slice(start, start + chunk_size)
        data = _profiled_features(np.linalg.inv(flat[chunk]), offset_kind, common_drift) - origin
        correlations = data @ templates.T
        along_segment = np.diff(correlations, axis=1) - start_along_segment
        fraction = np.divide(
            along_segment, length_squared, out=np.zeros_like(along_segment), where=length_squared > 0,
        )
        np.clip(fraction, 0, 1, out=fraction)
        distances = start_squared - 2 * correlations[:, :-1]
        distances += fraction * (fraction * length_squared - 2 * along_segment)
        segment = np.argmin(distances, axis=1)
        weight = fraction[np.arange(len(data)), segment]

        kappas[chunk] = grid[segment] + weight * (grid[segment + 1] - grid[segment])
        nominal_inverse = inverse[segment] + weight[:, None, None, None] * (inverse[segment + 1] - inverse[segment])
        prediction[chunk] = np.linalg.inv(nominal_inverse)

    return prediction.reshape(measured.shape), kappas.reshape(measured.shape[:-3])
