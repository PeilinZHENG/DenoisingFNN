"""A collective two-port readout with independently noisy physical dimers."""

from typing import NamedTuple

import numpy as np


class CollectiveDevice(NamedTuple):
    ideal_basis: np.ndarray
    ideal_readout: np.ndarray
    noisy_basis: np.ndarray
    noisy_readout: np.ndarray
    projection: np.ndarray


def collective_device(probe_basis, nominal_readout, first_basis, first_readout_error,
                      copies, gap, link_noise, onsite_noise, rng, common_readout_shift=0.0):
    """Build clean and noisy terminals sharing the first dimer's device draw.

    The physical ordering is [left, right] for each copy. The normalized
    copy-symmetric modes are the two logical readout ports, and the remaining
    copy modes have an additional energy gap. Only physically installed links
    are perturbed. Each device keeps the same draws across inputs and energies.
    """
    if copies < 1:
        raise ValueError("copies must be positive")
    devices = first_basis.shape[0]
    norm = np.sqrt(copies)
    projection = np.tile(np.eye(2), (copies, 1)) / norm
    ideal_basis = np.tile(probe_basis, (1, copies)) / norm
    copy_penalty = gap * (np.eye(copies) - np.ones((copies, copies)) / copies)
    ideal_readout = np.kron(np.eye(copies), nominal_readout) + np.kron(copy_penalty, np.eye(2))

    noisy_basis = np.broadcast_to(ideal_basis, (devices, *ideal_basis.shape)).copy()
    noisy_basis[..., :2] = first_basis / norm
    remaining = noisy_basis[..., 2:]
    remaining *= 1 + link_noise * rng.standard_normal(remaining.shape)

    noisy_readout = np.broadcast_to(ideal_readout, (devices, *ideal_readout.shape)).copy()
    noisy_readout[..., :2, :2] += first_readout_error
    for dim in range(1, copies):
        left = 2 * dim
        right = left + 1
        a, b, bond = onsite_noise * rng.standard_normal((3, devices))
        noisy_readout[:, left, left] += a + common_readout_shift
        noisy_readout[:, right, right] += b + common_readout_shift
        noisy_readout[:, left, right] += bond
        noisy_readout[:, right, left] += bond

    upper_i, upper_j = np.triu_indices(copies, k=1)
    for orbital in range(2):
        row, col = 2 * upper_i + orbital, 2 * upper_j + orbital
        error = (-gap / copies) * link_noise * rng.standard_normal((devices, row.size))
        noisy_readout[:, row, col] += error
        noisy_readout[:, col, row] += error
    return CollectiveDevice(ideal_basis, ideal_readout, noisy_basis, noisy_readout, projection)


def collective_response(projected, frequencies, readout, projection, probe_hopping):
    """Return Q†GQ for each device, disorder sample, parameter and frequency."""
    if readout.ndim == 3:
        readout = readout[:, None, None, None]
    identity = np.eye(projection.shape[0])
    inverse = frequencies[:, None, None] * identity - readout - probe_hopping**2 * projected
    return projection.conj().T @ np.linalg.solve(inverse, projection)
