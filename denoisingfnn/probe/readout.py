"""Physical probe responses and static device disorder."""

from dataclasses import dataclass

import numpy as np


READOUT = np.array([[-0.1, 0.15], [0.15, 0.1]])
PROBE_HOPPING = 0.6


@dataclass
class DeviceNoise:
    basis: np.ndarray
    readout: np.ndarray
    auxiliary_onsite: np.ndarray
    auxiliary_links: np.ndarray
    common_readout_shift: np.ndarray


def draw_devices(basis, count, link_noise, onsite_noise, common_readout_noise, rng):
    """Draw independent static devices with Hermitian onsite/edge errors."""
    rows, ports = basis.shape
    auxiliary_sites = ports - 2
    noisy_basis = basis * (1 + link_noise * rng.standard_normal((count, rows, ports)))
    diag_left, diag_right, edge = onsite_noise * rng.standard_normal((3, count))
    readout_error = np.array([[diag_left, edge], [edge, diag_right]]).transpose(2, 0, 1)
    auxiliary_onsite = onsite_noise * rng.standard_normal((count, auxiliary_sites))
    auxiliary_links = 1 + link_noise * rng.standard_normal((count, auxiliary_sites, 2))
    common_shift = common_readout_noise * rng.standard_normal(count)
    readout_error += common_shift[:, None, None] * np.eye(2)
    return DeviceNoise(noisy_basis, readout_error, auxiliary_onsite, auxiliary_links, common_shift)


def readout_response(projected, frequencies, noise=None, parameters=None):
    """Return the physical two-port Green function, including the noisy readout."""
    readout = READOUT if noise is None else READOUT + noise.readout[:, None, None, None]
    if parameters is None:
        inverse = frequencies[:, None, None] * np.eye(2) - readout
        return np.linalg.inv(inverse - PROBE_HOPPING**2 * projected[..., :2, :2])

    auxiliary_sites = projected.shape[-1] - 2
    sites = 2 + auxiliary_sites
    input_links = np.concatenate((np.full(2, PROBE_HOPPING), PROBE_HOPPING * np.tanh(parameters[:, 0])))
    probe_links = PROBE_HOPPING * np.tanh(parameters[:, 1:]) / np.sqrt(auxiliary_sites)
    auxiliary_onsite = 1.2 * np.where(np.arange(auxiliary_sites) % 2 == 0, -1, 1)
    if noise is not None:
        auxiliary_onsite = auxiliary_onsite + noise.auxiliary_onsite
        probe_links = probe_links * noise.auxiliary_links
    auxiliary = np.zeros((projected.shape[0], 1, 1, 1, sites, sites))
    auxiliary[..., :2, :2] = readout
    auxiliary[..., 2:, :2] = probe_links.reshape(-1, 1, 1, 1, auxiliary_sites, 2)
    auxiliary[..., :2, 2:] = auxiliary[..., 2:, :2].swapaxes(-1, -2)
    indices = np.arange(2, sites)
    auxiliary[..., indices, indices] = auxiliary_onsite.reshape(-1, 1, 1, 1, auxiliary_sites)
    self_energy = input_links[:, None] * projected * input_links
    inverse = frequencies[:, None, None] * np.eye(sites) - auxiliary - self_energy
    return np.linalg.solve(inverse, np.eye(sites)[:, :2])[..., :2, :]
