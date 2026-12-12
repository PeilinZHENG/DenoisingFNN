"""Chern lattice and fixed Bloch couplings for the two-probe experiment."""

import numpy as np


def _validate_lattice_size(lattice_size):
    if lattice_size < 4 or lattice_size % 2:
        raise ValueError("lattice_size must be even and at least 4")


def _chern_bonds(kappas, lattice_size):
    """Return the oriented bonds and amplitudes of datagen2D.Ham."""
    _validate_lattice_size(lattice_size)
    sites = np.arange(lattice_size**2)
    y, x = np.divmod(sites, lattice_size)
    offsets = np.array([(1, 0), (0, 1), (1, 1), (1, -1)])
    x_to = (x + offsets[:, 0, None]) % lattice_size
    y_to = (y + offsets[:, 1, None]) % lattice_size
    destination = (x_to + lattice_size * y_to).ravel()
    source = np.tile(sites, len(offsets))

    staggered = (-1) ** y
    kappas = kappas[:, None]
    phases = 0.5j * kappas * staggered
    amplitudes = np.concatenate(
        (
            np.broadcast_to(staggered, phases.shape),
            1 + (1 - kappas) * staggered,
            phases,
            -phases,
        ),
        axis=-1,
    )
    return destination, source, amplitudes


def chern_hamiltonian(kappa, lattice_size):
    """Return a complex128 Hamiltonian in the legacy site ordering x + L*y."""
    destination, source, amplitudes = _chern_bonds(np.array([kappa]), lattice_size)
    matrix = np.zeros((lattice_size**2, lattice_size**2), dtype=np.complex128)
    matrix[destination, source] = amplitudes[0]
    matrix[source, destination] = amplitudes[0].conj()
    return matrix


def bloch_modes(lattice_size, auxiliary_sites):
    """Return the two probe modes followed by orthonormal auxiliary Bloch modes."""
    _validate_lattice_size(lattice_size)
    if not 0 <= auxiliary_sites <= lattice_size**2 - 2:
        raise ValueError("auxiliary_sites must be between 0 and lattice_size**2 - 2")

    cell_rows = lattice_size // 2
    probe_ky = round(2 * cell_rows / 5)
    momenta = [(kx, ky) for kx in range(lattice_size) for ky in range(cell_rows)]

    def distance(momentum):
        kx, ky = momentum
        dx = min(kx, lattice_size - kx)
        dy = abs(ky - probe_ky)
        dy = min(dy, cell_rows - dy)
        return (dx / lattice_size) ** 2 + (dy / cell_rows) ** 2

    momenta.sort(key=distance)
    selected = [(*momentum, orbital) for momentum in momenta for orbital in range(2)]
    kx, ky, orbital = np.array(selected[: 2 + auxiliary_sites]).T
    y, x = np.divmod(np.arange(lattice_size**2), lattice_size)
    phase = x[:, None] * kx / lattice_size + (y[:, None] // 2) * ky / cell_rows
    modes = np.exp(2j * np.pi * phase) / np.sqrt(lattice_size * cell_rows)
    return modes * ((y[:, None] % 2) == orbital)


def noisy_inputs(kappas, lattice_size, samples, nn_noise, nnn_noise, rng, onsite_noise=0):
    """Draw Hermitian inputs shaped [sample, kappa, site, site].

    Bond noise is independent across bonds and samples. The same draw is used
    across the kappa axis so finite differences isolate the input signal.
    """
    kappas = np.asarray(kappas, dtype=float)
    if kappas.ndim != 1 or kappas.size == 0 or not np.all(np.isfinite(kappas)):
        raise ValueError("kappas must be a nonempty one-dimensional sequence of finite values")
    if samples < 1:
        raise ValueError("samples must be positive")
    sigmas = np.array([nn_noise, nn_noise, nnn_noise, nnn_noise])
    if not np.all(np.isfinite(sigmas) & (sigmas >= 0)) or not np.isfinite(onsite_noise) or onsite_noise < 0:
        raise ValueError("noise scales must be finite and nonnegative")

    destination, source, amplitudes = _chern_bonds(kappas, lattice_size)
    sites = lattice_size**2
    disorder = rng.normal(size=(samples, 4 * sites)) * np.repeat(sigmas, sites)
    perturbed = amplitudes[None, :, :] * (1 + disorder[:, None, :])
    matrices = np.zeros((samples, kappas.size, sites, sites), dtype=np.complex128)
    matrices[:, :, destination, source] = perturbed
    matrices[:, :, source, destination] = perturbed.conj()
    if onsite_noise:
        diagonal = np.arange(sites)
        matrices[:, :, diagonal, diagonal] = onsite_noise * rng.standard_normal((samples, 1, sites))
    return matrices


def project_resolvent(eigensystem, frequencies, bases):
    """Cache B†(zI−H)⁻¹B for each device, input realization and κ."""
    eigenvalues, eigenvectors = eigensystem
    resolvent = 1 / (frequencies[:, None] - eigenvalues[..., None, :])
    adjoint = eigenvectors.conj().swapaxes(-1, -2)
    ports = bases.shape[-1]
    projected = np.empty((len(bases), *resolvent.shape[:-1], ports, ports), dtype=resolvent.dtype)
    for index, basis in enumerate(bases):
        overlap = (adjoint @ basis)[..., None, :, :]
        projected[index] = overlap.conj().swapaxes(-1, -2) @ (resolvent[..., None] * overlap)
    return projected
