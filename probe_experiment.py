"""Compare fixed and trainable Chern probes under static device disorder."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from probe_physics import bloch_modes, chern_hamiltonian, noisy_inputs


READOUT = np.array([[-0.1, 0.15], [0.15, 0.1]])
PROBE_HOPPING = 0.6
TRAIN_KAPPAS = np.linspace(0.55, 1.0, 10)
TEST_KAPPAS = np.array([0.625, 0.725, 0.825, 0.925])


@dataclass
class DeviceNoise:
    basis: np.ndarray
    readout: np.ndarray
    auxiliary_onsite: np.ndarray
    auxiliary_links: np.ndarray
    common_readout_shift: np.ndarray


@dataclass
class Measurements:
    clean: np.ndarray
    clean_device: np.ndarray
    noisy_input: np.ndarray
    both: np.ndarray
    devices: DeviceNoise
    collective: dict | None = None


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


def measure(kappas, basis, frequencies, args, devices, inputs, rng, collective_rng=None):
    clean = np.stack([chern_hamiltonian(kappa, args.lattice_size) for kappa in kappas])
    noisy = noisy_inputs(kappas, args.lattice_size, inputs, args.nn_noise, args.nnn_noise, rng,
                         onsite_noise=args.input_onsite_noise)
    device = draw_devices(basis, devices, args.device_link_noise, args.device_onsite_noise,
                          args.device_common_readout_noise, rng)
    clean_eigen = np.linalg.eigh(clean[None])
    noisy_eigen = np.linalg.eigh(noisy)
    measurements = Measurements(
        project_resolvent(clean_eigen, frequencies, basis[None]),
        project_resolvent(clean_eigen, frequencies, device.basis),
        project_resolvent(noisy_eigen, frequencies, basis[None]),
        project_resolvent(noisy_eigen, frequencies, device.basis),
        device,
    )
    if collective_rng is not None and args.readout_copies > 1:
        measurements.collective = collective_controls(clean_eigen, noisy_eigen, basis, device, frequencies,
                                                      args, collective_rng)
    return measurements


def collective_controls(clean_eigen, noisy_eigen, basis, device, frequencies, args, rng):
    from probe_collective import collective_device, collective_response

    clean_basis, clean_h, noisy_basis, noisy_h, projection = collective_device(
        basis[:, :2], READOUT, device.basis[..., :2], device.readout, args.readout_copies,
        args.readout_gap, args.device_link_noise, args.device_onsite_noise, rng, device.common_readout_shift,
    )
    clean = project_resolvent(clean_eigen, frequencies, clean_basis[None])
    clean_with_noisy_links = project_resolvent(clean_eigen, frequencies, noisy_basis)
    return {
        "clean": collective_response(clean, frequencies, clean_h, projection, PROBE_HOPPING),
        "input_only": collective_response(project_resolvent(noisy_eigen, frequencies, clean_basis[None]),
                                          frequencies, clean_h, projection, PROBE_HOPPING),
        "readout_only": collective_response(clean, frequencies, noisy_h, projection, PROBE_HOPPING),
        "input_to_probe_links_only": collective_response(clean_with_noisy_links,
                                                         frequencies, clean_h, projection, PROBE_HOPPING),
        "device_only": collective_response(clean_with_noisy_links, frequencies, noisy_h, projection, PROBE_HOPPING),
        "both": collective_response(project_resolvent(noisy_eigen, frequencies, noisy_basis),
                                    frequencies, noisy_h, projection, PROBE_HOPPING),
    }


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


def relative_mse(output, reference):
    return np.mean(np.abs(output - reference)**2) / np.mean(np.abs(reference)**2)


def summarize(output, reference):
    """Aggregate response error and distortion of paired changes across κ."""
    denominator = np.mean(np.abs(reference)**2)
    per_device = np.sqrt(np.mean(np.abs(output - reference)**2, axis=(1, 2, 3, 4, 5)) / denominator)
    return {
        "relative_rms": float(np.sqrt(relative_mse(output, reference))),
        "relative_kappa_delta_rms": float(np.sqrt(relative_mse(np.diff(output, axis=2), np.diff(reference, axis=2)))),
        "per_device_relative_rms": per_device.tolist(),
        "device_median": float(np.median(per_device)),
        "device_p90": float(np.quantile(per_device, 0.90)),
    }


def paired_device_comparison(candidate, baseline, rng):
    paired = (np.array(candidate["both"]["per_device_relative_rms"])
              - np.array(baseline["both"]["per_device_relative_rms"]))
    bootstrap = rng.choice(paired, size=(2000, len(paired)), replace=True).mean(axis=1)
    return {
        "device_rms_change": paired.tolist(),
        "mean_change": float(paired.mean()),
        "devices_improved": int(np.count_nonzero(paired < 0)),
        "bootstrap_95_percent_interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    }


def controls(data, frequencies, reference, parameters=None):
    device = data.devices
    predicted = {
        "clean": readout_response(data.clean, frequencies, parameters=parameters),
        "input_only": readout_response(data.noisy_input, frequencies, parameters=parameters),
        "device_only": readout_response(data.clean_device, frequencies, device, parameters),
        "both": readout_response(data.both, frequencies, device, parameters),
    }
    if parameters is None:
        predicted.update({
            "readout_only": readout_response(data.clean, frequencies, device),
            "input_to_probe_links_only": readout_response(data.clean_device, frequencies),
        })
    return {key: summarize(output, reference) for key, output in predicted.items()}


def run(args):
    frequencies = np.linspace(-0.4, 0.4, args.frequencies) + 1j * args.eta
    basis = bloch_modes(args.lattice_size, args.auxiliary_sites)
    train_seed, test_seed, init_seed, collective_seed, stats_seed = np.random.SeedSequence(args.seed).spawn(5)
    stats_rng = np.random.default_rng(stats_seed)
    test = measure(TEST_KAPPAS, basis, frequencies, args, args.test_devices, args.test_inputs,
                   np.random.default_rng(test_seed), np.random.default_rng(collective_seed))
    reference = readout_response(test.clean, frequencies)
    midpoint = chern_hamiltonian(np.mean(TRAIN_KAPPAS), args.lattice_size)
    constant = readout_response(project_resolvent(np.linalg.eigh(midpoint[None, None]), frequencies, basis[None]),
                               frequencies)
    result = {
        "schema_version": 1,
        "config": {key: value for key, value in vars(args).items() if key != "output"},
        "train_kappas": TRAIN_KAPPAS.tolist(),
        "test_kappas": TEST_KAPPAS.tolist(),
        "frequency_real": frequencies.real.tolist(),
        "frequency_imag": args.eta,
        "fixed_probe": controls(test, frequencies, reference),
        "constant": summarize(np.broadcast_to(constant, reference.shape), reference),
    }
    if test.collective is not None:
        collective = {key: summarize(output, reference) for key, output in test.collective.items()}
        result["collective_probe"] = collective
        result["paired_collective_vs_fixed"] = paired_device_comparison(collective, result["fixed_probe"], stats_rng)
    if args.steps:
        from probe_optimizer import minimize

        train = measure(TRAIN_KAPPAS, basis, frequencies, args, args.train_devices, args.train_inputs,
                        np.random.default_rng(train_seed))
        train_reference = readout_response(train.clean, frequencies)
        train_delta = np.diff(train_reference, axis=2)

        def objective(parameters):
            clean = readout_response(train.clean, frequencies, parameters=parameters)
            noisy = readout_response(train.both, frequencies, train.devices, parameters)
            return (relative_mse(clean, train_reference) + relative_mse(noisy, train_reference)
                    + 0.25 * relative_mse(np.diff(noisy, axis=2), train_delta))

        initial = np.random.default_rng(init_seed).normal(0, 0.12, (args.auxiliary_sites, 3))
        parameters, history = minimize(objective, initial, steps=args.steps, learning_rate=args.learning_rate)
        initial_scores = controls(test, frequencies, reference, initial)
        trained_scores = controls(test, frequencies, reference, parameters)
        result["auxiliary"] = {
            "initial_parameters": initial.tolist(),
            "trained_parameters": parameters.tolist(),
            "training_objective": np.asarray(history).tolist(),
            "untrained": initial_scores,
            "trained": trained_scores,
            "paired_trained_vs_fixed": paired_device_comparison(trained_scores, result["fixed_probe"], stats_rng),
        }
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lattice-size", type=int, default=10)
    parser.add_argument("--frequencies", type=int, default=5)
    parser.add_argument("--eta", type=float, default=0.25)
    parser.add_argument("--auxiliary-sites", type=int, default=2)
    parser.add_argument("--readout-copies", type=int, default=4, help="one skips the collective readout comparator")
    parser.add_argument("--readout-gap", type=float, default=0.0, help="gap to antisymmetric readout modes")
    parser.add_argument("--nn-noise", type=float, default=0.05)
    parser.add_argument("--nnn-noise", type=float, default=0.01)
    parser.add_argument("--input-onsite-noise", type=float, default=0.0,
                        help="absolute standard deviation of additive input onsite disorder")
    parser.add_argument("--device-link-noise", type=float, default=0.01)
    parser.add_argument("--device-onsite-noise", type=float, default=0.01,
                        help="absolute standard deviation of onsite shifts and the readout bond")
    parser.add_argument("--device-common-readout-noise", type=float, default=0.0,
                        help="absolute standard deviation of an onsite shift shared by all readout sites")
    parser.add_argument("--train-devices", type=int, default=4)
    parser.add_argument("--train-inputs", type=int, default=6)
    parser.add_argument("--test-devices", type=int, default=8)
    parser.add_argument("--test-inputs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=0, help="zero runs only fixed-probe controls")
    parser.add_argument("--learning-rate", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, help="write the full metrics as JSON")
    args = parser.parse_args()
    if args.lattice_size < 4 or args.lattice_size % 2:
        parser.error("--lattice-size must be even and at least 4")
    if min(args.frequencies, args.auxiliary_sites, args.readout_copies, args.train_devices, args.train_inputs,
           args.test_devices, args.test_inputs) < 1 or args.auxiliary_sites > args.lattice_size**2 - 2:
        parser.error("sample and site counts must be positive and the modes must fit inside the lattice")
    scales = [args.eta, args.learning_rate, args.readout_gap, args.nn_noise, args.nnn_noise, args.input_onsite_noise,
              args.device_link_noise, args.device_onsite_noise, args.device_common_readout_noise]
    if not np.isfinite(scales).all() or min(scales) < 0 or min(args.eta, args.learning_rate) == 0:
        parser.error("noise scales and readout gap must be finite and nonnegative, with positive eta and learning rate")
    if min(args.steps, args.seed) < 0:
        parser.error("steps and seed must be nonnegative")
    return args


if __name__ == "__main__":
    config = parse_args()
    metrics = run(config)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    if config.output:
        config.output.parent.mkdir(parents=True, exist_ok=True)
        config.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
