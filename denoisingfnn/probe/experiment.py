"""Compare fixed and trainable Chern probes under static device disorder."""

from dataclasses import dataclass

import numpy as np

from .calibration import score_calibrations
from .collective import CollectiveDevice, collective_device, collective_response
from .metrics import paired_device_comparison, relative_mse, summarize
from .physics import bloch_modes, chern_hamiltonian, noisy_inputs, project_resolvent
from .readout import PROBE_HOPPING, READOUT, DeviceNoise, draw_devices, readout_response


TRAIN_KAPPAS = np.linspace(0.55, 1.0, 10)
TEST_KAPPAS = np.array([0.625, 0.725, 0.825, 0.925])


@dataclass
class Measurements:
    clean: np.ndarray
    clean_device: np.ndarray
    noisy_input: np.ndarray
    both: np.ndarray
    devices: DeviceNoise
    collective: dict | None = None
    collective_device: CollectiveDevice | None = None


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
        terminal = collective_device(
            basis[:, :2], READOUT, device.basis[..., :2], device.readout, args.readout_copies,
            args.readout_gap, args.device_link_noise, args.device_onsite_noise, collective_rng,
            device.common_readout_shift,
        )
        measurements.collective_device = terminal
        measurements.collective = collective_controls(clean_eigen, noisy_eigen, frequencies, terminal)
    return measurements


def collective_controls(clean_eigen, noisy_eigen, frequencies, device):
    clean_basis, clean_h, noisy_basis, noisy_h, projection = device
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


def evaluate_calibration(test, args, frequencies, kappa, nominal, reference, uncalibrated, seed, stats_rng):
    # Give each reference instance its own stream so larger budgets preserve earlier draws.
    calibration_inputs = np.concatenate([
        noisy_inputs([kappa], args.lattice_size, 1, args.nn_noise, args.nnn_noise,
                     np.random.default_rng(child), onsite_noise=args.input_onsite_noise)
        for child in seed.spawn(args.calibration_inputs)
    ])
    eigen = np.linalg.eigh(calibration_inputs)
    fixed_projection = project_resolvent(eigen, frequencies, test.devices.basis[..., :2])
    measured = readout_response(fixed_projection, frequencies, test.devices)
    test_output = readout_response(test.both, frequencies, test.devices)
    probes = {
        "fixed_probe": score_calibrations(
            nominal, measured, test_output, reference, uncalibrated["fixed_probe"], stats_rng,
        ),
    }
    result = {"kappa": float(kappa), "inputs": args.calibration_inputs, "probes": probes}
    if test.collective_device is not None:
        device = test.collective_device
        projected = project_resolvent(eigen, frequencies, device.noisy_basis)
        measured = collective_response(projected, frequencies, device.noisy_readout, device.projection, PROBE_HOPPING)
        probes["collective_probe"] = score_calibrations(
            nominal, measured, test.collective["both"], reference, uncalibrated["collective_probe"], stats_rng,
        )
        result["paired_collective_vs_fixed"] = {
            method: paired_device_comparison(scores, probes["fixed_probe"][method], stats_rng)
            for method, scores in probes["collective_probe"].items()
        }
    return result


def run(args):
    frequencies = np.linspace(-0.4, 0.4, args.frequencies) + 1j * args.eta
    basis = bloch_modes(args.lattice_size, args.auxiliary_sites)
    seeds = np.random.SeedSequence(args.seed)
    train_seed, test_seed, init_seed, collective_seed, stats_seed = seeds.spawn(5)
    stats_rng = np.random.default_rng(stats_seed)
    test = measure(TEST_KAPPAS, basis, frequencies, args, args.test_devices, args.test_inputs,
                   np.random.default_rng(test_seed), np.random.default_rng(collective_seed))
    reference = readout_response(test.clean, frequencies)
    midpoint_kappa = np.mean(TRAIN_KAPPAS)
    midpoint = chern_hamiltonian(midpoint_kappa, args.lattice_size)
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
        from .optimizer import minimize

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
    if getattr(args, "calibration_inputs", 0):
        calibration_seed, calibration_stats_seed = seeds.spawn(2)
        result["calibration"] = evaluate_calibration(
            test, args, frequencies, midpoint_kappa, constant, reference, result,
            calibration_seed, np.random.default_rng(calibration_stats_seed),
        )
    return result
