"""Test noisy auxiliary learning against calibrated and digital drift baselines."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .auxiliary_pilot import fit, subset_noise
from .calibration import estimate_offsets
from .drift import SCENARIOS, clean_responses, complex_noise, input_eigen
from .drift_fit import fit_clean_response
from .experiment import TEST_KAPPAS, TRAIN_KAPPAS
from .metrics import paired_device_comparison, summarize
from .physics import bloch_modes, chern_hamiltonian, project_resolvent
from .readout import DeviceNoise, draw_devices, readout_response


@dataclass
class RunData:
    clean: np.ndarray
    both: np.ndarray
    devices: DeviceNoise
    calibration_projection: np.ndarray
    calibration_devices: DeviceNoise
    calibration_measurement: np.ndarray
    response_measurement: np.ndarray


def prepare_data(kappas, frequencies, basis, scenario, args, count, inputs, rng):
    """Freeze each device and its post-calibration parameter increments across κ."""
    kappa_cal = float(TRAIN_KAPPAS.mean())
    scale = args.noise_scale
    hamiltonians = np.stack([chern_hamiltonian(kappa, args.lattice_size) for kappa in kappas])
    clean = project_resolvent(np.linalg.eigh(hamiltonians[None]), frequencies, basis[None])
    noisy_eigen = input_eigen(kappas, inputs, args, rng)
    before = draw_devices(basis, count, 0.01 * scale, 0.01 * scale, 0.03 * scale, rng)
    delta = draw_devices(np.ones(basis.shape), count, scenario.links, scenario.local_readout, scenario.common, rng)
    after = DeviceNoise(
        before.basis * delta.basis, before.readout + delta.readout,
        before.auxiliary_onsite + delta.auxiliary_onsite, before.auxiliary_links * delta.auxiliary_links,
        before.common_readout_shift + delta.common_readout_shift,
    )
    nominal = clean_responses([kappa_cal], args, basis, frequencies)
    calibration = project_resolvent(input_eigen([kappa_cal], 1, args, rng), frequencies, before.basis)
    response = project_resolvent(noisy_eigen, frequencies, after.basis)
    # Share these logical, post-readout measurement errors across all widths and baselines.
    calibration_error_shape = (*calibration.shape[:-2], 2, 2)
    response_error_shape = (*response.shape[:-2], 2, 2)
    calibration_error = scenario.measurement * np.sqrt(np.mean(np.abs(nominal)**2))
    reference = readout_response(clean, frequencies)
    response_error = scenario.measurement * np.sqrt(np.mean(np.abs(reference)**2))
    return RunData(
        clean, response, after, calibration, before,
        calibration_error * complex_noise(calibration_error_shape, rng),
        response_error * complex_noise(response_error_shape, rng),
    )


def evaluate(data, frequencies, reference, nominal, grid, grid_response, width=0, parameters=None):
    sites = width + 2
    measured = readout_response(data.calibration_projection[..., :sites, :sites], frequencies,
                                subset_noise(data.calibration_devices, width), parameters)
    output = readout_response(data.both[..., :sites, :sites], frequencies,
                              subset_noise(data.devices, width), parameters) + data.response_measurement
    offset = estimate_offsets(nominal, measured + data.calibration_measurement)["real_symmetric"]
    corrected = np.linalg.inv(np.linalg.inv(output) + offset[:, None, None, None])
    fitted, estimate = fit_clean_response(output, grid, grid_response, "real_symmetric")
    clean = readout_response(data.clean[..., :sites, :sites], frequencies, parameters=parameters)
    return {
        "clean": summarize(clean, reference),
        "raw": summarize(output, reference),
        "frozen_matrix": summarize(corrected, reference),
        "joint_fit": summarize(fitted, reference),
        "joint_fit_kappa_rmse": float(np.sqrt(np.mean((estimate - TEST_KAPPAS)**2))),
    }


def run(args, device):
    """Run the predefined single-layer width and training-noise ablations."""
    args.lattice_size = 10
    args.noise_scale = 1
    frequencies = np.linspace(-0.4, 0.4, 9) + 0.25j
    basis = bloch_modes(args.lattice_size, max(args.widths))
    calibrated_kappa = float(TRAIN_KAPPAS.mean())
    nominal = clean_responses([calibrated_kappa], args, basis, frequencies)
    grid = np.linspace(TRAIN_KAPPAS[0], TRAIN_KAPPAS[-1], 91)
    grid_response = clean_responses(grid, args, basis, frequencies)[0, 0]
    seeds = np.random.SeedSequence(args.seed).spawn(5)
    initial = np.random.default_rng(seeds[2]).normal(0, 0.12, (max(args.widths), 3))
    ideal = draw_devices(basis, 1, 0, 0, 0, np.random.default_rng(seeds[4]))
    nominal_eigen = np.linalg.eigh(chern_hamiltonian(calibrated_kappa, args.lattice_size)[None, None])
    nominal_projection = project_resolvent(nominal_eigen, frequencies, basis[None])
    clean_train = project_resolvent(
        np.linalg.eigh(np.stack([chern_hamiltonian(k, args.lattice_size) for k in TRAIN_KAPPAS])[None]),
        frequencies, basis[None],
    )
    pristine = SimpleNamespace(clean=clean_train, both=clean_train, devices=ideal)
    clean_fits = {
        width: fit(pristine, nominal_projection, nominal, frequencies, width, initial[:width], args.steps, device)
        for width in args.widths
    }
    results = {}
    for name in args.scenarios:
        scenario = SCENARIOS[name]
        train = prepare_data(TRAIN_KAPPAS, frequencies, basis, scenario, args, 6, 8,
                             np.random.default_rng(seeds[0]))
        test = prepare_data(TEST_KAPPAS, frequencies, basis, scenario, args, 64, 24,
                            np.random.default_rng(seeds[1]))
        rng = np.random.default_rng(seeds[3])
        reference = readout_response(test.clean, frequencies)
        fixed = evaluate(test, frequencies, reference, nominal, grid, grid_response)
        widths = {}
        for width in args.widths:
            trained, statistics = fit(
                train, train.calibration_projection, nominal, frequencies, width, initial[:width],
                args.steps, device, calibration_devices=train.calibration_devices,
                calibration_measurement=train.calibration_measurement, response_measurement=train.response_measurement,
            )
            clean_parameters, clean_statistics = clean_fits[width]
            widths[str(width)] = {}
            for method, parameters in (("untrained", initial[:width]), ("trained_clean", clean_parameters),
                                       ("trained_noisy", trained)):
                scores = evaluate(test, frequencies, reference, nominal, grid, grid_response, width, parameters)
                scores["paired_vs_fixed"] = {
                    strategy: paired_device_comparison({"both": scores[strategy]}, {"both": fixed[strategy]}, rng)
                    for strategy in ("frozen_matrix", "joint_fit")
                }
                widths[str(width)][method] = scores
            widths[str(width)].update(
                noisy_training=statistics, clean_training=clean_statistics,
                noisy_parameters=trained.tolist(), clean_parameters=clean_parameters.tolist(),
            )
        results[name] = {"drift": asdict(scenario), "fixed_probe": fixed, "auxiliary": widths}
    return {
        "schema_version": 1,
        "config": {**{k: v for k, v in vars(args).items() if k != "output"},
                   "train_devices": 6, "train_inputs": 8, "test_devices": 64, "test_inputs": 24},
        "test_kappas": TEST_KAPPAS.tolist(),
        "calibration_kappa": calibrated_kappa,
        "frequency_real": frequencies.real.tolist(), "frequency_imag": 0.25, "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 8, 16])
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=["static", "mixed_typical", "mixed_hard"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.steps < 1 or not all(1 <= width <= 16 for width in args.widths):
        parser.error("seed must be nonnegative, steps positive, and auxiliary widths between 1 and 16")
    if args.output.exists():
        parser.error("output already exists")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this PyTorch process")
    torch.set_num_threads(1)
    result = run(args, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
