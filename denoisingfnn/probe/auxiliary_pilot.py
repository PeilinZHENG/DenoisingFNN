"""Test noisy auxiliary readout training against a matrix-calibrated fixed probe."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from .calibration import score_calibrations
from .experiment import TEST_KAPPAS, TRAIN_KAPPAS, measure
from .metrics import paired_device_comparison, summarize
from .physics import bloch_modes, chern_hamiltonian, noisy_inputs, project_resolvent
from .readout import PROBE_HOPPING, READOUT, DeviceNoise, readout_response


def make_response(projected, frequencies, noise, device):
    """Prepare a differentiable version of the NumPy auxiliary readout."""
    projection = torch.as_tensor(projected, device=device)
    sites = projected.shape[-1]
    width = sites - 2
    onsite = 1.2 * np.where(np.arange(width) % 2 == 0, -1, 1)
    bare = np.zeros((len(projected), sites, sites))
    bare[:, :2, :2] = READOUT
    diagonal = np.arange(2, sites)
    bare[:, diagonal, diagonal] = onsite
    link_noise = 1
    if noise is not None:
        bare[:, :2, :2] += noise.readout
        bare[:, diagonal, diagonal] += noise.auxiliary_onsite
        link_noise = torch.as_tensor(noise.auxiliary_links[:, None, None, None], device=device)
    eye = torch.eye(sites, dtype=projection.dtype, device=device)
    bare_inverse = (
        torch.as_tensor(frequencies[:, None, None], device=device) * eye
        - torch.as_tensor(bare[:, None, None, None], device=device)
    )

    def response(parameters):
        bounded = PROBE_HOPPING * torch.tanh(parameters)
        input_links = torch.cat((parameters.new_full((2,), PROBE_HOPPING), bounded[:, 0]))
        probe_links = bounded[:, 1:] * link_noise / np.sqrt(width)
        inverse = bare_inverse.clone()
        inverse[..., 2:, :2] = -probe_links
        inverse[..., :2, 2:] = -probe_links.transpose(-1, -2)
        inverse = inverse - input_links[:, None] * projection * input_links
        return torch.linalg.solve_ex(inverse, eye[:, :2]).result[..., :2, :]

    return response


def fit(train, calibration_projection, nominal, frequencies, width, initial, steps, device, *,
        calibration_devices=None, calibration_measurement=None, response_measurement=None):
    sites = width + 2
    noise = subset_noise(train.devices, width)
    clean = make_response(train.clean[..., :sites, :sites], frequencies, None, device)
    noisy = make_response(train.both[..., :sites, :sites], frequencies, noise, device)
    calibration_noise = noise if calibration_devices is None else subset_noise(calibration_devices, width)
    calibration = make_response(calibration_projection[..., :sites, :sites], frequencies, calibration_noise, device)
    calibration_error = (0 if calibration_measurement is None
                         else torch.as_tensor(calibration_measurement, device=device))
    response_error = 0 if response_measurement is None else torch.as_tensor(response_measurement, device=device)
    reference = torch.as_tensor(readout_response(train.clean, frequencies), device=device)
    nominal_inverse = torch.as_tensor(np.linalg.inv(nominal), device=device)
    reference_delta = reference.diff(dim=2)
    reference_scale = reference.abs().square().mean()
    delta_scale = reference_delta.abs().square().mean()
    parameters = torch.tensor(initial, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([parameters], lr=0.015)
    with torch.no_grad():
        np.testing.assert_allclose(
            noisy(parameters).cpu().numpy(), readout_response(train.both[..., :sites, :sites], frequencies,
                                                               noise, initial),
            rtol=1e-10, atol=1e-11,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    best = initial
    losses = []
    for step in range(steps + 1):
        measured_inverse = torch.linalg.inv_ex(calibration(parameters) + calibration_error).inverse
        difference = (nominal_inverse - measured_inverse).real.mean(dim=(1, 2, 3))
        offset = (difference + difference.transpose(-1, -2)) / 2
        test_inverse = torch.linalg.inv_ex(noisy(parameters) + response_error).inverse
        corrected = torch.linalg.inv_ex(test_inverse + offset[:, None, None, None]).inverse
        clean_error = (clean(parameters) - reference).abs().square().mean() / reference_scale
        noisy_error = (corrected - reference).abs().square().mean() / reference_scale
        delta_error = (corrected.diff(dim=2) - reference_delta).abs().square().mean() / delta_scale
        loss = clean_error + noisy_error + 0.25 * delta_error
        value = float(loss.detach())
        if not np.isfinite(value):
            raise ValueError("nonfinite auxiliary training loss")
        if not losses or value < min(losses):
            best = parameters.detach().cpu().numpy().copy()
        losses.append(value)
        if step < steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return best, {
        "objective": losses,
        "seconds": time.perf_counter() - start,
        "peak_device_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }


def subset_noise(noise, width):
    return DeviceNoise(noise.basis[..., :width + 2], noise.readout, noise.auxiliary_onsite[:, :width],
                       noise.auxiliary_links[:, :width], noise.common_readout_shift)


def run(widths, seed, steps, device):
    args = SimpleNamespace(
        lattice_size=10, nn_noise=0.05, nnn_noise=0.01, input_onsite_noise=0.01,
        device_link_noise=0.01, device_onsite_noise=0.01, device_common_readout_noise=0.03,
    )
    frequencies = np.linspace(-0.4, 0.4, 7) + 0.25j
    basis = bloch_modes(args.lattice_size, max(widths))
    train_rng, test_rng, train_ref_rng, test_ref_rng, init_rng, stats_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(6)
    )
    # Draw at the largest width once. Every smaller width reuses identical physical draws.
    train = measure(TRAIN_KAPPAS, basis, frequencies, args, 6, 8, train_rng)
    test = measure(TEST_KAPPAS, basis, frequencies, args, 64, 24, test_rng)
    initial = init_rng.normal(0, 0.12, (max(widths), 3))
    kappa = float(np.mean(TRAIN_KAPPAS))
    nominal_eigen = np.linalg.eigh(chern_hamiltonian(kappa, args.lattice_size)[None, None])
    nominal = readout_response(project_resolvent(nominal_eigen, frequencies, basis[None, :, :2]), frequencies)
    test_reference = readout_response(test.clean, frequencies)

    def calibration_projection(data, rng):
        h = noisy_inputs([kappa], args.lattice_size, 1, args.nn_noise, args.nnn_noise, rng,
                         onsite_noise=args.input_onsite_noise)
        return project_resolvent(np.linalg.eigh(h), frequencies, data.devices.basis)

    train_ref = calibration_projection(train, train_ref_rng)
    test_ref = calibration_projection(test, test_ref_rng)

    def score(width=0, parameters=None):
        sites = width + 2
        noise = subset_noise(test.devices, width)
        measured = readout_response(test_ref[..., :sites, :sites], frequencies, noise, parameters)
        output = readout_response(test.both[..., :sites, :sites], frequencies, noise, parameters)
        clean = readout_response(test.clean[..., :sites, :sites], frequencies, parameters=parameters)
        raw = {"both": summarize(output, test_reference)}
        corrected = score_calibrations(nominal, measured, output, test_reference, raw, stats_rng)["real_symmetric"]
        return {"raw": raw, "calibrated": corrected, "clean": summarize(clean, test_reference)}

    fixed = score()
    results = {}
    for width in widths:
        parameters, training = fit(train, train_ref, nominal, frequencies, width, initial[:width], steps, device)
        untrained = score(width, initial[:width])
        trained = score(width, parameters)
        results[str(width)] = {
            "training": training, "untrained": untrained, "trained": trained,
            "trained_parameters": parameters.tolist(),
            "paired_calibrated_vs_fixed": paired_device_comparison(trained["calibrated"], fixed["calibrated"], stats_rng),
        }
    return {
        "config": {**vars(args), "seed": seed, "steps": steps, "device": str(device), "calibration_kappa": kappa,
                   "train_devices": 6, "train_inputs": 8, "test_devices": 64, "test_inputs": 24},
        "test_kappas": TEST_KAPPAS.tolist(), "frequency_real": frequencies.real.tolist(), "frequency_imag": 0.25,
        "fixed_probe": fixed, "auxiliary": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 16])
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.steps < 1 or not all(1 <= width <= 16 for width in args.widths):
        parser.error("seed must be nonnegative, steps positive, and auxiliary widths between 1 and 16")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this PyTorch process")
    torch.set_num_threads(1)
    result = run(args.widths, args.seed, args.steps, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
