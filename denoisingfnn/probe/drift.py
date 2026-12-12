"""Compare readout strategies when the device drifts after calibration."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .calibration import estimate_offsets
from .collective import CollectiveDevice, collective_device, collective_response
from .drift_fit import fit_clean_response
from .drift_metrics import drift_scores
from .experiment import TEST_KAPPAS, TRAIN_KAPPAS
from .metrics import paired_device_comparison
from .physics import bloch_modes, chern_hamiltonian, noisy_inputs, project_resolvent
from .readout import PROBE_HOPPING, READOUT, draw_devices, readout_response


@dataclass(frozen=True)
class Drift:
    common: float = 0.0
    local_readout: float = 0.0
    links: float = 0.0
    measurement: float = 0.0


SCENARIOS = {
    "static": Drift(),
    "common_003": Drift(common=0.003),
    "common_010": Drift(common=0.010),
    "common_030": Drift(common=0.030),
    "readout_010": Drift(local_readout=0.010),
    "links_010": Drift(links=0.010),
    "measurement_005": Drift(measurement=0.005),
    "measurement_010": Drift(measurement=0.010),
    "measurement_020": Drift(measurement=0.020),
    "mixed_typical": Drift(0.010, 0.010, 0.010, 0.010),
    "mixed_hard": Drift(0.030, 0.020, 0.030, 0.020),
}


def add_staggered_onsite(hamiltonians, lattice_size, amplitude):
    if amplitude:
        sites = np.arange(lattice_size**2)
        hamiltonians[..., sites, sites] += amplitude * (-1) ** (sites // lattice_size)
    return hamiltonians


def input_eigen(kappas, count, args, rng, *, staggered=0.0, independent_rng=None):
    def draw(values, draws):
        return noisy_inputs(values, args.lattice_size, count, 0.05 * args.noise_scale, 0.01 * args.noise_scale,
                            draws, onsite_noise=0.01 * args.noise_scale)

    hamiltonians = draw(kappas, rng)
    if independent_rng is not None:
        # Preserve the first κ draw and the RNG used later for the static device.
        for i, kappa in enumerate(kappas[1:], start=1):
            hamiltonians[:, i:i+1] = draw([kappa], independent_rng)
    return np.linalg.eigh(add_staggered_onsite(hamiltonians, args.lattice_size, staggered))


def clean_responses(kappas, args, basis, frequencies, *, staggered=0.0):
    hamiltonians = np.stack([chern_hamiltonian(kappa, args.lattice_size) for kappa in kappas])
    add_staggered_onsite(hamiltonians, args.lattice_size, staggered)
    projected = project_resolvent(np.linalg.eigh(hamiltonians[None]), frequencies, basis[None, :, :2])
    return readout_response(projected, frequencies)


def draw_drift(basis, rng):
    """Unit increments on the shared shift, installed dimer terms, and input links."""
    device_count, rows, ports = basis.shape
    common = rng.standard_normal(device_count)[:, None, None] * np.eye(ports)
    local = np.zeros_like(common)
    left = np.arange(0, ports, 2)
    right = left + 1
    onsite_a, onsite_b, bond = rng.standard_normal((3, device_count, len(left)))
    local[:, left, left] = onsite_a
    local[:, right, right] = onsite_b
    local[:, left, right] = bond
    local[:, right, left] = bond
    return common, local, rng.standard_normal((device_count, rows, ports))


def complex_noise(shape, rng):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def sweep_draw(rng, shape, frequency_count, scale, process):
    """Centered trajectory with a controlled first-to-last standard deviation."""
    if process == "linear":
        span = scale * rng.standard_normal(shape)
        return span[..., None] * np.linspace(-0.5, 0.5, frequency_count)
    increments = rng.standard_normal((*shape, frequency_count - 1)) * (scale / np.sqrt(frequency_count - 1))
    path = np.concatenate((np.zeros((*shape, 1)), increments.cumsum(axis=-1)), axis=-1)
    return path - path.mean(axis=-1, keepdims=True)


def score_strategy(output, reference, uncalibrated, rng):
    metrics = drift_scores(output, reference)
    if uncalibrated is not None:
        metrics["paired_response_vs_uncalibrated"] = paired_device_comparison(
            {"both": metrics["response"]}, {"both": uncalibrated["response"]}, rng,
        )
    return metrics


def score_terminal(terminal, eigen, frequencies, targets, drift_draws, measurement_draws, scenarios,
                   stats_rng, fit_modes):
    test_eigen, calibration_eigen, recalibration_eigen = eigen
    test_kappas, reference, nominal, grid, grid_response, matched_grid = targets
    _, _, basis, readout, projection = terminal
    ports = basis.shape[-1]
    common, local, links, test_sweep, recalibration_sweep = drift_draws
    test_draw, calibration_draw, recalibration_draw = measurement_draws
    reference_scale = np.sqrt(np.mean(np.abs(reference)**2))
    calibration_scale = np.sqrt(np.mean(np.abs(nominal)**2))
    common = common[:, :ports, :ports]
    local = local[:, :ports, :ports]
    links = links[..., :ports]

    def measure(eigensystem, actual_basis, actual_readout):
        projected = project_resolvent(eigensystem, frequencies, actual_basis)
        return collective_response(projected, frequencies, actual_readout, projection, PROBE_HOPPING)

    def during_sweep(actual_readout, sweep):
        if sweep is None:
            return actual_readout
        return actual_readout[:, None, None, None] + sweep[..., None, None] * np.eye(ports)

    static_projection = project_resolvent(test_eigen, frequencies, basis)
    static_test = collective_response(static_projection, frequencies, readout, projection, PROBE_HOPPING)
    static_calibration = measure(calibration_eigen, basis, readout)
    projections = {0.0: static_projection}
    results = {}
    for name, scenario in scenarios.items():
        basis_t1 = basis * (1 + scenario.links * links)
        readout_t1 = readout + scenario.common * common + scenario.local_readout * local
        if scenario.links not in projections:
            projections[scenario.links] = project_resolvent(test_eigen, frequencies, basis_t1)
        output = collective_response(projections[scenario.links], frequencies, during_sweep(readout_t1, test_sweep),
                                     projection, PROBE_HOPPING)
        test_noise = scenario.measurement * reference_scale * test_draw
        output = output + test_noise
        at_t0 = static_calibration + scenario.measurement * calibration_scale * calibration_draw
        at_t1 = (measure(recalibration_eigen, basis_t1, during_sweep(readout_t1, recalibration_sweep))
                 + scenario.measurement * calibration_scale * recalibration_draw)
        frozen = estimate_offsets(nominal, at_t0)
        fresh = estimate_offsets(nominal, at_t1)["real_symmetric"]
        inverse = np.linalg.inv(output)
        corrected = {
            "frozen_scalar": np.linalg.inv(inverse + frozen["scalar"][:, None, None, None]),
            "frozen_matrix": np.linalg.inv(inverse + frozen["real_symmetric"][:, None, None, None]),
            "fresh_matrix": np.linalg.inv(inverse + fresh[:, None, None, None]),
            "restore_t0_diagnostic": np.linalg.inv(np.linalg.inv(static_test + test_noise)
                                                    + frozen["real_symmetric"][:, None, None, None]),
        }
        fitted, estimate = fit_clean_response(output, grid, grid_response, "real_symmetric")
        baseline = score_strategy(output, reference, None, stats_rng)
        results[name] = {"uncalibrated": baseline}
        for strategy, response in {**corrected, "joint_fit": fitted}.items():
            results[name][strategy] = score_strategy(response, reference, baseline, stats_rng)
        results[name]["joint_fit"]["kappa_rmse"] = float(np.sqrt(np.mean((estimate - test_kappas)**2)))
        if fit_modes:
            results[name]["joint_fit"]["kappa_bias"] = float(np.mean(estimate - test_kappas))
        additional_fits = [
            (f"joint_fit_{mode}", output, grid_response, "real_symmetric", mode) for mode in fit_modes
        ]
        if "per_frequency" in fit_modes:
            additional_fits.append(
                ("joint_fit_anchored_per_frequency", corrected["frozen_matrix"], grid_response,
                 "scalar", "per_frequency"),
            )
        if matched_grid is not None:
            additional_fits.append(
                ("joint_fit_per_frequency_matched_diagnostic", output, matched_grid, "real_symmetric", "per_frequency"),
            )
        for strategy, measured, family, kind, mode in additional_fits:
            fitted, estimate = fit_clean_response(measured, grid, family, kind, common_drift=mode)
            scores = score_strategy(fitted, reference, baseline, stats_rng)
            scores["kappa_rmse"] = float(np.sqrt(np.mean((estimate - test_kappas)**2)))
            scores["kappa_bias"] = float(np.mean(estimate - test_kappas))
            scores["paired_response_vs_constant"] = paired_device_comparison(
                {"both": scores["response"]}, {"both": results[name]["joint_fit"]["response"]}, stats_rng,
            )
            results[name][strategy] = scores
    return results


def run(args):
    frequencies = np.linspace(-0.4, 0.4, args.frequencies) + 1j * args.eta
    basis = bloch_modes(args.lattice_size, 2)
    test_kappas = np.asarray(args.test_kappas)
    seeds = np.random.SeedSequence(args.seed).spawn(11)
    test_rng = np.random.default_rng(seeds[1])
    staggered = getattr(args, "staggered_onsite", 0.0)
    independent_rng = (np.random.default_rng(seeds[1].spawn(1)[0])
                       if getattr(args, "independent_kappa_noise", False) else None)
    test_eigen = input_eigen(test_kappas, args.test_inputs, args, test_rng, staggered=staggered,
                             independent_rng=independent_rng)
    scale = args.noise_scale
    noise = draw_devices(basis, args.test_devices, 0.01 * scale, 0.01 * scale, 0.03 * scale, test_rng)
    fixed = CollectiveDevice(basis[:, :2], READOUT, noise.basis[..., :2],
                             READOUT + noise.readout, np.eye(2))
    collective = collective_device(
        basis[:, :2], READOUT, noise.basis[..., :2], noise.readout, 4, 0, 0.01 * scale, 0.01 * scale,
        np.random.default_rng(seeds[3]), noise.common_readout_shift,
    )
    kappa_cal = float(TRAIN_KAPPAS.mean())
    calibration = input_eigen([kappa_cal], 1, args, np.random.default_rng(seeds[5].spawn(1)[0]),
                              staggered=staggered)
    recalibration = input_eigen([kappa_cal], 1, args, np.random.default_rng(seeds[7]), staggered=staggered)
    reference = clean_responses(test_kappas, args, basis, frequencies, staggered=staggered)
    nominal = clean_responses([kappa_cal], args, basis, frequencies)
    grid = np.linspace(TRAIN_KAPPAS[0], TRAIN_KAPPAS[-1], 91)
    grid_response = clean_responses(grid, args, basis, frequencies)[0, 0]
    matched_grid = clean_responses(grid, args, basis, frequencies, staggered=staggered)[0, 0] if staggered else None
    drift_draws = draw_drift(collective.noisy_basis, np.random.default_rng(seeds[8]))
    test_sweep = None
    recalibration_sweep = None
    sweep_scale = getattr(args, "sweep_common_drift", 0)
    if sweep_scale:
        sweep_rng = np.random.default_rng(seeds[8].spawn(1)[0])
        process = getattr(args, "sweep_process", "linear")
        independent_sweeps = getattr(args, "independent_sweeps", False)
        sweep_shape = ((args.test_devices, args.test_inputs, len(test_kappas)) if independent_sweeps
                       else (args.test_devices, 1, 1))
        test_sweep = sweep_draw(sweep_rng, sweep_shape, len(frequencies), sweep_scale, process)
        recalibration_sweep = (sweep_draw(sweep_rng, (args.test_devices, 1, 1), len(frequencies), sweep_scale, process)
                               if independent_sweeps else test_sweep)
    drift_draws = (*drift_draws, test_sweep, recalibration_sweep)
    rng = np.random.default_rng(seeds[9])
    shape = (args.test_devices, args.test_inputs, len(test_kappas), len(frequencies), 2, 2)
    calibration_shape = (args.test_devices, 1, 1, len(frequencies), 2, 2)
    measurement_draws = (complex_noise(shape, rng), complex_noise(calibration_shape, rng),
                         complex_noise(calibration_shape, rng))
    scenarios = {name: SCENARIOS[name] for name in args.scenarios}
    architectures = {}
    for name, terminal in (("fixed_probe", fixed), ("collective_probe", collective)):
        architectures[name] = score_terminal(
            terminal, (test_eigen, calibration, recalibration), frequencies,
            (test_kappas, reference, nominal, grid, grid_response, matched_grid), drift_draws, measurement_draws,
            scenarios, np.random.default_rng(seeds[10]), getattr(args, "fit_common_drift", ()),
        )
    return {
        "schema_version": 1,
        "config": {key: value for key, value in vars(args).items() if key not in ("output", "test_kappas")},
        "scenarios": {name: asdict(scenario) for name, scenario in scenarios.items()},
        "calibration_kappa": kappa_cal, "test_kappas": test_kappas.tolist(),
        "frequency_real": frequencies.real.tolist(), "frequency_imag": args.eta,
        "nominal_fit_grid_kappas": grid.tolist(),
        "architectures": architectures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--lattice-size", type=int, default=10)
    parser.add_argument("--test-devices", type=int, default=128)
    parser.add_argument("--test-inputs", type=int, default=64)
    parser.add_argument("--test-kappas", type=float, nargs="+", default=TEST_KAPPAS.tolist())
    parser.add_argument("--frequencies", type=int, default=9)
    parser.add_argument("--eta", type=float, default=0.25)
    parser.add_argument("--noise-scale", type=float, default=1, help="scale input and static device disorder")
    parser.add_argument("--sweep-common-drift", type=float, default=argparse.SUPPRESS,
                        help="standard deviation of the common shift from first to last frequency")
    parser.add_argument("--sweep-process", choices=("linear", "random_walk"), default=argparse.SUPPRESS)
    parser.add_argument("--independent-sweeps", action="store_true", default=argparse.SUPPRESS,
                        help="draw an independent sweep path for each input, κ and calibration")
    parser.add_argument("--independent-kappa-noise", action="store_true", default=argparse.SUPPRESS,
                        help="draw independent lattice disorder at each test κ")
    parser.add_argument("--fit-common-drift", choices=("linear", "per_frequency"), nargs="+",
                        default=argparse.SUPPRESS, help="additional offset models for the digital fit")
    parser.add_argument("--staggered-onsite", type=float, default=argparse.SUPPRESS,
                        help="extra alternating-row onsite energy in the measured lattice, absent from the fit")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.lattice_size < 4 or args.lattice_size % 2:
        parser.error("seed must be nonnegative and lattice size even and at least 4")
    if min(args.test_devices, args.test_inputs) < 1 or args.frequencies < 2:
        parser.error("device and input counts must be positive, with at least two frequencies")
    scales = [args.eta, args.noise_scale, getattr(args, "sweep_common_drift", 0)]
    if not np.isfinite([*scales, getattr(args, "staggered_onsite", 0)]).all() or args.eta <= 0 or min(scales) < 0:
        parser.error("eta must be positive and noise scales nonnegative")
    kappas = np.asarray(args.test_kappas)
    if (len(kappas) < 2 or not np.isfinite(kappas).all() or not (np.diff(kappas) > 0).all()
            or kappas[0] < TRAIN_KAPPAS[0] or kappas[-1] > TRAIN_KAPPAS[-1]):
        parser.error("test kappas must be ascending within the nominal fit grid and contain at least two values")
    if args.output.exists():
        parser.error("output already exists")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
