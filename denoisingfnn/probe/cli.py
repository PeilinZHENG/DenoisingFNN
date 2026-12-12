"""Compare fixed and trainable Chern probes under static device disorder."""

import argparse
import json
from pathlib import Path

import numpy as np

from .experiment import run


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
    parser.add_argument("--calibration-inputs", type=int, default=argparse.SUPPRESS,
                        help="number of independent input realizations at the known calibration κ")
    parser.add_argument("--steps", type=int, default=0, help="zero skips auxiliary-layer optimization")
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
    if getattr(args, "calibration_inputs", 1) < 1:
        parser.error("--calibration-inputs must be positive")
    return args


def main():
    config = parse_args()
    metrics = run(config)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    if config.output:
        config.output.parent.mkdir(parents=True, exist_ok=True)
        config.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
