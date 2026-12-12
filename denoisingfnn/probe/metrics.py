"""Response errors and paired device statistics."""

import numpy as np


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
