"""Static readout calibration from a known input at one κ."""

import numpy as np

from .metrics import paired_device_comparison, summarize


def estimate_offsets(nominal, measured):
    """Fit real scalar and real-symmetric offsets in the inverse response."""
    difference = np.linalg.inv(nominal) - np.linalg.inv(measured)
    # Average over calibration inputs, the single κ, and frequency.
    mean = difference.real.mean(axis=(1, 2, 3))
    symmetric = (mean + mean.swapaxes(-1, -2)) / 2
    scalar = np.trace(symmetric, axis1=-2, axis2=-1) / 2
    return {"scalar": scalar[:, None, None] * np.eye(2), "real_symmetric": symmetric}


def score_calibrations(nominal, measured, test_output, test_reference, uncalibrated, rng):
    """Apply each fitted offset to the held-out response of the same device."""
    test_inverse = np.linalg.inv(test_output)
    scores = {}
    for method, offset in estimate_offsets(nominal, measured).items():
        corrected = np.linalg.inv(test_inverse + offset[:, None, None, None])
        method_scores = {
            "estimated_readout_offset": offset.tolist(),
            "both": summarize(corrected, test_reference),
        }
        method_scores["paired_vs_uncalibrated"] = paired_device_comparison(method_scores, uncalibrated, rng)
        scores[method] = method_scores
    return scores
