"""Score two-port responses and observables insensitive to fixed offsets."""

import numpy as np

from .metrics import summarize


def _rms(values):
    return float(np.sqrt(np.mean(np.abs(values) ** 2)))


def _scores(output, reference):
    reference_rms = _rms(reference)
    reference_change = np.diff(reference, axis=2)
    reference_change_rms = _rms(reference_change) if reference_change.size else None
    if reference_rms and reference_change_rms:
        result = summarize(output, reference)
    elif reference_rms:
        squared_error = np.abs(output - reference) ** 2
        per_device = np.sqrt(np.mean(squared_error, axis=(1, 2, 3, 4, 5))) / reference_rms
        result = {
            "relative_rms": float(np.sqrt(np.mean(squared_error))) / reference_rms,
            "relative_kappa_delta_rms": None,
            "per_device_relative_rms": per_device.tolist(),
            "device_median": float(np.median(per_device)),
            "device_p90": float(np.quantile(per_device, 0.90)),
        }
    else:
        result = {
            "relative_rms": None,
            "relative_kappa_delta_rms": None,
            "per_device_relative_rms": [None] * max(output.shape[0], reference.shape[0]),
            "device_median": None,
            "device_p90": None,
        }
    result["reference_rms"] = reference_rms
    result["reference_kappa_delta_rms"] = reference_change_rms
    return result


def _traceless(inverse):
    return inverse - (np.trace(inverse, axis1=-2, axis2=-1) / 2)[..., None, None] * np.eye(2)


def drift_scores(output, reference):
    """Compare invertible two-port responses [device,input,κ,frequency,2,2].

    Transformations are scored against their own clean reference. The additional
    κ-change diagnostic compares the transformed and full inverse responses on
    the same energy scale. Undefined relative errors are reported as None.
    """
    scores = {"response": _scores(output, reference)}
    output_inverse = np.linalg.inv(output)
    reference_inverse = np.linalg.inv(reference)
    reference_inverse_change = np.diff(reference_inverse, axis=2)
    inverse_change_rms = _rms(reference_inverse_change) if reference_inverse_change.size else None
    transformed = {
        "traceless_inverse": _scores(_traceless(output_inverse), _traceless(reference_inverse)),
    }
    if reference.shape[3] > 1:
        transformed["frequency_difference_inverse"] = _scores(
            np.diff(output_inverse, axis=3), np.diff(reference_inverse, axis=3),
        )
    for group in transformed.values():
        group_delta = group["reference_kappa_delta_rms"]
        group["reference_kappa_delta_vs_inverse"] = (
            group_delta / inverse_change_rms if inverse_change_rms and group_delta is not None else None
        )
    return {
        **scores,
        **transformed,
        "reference_inverse_kappa_delta_rms": inverse_change_rms,
    }
