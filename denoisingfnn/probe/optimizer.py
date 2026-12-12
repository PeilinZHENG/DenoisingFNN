"""Small deterministic optimizer for real-valued probe parameters."""

import operator

import numpy as np


def minimize(objective, initial, *, steps, learning_rate):
    """Minimize a scalar objective using central differences and Adam.

    The objective receives float64 arrays in the shape of `initial` and
    should treat them as read-only. Return the best parameters and a list
    containing the initial loss followed by the best loss after each step.
    """
    try:
        steps = operator.index(steps)
    except TypeError as error:
        raise ValueError("steps must be a nonnegative integer") from error
    if steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    rate = np.asarray(learning_rate)
    if rate.ndim != 0 or rate.dtype.kind not in "uif" or not np.isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    learning_rate = float(rate)
    if np.iscomplexobj(initial):
        raise ValueError("initial parameters must be real")
    parameters = np.array(initial, dtype=np.float64, copy=True)
    if parameters.size == 0:
        raise ValueError("initial parameters must be nonempty")

    def evaluate(values):
        if not np.all(np.isfinite(values)):
            raise ValueError("parameters must be finite")
        loss = np.asarray(objective(values))
        if loss.ndim != 0 or loss.dtype.kind not in "uif" or not np.isfinite(loss):
            raise ValueError("objective must return a finite real scalar")
        return float(loss)

    best_parameters = parameters.copy()
    history = [evaluate(parameters)]
    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)
    beta1, beta2 = 0.9, 0.999
    relative_step = np.cbrt(np.finfo(np.float64).eps)

    for iteration in range(1, steps + 1):
        gradient = np.empty_like(parameters)
        perturbed = parameters.copy()
        for index in np.ndindex(parameters.shape):
            value = parameters[index]
            step = relative_step * max(1.0, abs(value))
            perturbed[index] = value + step
            upper = evaluate(perturbed)
            perturbed[index] = value - step
            lower = evaluate(perturbed)
            perturbed[index] = value
            gradient[index] = (upper - lower) / (2 * step)

        if not np.all(np.isfinite(gradient)):
            raise ValueError("finite differences produced a nonfinite gradient")
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        # Scale before squaring to postpone overflow at large gradients.
        second_moment = beta2 * second_moment + (np.sqrt(1 - beta2) * gradient) ** 2
        if not np.all(np.isfinite(second_moment)):
            raise ValueError("Adam's gradient second moment is nonfinite")
        direction = first_moment / (1 - beta1**iteration)
        magnitude = np.sqrt(second_moment) / np.sqrt(1 - beta2**iteration)
        parameters -= learning_rate * direction / (magnitude + 1e-8)

        loss = evaluate(parameters)
        if loss < history[-1]:
            best_parameters = parameters.copy()
        history.append(min(loss, history[-1]))

    return best_parameters, history
