"""Regression checks for the inverse-response nuisance model."""

import unittest

import numpy as np

from denoisingfnn.probe.drift_fit import fit_clean_response


class DriftFitTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.linspace(0.55, 1.0, 10)
        self.kappas = np.array([0.5925, 0.6975, 0.8125, 0.9475])
        self.time = np.linspace(-0.5, 0.5, 9)
        self.nominal = np.linalg.inv(self.inverse_response(self.grid))
        self.target_inverse = self.inverse_response(self.kappas)[None, None]
        self.static_offset = np.array([[0.02, 0.008], [0.008, -0.04]])

    def inverse_response(self, kappa):
        spectral_terms = (self.time + 0.7j)[:, None, None] * np.eye(2)
        signal = self.time[:, None, None] * np.eye(2) + np.array([[0.0, 0.06j], [-0.06j, 0.0]])
        return spectral_terms + kappa[:, None, None, None] * signal

    def test_linear_offset(self):
        measured = np.linalg.inv(
            self.target_inverse - self.static_offset - 0.08 * self.time[:, None, None] * np.eye(2)
        )
        predicted, kappa = fit_clean_response(measured, self.grid, self.nominal, "real_symmetric",
                                              common_drift="linear")
        np.testing.assert_allclose(predicted, np.linalg.inv(self.target_inverse), atol=1e-12, rtol=0)
        np.testing.assert_allclose(kappa, self.kappas[None, None], atol=1e-12, rtol=0)

    def test_frequency_dependent_offset(self):
        shift = np.array([0.03, 0.0, 0.08, -0.01, 0.03, -0.04, -0.02, 0.01, 0.03])
        measured = np.linalg.inv(self.target_inverse - self.static_offset - shift[:, None, None] * np.eye(2))
        _, kappa = fit_clean_response(measured, self.grid, self.nominal, "real_symmetric",
                                      common_drift="per_frequency")
        _, static_kappa = fit_clean_response(measured, self.grid, self.nominal, "real_symmetric")
        np.testing.assert_allclose(kappa, self.kappas[None, None], atol=1e-12, rtol=0)
        self.assertGreater(np.max(np.abs(static_kappa - self.kappas)), 1e-3)


if __name__ == "__main__":
    unittest.main()
