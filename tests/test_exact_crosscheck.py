"""Independent numerical cross-checks of the closed-form theory.

Uses scipy.optimize.brentq on the raw stationarity equation and pull-force
formula (not the package's algebraic q*/x* closed form) as a fully
independent implementation, per the acceptance gate "independent numerical
root agreement".
"""

from __future__ import annotations

import math
import unittest

from scipy.optimize import brentq

from closed_mitosis_mechanics import load_baseline
from closed_mitosis_mechanics.theory import mu_margin, p_star, q_star_exact, x_star_from_mu

BASELINE = load_baseline()
KAPPA_J = BASELINE.kappa_effective_ne_j
SIGMA_NPM = BASELINE.sigma_effective_ne_npm
BUCKLING_N = BASELINE.buckling_force_n

STRESS_TEST_CASES = {
    "baseline": (KAPPA_J, SIGMA_NPM, BUCKLING_N),
    "kappa -20%": (KAPPA_J * 0.8, SIGMA_NPM, BUCKLING_N),
    "kappa +10%": (KAPPA_J * 1.1, SIGMA_NPM, BUCKLING_N),
    "sigma -20%": (KAPPA_J, SIGMA_NPM * 0.8, BUCKLING_N),
    "sigma +10%": (KAPPA_J, SIGMA_NPM * 1.1, BUCKLING_N),
    "F_b -5%": (KAPPA_J, SIGMA_NPM, BUCKLING_N * 0.95),
    "F_b +20%": (KAPPA_J, SIGMA_NPM, BUCKLING_N * 1.2),
}


def _stationary_radius_m(kappa_j: float, sigma_npm: float, pressure_pa: float) -> float:
    """Independent numeric solve of 2*p*R^3 + 2*sigma*R^2 - kappa = 0 for R>0."""
    if pressure_pa == 0.0:
        return math.sqrt(kappa_j / (2.0 * sigma_npm))

    def residual(radius_m: float) -> float:
        return 2.0 * pressure_pa * radius_m**3 + 2.0 * sigma_npm * radius_m**2 - kappa_j

    r_d = math.sqrt(kappa_j / (2.0 * sigma_npm))
    return brentq(residual, 1.0e-12, r_d, xtol=1e-16, rtol=1e-14)


def _pull_force_n(kappa_j: float, sigma_npm: float, pressure_pa: float) -> float:
    radius_m = _stationary_radius_m(kappa_j, sigma_npm, pressure_pa)
    return math.pi * kappa_j / radius_m + 2.0 * math.pi * sigma_npm * radius_m + math.pi * pressure_pa * radius_m**2


def _numeric_p_star_pa(kappa_j: float, sigma_npm: float, buckling_n: float) -> float:
    """Independent brentq root of pull_force(p) - F_b = 0, never raising for
    mu<=1 (returns 0.0, matching the closed form's semantic clamp)."""

    def residual(pressure_pa: float) -> float:
        return _pull_force_n(kappa_j, sigma_npm, pressure_pa) - buckling_n

    if residual(0.0) >= 0.0:
        return 0.0
    upper = 100.0
    while residual(upper) < 0.0:
        upper *= 2.0
    return brentq(residual, 0.0, upper, xtol=1e-10, rtol=1e-12)


class IndependentNumericRootAgreementTests(unittest.TestCase):
    def test_closed_form_matches_independent_numeric_root_across_oat_cases(self):
        for label, (kappa_j, sigma_npm, buckling_n) in STRESS_TEST_CASES.items():
            with self.subTest(label=label):
                closed_form = p_star(kappa_j, sigma_npm, buckling_n)
                numeric = _numeric_p_star_pa(kappa_j, sigma_npm, buckling_n)
                self.assertAlmostEqual(closed_form.p_star_pa, numeric, delta=1e-6)

    def test_zero_pressure_pull_force_matches_f0(self):
        from closed_mitosis_mechanics import f0_zero_pressure

        numeric_f0 = _pull_force_n(KAPPA_J, SIGMA_NPM, 0.0)
        self.assertAlmostEqual(numeric_f0, f0_zero_pressure(KAPPA_J, SIGMA_NPM), places=20)


class QStarEquivalenceTests(unittest.TestCase):
    def test_x_star_based_and_polynomial_forms_agree(self):
        # Relative tolerance: catastrophic cancellation in x*=2*mu-sqrt(4*mu^2-3)
        # at large mu degrades absolute agreement in proportion to q*'s own
        # growing magnitude, not because either formula is wrong.
        for mu in (1.0, 1.0818079234210305, 1.5, 5.0, 100.0):
            x_star = x_star_from_mu(mu)
            q_from_x = (1.0 - x_star * x_star) / x_star**3
            self.assertAlmostEqual(q_star_exact(mu), q_from_x, delta=abs(q_from_x) * 1e-9 + 1e-9)

    def test_q_star_matches_p_star_dot_field(self):
        result = p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N)
        self.assertAlmostEqual(result.q_star, q_star_exact(result.mu), places=10)


class BaselineMuValueTests(unittest.TestCase):
    def test_mu_value(self):
        self.assertAlmostEqual(mu_margin(BUCKLING_N, KAPPA_J, SIGMA_NPM), 1.08180792, places=6)


if __name__ == "__main__":
    unittest.main()
