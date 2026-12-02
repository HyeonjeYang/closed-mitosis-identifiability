"""Core physics: f0, mu, x*, q*, p*, elasticities, identities, asymptotics."""

from __future__ import annotations

import math
import unittest

from closed_mitosis_mechanics import (
    THRESHOLD_STATUS_BASELINE_SUPERTHRESHOLD,
    THRESHOLD_STATUS_POSITIVE_CROSSING,
    THRESHOLD_STATUS_ZERO_PRESSURE,
    CROSSING_NOT_APPLICABLE,
    CROSSING_NOT_REQUIRED,
    CROSSING_REQUIRED,
    chi_criterion,
    critical_length,
    d2q_star_dmu2,
    dq_star_dmu,
    exact_elasticities,
    f0_zero_pressure,
    is_threshold_compatible,
    mu_margin,
    p_star,
    q_star_exact,
    static_tension_multiplier_elasticities,
    x_star_from_mu,
)
from closed_mitosis_mechanics.theory import log_log_elasticity

# ILLUSTRATIVE_BASELINE: Lim effective whole-NE pair + adopted spindle
# buckling threshold. Not a universal biological measurement.
KAPPA_J = 400.0 * 1.0e-21
SIGMA_NPM = 0.026 * 1.0e-3
BUCKLING_N = 31.0 * 1.0e-12


class F0Tests(unittest.TestCase):
    def test_f0_zero_pressure_value(self):
        self.assertAlmostEqual(f0_zero_pressure(KAPPA_J, SIGMA_NPM) * 1.0e12, 28.6557339, places=6)

    def test_f0_scales_as_sqrt_kappa_sigma(self):
        # d ln(f0)/d ln(kappa) = d ln(f0)/d ln(sigma) = 1/2, exact, any kappa/sigma.
        def elasticity(func, x0, step=1.0e-6):
            return (math.log(func(x0 * math.exp(step))) - math.log(func(x0 * math.exp(-step)))) / (2 * step)

        d_kappa = elasticity(lambda k: f0_zero_pressure(k, SIGMA_NPM), KAPPA_J)
        d_sigma = elasticity(lambda s: f0_zero_pressure(KAPPA_J, s), SIGMA_NPM)
        self.assertAlmostEqual(d_kappa, 0.5, places=6)
        self.assertAlmostEqual(d_sigma, 0.5, places=6)

    def test_rejects_nonpositive_inputs(self):
        with self.assertRaises(ValueError):
            f0_zero_pressure(0.0, SIGMA_NPM)
        with self.assertRaises(ValueError):
            f0_zero_pressure(KAPPA_J, -1.0)


class BaselineScalarTests(unittest.TestCase):
    """ILLUSTRATIVE_BASELINE scalars (docs/PARAMETER_PROVENANCE.md)."""

    def test_mu(self):
        self.assertAlmostEqual(mu_margin(BUCKLING_N, KAPPA_J, SIGMA_NPM), 1.08180792, places=6)

    def test_p_star(self):
        result = p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N)
        self.assertAlmostEqual(result.p_star_pa, 112.958835, places=3)
        self.assertEqual(result.threshold_status, THRESHOLD_STATUS_POSITIVE_CROSSING)
        self.assertEqual(result.confinement_induced_crossing, CROSSING_REQUIRED)

    def test_t_crit_170(self):
        p = p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N).p_star_pa
        self.assertAlmostEqual(p / 170.0, 0.664464, places=5)

    def test_t_crit_600_890(self):
        p = p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N).p_star_pa
        self.assertAlmostEqual(p / 600.0, 0.188265, places=5)
        self.assertAlmostEqual(p / 890.0, 0.126920, places=5)

    def test_exact_elasticities(self):
        mu = mu_margin(BUCKLING_N, KAPPA_J, SIGMA_NPM)
        e = exact_elasticities(mu)
        self.assertAlmostEqual(e["F_b"], 15.10793, places=3)
        self.assertAlmostEqual(e["kappa"], -8.05396, places=3)
        self.assertAlmostEqual(e["sigma"], -6.05396, places=3)

    def test_e_l_from_f_b_equals_a_over_l4(self):
        mu = mu_margin(BUCKLING_N, KAPPA_J, SIGMA_NPM)
        e_fb = exact_elasticities(mu)["F_b"]
        self.assertAlmostEqual(-4.0 * e_fb, -60.4317, places=3)

    def test_critical_length(self):
        a_pn_um4 = 1.94e4
        self.assertAlmostEqual(critical_length(a_pn_um4, KAPPA_J, SIGMA_NPM), 5.100909, places=5)

    def test_static_tension_multiplier(self):
        mu = mu_margin(BUCKLING_N, KAPPA_J, SIGMA_NPM)
        self.assertAlmostEqual(mu * mu, 1.170308, places=5)


class QStarClosedFormTests(unittest.TestCase):
    def test_q_star_zero_at_mu_one(self):
        self.assertAlmostEqual(q_star_exact(1.0), 0.0, places=12)

    def test_q_star_matches_x_star_expression(self):
        # Relative tolerance: at large mu, x*=2*mu-sqrt(4*mu^2-3) subtracts
        # two close large numbers (catastrophic cancellation), so absolute
        # agreement between the two algebraically-equivalent formulas
        # degrades in proportion to q*'s own growing magnitude, not because
        # either formula is wrong.
        for mu in (1.0, 1.08180792, 1.5, 5.0, 50.0):
            x_star = x_star_from_mu(mu)
            q_from_x = (1.0 - x_star * x_star) / x_star**3
            self.assertAlmostEqual(q_star_exact(mu), q_from_x, delta=abs(q_from_x) * 1e-9 + 1e-9)

    def test_q_star_monotonically_increasing_for_mu_above_one(self):
        mus = [1.0 + 0.05 * i for i in range(1, 60)]
        values = [q_star_exact(m) for m in mus]
        self.assertTrue(all(b > a for a, b in zip(values, values[1:])))

    def test_q_star_raises_below_one(self):
        with self.assertRaises(ValueError):
            q_star_exact(0.9)

    def test_dq_star_dmu_matches_finite_difference(self):
        for mu in (1.5, 3.0, 10.0):
            step = 1.0e-6
            fd = (q_star_exact(mu + step) - q_star_exact(mu - step)) / (2 * step)
            self.assertAlmostEqual(dq_star_dmu(mu), fd, places=4)

    def test_d2q_star_dmu2_matches_finite_difference(self):
        for mu in (1.5, 3.0, 10.0):
            step = 1.0e-4
            fd = (q_star_exact(mu + step) - 2 * q_star_exact(mu) + q_star_exact(mu - step)) / (step**2)
            self.assertAlmostEqual(d2q_star_dmu2(mu), fd, delta=abs(fd) * 1.0e-3 + 1.0e-6)

    def test_dq_star_and_d2q_star_positive_for_mu_above_one(self):
        for mu in (1.01, 1.1, 2.0, 10.0, 100.0):
            self.assertGreater(dq_star_dmu(mu), 0.0)
            self.assertGreater(d2q_star_dmu2(mu), 0.0)


class ElasticityIdentityTests(unittest.TestCase):
    """Exact algebraic identities, independent of the specific baseline mu."""

    def test_sum_identity(self):
        for mu in (1.001, 1.08180792, 1.5, 3.0, 20.0):
            e = exact_elasticities(mu)
            self.assertAlmostEqual(e["F_b"] + e["kappa"] + e["sigma"], 1.0, places=9)

    def test_difference_identity(self):
        for mu in (1.001, 1.08180792, 1.5, 3.0, 20.0):
            e = exact_elasticities(mu)
            self.assertAlmostEqual(e["kappa"] - e["sigma"], -2.0, places=9)

    def test_exact_elasticities_match_central_differences_of_p_star(self):
        for fb_scale in (1.0, 1.5, 3.0):
            fb = BUCKLING_N * fb_scale
            exact = exact_elasticities(mu_margin(fb, KAPPA_J, SIGMA_NPM))
            numeric = {
                "F_b": log_log_elasticity(lambda x: p_star(KAPPA_J, SIGMA_NPM, x).p_star_pa, fb),
                "kappa": log_log_elasticity(lambda x: p_star(x, SIGMA_NPM, fb).p_star_pa, KAPPA_J),
                "sigma": log_log_elasticity(lambda x: p_star(KAPPA_J, x, fb).p_star_pa, SIGMA_NPM),
            }
            for name, value in numeric.items():
                with self.subTest(fb_scale=fb_scale, parameter=name):
                    self.assertAlmostEqual(exact[name], value, delta=1e-5 * abs(value))

    def test_elasticities_undefined_at_or_below_mu_one(self):
        with self.assertRaises(ValueError):
            exact_elasticities(1.0)
        with self.assertRaises(ValueError):
            exact_elasticities(0.9)


class StaticTensionMultiplierTests(unittest.TestCase):
    def test_exact_elasticities(self):
        e = static_tension_multiplier_elasticities()
        self.assertEqual(e["kappa"], -1.0)
        self.assertEqual(e["sigma"], -1.0)
        self.assertEqual(e["F_b"], 2.0)


class AsymptoticTests(unittest.TestCase):
    def test_near_threshold_mu_equals_one_plus_eps(self):
        for eps in (1.0e-2, 1.0e-3, 1.0e-4):
            mu = 1.0 + eps
            approx = 4.0 * eps + 8.0 * eps**2
            self.assertLess(abs(q_star_exact(mu) - approx) / q_star_exact(mu), 10.0 * eps)

    def test_near_threshold_error_shrinks_as_eps_shrinks(self):
        errors = []
        for eps in (1.0e-2, 1.0e-3, 1.0e-4):
            mu = 1.0 + eps
            approx = 4.0 * eps + 8.0 * eps**2
            errors.append(abs(q_star_exact(mu) - approx) / q_star_exact(mu))
        self.assertTrue(all(b < a for a, b in zip(errors, errors[1:])))

    def test_near_threshold_p_star_linear_form(self):
        f0_n = f0_zero_pressure(KAPPA_J, SIGMA_NPM)
        for delta_n in (1.0e-14, 1.0e-15, 1.0e-16):
            buckling_n = f0_n + delta_n
            result = p_star(KAPPA_J, SIGMA_NPM, buckling_n)
            approx_pa = (2.0 * SIGMA_NPM / (math.pi * KAPPA_J)) * (buckling_n - f0_n)
            if result.p_star_pa > 0:
                self.assertLess(abs(result.p_star_pa - approx_pa) / result.p_star_pa, 0.5)

    def test_near_one_remainder_is_fourth_order(self):
        # Eq. 18: q* - 4e - 8e^2 = 8e^4 + O(e^5), so no e^3 term.
        for eps in (3e-2, 1e-2, 3e-3, 1e-3):
            remainder = (q_star_exact(1.0 + eps) - 4.0 * eps - 8.0 * eps**2) / eps**4
            self.assertAlmostEqual(remainder, 8.0, delta=40.0 * eps)

    def test_large_mu_remainder_is_third_order(self):
        # Eq. 19: remainder = mu^-3/32 + O(mu^-5).
        for mu in (5.0, 10.0, 20.0, 40.0):
            approx = (64.0 / 27.0) * mu**3 - (8.0 / 3.0) * mu + 1.0 / (4.0 * mu)
            self.assertAlmostEqual((q_star_exact(mu) - approx) * mu**3, 1.0 / 32.0, delta=2e-3)

    def test_large_mu_asymptotic_series(self):
        for mu in (10.0, 100.0, 1000.0, 10000.0):
            approx = (64.0 / 27.0) * mu**3 - (8.0 / 3.0) * mu + 1.0 / (4.0 * mu)
            self.assertLess(abs(q_star_exact(mu) - approx) / q_star_exact(mu), 1.0e-6)


class UniversalCriterionTests(unittest.TestCase):
    """chi = T*p_confine*sqrt(kappa/(2*sigma^3)) >= q_star(mu)."""

    def test_chi_equals_q_star_at_p_confine_equals_p_star(self):
        mu = mu_margin(BUCKLING_N, KAPPA_J, SIGMA_NPM)
        result = p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N)
        chi = chi_criterion(1.0, result.p_star_pa, KAPPA_J, SIGMA_NPM)
        self.assertAlmostEqual(chi, q_star_exact(mu), places=6)

    def test_is_threshold_compatible_matches_p_star_comparison(self):
        mu = mu_margin(BUCKLING_N, KAPPA_J, SIGMA_NPM)
        p_star_pa = p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N).p_star_pa
        for p_confine_pa in (50.0, 112.958835, 170.0, 600.0, 890.0):
            chi = chi_criterion(1.0, p_confine_pa, KAPPA_J, SIGMA_NPM)
            expected = p_confine_pa >= p_star_pa
            self.assertEqual(is_threshold_compatible(chi, mu), expected)

    def test_mu_less_equal_one_always_compatible(self):
        for mu in (0.5, 0.9, 1.0):
            self.assertTrue(is_threshold_compatible(0.0, mu))
            self.assertTrue(is_threshold_compatible(1.0, mu))


if __name__ == "__main__":
    unittest.main()
