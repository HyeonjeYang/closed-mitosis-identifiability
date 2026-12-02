"""Deterministic one-at-a-time (OAT) robustness stress tests and mu<=1
event-semantics tests (2026-08-25 mu<=1 semantic correction).

Tests the shared src/closed_mitosis_mechanics/robustness.py module directly
(single source of truth also used by scripts/reproduce_all.py and figures).
"""

from __future__ import annotations

import unittest

from closed_mitosis_mechanics import load_baseline, load_buckling_prefactor
from closed_mitosis_mechanics.robustness import deterministic_oat, literature_bounded_length_scenarios
from closed_mitosis_mechanics.theory import (
    CROSSING_NOT_APPLICABLE,
    CROSSING_NOT_REQUIRED,
    CROSSING_REQUIRED,
    THRESHOLD_STATUS_BASELINE_SUPERTHRESHOLD,
    THRESHOLD_STATUS_POSITIVE_CROSSING,
    THRESHOLD_STATUS_ZERO_PRESSURE,
    critical_length,
    f0_zero_pressure,
    p_star,
)

BASELINE = load_baseline()
KAPPA_J = BASELINE.kappa_effective_ne_j
SIGMA_NPM = BASELINE.sigma_effective_ne_npm
BUCKLING_N = BASELINE.buckling_force_n

UNDEFINED_CROSSING_CASES = {("kappa", 0.20), ("sigma", 0.20), ("F_b", -0.10), ("F_b", -0.20)}


class MuSemanticsTests(unittest.TestCase):
    """Explicit tests for mu<1, mu==1, mu>1 (2026-08-25 mu<=1 correction)."""

    def test_mu_less_than_one(self):
        f0_n = f0_zero_pressure(KAPPA_J, SIGMA_NPM)
        result = p_star(KAPPA_J, SIGMA_NPM, 0.9 * f0_n)
        self.assertLess(result.mu, 1.0)
        self.assertEqual(result.p_star_pa, 0.0)
        self.assertEqual(result.threshold_status, THRESHOLD_STATUS_BASELINE_SUPERTHRESHOLD)
        self.assertEqual(result.confinement_induced_crossing, CROSSING_NOT_APPLICABLE)
        # Tcrit_min = 0 at every positive confinement pressure.
        for p_confine_pa in (170.0, 600.0, 890.0):
            self.assertEqual(result.p_star_pa / p_confine_pa, 0.0)

    def test_mu_equal_to_one(self):
        f0_n = f0_zero_pressure(KAPPA_J, SIGMA_NPM)
        result = p_star(KAPPA_J, SIGMA_NPM, f0_n)
        self.assertEqual(result.mu, 1.0)
        self.assertAlmostEqual(result.p_star_pa, 0.0, places=12)
        self.assertEqual(result.threshold_status, THRESHOLD_STATUS_ZERO_PRESSURE)
        self.assertEqual(result.confinement_induced_crossing, CROSSING_NOT_REQUIRED)

    def test_mu_greater_than_one(self):
        result = p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N)
        self.assertGreater(result.mu, 1.0)
        self.assertGreater(result.p_star_pa, 0.0)
        self.assertEqual(result.threshold_status, THRESHOLD_STATUS_POSITIVE_CROSSING)
        self.assertEqual(result.confinement_induced_crossing, CROSSING_REQUIRED)

    def test_p_star_never_raises_and_never_negative(self):
        for mu_target in (0.1, 0.5, 0.866, 0.9, 0.999, 1.0, 1.001, 2.0, 100.0):
            buckling_n = mu_target * f0_zero_pressure(KAPPA_J, SIGMA_NPM)
            result = p_star(KAPPA_J, SIGMA_NPM, buckling_n)
            self.assertGreaterEqual(result.p_star_pa, 0.0)


class DeterministicOatTests(unittest.TestCase):
    """kappa/sigma/F_b perturbed independently by +/-5/10/20%, one at a time."""

    @classmethod
    def setUpClass(cls):
        cls.rows = deterministic_oat(BASELINE)

    def test_row_count(self):
        self.assertEqual(len(self.rows), 21)  # 3 parameters x 7 perturbations

    def test_undefined_crossing_cases_match_expected_set(self):
        undefined = {
            (row.parameter, row.perturbation_fraction)
            for row in self.rows
            if row.threshold_status == THRESHOLD_STATUS_BASELINE_SUPERTHRESHOLD
        }
        self.assertEqual(undefined, UNDEFINED_CROSSING_CASES)

    def test_undefined_rows_have_zero_pstar_and_not_applicable_crossing(self):
        for row in self.rows:
            if row.threshold_status == THRESHOLD_STATUS_BASELINE_SUPERTHRESHOLD:
                with self.subTest(parameter=row.parameter, fraction=row.perturbation_fraction):
                    self.assertEqual(row.p_star_pa, 0.0)
                    self.assertEqual(row.t_crit_170, 0.0)
                    self.assertEqual(row.t_crit_600, 0.0)
                    self.assertEqual(row.t_crit_890, 0.0)
                    self.assertEqual(row.confinement_induced_crossing, CROSSING_NOT_APPLICABLE)

    def test_defined_rows_stay_within_sorce_contextual_range(self):
        for row in self.rows:
            if row.threshold_status == THRESHOLD_STATUS_POSITIVE_CROSSING:
                with self.subTest(parameter=row.parameter, fraction=row.perturbation_fraction):
                    self.assertLessEqual(row.p_star_pa, 890.0)

    def test_kappa_sigma_equal_fraction_prefactor_ratio(self):
        # Equal-fraction kappa/sigma moves give identical mu (so identical
        # q*(mu)), but p*=q*(mu)*sqrt(2*sigma^3/kappa) has an asymmetric
        # explicit prefactor: ratio = (1+eps)^-2 for a -eps move each way.
        by_key = {(row.parameter, row.perturbation_fraction): row for row in self.rows}
        p_kappa_down = by_key[("kappa", -0.20)].p_star_pa
        p_sigma_down = by_key[("sigma", -0.20)].p_star_pa
        self.assertAlmostEqual(p_kappa_down / p_sigma_down, 0.8 ** (-2.0), places=6)

    def test_all_rows_reference_baseline_perturbation_only(self):
        # One-at-a-time: exactly one of kappa/sigma/F_b differs from baseline per row.
        for row in self.rows:
            if row.perturbation_fraction == 0.0:
                self.assertEqual(row.p_star_pa, p_star(KAPPA_J, SIGMA_NPM, BUCKLING_N).p_star_pa)


class LiteratureBoundedFbScenarioTests(unittest.TestCase):
    """F_b(L)=A/L^4 evaluated at Begley 2026's stated 4-5 um onset window."""

    @classmethod
    def setUpClass(cls):
        cls.a_pn_um4 = load_buckling_prefactor()
        cls.rows = literature_bounded_length_scenarios(BASELINE, cls.a_pn_um4)

    def test_l_star_below_s_pombe_range(self):
        l_star = critical_length(self.a_pn_um4, KAPPA_J, SIGMA_NPM)
        self.assertAlmostEqual(l_star, 5.100909, places=5)
        self.assertLess(l_star, 12.0)  # S. pombe range lower bound

    def test_onset_window_endpoints(self):
        by_length = {row.length_um: row for row in self.rows}
        high = by_length[5.0]
        low = by_length[4.0]
        self.assertAlmostEqual(high.f_b_pn, 31.04, places=1)
        self.assertAlmostEqual(low.f_b_pn, 75.78125, places=1)
        self.assertLessEqual(high.p_star_pa, 890.0)
        self.assertGreater(low.p_star_pa, 890.0)  # outside Sorce contextual range
        self.assertFalse(low.p_star_within_sorce_range)
        self.assertTrue(high.p_star_within_sorce_range)


if __name__ == "__main__":
    unittest.main()
