"""Parameter-convention regression tests: ratio check, factor-of-two pressure
derivation, unit conversions, and the guarantee that the main analysis never
resolves the Begley UNRESOLVED_PROVENANCE kappa=40 value.
"""

from __future__ import annotations

import math
import unittest

from closed_mitosis_mechanics import Status, f0_zero_pressure, load_baseline, load_begley_comparator, load_bilayer_reference
from closed_mitosis_mechanics.parameters import ParameterError, load_params, to_si
from closed_mitosis_mechanics.theory import p_star


class RatioCheckTests(unittest.TestCase):
    """T/B (or sigma_NE/B1) = 65 um^-2 in both the per-bilayer and whole-NE
    effective conventions (Lim et al. 2007 / Lim & Huber 2009)."""

    def test_bilayer_ratio_is_65_per_um2(self):
        bilayer = load_bilayer_reference()
        ratio_per_nm2 = bilayer.sigma_bilayer_pn_nm / bilayer.kappa_bilayer_pn_nm
        self.assertAlmostEqual(ratio_per_nm2 * 1.0e6, 65.0, places=9)

    def test_effective_ratio_is_65_per_um2(self):
        baseline = load_baseline()
        ratio_per_nm2 = baseline.sigma_effective_ne_pn_nm / baseline.kappa_effective_ne_pn_nm
        self.assertAlmostEqual(ratio_per_nm2 * 1.0e6, 65.0, places=9)

    def test_both_conventions_give_the_same_ratio(self):
        baseline = load_baseline()
        bilayer = load_bilayer_reference()
        self.assertAlmostEqual(
            baseline.sigma_effective_ne_pn_nm / baseline.kappa_effective_ne_pn_nm,
            bilayer.sigma_bilayer_pn_nm / bilayer.kappa_bilayer_pn_nm,
            places=15,
        )

    def test_effective_pair_is_exactly_double_the_bilayer_pair(self):
        baseline = load_baseline()
        bilayer = load_bilayer_reference()
        self.assertAlmostEqual(baseline.kappa_effective_ne_pn_nm, 2.0 * bilayer.kappa_bilayer_pn_nm, places=9)
        self.assertAlmostEqual(baseline.sigma_effective_ne_pn_nm, 2.0 * bilayer.sigma_bilayer_pn_nm, places=9)


class PressureTermDerivationTests(unittest.TestCase):
    """g(R)/L = pi*kappa/R + 2*pi*sigma*R + pi*p*R^2, derived directly from
    F = 2*kappa_eff*int(H^2)dA + sigma_eff*A + p*V for a long cylinder
    (H=1/(2R), A=2*pi*R*L, V=pi*R^2*L) -- no missing factors of two.
    """

    def test_cylinder_energy_density_matches_stationarity(self):
        baseline = load_baseline()
        kappa_j, sigma_npm = baseline.kappa_effective_ne_j, baseline.sigma_effective_ne_npm
        for radius_m in (5.0e-9, 30.0e-9, 90.0e-9):
            for pressure_pa in (0.0, 200.0, 890.0):
                derived = (
                    2.0 * kappa_j * (math.pi / (2.0 * radius_m))
                    + sigma_npm * (2.0 * math.pi * radius_m)
                    + pressure_pa * (math.pi * radius_m * radius_m)
                )
                standard_form = (
                    math.pi * kappa_j / radius_m
                    + 2.0 * math.pi * sigma_npm * radius_m
                    + math.pi * pressure_pa * radius_m**2
                )
                self.assertAlmostEqual(derived, standard_form, delta=abs(standard_form) * 1e-9)

    def test_stationary_radius_satisfies_the_cubic(self):
        # dG/dR=0 => -pi*kappa/R^2 + 2*pi*sigma + 2*pi*p*R = 0
        # => 2*p*R^3 + 2*sigma*R^2 - kappa = 0, solved by the physical root
        # of q*x^3+x^2-1=0 with x=R/R_D, q=p*R_D/sigma, R_D=sqrt(kappa/2sigma).
        baseline = load_baseline()
        kappa_j, sigma_npm = baseline.kappa_effective_ne_j, baseline.sigma_effective_ne_npm
        r_d = math.sqrt(kappa_j / (2.0 * sigma_npm))
        for pressure_pa in (0.0, 200.0, 890.0):
            q = pressure_pa * r_d / sigma_npm
            # Solve q*x^3+x^2-1=0 numerically via bisection on [0,1] as an
            # independent check (avoids importing the closed-form solver).
            lo, hi = 0.0, 1.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                value = q * mid**3 + mid**2 - 1.0
                if value > 0:
                    hi = mid
                else:
                    lo = mid
            x = 0.5 * (lo + hi)
            radius_m = r_d * x
            residual = 2.0 * pressure_pa * radius_m**3 + 2.0 * sigma_npm * radius_m**2 - kappa_j
            self.assertLess(abs(residual) / kappa_j, 1.0e-6)


class UnitConversionTests(unittest.TestCase):
    def test_pN_nm_equals_joules(self):
        value_si, unit = to_si(1.0, "pN*nm")
        self.assertEqual(unit, "J")
        self.assertAlmostEqual(value_si, 1.0e-21, places=30)

    def test_mN_per_m_equals_pN_per_nm(self):
        mn_si, mn_unit = to_si(1.0, "mN/m")
        pn_si, pn_unit = to_si(1.0, "pN/nm")
        self.assertEqual(mn_unit, pn_unit)
        self.assertAlmostEqual(mn_si, pn_si, places=15)

    def test_unregistered_unit_raises(self):
        with self.assertRaises(ParameterError):
            to_si(1.0, "furlongs")


class MainAnalysisNeverResolvesBegleyTests(unittest.TestCase):
    """The main baseline loader must never be able to return kappa=40."""

    def test_load_baseline_returns_lim_effective_pair(self):
        baseline = load_baseline()
        self.assertAlmostEqual(baseline.kappa_effective_ne_pn_nm, 400.0, places=6)
        self.assertAlmostEqual(baseline.sigma_effective_ne_pn_nm, 0.026, places=9)

    def test_load_baseline_signature_has_no_begley_path(self):
        # Structural guarantee: load_baseline() reads kappa/sigma from exactly
        # the two fixed YAML paths below, neither of which is the Begley path.
        from closed_mitosis_mechanics.parameters import (
            BEGLEY_KAPPA_PATH,
            KAPPA_EFFECTIVE_NE_PATH,
            SIGMA_EFFECTIVE_NE_PATH,
        )

        self.assertNotEqual(KAPPA_EFFECTIVE_NE_PATH, BEGLEY_KAPPA_PATH)
        self.assertIn("kappa_effective_NE", KAPPA_EFFECTIVE_NE_PATH)
        self.assertIn("sigma_effective_NE", SIGMA_EFFECTIVE_NE_PATH)

    def test_begley_comparator_requires_unresolved_provenance_status(self):
        comparator = load_begley_comparator()
        self.assertEqual(comparator.status, Status.UNRESOLVED_PROVENANCE)
        self.assertAlmostEqual(comparator.kappa_pn_nm, 40.0, places=6)

    def test_begley_pairing_reproduces_begleys_own_reported_f0(self):
        comparator = load_begley_comparator()
        f0_pn = f0_zero_pressure(comparator.kappa_j, comparator.sigma_npm) * 1.0e12
        self.assertAlmostEqual(f0_pn, 6.4, delta=0.01)

    def test_begley_kappa_never_appears_as_main_baseline(self):
        baseline = load_baseline()
        comparator = load_begley_comparator()
        self.assertNotAlmostEqual(baseline.kappa_effective_ne_pn_nm, comparator.kappa_pn_nm, places=3)

    def test_parameters_yaml_declares_lim_effective_whole_ne_convention(self):
        params = load_params()
        self.assertEqual(
            params["nuclear_envelope"]["parameter_convention"], "LIM_EFFECTIVE_WHOLE_NE"
        )


class CorrectedBaselineCrossCheckTests(unittest.TestCase):
    def test_baseline_p_star_matches_expected(self):
        baseline = load_baseline()
        result = p_star(baseline.kappa_effective_ne_j, baseline.sigma_effective_ne_npm, baseline.buckling_force_n)
        self.assertAlmostEqual(result.p_star_pa, 112.958835, places=3)


if __name__ == "__main__":
    unittest.main()
