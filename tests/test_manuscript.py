"""The versioned results/*.csv snapshot agrees with the manuscript at the printed precision."""

from __future__ import annotations

import csv
import unittest
from decimal import Decimal
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

RF = "fixed_fitted_sigma_over_kappa_fb"
IND = "independent_kappa_sigma_fb"
# Manuscript Table 2: P(mu>1) %, median p* Pa, 97.5th pct p* Pa (both | mu>1), P(p*>890 Pa) %.
TABLE_2 = {
    (RF, 0.05): ("97.7", "115", "260", "0.0"),
    (IND, 0.05): ("99.3", "114", "238", "0.0"),
    (RF, 0.10): ("81.6", "146", "458", "0.0"),
    (IND, 0.10): ("85.1", "140", "405", "0.0"),
    (RF, 0.20): ("67.7", "246", "1048", "3.9"),
    (IND, 0.20): ("69.5", "235", "902", "1.9"),
}


def _read(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.is_file():
        raise AssertionError(f"{path} is missing; run the scripts listed in README first")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _rounds_to(value: float, text: str) -> bool:
    if text[0] in "<>":
        return value < float(text[1:]) if text[0] == "<" else value > float(text[1:])
    tolerance = 0.5 * 10.0 ** Decimal(text).as_tuple().exponent
    return abs(value - float(text)) <= tolerance * (1 + 1e-9)


class Table2Tests(unittest.TestCase):
    def test_scenario_csv_matches_table_2(self):
        rows = {(r["scenario"], float(r["uniform_half_width_fraction"])): r for r in _read("robustness_uniform_scenarios.csv")}
        self.assertEqual(set(rows), set(TABLE_2))
        for key, (p_cross, median, q975, p_over) in TABLE_2.items():
            r = rows[key]
            computed = (
                100 * float(r["positive_crossing_fraction"]),
                float(r["p_star_positive_median_Pa"]),
                float(r["p_star_positive_q975_Pa"]),
                100 * (1 - float(r["fraction_p_star_le_890Pa"])),
            )
            for column, value, text in zip(("P(mu>1)", "median", "q975", "P(p*>890)"), computed, (p_cross, median, q975, p_over)):
                with self.subTest(scenario=key, column=column):
                    self.assertTrue(_rounds_to(value, text), f"{value} does not round to {text}")

    def test_seed_and_draws(self):
        for r in _read("robustness_uniform_scenarios.csv"):
            self.assertEqual(int(r["seed"]), 20261101)
            self.assertEqual(int(r["draws"]), 1_000_000)


class ManuscriptNumbersTests(unittest.TestCase):
    def test_every_number_matches_its_printed_text(self):
        rows = _read("manuscript_numbers.csv")
        self.assertEqual(len({r["key"] for r in rows}), len(rows))
        for r in rows:
            with self.subTest(key=r["key"], location=r["location"]):
                self.assertTrue(_rounds_to(float(r["value"]), r["manuscript_text"]),
                                f"{r['value']} vs printed {r['manuscript_text']}")
                self.assertEqual(r["matches_printed"], "True")


if __name__ == "__main__":
    unittest.main()
