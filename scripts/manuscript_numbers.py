#!/usr/bin/env python3
"""Every number quoted in the manuscript, recomputed -> results/manuscript_numbers.csv.

One row per printed number: computed value (in the printed unit), the text as
printed, where it appears, the generating function, and whether the value
matches the text at the printed precision. Run after export_results.py,
statistical_robustness.py, and convention_comparison.py (Tables 1-2 are read
from their CSVs).
"""

from __future__ import annotations

import csv
import math
import sys
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from closed_mitosis_mechanics import (  # noqa: E402
    load_baseline,
    load_begley_comparator,
    load_bilayer_reference,
    load_buckling_onset_window_um,
    load_buckling_prefactor,
    load_confinement_range_pa,
)
from closed_mitosis_mechanics.robustness import deterministic_oat  # noqa: E402
from closed_mitosis_mechanics.theory import (  # noqa: E402
    THRESHOLD_STATUS_POSITIVE_CROSSING,
    critical_length,
    exact_elasticities,
    f0_zero_pressure,
    p_star,
)

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "manuscript_numbers.csv"
SCENARIO_LABELS = {"fixed_fitted_sigma_over_kappa_fb": "RF", "independent_kappa_sigma_fb": "Ind"}
# sd(ln mu) per unit uniform half-width (Sec. 3.8): delta/sqrt(2) independent, delta*sqrt(2/3) ratio fixed.
SD_PER_DELTA = {"Ind": 1.0 / math.sqrt(2.0), "RF": math.sqrt(2.0 / 3.0)}


def matches_printed(value: float, text: str) -> bool:
    """True if value rounds to text ('<x'/'>x' are strict bounds)."""
    if text[0] in "<>":
        bound = float(text[1:])
        return value < bound if text[0] == "<" else value > bound
    tolerance = 0.5 * 10.0 ** Decimal(text).as_tuple().exponent
    return abs(value - float(text)) <= tolerance * (1 + 1e-9)


def _read_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.is_file():
        raise SystemExit(f"{path.relative_to(ROOT)} not found; run the scripts listed in README first.")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def add(key: str, quantity: str, value: float, unit: str, text: str, location: str, source: str) -> None:
        rows.append({
            "key": key,
            "quantity": quantity,
            "value": value,
            "unit": unit,
            "manuscript_text": text,
            "location": location,
            "generated_by": source,
            "matches_printed": matches_printed(value, text),
        })

    b = load_baseline()
    bl = load_bilayer_reference()
    bg = load_begley_comparator()
    a_pn_um4 = load_buckling_prefactor()
    l_low, l_high = load_buckling_onset_window_um()
    p_low, p_high = load_confinement_range_pa()
    kappa, sigma, fb = b.kappa_effective_ne_j, b.sigma_effective_ne_npm, b.buckling_force_n

    # Inputs (data/parameters.yaml)
    yaml_src = "data/parameters.yaml"
    ratio_um2 = sigma / kappa * 1e-12
    add("input.kappa_eff", "kappa_eff (whole NE)", b.kappa_effective_ne_pn_nm, "pN nm", "400", "Eq. 20; Table 1", yaml_src)
    add("input.sigma_eff", "sigma_eff (whole NE)", b.sigma_effective_ne_pn_nm, "pN/nm", "0.026", "Eq. 20; Table 1", yaml_src)
    add("input.B", "adopted bending modulus B", kappa, "J", "4.00e-19", "Sec. 3.4", yaml_src)
    add("input.kappa_bilayer", "B1 (per bilayer)", bl.kappa_bilayer_pn_nm, "pN nm", "200", "Sec. 3.4; Table 1", yaml_src)
    add("input.sigma_bilayer", "sigma_NE (per bilayer)", bl.sigma_bilayer_pn_nm, "pN/nm", "0.013", "Sec. 3.4; Table 1", yaml_src)
    add("input.ratio", "fitted sigma_eff/kappa_eff", ratio_um2, "um^-2", "65", "Sec. 3.4; Sec. 3.5", yaml_src)
    add("input.F_b", "F_b (baseline)", b.buckling_force_pn, "pN", "31", "Secs. 3.4-3.5; Figs. 2-4 captions", yaml_src)
    add("input.F_b_table", "F_b (baseline)", b.buckling_force_pn, "pN", "31.0", "Table 1, rows 1-3", yaml_src)
    add("input.begley_kappa", "kappa (Begley Table 1)", bg.kappa_pn_nm, "pN nm", "40", "Sec. 3.5; Table 1", yaml_src)
    add("input.begley_sigma", "sigma (Begley Table 1)", bg.sigma_pn_nm, "pN/nm", "0.013", "Sec. 3.5; Table 1", yaml_src)
    add("input.A", "buckling prefactor A", a_pn_um4, "pN um^4", "1.94e4", "Sec. 3.5", yaml_src)
    add("input.L_high", "F_b evaluation length (window high end)", l_high, "um", "5", "Sec. 3.5", yaml_src)
    add("input.L_low", "F_b evaluation length (window low end)", l_low, "um", "4", "Sec. 3.5; Table 1", yaml_src)
    add("input.p_low", "context pressure (low)", p_low, "Pa", "170", "Sec. 3.6; Fig. 4 caption", yaml_src)
    add("input.p_high", "context pressure (high)", p_high, "Pa", "890", "Secs. 3.5-3.8; Tables 1-2; Fig. 4 caption", yaml_src)

    # Baseline (Eqs. 21-22) and identities (Eq. 17)
    base = p_star(kappa, sigma, fb)
    mu0 = base.mu
    f0_pn = f0_zero_pressure(kappa, sigma) * 1e12
    e = exact_elasticities(mu0)
    add("baseline.f0", "f0", f0_pn, "pN", "28.656", "Eq. 21", "theory.f0_zero_pressure")
    add("baseline.f0_2dp", "f0", f0_pn, "pN", "28.66", "Fig. 3 caption", "theory.f0_zero_pressure")
    add("baseline.mu", "mu", mu0, "dimensionless", "1.0818", "Eq. 21", "theory.p_star")
    add("baseline.mu_3dp", "mu", mu0, "dimensionless", "1.082", "Abstract; Figs. 2-3 captions", "theory.p_star")
    add("baseline.mu_2dp", "mu", mu0, "dimensionless", "1.08", "Abstract; Sec. 3.5; Table 1", "theory.p_star")
    add("baseline.p_star", "p*", base.p_star_pa, "Pa", "112.96", "Eq. 21; Fig. S1 caption", "theory.p_star")
    add("baseline.p_star_0dp", "p*", base.p_star_pa, "Pa", "113",
        "Abstract; Secs. 3.4-3.5; Fig. 3 caption; Table 1; Sec. 4", "theory.p_star")
    add("baseline.E_Fb", "E_Fb", e["F_b"], "dimensionless", "15.11", "Eq. 22; Fig. 3 caption", "theory.exact_elasticities")
    add("baseline.E_Fb_1dp", "E_Fb", e["F_b"], "dimensionless", "15.1", "Abstract; Sec. 4", "theory.exact_elasticities")
    add("baseline.E_kappa", "E_kappa", e["kappa"], "dimensionless", "-8.05", "Eq. 22; Fig. 3 caption", "theory.exact_elasticities")
    add("baseline.E_sigma", "E_sigma", e["sigma"], "dimensionless", "-6.05", "Eq. 22; Fig. 3 caption", "theory.exact_elasticities")
    add("identity.sum", "E_Fb + E_kappa + E_sigma", e["F_b"] + e["kappa"] + e["sigma"], "dimensionless", "1", "Eq. 17",
        "theory.exact_elasticities")
    add("identity.diff", "E_kappa - E_sigma", e["kappa"] - e["sigma"], "dimensionless", "-2", "Eq. 17",
        "theory.exact_elasticities")

    # Calibration margins (mu ~ 1/kappa at fixed ratio; mu ~ (kappa*sigma)^-1/2 otherwise)
    add("margin.kappa_at_mu1", "kappa_eff at mu=1, fitted ratio fixed", b.kappa_effective_ne_pn_nm * mu0, "pN nm", "433",
        "Sec. 3.5", "theory.p_star (mu scaling)")
    add("margin.kappa_at_mu1_pct", "kappa_eff increase to mu=1, fitted ratio fixed", 100 * (mu0 - 1), "%", "8.2",
        "Sec. 3.5", "theory.p_star (mu scaling)")
    add("margin.single_param_pct", "kappa or sigma alone increase to mu=1", 100 * (mu0**2 - 1), "%", "17",
        "Secs. 3.4-3.5", "theory.p_star (mu scaling)")

    # Transmission (Sec. 3.6, Table 1)
    add("tcrit.low", "T_crit at low context pressure", base.p_star_pa / p_low, "dimensionless", "0.664", "Sec. 3.6",
        "theory.p_star / parameters.load_confinement_range_pa")
    add("tcrit.high", "T_crit at high context pressure", base.p_star_pa / p_high, "dimensionless", "0.127", "Sec. 3.6",
        "theory.p_star / parameters.load_confinement_range_pa")
    add("tcrit.high_2dp", "T_crit at high context pressure", base.p_star_pa / p_high, "dimensionless", "0.13", "Table 1",
        "theory.p_star / parameters.load_confinement_range_pa")

    # Table 1 and Sec. 3.5 (convention_comparison.py)
    table1 = {r["case"]: r for r in _read_csv("convention_comparison.csv")}
    lim = table1["Lim whole-NE (main)"]
    bil = table1["Per-bilayer reading (convention check)"]
    beg = table1["Begley Table 1 (unresolved provenance)"]
    low = table1[f"Lim whole-NE, F_b(L={l_low:g} um)"]
    cc = "convention_comparison.py"

    def v(row: dict[str, str], col: str) -> float:
        return float(row[col])

    add("bilayer.mu", "mu (per-bilayer reading)", v(bil, "mu"), "dimensionless", "2.16", "Sec. 3.5; Table 1", cc)
    add("bilayer.mu_ratio", "mu ratio, per-bilayer / whole-NE", v(bil, "mu") / v(lim, "mu"), "dimensionless", "2",
        "Sec. 3.5; Sec. 4", cc)
    add("bilayer.p_star_kPa", "p* (per-bilayer reading)", v(bil, "p_star_Pa") / 1e3, "kPa", "2.72", "Sec. 3.5", cc)
    add("bilayer.p_star", "p* (per-bilayer reading)", v(bil, "p_star_Pa"), "Pa", "2721", "Table 1", cc)
    add("bilayer.Tcrit", "T_crit(890 Pa) (per-bilayer reading)", v(bil, "Tcrit_890Pa"), "dimensionless", "3.06", "Table 1", cc)
    add("begley.f0", "f0 (Begley pair)", v(beg, "f0_pN"), "pN", "6.4", "Sec. 3.5", cc)
    add("begley.mu", "mu (Begley pair)", v(beg, "mu"), "dimensionless", "4.84", "Abstract; Sec. 3.5; Table 1; Sec. 4", cc)
    add("begley.p_star_kPa", "p* (Begley pair)", v(beg, "p_star_Pa") / 1e3, "kPa", "85", "Abstract; Sec. 3.5", cc)
    add("begley.p_star", "p* (Begley pair)", v(beg, "p_star_Pa"), "Pa", "84705", "Table 1", cc)
    add("begley.E_Fb", "E_Fb (Begley pair)", v(beg, "E_Fb"), "dimensionless", "3.1", "Sec. 3.5", cc)
    add("begley.ratio", "sigma/kappa (Begley pair)", v(beg, "sigma_over_kappa_um^-2"), "um^-2", "325", "Sec. 3.5", cc)
    add("begley.ratio_over_lim", "Begley ratio / Lim ratio",
        v(beg, "sigma_over_kappa_um^-2") / v(lim, "sigma_over_kappa_um^-2"), "dimensionless", "5", "Sec. 3.5", cc)
    add("begley.Tcrit", "T_crit(890 Pa) (Begley pair)", v(beg, "Tcrit_890Pa"), "dimensionless", "95.2", "Table 1", cc)
    add("length.L_star", "L* where F_b(L)=f0", critical_length(a_pn_um4, kappa, sigma), "um", "5.10", "Sec. 3.5",
        "theory.critical_length")
    add("length.dlnp_dlnL", "d ln p*/d ln L = -4 E_Fb", -4 * e["F_b"], "dimensionless", "-60", "Sec. 3.5",
        "theory.exact_elasticities")
    add("length.F_b_low", "F_b(L=4 um)", v(low, "F_b_pN"), "pN", "75.8", "Sec. 3.5; Table 1", cc)
    add("length.mu_low", "mu at L=4 um", v(low, "mu"), "dimensionless", "2.64", "Sec. 3.5; Table 1; Sec. 4", cc)
    add("length.p_star_low_kPa", "p* at L=4 um", v(low, "p_star_Pa") / 1e3, "kPa", "10.9", "Sec. 3.5", cc)
    add("length.p_star_low", "p* at L=4 um", v(low, "p_star_Pa"), "Pa", "10934", "Table 1", cc)
    add("length.Tcrit_low", "T_crit(890 Pa) at L=4 um", v(low, "Tcrit_890Pa"), "dimensionless", "12.3", "Table 1", cc)
    add("regime.p_star_span", "p* ratio, Begley / baseline", v(beg, "p_star_Pa") / v(lim, "p_star_Pa"), "dimensionless",
        "750", "Sec. 3.5", cc)
    others = [v(r, "E_Fb") for r in (bil, beg, low)]
    add("regime.E_Fb_min", "E_Fb away from mu=1 (min over Table 1)", min(others), "dimensionless", "3", "Sec. 3.5", cc)
    add("regime.E_Fb_max", "E_Fb away from mu=1 (max over Table 1)", max(others), "dimensionless", "4", "Sec. 3.5", cc)

    # Deterministic OAT (Sec. 3.7)
    oat = deterministic_oat(b)
    positive = [r.p_star_pa for r in oat if r.threshold_status == THRESHOLD_STATUS_POSITIVE_CROSSING]
    add("oat.rows", "OAT rows", len(oat), "count", "21", "Sec. 3.7", "robustness.deterministic_oat")
    add("oat.mu_le_1", "OAT rows with mu<=1", len(oat) - len(positive), "count", "4", "Sec. 3.7",
        "robustness.deterministic_oat")
    add("oat.max_p_star", "max OAT p* (F_b +20%)", max(positive), "Pa", "573", "Sec. 3.7", "robustness.deterministic_oat")
    add("oat.max_p_star_bound", "max OAT p*", max(positive), "Pa", f"<{p_high:g}", "Sec. 3.7",
        "robustness.deterministic_oat")

    # Scenario propagation (Sec. 3.8, Table 2)
    sr = "statistical_robustness.py"
    scen = {(SCENARIO_LABELS[r["scenario"]], float(r["uniform_half_width_fraction"])): r
            for r in _read_csv("robustness_uniform_scenarios.csv")}
    draws = {int(r["draws"]) for r in scen.values()}
    seeds = {int(r["seed"]) for r in scen.values()}
    add("scenario.draws", "draws per scenario", min(draws), "count", "1000000", "Sec. 3.8", sr)
    add("scenario.seed", "random seed", min(seeds), "count", "20261101", "Sec. 3.8", sr)
    max_se = max(
        100 * math.sqrt(float(r["positive_crossing_fraction"]) * (1 - float(r["positive_crossing_fraction"])) / int(r["draws"]))
        for r in scen.values()
    )
    add("scenario.max_mc_se", "max MC standard error of P(mu>1)", max_se, "pp", "<0.05", "Sec. 3.8", sr)

    table2 = {
        "P_mu_gt_1": {("RF", 0.05): "97.7", ("Ind", 0.05): "99.3", ("RF", 0.10): "81.6", ("Ind", 0.10): "85.1",
                      ("RF", 0.20): "67.7", ("Ind", 0.20): "69.5"},
        "median": {("RF", 0.05): "115", ("Ind", 0.05): "114", ("RF", 0.10): "146", ("Ind", 0.10): "140",
                   ("RF", 0.20): "246", ("Ind", 0.20): "235"},
        "q975": {("RF", 0.05): "260", ("Ind", 0.05): "238", ("RF", 0.10): "458", ("Ind", 0.10): "405",
                 ("RF", 0.20): "1048", ("Ind", 0.20): "902"},
        "P_gt_890": {("RF", 0.05): "0.0", ("Ind", 0.05): "0.0", ("RF", 0.10): "0.0", ("Ind", 0.10): "0.0",
                     ("RF", 0.20): "3.9", ("Ind", 0.20): "1.9"},
    }
    for (label, delta), text in table2["P_mu_gt_1"].items():
        r = scen[(label, delta)]
        add(f"table2.P_mu_gt_1.{label}.{delta:g}", f"P(mu>1), {label}, delta={delta:g}",
            100 * float(r["positive_crossing_fraction"]), "%", text, "Table 2", sr)
    for (label, delta), text in table2["median"].items():
        add(f"table2.median.{label}.{delta:g}", f"median p* | mu>1, {label}, delta={delta:g}",
            float(scen[(label, delta)]["p_star_positive_median_Pa"]), "Pa", text, "Table 2", sr)
    for (label, delta), text in table2["q975"].items():
        add(f"table2.q975.{label}.{delta:g}", f"97.5th pct p* | mu>1, {label}, delta={delta:g}",
            float(scen[(label, delta)]["p_star_positive_q975_Pa"]), "Pa", text, "Table 2", sr)
    for (label, delta), text in table2["P_gt_890"].items():
        loc = "Table 2; Sec. 3.8" if delta == 0.20 else "Table 2"
        add(f"table2.P_gt_890.{label}.{delta:g}", f"P(p*>890 Pa), {label}, delta={delta:g}",
            100 * (1 - float(scen[(label, delta)]["fraction_p_star_le_890Pa"])), "%", text, loc, sr)
    for label, text in (("Ind", "15"), ("RF", "18")):
        add(f"scenario.P_mu_le_1.{label}.0.1", f"P(mu<=1), {label}, delta=0.1",
            100 * (1 - float(scen[(label, 0.10)]["positive_crossing_fraction"])), "%", text, "Abstract; Sec. 4", sr)

    # Analytic checks (Sec. 3.8)
    ln_mu0 = math.log(mu0)
    add("analytic.sqrt_Ek2_Es2", "sqrt(E_kappa^2 + E_sigma^2)", math.hypot(e["kappa"], e["sigma"]), "dimensionless",
        "10.1", "Sec. 3.8", "theory.exact_elasticities")
    add("analytic.abs_1_minus_E_Fb", "|E_kappa + E_sigma| = |1 - E_Fb|", abs(1 - e["F_b"]), "dimensionless", "14.1",
        "Sec. 3.8", "theory.exact_elasticities")
    add("analytic.ln_mu0", "ln mu0", ln_mu0, "dimensionless", "0.079", "Eq. 26", "theory.p_star")
    normal_texts = {("Ind", 0.05): "98.7", ("Ind", 0.10): "86.7", ("Ind", 0.20): "71.1",
                    ("RF", 0.05): "97.3", ("RF", 0.10): "83.2", ("RF", 0.20): "68.5"}
    gaps = []
    for (label, delta), text in normal_texts.items():
        approx = 100 * NormalDist().cdf(ln_mu0 / (SD_PER_DELTA[label] * delta))
        gaps.append(abs(approx - 100 * float(scen[(label, delta)]["positive_crossing_fraction"])))
        add(f"analytic.normal.{label}.{delta:g}", f"normal-approx P(mu>1), {label}, delta={delta:g}", approx, "%", text,
            "Sec. 3.8", "manuscript_numbers (Eq. 26)")
    add("analytic.normal_vs_mc", "max |normal approx - Monte Carlo|", max(gaps), "pp", "<2", "Sec. 3.8",
        "manuscript_numbers (Eq. 26)")
    for label, text in (("Ind", "11"), ("RF", "9.6")):
        add(f"analytic.delta_1sd.{label}", f"delta where ln mu0 = sd(ln mu), {label}", 100 * ln_mu0 / SD_PER_DELTA[label],
            "%", text, "Sec. 3.8", "manuscript_numbers (Eq. 26)")

    # Precision targets (Sec. 4)
    add("target.sd_ln_mu", "sd(ln mu) for one-sided 95% above mu=1", 100 * ln_mu0 / NormalDist().inv_cdf(0.95), "%",
        "4.8", "Sec. 4", "theory.p_star")
    add("target.F_b_precision", "F_b precision keeping p* within 2x (ln2/E_Fb)", 100 * math.log(2) / e["F_b"], "%",
        "4.6", "Sec. 4", "theory.exact_elasticities")
    return rows


def main() -> None:
    rows = build_rows()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["matches_printed"]]
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({len(rows)} numbers, {len(bad)} not matching the printed text)")
    for r in bad:
        print(f"  MISMATCH {r['key']}: computed {r['value']:.6g} vs printed {r['manuscript_text']} ({r['location']})")


if __name__ == "__main__":
    main()
