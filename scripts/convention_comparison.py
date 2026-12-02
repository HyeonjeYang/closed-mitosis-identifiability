#!/usr/bin/env python3
"""Regime-level comparison across NE conventions and F_b evaluation lengths (Table 1).

Writes results/convention_comparison.csv. All inputs come from data/parameters.yaml.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tqdm import tqdm  # noqa: E402

from closed_mitosis_mechanics import (  # noqa: E402
    load_baseline,
    load_begley_comparator,
    load_bilayer_reference,
    load_buckling_onset_window_um,
    load_buckling_prefactor,
    load_confinement_range_pa,
)
from closed_mitosis_mechanics.theory import (  # noqa: E402
    critical_length,
    exact_elasticities,
    f0_zero_pressure,
    p_star,
)

OUTPUT = ROOT / "results" / "convention_comparison.csv"
CONTEXT_LOW_PA, CONTEXT_HIGH_PA = load_confinement_range_pa()  # Sorce et al. 2015: 170, 890 Pa


def row(label: str, kappa_j: float, sigma_npm: float, fb_n: float) -> dict:
    res = p_star(kappa_j, sigma_npm, fb_n)
    e_fb = exact_elasticities(res.mu)["F_b"] if res.mu > 1.0 else float("nan")
    return {
        "case": label,
        "kappa_pN_nm": kappa_j / 1e-21,
        "sigma_pN_nm": sigma_npm / 1e-3,
        "sigma_over_kappa_um^-2": sigma_npm / kappa_j * 1e-12,
        "F_b_pN": fb_n / 1e-12,
        "f0_pN": f0_zero_pressure(kappa_j, sigma_npm) * 1e12,
        "mu": res.mu,
        "p_star_Pa": res.p_star_pa,
        "E_Fb": e_fb,
        "Tcrit_170Pa": res.p_star_pa / CONTEXT_LOW_PA,
        "Tcrit_890Pa": res.p_star_pa / CONTEXT_HIGH_PA,
        "threshold_status": res.threshold_status,
    }


def main() -> None:
    b = load_baseline()
    bl = load_bilayer_reference()
    bg = load_begley_comparator()
    a = load_buckling_prefactor()  # pN*um^4
    fb = b.buckling_force_n
    l_low, l_high = load_buckling_onset_window_um()
    cases = [
        ("Lim whole-NE (main)", b.kappa_effective_ne_j, b.sigma_effective_ne_npm, fb),
        ("Per-bilayer reading (convention check)", bl.kappa_bilayer_j, bl.sigma_bilayer_npm, fb),
        ("Begley Table 1 (unresolved provenance)", bg.kappa_j, bg.sigma_npm, fb),
        (f"Lim whole-NE, F_b(L={l_high:g} um)", b.kappa_effective_ne_j, b.sigma_effective_ne_npm, a / l_high**4 * 1e-12),
        (f"Lim whole-NE, F_b(L={l_low:g} um)", b.kappa_effective_ne_j, b.sigma_effective_ne_npm, a / l_low**4 * 1e-12),
    ]
    rows = [row(*c) for c in tqdm(cases, desc="cases")]
    mu0 = rows[0]["mu"]
    l_star = critical_length(a, b.kappa_effective_ne_j, b.sigma_effective_ne_npm)
    print(f"L* = {l_star:.3f} um; dln p*/dln L = {-4 * rows[0]['E_Fb']:.1f}")
    print(f"kappa crossing at fixed fitted ratio = {b.kappa_effective_ne_pn_nm * mu0:.1f} pN nm (+{(mu0 - 1) * 100:.1f}%)")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
