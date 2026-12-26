"""CPU-only design sensitivity with known truth. No evaluation-data inputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import betabinom, binom

from per_class_cert.stats.binomial import k_star, tau

K = 96
ALPHA = .025 / K
BASE_TAU = tau(.05, 24)


def distribution_rows(seed: int, repeats: int):
    rng = np.random.default_rng(seed)
    for mean in (.25, .45):
        for spread in (.08, .15):
            strength = mean * (1 - mean) / spread**2 - 1
            for shape in ("beta", "matched_two_point"):
                if shape == "beta":
                    rates = rng.beta(mean * strength, (1 - mean) * strength, (repeats, K))
                else:
                    rates = mean + spread * rng.choice((-1, 1), size=(repeats, K))
                pilot = rng.binomial(12, rates) / 12
                theta = pilot.mean(axis=1)
                noise = (1 - 1 / K) * (pilot * (1 - pilot) / 11).mean(axis=1)
                v = pilot.var(axis=1) - noise
                fit = (theta > 0) & (theta < 1) & (v > 0) & (v < theta * (1 - theta))
                phi = theta[fit] * (1 - theta[fit]) / v[fit] - 1
                a, b = theta[fit] * phi, (1 - theta[fit]) * phi
                by_n = {}
                for n in (12, 24):
                    k = k_star(n, BASE_TAU, ALPHA)
                    tier2 = np.full(repeats, np.nan)
                    tier2[fit] = betabinom.sf(k - 1, n, a, b) * K
                    by_n[n] = {
                        "truth": binom.sf(k - 1, n, rates).sum(axis=1),
                        "tier1": binom.sf(k - 1, n, theta) * K,
                        "tier2": tier2,
                        "tier3": binom.sf(k - 1, n, pilot).sum(axis=1),
                    }
                for endpoint in ("coverage_24", "gain_12_to_24"):
                    def values(key):
                        change = by_n[12][key] if endpoint == "gain_12_to_24" else 0
                        return by_n[24][key] - change

                    for tier in ("tier1", "tier2", "tier3"):
                        error = (values(tier) - values("truth"))[fit]
                        absolute = np.abs(error)
                        yield {
                            "generator": shape, "mean": mean, "sd": spread, "endpoint": endpoint,
                            "tier": tier, "repetitions": repeats, "paired_valid": len(error),
                            "missing_beta_fit": int((~fit).sum()),
                            "bias_certified_classes": error.mean() if len(error) else "",
                            "mae_certified_classes": absolute.mean() if len(error) else "",
                            "mae_mcse": absolute.std(ddof=1) / np.sqrt(len(error)) if len(error) > 1 else "",
                        }


def cluster_rows():
    n = 24
    threshold = k_star(n, BASE_TAU, ALPHA)
    for size in (1, 2, 4, 6):
        for rho in (0, .05, .15, .30):
            count = np.arange(size + 1)
            if rho:
                strength = 1 / rho - 1
                a, b = BASE_TAU * strength, (1 - BASE_TAU) * strength
                pmf = betabinom.pmf(count, size, a, b)
            else:
                pmf = binom.pmf(count, size, BASE_TAU)
            total = np.array([1.0])
            for _ in range(n // size):
                total = np.convolve(total, pmf)
            modeled_k = next(k for k in range(1, n + 2) if total[k:].sum() <= ALPHA)
            yield {
                "n": n, "cluster_size": size, "rho": rho, "tau": BASE_TAU, "alpha": ALPHA,
                "binomial_threshold": threshold, "design_effect": 1 + rho * (size - 1),
                "actual_null_tail": total[threshold:].sum(), "cluster_model_threshold": modeled_k,
            }


def design_rows():
    rates = (.15, .25, .45, .65)
    design = [
        ("base", 12, BASE_TAU, .05, .05),
        ("m_6", 6, BASE_TAU, .05, .05),
        ("m_24", 24, BASE_TAU, .05, .05),
        ("tau_030", 12, .30, .05, .05),
        ("alpha_family_0025", 12, BASE_TAU, .025, .05),
        ("alpha_family_010", 12, BASE_TAU, .10, .05),
        ("alpha0_001_fixed_tau", 12, BASE_TAU, .05, .01),
        ("alpha0_010_fixed_tau", 12, BASE_TAU, .05, .10),
    ]
    for name, n, ref, family, alpha0 in design:
        alpha = family / (2 * K)
        k_n, k_extra = k_star(n, ref, alpha), k_star(n + 3, ref, alpha)
        value = binom.sf(k_n - 1, n, rates).mean()
        yield {
            "scenario": name, "n": n, "tau": ref, "alpha_per_class": alpha, "alpha0": alpha0,
            "zero_hit_upper": tau(alpha0, n), "threshold": k_n, "V": value,
            "gain_3": binom.sf(k_extra - 1, n + 3, rates).mean() - value,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in {
        "E01_distribution_sensitivity": distribution_rows(20261211, 2000),
        "M01_cluster_null_sensitivity": cluster_rows(),
        "D01_design_sensitivity": design_rows(),
    }.items():
        rows = list(rows)
        for row in rows:
            row["provenance"] = "cpu_simulation_or_analytical_no_model_outputs"
        with (args.output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
