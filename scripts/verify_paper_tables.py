"""Offline stdlib verification of all tables and headline numbers in the paper.

Runs on CPU with only the Python standard library (Python 3.10+):
    python scripts/verify_paper_tables.py

Reads only the lightweight split manifests in ``data/splits/`` and summary CSVs
in ``data/results/``; no raw third-party corpora, model weights, or API calls
are required.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import comb, isclose, prod
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "data" / "results"
SPLITS = REPO / "data" / "splits"


def read_csv(rel_path: str) -> list[dict[str, str]]:
    with (RESULTS / rel_path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def approx(got: float, want: float, tol: float = 0.005001, label: str = "") -> None:
    if not isclose(got, want, rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"{label}: got {got:.6f}, expected {want:.6f} (tol={tol})")


@lru_cache(maxsize=None)
def binom_tail(n: int, p: float, k: int) -> float:
    return sum(comb(n, j) * (p**j) * ((1.0 - p) ** (n - j)) for j in range(k, n + 1))


@lru_cache(maxsize=None)
def cutoff(n: int, tau_val: float, alpha: float) -> int:
    return next((k for k in range(1, n + 2) if binom_tail(n, tau_val, k) <= alpha), n + 1)


@lru_cache(maxsize=None)
def hypergeom_tail(n: int, N: int, H: int, k: int) -> float:
    return sum(comb(H, j) * comb(N - H, n - j) for j in range(k, n + 1)) / comb(N, n)


@lru_cache(maxsize=None)
def jeffreys_tail(n: int, k: int, c: int, m: int = 12) -> float:
    def rising_odd(start: int, count: int) -> int:
        return prod(range(start, start + 2 * count, 2))

    num = sum(
        comb(n, x) * rising_odd(2 * c + 1, x) * rising_odd(2 * (m - c) + 1, n - x)
        for x in range(k, n + 1)
    )
    den = rising_odd(2 * m + 2, n)
    return float(Fraction(num, den))


def verify_table1_datasets() -> None:
    rows = read_csv("inventory.csv")
    expected = {
        "CLINC150": (150, 147, 3663, 5005, 5871),
        "BANKING77": (77, 72, 2471, 3429, 3790),
        "MASSIVE_enUS": (60, 28, 909, 1255, 1679),
        "medmentions_full": (127, 94, 3941, 7228, 7523),
        "redocred": (96, 66, 2486, 4147, 4450),
        "maven": (168, 128, 5315, 9701, 9844),
    }
    assert len(rows) == 6
    totals = [0, 0, 0, 0, 0]
    for r in rows:
        ds = r["dataset_id"]
        vals = (
            int(r["k_full"]),
            int(r["k_eligible"]),
            int(r["pilot_capped_inventory"]),
            int(r["target_capped_inventory"]),
            int(r["reserve_capped_inventory"]),
        )
        assert vals == expected[ds], (ds, vals, expected[ds])
        lock = json.loads((SPLITS / f"{ds}.lock.json").read_text(encoding="utf-8"))
        assert lock["totals"]["k_full"] == vals[0]
        assert lock["totals"]["k_eligible"] == vals[1]
        assert sum(len(v) for v in lock["inventory"]["pilot"].values()) == vals[2]
        assert sum(len(v) for v in lock["inventory"]["target"].values()) == vals[3]
        assert sum(len(v) for v in lock["inventory"]["reserve"].values()) == vals[4]
        for i, v in enumerate(vals):
            totals[i] += v
    assert tuple(totals) == (678, 535, 18785, 30765, 33157), totals
    print("Table 1 (datasets & split inventories) .................... OK")


def verify_worked_example_figures1_2() -> None:
    """Verify the three-class worked example in Figures 1, 2 and Appendix A.3."""
    hits = (10, 6, 0)
    m_base = 12
    budget = 12
    tau_ex = 1.0 - 0.05 ** (1.0 / 15.0)
    alpha_ex = 0.025 / 3.0
    c12 = cutoff(m_base, tau_ex, alpha_ex)
    assert c12 == 7, c12
    # Macro-average recall = (10 + 6 + 0) / 36 = 44.44%
    approx(100.0 * sum(hits) / (3 * m_base), 44.444444, tol=1e-4, label="Fig 1 macro recall")
    # Class A certified (10 >= 7), B borderline (6 < 7), C zero-hit (0)
    assert [c >= c12 for c in hits] == [True, False, False]

    # Exact enumeration over all b_A + b_B + b_C <= 12
    def expected_cov(b: tuple[int, int, int]) -> float:
        return sum(
            binom_tail(m_base + bj, cj / m_base, cutoff(m_base + bj, tau_ex, alpha_ex))
            for cj, bj in zip(hits, b)
        ) / 3.0

    best_b, best_v = None, -1.0
    for b0 in range(budget + 1):
        for b1 in range(budget - b0 + 1):
            b2 = budget - b0 - b1
            v = expected_cov((b0, b1, b2))
            if v > best_v:
                best_v, best_b = v, (b0, b1, b2)
    assert best_b == (0, 12, 0), best_b
    assert best_v > expected_cov((4, 4, 4))
    print("Figures 1-2 (three-class worked example) .................. OK")


def verify_table2_and_b1_b4() -> None:
    """Verify Table 2 (coverage prediction MAE) and Appendix Tables B1-B4."""
    pilot = read_csv("pilot_counts.csv")
    pred = read_csv("prediction.csv")

    # Pilot totals (Section 5.1 & Table B2)
    p6 = [r for r in pilot if r["design"] == "low6"]
    p12 = [r for r in pilot if r["design"] == "primary12"]
    assert sum(int(r["s_obs"]) for r in p6) == 387
    assert sum(int(r["s_obs"]) for r in p12) == 547

    # Table B1 (model totals at 12 examples per class, main vs strict JSON)
    b1_expected = {
        "Model01": (2960, 2557, 903, 231, 231),
        "Model02": (77, 25, 6318, 1, 1),
        "Model03": (1081, 1584, 3755, 58, 0),
        "Model04": (3253, 2787, 380, 257, 0),
    }
    for mid, want in b1_expected.items():
        rows = [r for r in p12 if r["model_id"] == mid]
        items = sum(int(r["item_count"]) for r in rows)
        hits = sum(int(r["correct_count"]) for r in rows)
        inv = sum(int(r["invalid_count"]) for r in rows)
        valid_mis = items - hits - inv
        s_main = sum(int(r["s_obs"]) for r in rows)
        s_strict = sum(int(r["strict_s_12"]) for r in rows)
        assert items == 6420 and (hits, valid_mis, inv, s_main, s_strict) == want, (mid, hits, valid_mis, inv, s_main, s_strict)

    # Headline gap (Section 5.1): Ministral on MASSIVE vs Qwen on CLINC150
    m_massive = next(r for r in p12 if r["dataset_id"] == "MASSIVE_enUS" and r["model_id"] == "Model04")
    q_clinc = next(r for r in p12 if r["dataset_id"] == "CLINC150" and r["model_id"] == "Model01")
    approx(100.0 * float(m_massive["macro_recall_evaluable"]), 77.98, tol=0.01, label="MASSIVE Ministral recall")
    approx(100.0 * float(q_clinc["macro_recall_evaluable"]), 78.80, tol=0.01, label="CLINC Qwen recall")
    approx(100.0 * (float(q_clinc["s_over_k"]) - float(m_massive["s_over_k"])), 40.00, tol=0.01, label="40pp coverage gap")

    # Table 2 (coverage prediction MAE on target set)
    def mae_map(est: str, col_kind: str, design: str = "primary12") -> dict[tuple[str, str], float]:
        out = {}
        for r in pred:
            if r["design"] != design or r["estimator"] != est:
                continue
            if col_kind in ("L12", "L24"):
                target_n = 12 if col_kind == "L12" else 24
                if r["metric"] != "level" or int(float(r["target_n"])) != target_n:
                    continue
                if not r["fixed_error_pp"]:
                    continue
                val = abs(float(r["fixed_error_pp"]))
            elif col_kind == "gain_exp":
                if r["metric"] != "increment" or not r["fixed_error_pp"]:
                    continue
                val = abs(float(r["fixed_error_pp"]))
            elif col_kind == "gain_resamp":
                if r["metric"] != "increment" or not r["repeated_mae_pp"]:
                    continue
                val = float(r["repeated_mae_pp"])
            elif col_kind == "gain_single":
                if r["metric"] != "increment" or not r["fixed_predicted_count"]:
                    continue
                val = abs(float(r["fixed_predicted_count"]) - float(r["target_primary_count"])) * 100.0 / int(r["k_full"])
            else:
                raise ValueError(col_kind)
            out[(r["dataset_id"], r["model_id"])] = val
        return out

    table2_expected = {
        "no_change": (0.96, 4.22, 3.97, 3.97, 4.29, 6.43),
        "tier1": (6.52, 7.40, 3.97, 4.11, 3.41, 5.69),
        "tier2": (1.00, 0.86, 0.67, 0.58, 2.06, 0.88),
        "tier3": (0.84, 0.99, 0.50, 0.50, 1.71, 0.98),
    }
    for est, want in table2_expected.items():
        got = (
            mean(mae_map(est, "L12").values()),
            mean(mae_map(est, "L24").values()),
            mean(mae_map(est, "gain_exp").values()),
            mean(mae_map(est, "gain_resamp").values()),
            mean(mae_map(est, "gain_single").values()),
            mean(mae_map(est, "gain_exp", design="low6").values()),
        )
        for j, (g, w) in enumerate(zip(got, want)):
            approx(g, w, label=f"Table 2 {est} col {j}")

    # Table B3 (matched settings where Tier 2 has a valid Beta fit)
    valid24 = set(mae_map("tier2", "gain_exp").keys())
    valid6 = set(mae_map("tier2", "gain_exp", design="low6").keys())
    assert len(valid24) == 21 and len(valid6) == 20
    b3_rows = [
        ("12->24 (11.73%)", valid24, "gain_exp", "primary12", (4.53, 4.54, 0.67, 0.57, 0.59)),
        ("6->12 (11.73%)", valid6, "gain_exp", "low6", (7.72, 6.82, 0.88, 1.18, 1.61)),
        ("Level 24 (11.73%)", valid24, "L24", "primary12", (4.82, 8.45, 0.86, 1.13, 1.92)),
    ]
    for name, keys, kind, design, wants in b3_rows:
        for est, w in zip(("no_change", "tier1", "tier2", "tier3", "jeffreys"), wants):
            m = mae_map(est, kind, design=design)
            approx(mean(m[k] for k in keys), w, label=f"Table B3 {name} {est}")

    # Table B4 (nominal 90% prediction intervals at 24 examples per class)
    b4_expected = {
        "tier1": (24000, 32.07, 2.59, 13094),
        "tier2": (21799, 99.51, 8.16, 1246),
        "tier3": (24000, 83.84, 3.79, 3273),
        "jeffreys": (24000, 84.17, 5.44, 0),
    }
    for est, (w_draws, w_cov, w_width, w_zero) in b4_expected.items():
        sub = [
            r for r in pred
            if r["design"] == "primary12" and r["estimator"] == est
            and r["metric"] == "level" and int(float(r["target_n"])) == 24
        ]
        valid_rows = [(int(float(r["repeated_n"])), r) for r in sub if r["repeated_n"]]
        draws = sum(n for n, _ in valid_rows)
        cov = mean(float(r["repeated_coverage"]) for n, r in valid_rows if n > 0) * 100.0
        width = mean(float(r["repeated_mean_width_pp_full"]) for n, r in valid_rows if n > 0)
        zeros = sum(int(float(r["repeated_degenerate_intervals"])) for n, r in valid_rows if n > 0)
        assert draws == w_draws and zeros == w_zero, (est, draws, zeros)
        approx(cov, w_cov, tol=0.02, label=f"Table B4 {est} cov")
        approx(width, w_width, tol=0.02, label=f"Table B4 {est} width")

    print("Table 2 & Appendix Tables B1-B4 (cert & prediction) ....... OK")


def verify_table3_and_b8_b9() -> None:
    """Verify Table 3 (confirmation allocation) and Appendix Tables B8-B9."""
    alloc = read_csv("allocation.csv")
    replan = read_csv("budget_replan.csv")

    table3_expected = {
        "uniform": (2.31, 25.03, 0.00, 607, 0.00, 0.00),
        "random": (2.34, 25.05, 0.02, 606, -0.04, -0.11),
        "low_recall": (1.46, 24.18, -0.86, 582, -1.04, -0.86),
        "near_line": (3.65, 26.37, 1.34, 631, 1.00, 1.38),
        "continuous_dp": (4.40, 27.12, 2.09, 655, 2.00, 2.07),
    }
    unif_draw = None
    for strat, want in table3_expected.items():
        u = [r for r in alloc if r["design"] == "primary12" and r["strategy"] == strat and r["is_main_budget"] == "True"]
        v = [r for r in replan if r["design"] == "primary12" and r["strategy"] == strat]
        assert len(u) == 24 and len(v) == 24
        draw_sum = int(round(sum(float(r["fixed_S_final"]) for r in u)))
        if strat == "uniform":
            unif_draw = draw_sum
        got = (
            mean(float(r["finite_net"]) for r in u),
            mean(float(r["finite_S_final"]) for r in u),
            mean(float(r["paired_vs_uniform_finite"]) for r in u),
            draw_sum,
            (draw_sum - unif_draw) / 24.0,
            mean(float(r["replan_replay_mean"]) for r in v),
        )
        assert got[3] == want[3], (strat, got[3], want[3])
        for j in (0, 1, 2, 4, 5):
            approx(got[j], want[j], label=f"Table 3 {strat} col {j}")
        if strat == "continuous_dp":
            diffs = [float(r["paired_vs_uniform_fixed"]) for r in u]
            assert (sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs)) == (16, 7, 1)

    # Table B8 (100 pilot resamples with replanning, primary12 + low6)
    r12 = [r for r in replan if r["design"] == "primary12" and r["strategy"] == "continuous_dp"]
    r6 = [r for r in replan if r["design"] == "low6" and r["strategy"] == "continuous_dp"]
    w12 = round(sum(100.0 * float(r["replan_positive"]) for r in r12))
    t12 = round(sum(100.0 * float(r["replan_zero"]) for r in r12))
    l12 = round(sum(100.0 * float(r["replan_negative"]) for r in r12))
    assert (w12, t12, l12) == (1549, 818, 33), (w12, t12, l12)
    w6 = round(sum(100.0 * float(r["replan_positive"]) for r in r6))
    t6 = round(sum(100.0 * float(r["replan_zero"]) for r in r6))
    l6 = round(sum(100.0 * float(r["replan_negative"]) for r in r6))
    assert (w6, t6, l6) == (1163, 974, 263), (w6, t6, l6)
    approx(mean(float(r["replan_replay_mean"]) for r in r6), 1.42, label="Table B8 low6 diff")

    # Table B9 (inverse minimum budget across 15 positive feasible targets)
    inv = read_csv("inverse.csv")
    pos = [r for r in inv if r["inverse_state"] == "feasible" and float(r["inverse_budget"]) > 0]
    assert len(pos) == 15
    approx(mean(float(r["inverse_budget"]) for r in pos), 106.3, tol=0.1, label="Table B9 mean B")
    approx(mean(float(r["inverse_uniform_budget"]) for r in pos), 362.2, tol=0.1, label="Table B9 unif B")
    approx(100.0 * mean(float(r["inverse_replay_success_rate"]) for r in pos), 39.5, tol=0.1, label="Table B9 gain success")
    approx(100.0 * mean(float(r["inverse_same_cost_uniform_replay_success_rate"]) for r in pos), 12.1, tol=0.1, label="Table B9 unif same B")
    approx(100.0 * mean(float(r["inverse_uniform_replay_success_rate"]) for r in pos), 66.8, tol=0.1, label="Table B9 unif own B")

    print("Table 3 & Appendix Tables B8-B9 (budget allocation) ....... OK")


def verify_table4_and_section6_b5_b7() -> None:
    """Verify Table 4 (tau=11.73% vs 30%), exact rational cross-check, diagnostics & B5-B7."""
    # Recompute exact pool/binom/Jeffreys checks from per-class reanalysis counts
    t4_pred_expected = {
        "main": {
            "no_change": (3.97, 4.29),
            "tier1": (3.97, 3.41),
            "tier2": (0.67, 2.06),
            "tier3": (0.50, 1.71),
            "jeffreys": (0.52, 1.83),
        },
        "tau30": {
            "no_change": (5.56, 5.37),
            "tier1": (7.26, 7.85),
            "tier2": (0.77, 1.52),
            "tier3": (0.64, 1.21),
            "jeffreys": (0.63, 1.27),
        },
    }
    t4_alloc_expected = {
        "main": {
            "near_line": (1.34, 1.00),
            "continuous_dp": (2.09, 2.00),
            "continuous_jeffreys": (2.15, 2.21),
        },
        "tau30": {
            "near_line": (0.29, -0.12),
            "continuous_dp": (1.58, 1.58),
            "continuous_jeffreys": (1.98, 1.92),
        },
    }

    for tag, tau_val in (("main", 1.0 - 0.05 ** (1.0 / 24.0)), ("tau30", 0.30)):
        ec = [r for r in read_csv(f"reanalysis/{tag}_E01.csv") if r["design"] == "primary12" and r["metric"] == "increment"]
        dc = read_csv(f"reanalysis/{tag}_D01.csv")
        cl = read_csv(f"reanalysis/{tag}_classes.csv")
        assert len(cl) == 2140 and len(ec) == 120 and len(dc) == 144

        # Cross-check exact hypergeometric & Jeffreys rational arithmetic on every panel
        panels: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for r in cl:
            panels[(r["dataset"], r["model"])].append(r)
        for (d, m), rows in panels.items():
            K = int(rows[0]["K"])
            alpha = 0.025 / K
            k12, k24 = cutoff(12, tau_val, alpha), cutoff(24, tau_val, alpha)
            exp_gain = sum(
                hypergeom_tail(24, int(r["target_N"]), int(r["target_H"]), k24)
                - hypergeom_tail(12, int(r["target_N"]), int(r["target_H"]), k12)
                for r in rows
            )
            jeff_gain = sum(
                jeffreys_tail(24, k24, int(r["c12"])) - jeffreys_tail(12, k12, int(r["c12"]))
                for r in rows
            )
            jrow = next(r for r in ec if r["dataset"] == d and r["model"] == m and r["estimator"] == "jeffreys")
            approx(exp_gain, float(jrow["conditional_reference_count"]), tol=1e-8, label=f"{tag} {d} {m} hg")
            approx(jeff_gain, float(jrow["fixed_predicted_count"]), tol=1e-8, label=f"{tag} {d} {m} jeff")

        for est, (w_exp, w_sin) in t4_pred_expected[tag].items():
            sub = [r for r in ec if r["estimator"] == est and r["abs_mae_pp"]]
            approx(mean(float(r["abs_mae_pp"]) for r in sub), w_exp, label=f"Table 4 {tag} {est} exp")
            approx(mean(float(r["single_mae_pp"]) for r in sub), w_sin, label=f"Table 4 {tag} {est} single")
        for pol, (w_exp, w_sin) in t4_alloc_expected[tag].items():
            sub = [r for r in dc if r["strategy"] == pol]
            approx(mean(float(r["paired_vs_uniform_finite"]) for r in sub), w_exp, label=f"Table 4 {tag} {pol} exp")
            approx(mean(float(r["paired_vs_uniform_fixed"]) for r in sub), w_sin, label=f"Table 4 {tag} {pol} single")

    # Permutation decomposition (Section 6.1)
    aid = read_csv("reanalysis/allocation_identity.csv")
    for tag, (w_plan, w_perm, w_unif) in (("main", (27.12, 25.21, 25.03)), ("tau30", (17.85, 15.87, 16.27))):
        sub = [r for r in aid if r["tag"] == tag and r["strategy"] == "continuous_dp"]
        approx(mean(float(r["planned"]) for r in sub), w_plan, label=f"Perm {tag} planned")
        approx(mean(float(r["permuted_expectation"]) for r in sub), w_perm, label=f"Perm {tag} permuted")
        approx(mean(float(r["uniform"]) for r in sub), w_unif, label=f"Perm {tag} uniform")

    # Held-out diagnostics (Section 6.2, Figure 6 & Table B6)
    resp = read_csv("Figure_6_response.csv")
    def get_resp(method: str, group: str) -> float:
        row = next(r for r in resp if r["method"] == method and r["group"] == group and int(r["extra"]) == 6)
        return float(row["conditional_delta_pp"])

    approx(get_resp("eta_sensitivity", "2a"), 9.59, label="Fig 6a eta 2a")
    approx(get_resp("eta_sensitivity", "2b"), 0.49, label="Fig 6a eta 2b")
    approx(get_resp("word_kappa", "2a"), 4.60, label="Fig 6a kappa 2a")
    approx(get_resp("word_kappa", "2b"), 5.42, label="Fig 6a kappa 2b")

    errs = read_csv("Figure_6_errors.csv")
    err_pilot = [float(r["inbound_coverage"]) * 100.0 for r in errs if r["name"] == "pilot_legal_error" and r["inbound_coverage"]]
    err_diag = [float(r["inbound_coverage"]) * 100.0 for r in errs if r["name"] == "candidate_priority" and r["inbound_coverage"]]
    assert len(err_pilot) == 10 and len(err_diag) == 10
    approx(mean(err_pilot), 43.5, tol=0.1, label="Fig 6b raw error ranking")
    approx(mean(err_diag), 41.8, tol=0.1, label="Fig 6b diagnostic ranking")

    diag = read_csv("reanalysis/diagnostic_records.csv")
    assert len(diag) == 888
    assert Counter(r["code_e"] for r in diag) == {
        "0": 391, "1a": 23, "1b": 51, "2a": 102, "2b": 207, "3": 93, "4a": 7, "4b": 14,
    }

    # Table B5 (Beta vs two-point controlled simulation)
    b5 = [r for r in read_csv("E01_distribution_sensitivity.csv") if r["endpoint"] == "gain_12_to_24"]
    b5_row = next(r for r in b5 if r["mean"] == "0.45" and r["sd"] == "0.15" and r["generator"] == "matched_two_point" and r["tier"] == "tier2")
    b5_t3 = next(r for r in b5 if r["mean"] == "0.45" and r["sd"] == "0.15" and r["generator"] == "matched_two_point" and r["tier"] == "tier3")
    approx(float(b5_row["mae_certified_classes"]), 5.75, label="Table B5 two-point Tier2")
    approx(float(b5_t3["mae_certified_classes"]), 1.38, label="Table B5 two-point Tier3")

    # Table B7 (cluster null simulation + leave-one-source-group-out resampling)
    cl_sim = read_csv("M01_cluster_null_sensitivity.csv")
    r0 = next(r for r in cl_sim if int(r["cluster_size"]) == 4 and float(r["rho"]) == 0.0)
    r15 = next(r for r in cl_sim if int(r["cluster_size"]) == 4 and isclose(float(r["rho"]), 0.15))
    approx(float(r0["actual_null_tail"]), 0.000202, tol=1e-6, label="Table B7 rho=0")
    approx(float(r15["actual_null_tail"]), 0.002344, tol=1e-6, label="Table B7 rho=0.15")

    sg = read_csv("shared_groups.csv")
    valid_res = sum(int(r["total"]) - int(r["nonreplaceable"]) for r in sg)
    unchanged = sum(int(r["unchanged"]) for r in sg)
    total_res = sum(int(r["total"]) for r in sg)
    assert (total_res, valid_res, unchanged) == (7820, 7548, 7343), (total_res, valid_res, unchanged)
    approx(100.0 * unchanged / valid_res, 97.3, tol=0.1, label="Table B7 unchanged %")

    # Total scored outputs across 4 models x 82,707 requests
    outcomes = read_csv("reanalysis/all_outcomes.csv")
    assert sum(int(r["n"]) for r in outcomes) == 330828

    print("Table 4, Section 6 & Appendix Tables B5-B7 ................ OK")


def main() -> None:
    verify_table1_datasets()
    verify_worked_example_figures1_2()
    verify_table2_and_b1_b4()
    verify_table3_and_b8_b9()
    verify_table4_and_section6_b5_b7()
    print("\nAll paper tables and headline results verified successfully.")


if __name__ == "__main__":
    main()
