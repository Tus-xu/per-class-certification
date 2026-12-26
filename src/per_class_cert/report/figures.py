"""Section 4 vector figures driven by the exported paper source rows."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .tables import DESIGNS, ESTIMATORS

DATASET_LABELS = {
    "CLINC150": "CLINC150", "BANKING77": "BANKING77", "MASSIVE_enUS": "MASSIVE en-US",
    "medmentions_full": "MedMentions", "redocred": "Re-DocRED", "maven": "MAVEN",
}
MODEL_MARKERS = ("o", "s", "^", "D")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#74509C", "#575757")
ESTIMATOR_LABELS = ("Tier 1", "Tier 2", "Tier 3", "Jeffreys", "No change")
DESIGN_LABELS = {"primary12": "Primary 12", "low6": "Low resource 6"}
TRIAGE_LABELS = {
    "word_kappa": "Original candidate", "eta_sensitivity": "Gain sensitivity",
    "rule_tree": "Rule tree", "continuous": "Continuous",
}
PLOT_CONFIG = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "tacl4-public-report-v1",
}


def _figure(rows: int, columns: int, width: float, height: float, kind: str):
    figure = Figure(figsize=(width, height), layout="constrained")
    if kind == "synthetic":
        figure.suptitle("SYNTHETIC FIXTURE", color="#8E2100", fontweight="bold")
    return figure, figure.subplots(rows, columns, squeeze=False)


def _datasets(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(row["dataset_id"] for row in rows))


def _models(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(row["model_id"] for row in rows))


def _dataset_mean(rows: list[dict], value: str) -> float:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset_id"]].append(row[value])
    return mean(mean(values) for values in grouped.values())


def _measurement(rows: list[dict], kind: str) -> Figure:
    fig, grid = _figure(1, 2, 8.8, 3.4, kind)
    scatter, response = grid[0]
    datasets, models = _datasets(rows), _models(rows)
    cells = {(row["dataset_id"], row["model_id"], row["design"]): row for row in rows}
    for y, dataset in enumerate(datasets):
        color = COLORS[y]
        panels = [cells[dataset, model, "primary12"] for model in models if (dataset, model, "primary12") in cells]
        scatter.plot(
            [100 * row["macro_recall_evaluable"] for row in panels],
            [100 * row["s_over_k"] for row in panels],
            color=color, linewidth=1, alpha=.65, zorder=2,
        )
        cap = 100 * panels[0]["structural_cap_full_share"]
        scatter.axhline(cap, color=color, linewidth=.65, linestyle=":", alpha=.58)
        response.scatter(cap, y, marker="|", s=170, color=color, linewidths=1.5)
        for idx, model in enumerate(models):
            main = cells.get((dataset, model, "primary12"))
            if main is None:
                continue
            low = cells[dataset, model, "low6"]
            macro = [100 * row["macro_recall_evaluable"] for row in (low, main)]
            coverage = [100 * row["s_over_k"] for row in (low, main)]
            scatter.plot(macro, coverage, color=color, linestyle=":", linewidth=.75, alpha=.75)
            scatter.scatter(macro[0], coverage[0], marker="o", s=23, facecolors="white", edgecolors=color, zorder=3)
            scatter.scatter(macro[1], coverage[1], marker="s", s=23, color=color, zorder=4)
            yy = y + .14 * (idx - (len(models) - 1) / 2)
            response.plot(coverage, (yy, yy), color=color, linewidth=.9)
            response.scatter(coverage[0], yy, marker="o", s=16, facecolors="white", edgecolors=color, zorder=3)
            response.scatter(coverage[1], yy, marker="s", s=16, color=color, zorder=4)
    scatter.set(
        title="A  Pilot recall and observed coverage",
        xlabel="Macro recall over evaluable classes (%)",
        ylabel="Certified classes / full K (%)", xlim=(-2, 102), ylim=(-2, 102),
    )
    response.set(
        title="B  Change from 6 to 12 Pilot items",
        xlabel="Certified classes / full K (%)", xlim=(-2, 102),
        yticks=range(len(datasets)), yticklabels=[DATASET_LABELS[d] for d in datasets],
    )
    response.set_ylim(-.55, len(datasets) - .45)
    response.invert_yaxis()
    response.legend(handles=[
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#444444", color="none", label="6 items"),
        Line2D([], [], marker="s", color="none", markerfacecolor="#444444", markeredgecolor="#444444", label="12 items"),
        Line2D([], [], marker="|", color="#444444", linestyle=":", label="Evaluable K_e / full K"),
    ], loc="upper left", bbox_to_anchor=(0, -.14), ncols=3)
    scatter.grid(alpha=.19)
    response.grid(axis="x", alpha=.19)
    return fig


def _estimation(rows: list[dict], kind: str) -> Figure:
    fig, grid = _figure(3, 2, 7.3, 8.4, kind)
    increments = [
        100 * abs(row[key]) for row in rows if row["metric"] == "increment"
        for key in ("conditional_reference_share_full", "fixed_predicted_share_full")
        if row[key] is not None
    ]
    extent = max([1, *increments]) * 1.08
    handles = []
    for column, design in enumerate(DESIGNS):
        panel = [row for row in rows if row["design"] == design]
        m = panel[0]["pilot_n"]
        for index, (metric, target_n) in enumerate((("level", m), ("level", 2 * m), ("increment", 2 * m))):
            ax = grid[index, column]
            plotted = [row for row in panel if row["metric"] == metric and row["target_n"] == target_n]
            for k, (method, label) in enumerate(zip(ESTIMATORS, ESTIMATOR_LABELS)):
                data = [row for row in plotted if row["estimator"] == method and row["fixed_predicted_count"] is not None]
                point = ax.scatter(
                    [100 * row["conditional_reference_share_full"] for row in data],
                    [100 * row["fixed_predicted_share_full"] for row in data],
                    c=COLORS[k], marker=("o", "s", "^", "D", "x")[k], label=label,
                    s=15, alpha=.76, linewidths=.65, zorder=3,
                )
                if column == index == 0:
                    handles.append(point)
            if metric == "level":
                limits = (-2, 102)
                caption = f"Pilot {m} to Target {target_n}"
                x_label = "Target finite-pool coverage (% of full K)"
                y_label = "Fixed-Pilot coverage forecast (% of full K)"
            else:
                limits = (-extent, extent)
                caption = f"Pilot {m}, Target {m} to {target_n} change"
                x_label = "Target finite-pool change (pp of full K)"
                y_label = "Fixed-Pilot change forecast (pp of full K)"
            ax.plot(limits, limits, color="#575757", linestyle="--", linewidth=.8)
            ax.set(
                title=f"{chr(65 + 2*index + column)}  {caption}", xlabel=x_label, ylabel=y_label,
                xlim=limits, ylim=limits, aspect="equal",
            )
            ax.grid(alpha=.16)
    fig.legend(handles=handles, loc="outside lower center", ncols=len(ESTIMATORS))
    return fig


def _decision_curves(rows: list[dict], axes) -> list[Line2D]:
    handles = []
    for design, ax in zip(DESIGNS, axes):
        selected = [row for row in rows if row["design"] == design and row["record_type"] == "budget_curve" and row["cost_mode"] == "exact_cost"]
        ticks = sorted({row["extra_gold_per_evaluable_class"] for row in selected})
        for ix, (strategy, color, name) in enumerate((
            ("continuous_dp", COLORS[0], "Continuous DP"),
            ("uniform", COLORS[1], "Uniform"),
        )):
            for source, style, suffix in (
                ("finite", "-", "conditional mean"),
                ("predicted", "--", "Pilot forecast"),
                ("fixed", ":", "single Reserve list"),
            ):
                ys = []
                for cost in ticks:
                    at_cost = [
                        row for row in selected
                        if row["strategy"] == strategy and row["extra_gold_per_evaluable_class"] == cost
                    ]
                    ys.append(100 * _dataset_mean(at_cost, f"{source}_S_final_share_full"))
                line, = ax.plot(ticks, ys, color=color, linestyle=style, marker=("o", "s")[ix],
                                markersize=2.7, linewidth=1.15, label=f"{name}, {suffix}")
                if design == "primary12":
                    handles.append(line)
        ax.set(
            title=f"{'A' if design == 'primary12' else 'B'}  {DESIGN_LABELS[design]}",
            xlabel="Actual extra gold items per evaluable class",
            ylabel="Certified classes / full K (%)", xticks=ticks, ylim=(-2, 102),
        )
        ax.grid(alpha=.17)
    return handles


def _decision_difference(rows: list[dict], ax) -> list[Line2D]:
    data = [
        row for row in rows if row.get("is_main_budget") and row["design"] == "primary12"
        and row["strategy"] == "continuous_dp"
    ]
    cells = {(row["dataset_id"], row["model_id"]): row for row in data}
    datasets, models = _datasets(data), _models(data)
    for d, dataset in enumerate(datasets):
        for m, model in enumerate(models):
            row = cells.get((dataset, model))
            if row is None:
                continue
            y = d + .15 * (m - (len(models) - 1) / 2)
            shown = [row[f"paired_vs_uniform_{source}_pp_full"] for source in ("finite", "fixed")]
            ax.plot(shown, (y, y), color=COLORS[d], linewidth=.7, alpha=.62)
            ax.scatter(shown[0], y, color=COLORS[d], s=17, marker=MODEL_MARKERS[m])
            ax.scatter(shown[1], y, facecolors="white", edgecolors=COLORS[d], s=24, marker=MODEL_MARKERS[m])
    ax.axvline(0, linewidth=.8, color="#555555")
    extent = max(1., *(abs(row[f"paired_vs_uniform_{key}_pp_full"]) for row in data for key in ("fixed", "finite"))) * 1.1
    ax.set(
        title="C  Paired differences at the primary budget",
        xlim=(-extent, extent),
        xlabel="Continuous DP minus uniform (pp of full K)",
        yticks=range(len(datasets)), yticklabels=[DATASET_LABELS[d] for d in datasets],
        ylim=(-.55, len(datasets) - .45),
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.17)
    return [
        Line2D([], [], marker="o", color="#444444", linestyle="none", label="Conditional mean"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#444444",
               color="none", label="Single list"),
    ]


def _inverse(rows: list[dict], ax) -> None:
    data = [row for row in rows if row["record_type"] == "inverse" and row["design"] == "primary12"]
    targets = list(dict.fromkeys((row["inverse_denominator"], row["inverse_target_fraction"]) for row in data))
    handles = []
    for pos, (denom, target) in enumerate(targets):
        group = [row for row in data if row["inverse_denominator"] == denom and row["inverse_target_fraction"] == target]
        achieved = [row["inverse_replay_success_rate"] for row in group if row["inverse_replay_success_rate"] is not None]
        baseline = [
            row["inverse_same_cost_uniform_replay_success_rate"]
            for row in group if row["inverse_same_cost_uniform_replay_success_rate"] is not None
        ]
        for series, (values, color, marker, label) in enumerate((
            (achieved, COLORS[0], "o", "Continuous DP"),
            (baseline, COLORS[1], "s", "Same-cost uniform"),
        )):
            marks = ax.scatter(
                [pos + (series - .5) * .32] * len(values), [100 * value for value in values],
                marker=marker, color=color, s=15, alpha=.65, label=label,
            )
            if pos == 0:
                handles.append(marks)
        ax.text(pos, -9, f"{len(achieved)}/{len(group)}", va="center", ha="center", fontsize=7)
    ax.set(
        title="D  Inverse targets and conditional attainment",
        ylabel="Replay draws meeting target (%)",
        xticks=range(len(targets)),
        xticklabels=[f"{100 * value:.0f}% {'K' if denom == 'K_full' else 'K_e'}" for denom, value in targets],
        ylim=(-15, 105), yticks=(0, 25, 50, 75, 100),
    )
    ax.set_xlabel("Target share and denominator · evaluated DP cells below")
    ax.legend(handles=handles, loc="upper left", ncols=2)
    ax.grid(axis="y", alpha=.17)


def _decision(rows: list[dict], kind: str) -> Figure:
    fig, grid = _figure(2, 2, 9.2, 6.2, kind)
    handles = _decision_curves(rows, grid[0])
    paired_handles = _decision_difference(rows, grid[1, 0])
    grid[1, 0].legend(handles=paired_handles, loc="upper left", bbox_to_anchor=(0, -.15), ncols=2)
    _inverse(rows, grid[1, 1])
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return fig


def _triage_gains(rows: list[dict], ax) -> None:
    extent = 1.
    for idx, strategy in enumerate(TRIAGE_LABELS):
        data = [
            row for row in rows if row["record_type"] == "response" and row["strategy"] == strategy
            and "type_id" not in row
        ]
        if data:
            expected = [100 * row["expected_gain"] for row in data]
            observed = [100 * row["observed_gain"] for row in data]
            extent = max(extent, *(abs(value) for value in expected + observed))
            ax.scatter(
                expected, observed, c=COLORS[idx], marker=MODEL_MARKERS[idx],
                s=19, alpha=.68, label=TRIAGE_LABELS[strategy],
            )
    limits = (-1.09 * extent, 1.09 * extent)
    ax.plot(limits, limits, color="#575757", linestyle="--", linewidth=.65)
    ax.set(
        title="A  Held-out gain response", xlabel="Mean predicted class gain (pp)",
        ylabel="Mean Reserve class gain (pp)", xlim=limits, ylim=limits,
    )
    ax.legend(loc="best", ncols=2)
    ax.grid(alpha=.17)


def _triage_validation(rows: list[dict], ax) -> None:
    outcomes = (
        ("net_predicted_share_full", "Predicted", "o"),
        ("net_expected_share_full", "Reserve conditional", "s"),
        ("net_primary_share_full", "Single list", "^"),
    )
    for pos, strategy in enumerate(TRIAGE_LABELS):
        data = [row for row in rows if row["record_type"] == "validation" and row["strategy"] == strategy]
        for ix, (metric, label, marker) in enumerate(outcomes):
            eligible = [row for row in data if row[metric] is not None]
            if eligible:
                ax.scatter(
                    pos + .19 * (ix - 1), 100 * _dataset_mean(eligible, metric),
                    c=COLORS[ix], marker=marker, s=22, label=label if pos == 0 else None,
                )
    ax.axhline(0, linewidth=.7, color="#575757")
    ax.set(
        title="B  Same-cost decisions on held-out datasets",
        ylabel="Mean net gain (pp of full K)", xticks=range(len(TRIAGE_LABELS)),
        xticklabels=("Original", "Sensitivity", "Rule tree", "Continuous"),
    )
    ax.legend(loc="best", ncols=2)
    ax.grid(axis="y", alpha=.17)


def _triage_support(rows: list[dict], ax) -> None:
    types = [
        row for row in rows
        if row["record_type"] == "type_support" and row["strategy"] in ("word_kappa", "rule_tree")
    ]
    ys = range(len(types))
    ax.barh(
        ys, [row["n_dataset_classes"] for row in types],
        color=[COLORS[0] if row["status"] == "comparison_supported" else "#A5A5A5" for row in types],
    )
    ax.set(
        title="C  Held-out candidate and tree support", xlabel="Distinct dataset-class units",
        yticks=ys, yticklabels=[
            f"{'Original' if row['strategy'] == 'word_kappa' else 'Tree'} {row['type_id']}" for row in types
        ],
    )
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(
        handles=[
            Line2D([], [], color=COLORS[0], lw=4, label="Two scored source families"),
            Line2D([], [], color="#A5A5A5", lw=4, label="Descriptive"),
        ], loc="upper left", bbox_to_anchor=(0, -.13), ncols=2,
    )


def _triage_diagnosis(rows: list[dict], ax) -> None:
    metrics = ("inbound_coverage", "outbound_coverage", "edge_recurrence")
    diagnostic = [row for row in rows if row["record_type"] == "error_investigation"]
    available = any(row.get(metric) is not None for row in diagnostic for metric in metrics)
    if available:
        names = {
            "candidate_priority": "Candidate priority",
            "pilot_legal_error": "Pilot error count",
            "uniform_random": "Uniform random",
        }
        for idx, strategy in enumerate(dict.fromkeys(row["strategy"] for row in diagnostic)):
            data = [row for row in diagnostic if row["strategy"] == strategy]
            for y, metric in enumerate(metrics):
                values = [row[metric] for row in data if row.get(metric) is not None]
                ax.scatter(
                    [100 * value for value in values], [y + .13 * idx] * len(values),
                    c=COLORS[idx], marker=MODEL_MARKERS[idx], s=12, alpha=.65,
                    label=names[strategy] if y == 0 else None,
                )
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.13), ncols=2, fontsize=6)
    else:
        ax.text(.5, .5, "Diagnostics unavailable", transform=ax.transAxes, ha="center")
    ax.set(
        title="D  Independent error diagnosis", xlabel="Share of legal errors or edges (%)",
        yticks=range(3), yticklabels=("Inbound", "Outbound", "Edge recurrence"), xlim=(-2, 102),
        ylim=(-.45, 2.55),
    )
    ax.grid(axis="x", alpha=.17)


def _triage(rows: list[dict], kind: str) -> Figure:
    fig, grid = _figure(2, 2, 8.8, 7.3, kind)
    _triage_gains(rows, grid[0, 0])
    _triage_validation(rows, grid[0, 1])
    _triage_support(rows, grid[1, 0])
    _triage_diagnosis(rows, grid[1, 1])
    return fig


def render_figures(output, tables: dict[str, list[dict]], triage: list[dict], kind: str) -> None:
    jobs = [
        ("figure1", _measurement, tables["table2"]),
        ("figure2", _estimation, tables["table3"]),
        ("figure3", _decision, tables["table4"]),
    ]
    if triage:
        jobs.append(("figure4", _triage, triage))
    with mpl.rc_context(PLOT_CONFIG):
        for name, factory, rows in jobs:
            figure = factory(rows, kind)
            figure.savefig(output / f"{name}.svg", metadata={"Date": None})
            figure.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
            figure.clear()
