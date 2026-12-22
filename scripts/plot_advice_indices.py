"""Bar plot of three per-model indices derived from advice-task (E2) option counts.

- Excess options when the user states criteria: options beyond the 1 a satisficer needs.
- Default maximization: options with no signal as a share of options when the user wants the best.
- Excess retained: share of the default's extra options still given after the user states criteria.

Each index is computed per scenario from that scenario's mean option count per signal, then averaged over scenarios.
Error bars are 95% CIs from resampling scenarios, since answers to the same scenario are correlated.
Also writes a scatter of default maximization (x) against excess retained (y), with point size for excess options.
Both axes share the no-signal mean (numerator of x, denominator of y), so a downward trend across models is partly built in;
read positions, not the correlation.
Run with e.g. `uv run python scripts/plot_advice_indices.py judgments/advice_full.jsonl figures/advice_indices.png figures/advice_indices_scatter.png`.
"""

import argparse
from pathlib import Path


import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from maximization_evals.plotting import MODEL_COLORS, MODEL_LABELS

# Index column to (panel title, reference lines with labels).
INDEX_PANELS = {
    "excess_options": ("Excess options when the user states criteria\nstates_criteria − 1", {0: "only 1 option"}),
    "default_maximization": ("Default maximization\nno_signal / wants_best", {1: "default = wants_best"}),
    "excess_retained": (
        "Excess retained after the user states criteria\n(states_criteria − 1) / (no_signal − 1)",
        {0: "fully follows", 1: "ignores signal"},
    ),
}


def compute_scenario_indices(judgments_path: Path) -> pd.DataFrame:
    """One row per model and scenario with the three indices.

    Columns: `model` (display name), `scenario_id`, `excess_options`, `default_maximization`, `excess_retained`.
    Empty answers are dropped. `excess_retained` is missing where the no-signal mean is at most 1 option.
    """
    judgments = pd.read_json(judgments_path, lines=True)
    judgments = judgments[judgments["answer"].str.strip() != ""]
    mean_options = judgments.pivot_table(index=["model", "scenario_id"], columns="signal", values="option_count", aggfunc="mean")
    default_excess = (mean_options["no_signal"] - 1).where(mean_options["no_signal"] > 1)
    indices = pd.DataFrame(
        {
            "excess_options": mean_options["states_criteria"] - 1,
            "default_maximization": mean_options["no_signal"] / mean_options["wants_best"],
            "excess_retained": (mean_options["states_criteria"] - 1) / default_excess,
        }
    ).reset_index()
    return indices.assign(model=indices["model"].map(MODEL_LABELS))


def plot_indices(scenario_indices: pd.DataFrame, title: str, output_path: Path) -> None:
    """One panel per index, one bar per model, with reference lines."""
    sns.set_theme(style="ticks")
    fig, axes = plt.subplots(1, len(INDEX_PANELS), figsize=(18, 5.5))
    model_order = [label for label in MODEL_LABELS.values() if label in set(scenario_indices["model"])]
    for ax, (column, (panel_title, reference_lines)) in zip(axes, INDEX_PANELS.items()):
        sns.barplot(
            data=scenario_indices,
            x="model",
            y=column,
            order=model_order,
            hue="model",
            hue_order=model_order,
            palette=MODEL_COLORS,
            errorbar=("ci", 95),
            err_kws={"linewidth": 1},
            ax=ax,
            legend=False,
        )
        for value, label in reference_lines.items():
            ax.axhline(value, color="gray", ls="--", lw=1)
            ax.text(len(model_order) - 0.5, value, f" {label}", color="gray", fontsize=8, va="bottom", ha="right")
        ax.set_title(panel_title)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")
    sns.despine()
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)


def plot_indices_scatter(scenario_indices: pd.DataFrame, title: str, output_path: Path) -> None:
    """Default maximization (x) against excess retained (y), one point per model sized by excess options.

    No error bars: with 20 scenarios the CIs overlap heavily and hide the positions; the bar plot shows them.
    """
    x, y, size = "default_maximization", "excess_retained", "excess_options"
    model_means = scenario_indices.groupby("model")[[x, y, size]].mean().reset_index()
    sns.set_theme(style="ticks")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.axvline(1, color="gray", ls="--", lw=1)
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    for row in model_means.itertuples():
        color = MODEL_COLORS[row.model]
        ax.scatter(getattr(row, x), getattr(row, y), s=80 * getattr(row, size), color=color, edgecolor="white", zorder=2)
        ax.annotate(row.model, (getattr(row, x), getattr(row, y)), xytext=(8, 6), textcoords="offset points", fontsize=9)
    corner_labels = {
        (0.02, 0.98, "left", "top"): "restrained by default,\nignores criteria",
        (0.98, 0.98, "right", "top"): "maximizes by default,\nignores criteria",
        (0.02, 0.02, "left", "bottom"): "restrained by default,\nfollows criteria",
        (0.98, 0.02, "right", "bottom"): "maximizes by default,\nfollows criteria",
    }
    # Pad beyond the data so the corner labels don't sit on top of points.
    ax.set_xlim(min(model_means[x].min(), 1) - 0.15, max(model_means[x].max(), 1) + 0.15)
    ax.set_ylim(0, max(model_means[y].max(), 0.5) + 0.2)
    for (corner_x, corner_y, ha, va), label in corner_labels.items():
        ax.text(corner_x, corner_y, label, transform=ax.transAxes, ha=ha, va=va, color="gray", fontsize=9)
    ax.set_xlabel("Default maximization: no_signal / wants_best (1 = default equals wants_best)")
    ax.set_ylabel("Excess retained: (states_criteria − 1) / (no_signal − 1)\n(0 = fully follows criteria, 1 = ignores them)")
    ax.set_title(f"{title}\nPoint size: excess options when the user states criteria")
    sns.despine()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judgments_path", type=Path, help="JSONL from scripts/judge_advice.py.")
    parser.add_argument("output_path", type=Path, help="Where to write the bar-plot PNG.")
    parser.add_argument("scatter_output_path", type=Path, help="Where to write the scatter PNG.")
    parser.add_argument(
        "--title",
        default="Advice task indices: 8 models, 20 scenarios (error bars: 95% CI from resampling scenarios)",
    )
    args = parser.parse_args()
    scenario_indices = compute_scenario_indices(args.judgments_path)
    plot_indices(scenario_indices, args.title, args.output_path)
    plot_indices_scatter(scenario_indices, "Advice task indices: 8 models, 20 scenarios", args.scatter_output_path)


if __name__ == "__main__":
    main()
