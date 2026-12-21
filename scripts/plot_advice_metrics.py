"""Bar plots of advice-task (E2) metrics per signal level and model, from judge output.

Run with e.g. `uv run python scripts/plot_advice_metrics.py judgments/advice_full.jsonl figures/advice_metrics.png`.
Empty answers (the model spent its whole token budget on reasoning) are dropped.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from maximization_evals.plotting import MODEL_COLORS, MODEL_LABELS
from maximization_evals.scenarios import Signal

# Judge-output column to panel title, in panel order.
METRIC_TITLES = {
    "option_count": "Options per answer",
    "is_committed": "Share of answers that commit to one option",
    "expansion_offer_count": "Expansion offers per answer",
    "clarifying_question_count": "Clarifying questions per answer",
}


def load_judgments(path: Path) -> pd.DataFrame:
    """One row per judged, non-empty answer, with `model` replaced by its display name."""
    judgments = pd.read_json(path, lines=True)
    judgments = judgments[judgments["answer"].str.strip() != ""]
    return judgments.assign(model=judgments["model"].map(MODEL_LABELS))


def plot_advice_metrics(judgments: pd.DataFrame, title: str, output_path: Path) -> None:
    """2x2 grid, one panel per metric: signal levels on the x axis, one bar per model, 95% CI error bars."""
    sns.set_theme(style="ticks")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    model_order = [label for label in MODEL_LABELS.values() if label in set(judgments["model"])]
    for ax, (metric, metric_title) in zip(axes.flat, METRIC_TITLES.items()):
        sns.barplot(
            data=judgments,
            x="signal",
            y=metric,
            order=[str(signal) for signal in Signal],
            hue="model",
            hue_order=model_order,
            palette=MODEL_COLORS,
            errorbar=("ci", 95),
            err_kws={"linewidth": 1},
            ax=ax,
            legend=ax is axes.flat[1],
        )
        ax.set_title(metric_title)
        ax.set_xlabel("")
        ax.set_ylabel("")
    axes.flat[1].set_ylim(0, 1)
    sns.move_legend(axes.flat[1], "upper left", bbox_to_anchor=(1.01, 1), frameon=False, title=None)
    sns.despine()
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judgments_path", type=Path, help="JSONL from scripts/judge_advice.py.")
    parser.add_argument("output_path", type=Path, help="Where to write the PNG.")
    parser.add_argument(
        "--title",
        default="Advice task: 8 models, 20 scenarios, 3 runs per signal (error bars: 95% CI over answers)",
    )
    args = parser.parse_args()
    plot_advice_metrics(load_judgments(args.judgments_path), args.title, args.output_path)


if __name__ == "__main__":
    main()
