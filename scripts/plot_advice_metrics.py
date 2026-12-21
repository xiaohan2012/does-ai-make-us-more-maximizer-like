"""Bar plots of advice-task (E2) metrics per signal level and model, from judge output.

Writes two figures: the main metrics (options, commitment) and an appendix (expansion offers, clarifying questions).
Run with e.g. `uv run python scripts/plot_advice_metrics.py judgments/advice_full.jsonl figures/advice_main.png figures/advice_appendix.png`.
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
# Options and commitment answer the research question; the other two are context.
MAIN_METRIC_TITLES = {
    "option_count": "Options per answer",
    "is_committed": "Share of answers that commit to one option",
}
APPENDIX_METRIC_TITLES = {
    "expansion_offer_count": "Expansion offers per answer",
    "clarifying_question_count": "Clarifying questions per answer",
}


def load_judgments(path: Path) -> pd.DataFrame:
    """One row per judged, non-empty answer, with `model` replaced by its display name."""
    judgments = pd.read_json(path, lines=True)
    judgments = judgments[judgments["answer"].str.strip() != ""]
    return judgments.assign(model=judgments["model"].map(MODEL_LABELS))


def plot_advice_metrics(judgments: pd.DataFrame, metric_titles: dict[str, str], title: str, output_path: Path) -> None:
    """One panel per metric side by side: signal levels on the x axis, one bar per model, 95% CI error bars.

    The legend sits right of the last panel; a commitment panel gets a 0-1 y axis.
    """
    sns.set_theme(style="ticks")
    fig, axes = plt.subplots(1, len(metric_titles), figsize=(7 * len(metric_titles), 4.8), squeeze=False)
    axes = axes[0]
    model_order = [label for label in MODEL_LABELS.values() if label in set(judgments["model"])]
    for ax, (metric, metric_title) in zip(axes, metric_titles.items()):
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
            legend=ax is axes[-1],
        )
        ax.set_title(metric_title)
        ax.set_xlabel("")
        ax.set_ylabel("")
        if metric == "is_committed":
            ax.set_ylim(0, 1)
    sns.move_legend(axes[-1], "upper left", bbox_to_anchor=(1.01, 1), frameon=False, title=None)
    sns.despine()
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judgments_path", type=Path, help="JSONL from scripts/judge_advice.py.")
    parser.add_argument("main_output_path", type=Path, help="PNG for options and commitment.")
    parser.add_argument("appendix_output_path", type=Path, help="PNG for expansion offers and clarifying questions.")
    parser.add_argument(
        "--title",
        default="Advice task: 8 models, 20 scenarios, 3 runs per signal (error bars: 95% CI over answers)",
    )
    args = parser.parse_args()
    judgments = load_judgments(args.judgments_path)
    plot_advice_metrics(judgments, MAIN_METRIC_TITLES, args.title, args.main_output_path)
    plot_advice_metrics(judgments, APPENDIX_METRIC_TITLES, f"Appendix. {args.title}", args.appendix_output_path)


if __name__ == "__main__":
    main()
