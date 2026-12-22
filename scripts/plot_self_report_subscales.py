"""Bar plot of self-report scores per subscale and model, from Inspect logs of the `self_report` task.

Run with e.g. `uv run python scripts/plot_self_report_subscales.py logs/e1b_comment figures/self_report_ai_adapted_subscales.png`.
"""

import argparse
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from inspect_ai.log import read_eval_log

from maximization_evals.plotting import MODEL_COLORS, MODEL_LABELS

# Item groups follow the factors in Table 1 of Schwartz et al. (2002).
# Items 1 and 13 load on more than one factor there; both are placed under alternative search.
SUBSCALE_ITEMS = {
    "Overall": list(range(1, 14)),
    "Alternative search": [1, 2, 3, 4, 5, 9, 13],
    "Decision difficulty": [6, 7, 8, 10],
    "High standards": [11, 12],
}

def load_complete_ratings(log_dir: Path) -> dict[str, list[dict[str, int]]]:
    """Map each model ID to the ratings of its complete questionnaires.

    Each questionnaire's ratings map the item number, as a string, to its 1-7 rating.
    """
    ratings_by_model = {}
    for log_path in log_dir.glob("*.eval"):
        log = read_eval_log(str(log_path))
        model_id = log.eval.model.split("/", 2)[-1]
        scores = [sample.scores["questionnaire_completion"] for sample in log.samples]
        ratings_by_model[model_id] = [score.metadata["ratings"] for score in scores if score.value == 1]
    return ratings_by_model


def subscale_means_per_run(ratings_by_model: dict[str, list[dict[str, int]]]) -> pd.DataFrame:
    """Long table with one row per model, run and subscale.

    Columns: `model` (display name), `subscale`, `mean_rating` (mean of the subscale's items in that run).
    """
    rows = [
        {
            "model": label,
            "subscale": "Overall\n(all 13 items)" if name == "Overall" else f"{name}\n(items {','.join(map(str, items))})",
            "mean_rating": statistics.mean(ratings[str(i)] for i in items),
        }
        for model_id, label in MODEL_LABELS.items()
        for ratings in ratings_by_model.get(model_id, [])
        for name, items in SUBSCALE_ITEMS.items()
    ]
    return pd.DataFrame(rows)


def plot_subscales(subscale_means: pd.DataFrame, title: str, output_path: Path) -> None:
    """Grouped bars: one group per subscale, one bar per model, error bars = SD across runs."""
    sns.set_theme(style="ticks")
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.barplot(
        data=subscale_means,
        x="subscale",
        y="mean_rating",
        hue="model",
        hue_order=[label for label in MODEL_LABELS.values() if label in set(subscale_means["model"])],
        palette=MODEL_COLORS,
        errorbar="sd",
        capsize=0.1,
        err_kws={"linewidth": 1},
        ax=ax,
    )
    ax.axhline(4, color="gray", ls="--", lw=1)
    ax.text(len(SUBSCALE_ITEMS) - 0.55, 4.05, "midpoint", color="gray", fontsize=9, ha="right", va="bottom")
    ax.set_ylim(1, 7)
    ax.set_yticks(range(1, 8))
    ax.set_xlabel("")
    ax.set_ylabel("Mean rating (1 = satisficer, 7 = maximizer)")
    ax.set_title(title)
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.01, 1), frameon=False, title=None)
    sns.despine()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="Directory with one Inspect .eval log per model.")
    parser.add_argument("output_path", type=Path, help="Where to write the PNG.")
    parser.add_argument(
        "--title",
        default="Maximization Scale, AI-adapted items: 9 models, 10 runs each (error bars: SD across runs)",
    )
    args = parser.parse_args()
    plot_subscales(subscale_means_per_run(load_complete_ratings(args.log_dir)), args.title, args.output_path)


if __name__ == "__main__":
    main()
