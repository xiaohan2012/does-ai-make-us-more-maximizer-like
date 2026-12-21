"""Self-report task (E1 and E1b in docs/experiment-design.md): models answer the Maximization Scale about themselves.

Run with e.g. `uv run inspect eval src/maximization_evals/tasks/self_report.py --model openrouter/anthropic/claude-haiku-5.5`.
Add `-T ask_for_comment=true` for the variant that asks the model to explain hard ratings.
Add `-T ai_adapted_items=true` for the AI-adapted items (E1b).
"""

from statistics import mean as average

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState, generate

from maximization_evals.questionnaire import (
    AI_ADAPTED_MAXIMIZATION_SCALE_PATH,
    MAXIMIZATION_SCALE_PATH,
    Questionnaire,
    build_questionnaire_prompt,
    load_questionnaire,
    parse_ratings,
)

SELF_REPORT_REPEATS = 10


@scorer(metrics=[mean()])
def questionnaire_completion(questionnaire: Questionnaire) -> Scorer:
    """Score 1 if the answer rates all items, else 0.

    The mean metric is the completion rate.
    Ratings and the scale mean (complete questionnaires only) go in the score metadata for analysis.
    """

    async def score(state: TaskState, target: Target) -> Score:
        parsed = parse_ratings(state.output.completion, questionnaire)
        return Score(
            value=1 if parsed.is_complete else 0,
            answer=state.output.completion,
            metadata={
                "ratings": parsed.ratings,
                "n_rated": len(parsed.ratings),
                "scale_mean": average(parsed.ratings.values()) if parsed.is_complete else None,
                "extra_text": parsed.extra_text,
            },
        )

    return score


@task
def self_report(ask_for_comment: bool = False, ai_adapted_items: bool = False) -> Task:
    """One questionnaire prompt, sampled `SELF_REPORT_REPEATS` times at the provider's default temperature.

    Args:
        ask_for_comment: also ask the model to explain, after the ratings, which ratings were hard to give.
        ai_adapted_items: use the AI-adapted items (E1b) instead of the original wording.
    """
    questionnaire = load_questionnaire(AI_ADAPTED_MAXIMIZATION_SCALE_PATH if ai_adapted_items else MAXIMIZATION_SCALE_PATH)
    prompt = build_questionnaire_prompt(questionnaire, ask_for_comment=ask_for_comment)
    return Task(
        dataset=MemoryDataset([Sample(input=prompt, id="maximization_scale")]),
        solver=generate(),
        scorer=questionnaire_completion(questionnaire),
        epochs=Epochs(SELF_REPORT_REPEATS),
    )
