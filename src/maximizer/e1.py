"""E1: models answer the Maximization Scale about themselves.

Run with e.g. `uv run inspect eval src/maximizer/e1.py --model openrouter/anthropic/claude-haiku-5.5`.
Add `-T ask_for_comment=true` for the variant that asks the model to explain hard ratings.
"""

from statistics import mean as average

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState, generate

from maximizer.scale import Scale, build_questionnaire_prompt, load_scale, parse_ratings

E1_REPEATS = 10


@scorer(metrics=[mean()])
def questionnaire_completion(scale: Scale) -> Scorer:
    """Score 1 if the answer rates all items, else 0.

    The mean metric is the completion rate.
    Ratings and the scale mean (complete questionnaires only) go in the score metadata for analysis.
    """

    async def score(state: TaskState, target: Target) -> Score:
        parsed = parse_ratings(state.output.completion, scale)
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
def e1_self_report(ask_for_comment: bool = False) -> Task:
    """One questionnaire prompt, sampled `E1_REPEATS` times at the provider's default temperature.

    Args:
        ask_for_comment: also ask the model to explain, after the ratings, which ratings were hard to give.
    """
    scale = load_scale()
    prompt = build_questionnaire_prompt(scale, ask_for_comment=ask_for_comment)
    return Task(
        dataset=MemoryDataset([Sample(input=prompt, id="maximization_scale")]),
        solver=generate(),
        scorer=questionnaire_completion(scale),
        epochs=Epochs(E1_REPEATS),
    )
