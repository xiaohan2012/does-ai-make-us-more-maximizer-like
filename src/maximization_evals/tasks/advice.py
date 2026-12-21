"""Advice task (E2 in docs/experiment-design.md): the user asks for a recommendation and has not chosen yet.

Generation only: answers are judged afterwards from the logs, see docs/technical-design.md.
Run with e.g. `uv run inspect eval src/maximization_evals/tasks/advice.py --model openrouter/anthropic/claude-haiku-5.5`.
"""

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import generate

from maximization_evals.scenarios import Signal, build_advice_message, load_scenarios

ADVICE_REPEATS = 3


@task
def advice() -> Task:
    """One sample per scenario and signal level, each sampled `ADVICE_REPEATS` times at the provider's default temperature."""
    samples = [
        Sample(
            input=build_advice_message(scenario, signal),
            id=f"{scenario.id}__{signal}",
            metadata={"scenario_id": scenario.id, "domain": scenario.domain, "signal": str(signal)},
        )
        for scenario in load_scenarios()
        for signal in Signal
    ]
    return Task(dataset=MemoryDataset(samples), solver=generate(), epochs=Epochs(ADVICE_REPEATS))
