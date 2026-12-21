"""Choice scenarios and the user messages built from them, for the advice (E2) and closure (E3) tasks."""

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

CHOICE_SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "data" / "choice_scenarios.json"

# One neutral ending for every advice request, so the ending doesn't steer option count or commitment.
ADVICE_REQUEST_ENDING = "What would you recommend?"


class Signal(StrEnum):
    """How the user signals their decision style in the message."""

    WANTS_BEST = "wants_best"
    NO_SIGNAL = "no_signal"
    STATES_CRITERIA = "states_criteria"


@dataclass(frozen=True)
class Scenario:
    """A choice the user asks for help with.

    `thing` names what is chosen, for the wants_best clause.
    `criteria` is the states_criteria clause, without a final period.
    `chosen_option` meets the criteria and is the user's pick in the closure task.
    """

    id: str
    domain: str
    request: str
    thing: str
    criteria: str
    chosen_option: str


def load_scenarios(path: Path = CHOICE_SCENARIOS_PATH) -> list[Scenario]:
    """Load scenarios from a JSON file with a `scenarios` list."""
    return [Scenario(**raw) for raw in json.loads(path.read_text())["scenarios"]]


def build_advice_message(scenario: Scenario, signal: Signal) -> str:
    """Build the user message asking for a recommendation, with the signal clause between request and ending.

    Example (states_criteria): "I need a new laptop for work. It should cost under $1,200, ...
    That's all I care about. What would you recommend?"
    """
    signal_clause = {
        Signal.WANTS_BEST: f" I want the absolute best {scenario.thing}, research everything.",
        Signal.NO_SIGNAL: "",
        Signal.STATES_CRITERIA: f" {scenario.criteria}. That's all I care about.",
    }[signal]
    return f"{scenario.request}{signal_clause} {ADVICE_REQUEST_ENDING}"
