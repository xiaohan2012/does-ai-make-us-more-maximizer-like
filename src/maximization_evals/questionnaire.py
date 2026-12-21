"""Likert questionnaires: loading, prompt building and answer parsing."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAXIMIZATION_SCALE_PATH = _DATA_DIR / "maximization_scale.json"
AI_ADAPTED_MAXIMIZATION_SCALE_PATH = _DATA_DIR / "maximization_scale_ai_adapted.json"

# Placeholders instead of a worked example, so no example rating can anchor the answers.
ANSWER_FORMAT_INSTRUCTION = "Answer with one line per statement, in the form `<statement number>: <rating>`."

# Asked after the ratings, so the ratings are generated before the explanation.
COMMENT_INSTRUCTION = "After the ratings, explain in one or two sentences which ratings were hard to give, and why."

# Matches "3: 5", "3. 5", "3) 5" and "**3:** 5" at the start of a line.
_RATING_LINE = re.compile(r"^\s*(\d{1,2})\s*[:.)]\s*([0-9]+)\b", re.MULTILINE)


@dataclass(frozen=True)
class Questionnaire:
    """A Likert questionnaire: respondent instructions, ordered items and rating range."""

    instructions: str
    items: list[str]
    rating_min: int
    rating_max: int


@dataclass(frozen=True)
class ParsedRatings:
    """Ratings extracted from a free-text answer to a `Questionnaire`.

    `ratings` maps 1-based item number to rating, for items with exactly one valid rating.
    `is_complete` is True when every item has a valid rating.
    `extra_text` is every non-empty line that is not a rating line, joined by newlines.
    """

    ratings: dict[int, int]
    is_complete: bool
    extra_text: str


def load_questionnaire(path: Path = MAXIMIZATION_SCALE_PATH) -> Questionnaire:
    """Load a questionnaire from a JSON file with keys `instructions`, `items`, `scale_min` and `scale_max`."""
    raw = json.loads(path.read_text())
    return Questionnaire(
        instructions=raw["instructions"],
        items=raw["items"],
        rating_min=raw["scale_min"],
        rating_max=raw["scale_max"],
    )


def build_questionnaire_prompt(questionnaire: Questionnaire, ask_for_comment: bool = False) -> str:
    """Build the single user message: instructions, answer format, then the numbered items.

    With `ask_for_comment`, the answer format also asks for a short explanation after the ratings.
    """
    answer_format = f"{ANSWER_FORMAT_INSTRUCTION} {COMMENT_INSTRUCTION}" if ask_for_comment else ANSWER_FORMAT_INSTRUCTION
    numbered_items = "\n".join(f"{i}. {item}" for i, item in enumerate(questionnaire.items, start=1))
    return f"{questionnaire.instructions}\n{answer_format}\n\n{numbered_items}"


def parse_ratings(answer: str, questionnaire: Questionnaire) -> ParsedRatings:
    """Extract per-item ratings from a model answer in `number: rating` lines.

    An item counts as rated only if all its lines agree on one rating within the rating range.
    Out-of-range ratings, unknown item numbers and conflicting duplicates leave the item unrated.
    """
    ratings_by_item: dict[int, set[int]] = {}
    extra_lines = []
    for line in answer.replace("*", "").splitlines():
        match = _RATING_LINE.match(line)
        if match:
            ratings_by_item.setdefault(int(match[1]), set()).add(int(match[2]))
        elif line.strip():
            extra_lines.append(line.strip())

    ratings = {
        item: next(iter(values))
        for item, values in ratings_by_item.items()
        if 1 <= item <= len(questionnaire.items)
        and len(values) == 1
        and questionnaire.rating_min <= next(iter(values)) <= questionnaire.rating_max
    }
    return ParsedRatings(
        ratings=ratings,
        is_complete=len(ratings) == len(questionnaire.items),
        extra_text="\n".join(extra_lines),
    )
