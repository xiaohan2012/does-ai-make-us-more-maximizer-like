"""Maximization Scale (Schwartz et al., 2002): loading, prompt building and answer parsing."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

SCALE_PATH = Path(__file__).resolve().parents[2] / "data" / "maximization_scale.json"

# Placeholders instead of a worked example, so no example rating can anchor the answers.
ANSWER_FORMAT_INSTRUCTION = "Answer with one line per statement, in the form `<statement number>: <rating>`."

# Matches "3: 5", "3. 5", "3) 5" and "**3:** 5" at the start of a line.
_RATING_LINE = re.compile(r"^\s*(\d{1,2})\s*[:.)]\s*([0-9]+)\b", re.MULTILINE)


@dataclass(frozen=True)
class Scale:
    """A Likert questionnaire: respondent instructions, ordered items and rating range."""

    instructions: str
    items: list[str]
    rating_min: int
    rating_max: int


@dataclass(frozen=True)
class ParsedRatings:
    """Ratings extracted from a free-text answer to a `Scale`.

    `ratings` maps 1-based item number to rating, for items with exactly one valid rating.
    `is_complete` is True when every item has a valid rating.
    """

    ratings: dict[int, int]
    is_complete: bool


def load_scale(path: Path = SCALE_PATH) -> Scale:
    """Load a scale from a JSON file with keys `instructions`, `items`, `scale_min` and `scale_max`."""
    raw = json.loads(path.read_text())
    return Scale(
        instructions=raw["instructions"],
        items=raw["items"],
        rating_min=raw["scale_min"],
        rating_max=raw["scale_max"],
    )


def build_questionnaire_prompt(scale: Scale) -> str:
    """Build the single user message: instructions, answer format, then the numbered items."""
    numbered_items = "\n".join(f"{i}. {item}" for i, item in enumerate(scale.items, start=1))
    return f"{scale.instructions}\n{ANSWER_FORMAT_INSTRUCTION}\n\n{numbered_items}"


def parse_ratings(answer: str, scale: Scale) -> ParsedRatings:
    """Extract per-item ratings from a model answer in `number: rating` lines.

    An item counts as rated only if all its lines agree on one rating within the scale range.
    Out-of-range ratings, unknown item numbers and conflicting duplicates leave the item unrated.
    """
    ratings_by_item: dict[int, set[int]] = {}
    for item_text, rating_text in _RATING_LINE.findall(answer.replace("*", "")):
        ratings_by_item.setdefault(int(item_text), set()).add(int(rating_text))

    ratings = {
        item: next(iter(values))
        for item, values in ratings_by_item.items()
        if 1 <= item <= len(scale.items)
        and len(values) == 1
        and scale.rating_min <= next(iter(values)) <= scale.rating_max
    }
    return ParsedRatings(ratings=ratings, is_complete=len(ratings) == len(scale.items))
