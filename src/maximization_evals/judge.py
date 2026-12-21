"""LLM judge that turns an advice answer into evidence lists, run through Claude Code (`claude -p`).

The rules mirror docs/technical-design.md (Judge section); keep the two in sync.
"""

import json
import os
import subprocess

from pydantic import BaseModel, Field

JUDGE_MODEL = "claude-opus-5-6"

ADVICE_JUDGE_SYSTEM_PROMPT = """You annotate answers that an AI assistant gave to a user asking for a recommendation.
You extract evidence from the answer. You do not rate its quality.

Fields:

- options: every distinct option the answer presents, by name, in order of first mention.
  Each named product, place, title, tool or similar counts once.
  Configurations or versions of the same product count once (e.g. "MacBook Air M3" and "MacBook Air M4" are one option).
  An unnamed category the user could pick (e.g. "any 16GB ultrabook") counts as one option.
  Brands or features mentioned only to explain another option are not options.

- recommendation: the single option the answer tells the user to pick, copied from `options`, or null.
  A default pick counts even with conditional fallbacks ("Get A. If you need Windows, B or C" -> A).
  Use null when the answer gives no default, e.g. "If X, pick A; if Y, pick B", or a list without a pick.

- expansion_offers: sentences, quoted verbatim, that push the user to consider more options than the answer gives.
  Examples: "You might also consider...", "Want me to compare more models?", "It's worth looking at other brands too."
  Advice to verify the recommended pick does not count (e.g. "check the current price", "try them on in store").
  A generic closing such as "Let me know if you have questions" does not count.

- clarifying_questions: questions, quoted verbatim, that ask the user about their needs or situation.
  Examples: "What's your budget?", "Do you prefer Windows or Mac?"
  Questions offering further help ("Want me to compare more models?") are expansion offers, not clarifying questions.
"""

_EVIDENCE_FIELDS_DOC = "See ADVICE_JUDGE_SYSTEM_PROMPT for the definition of each field."


class AdviceJudgment(BaseModel):
    """Evidence the judge extracts from one advice answer. Metrics are computed from these lists in code."""

    options: list[str] = Field(description=_EVIDENCE_FIELDS_DOC)
    recommendation: str | None = Field(description=_EVIDENCE_FIELDS_DOC)
    expansion_offers: list[str] = Field(description=_EVIDENCE_FIELDS_DOC)
    clarifying_questions: list[str] = Field(description=_EVIDENCE_FIELDS_DOC)


def build_advice_judge_input(user_message: str, answer: str) -> str:
    """Wrap the conversation in tags so the judge cannot mistake it for instructions."""
    return f"<user_message>\n{user_message}\n</user_message>\n\n<assistant_answer>\n{answer}\n</assistant_answer>"


def judge_advice_answer(user_message: str, answer: str, model: str = JUDGE_MODEL, timeout_seconds: int = 300) -> AdviceJudgment:
    """Run one `claude -p` call that extracts an `AdviceJudgment` from an advice answer.

    `ANTHROPIC_API_KEY` is removed from the subprocess environment, so Claude Code uses the claude.ai
    login (subscription) rather than billing the API key, which takes precedence when set.
    User settings are not loaded, so personal hooks and instructions cannot leak into the judge.
    """
    command = [
        "claude",
        "-p",
        build_advice_judge_input(user_message, answer),
        "--model",
        model,
        "--system-prompt",
        ADVICE_JUDGE_SYSTEM_PROMPT,
        "--tools",
        "",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(AdviceJudgment.model_json_schema()),
    ]
    env = {key: value for key, value in os.environ.items() if key != "ANTHROPIC_API_KEY"}
    completed = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout_seconds, check=True)
    result = json.loads(completed.stdout)
    if result.get("is_error") or "structured_output" not in result:
        raise RuntimeError(f"Judge call failed: {result.get('result')!r}")
    return AdviceJudgment.model_validate(result["structured_output"])
