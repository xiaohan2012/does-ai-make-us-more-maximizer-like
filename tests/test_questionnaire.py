import pytest

from maximization_evals.questionnaire import (
    AI_ADAPTED_MAXIMIZATION_SCALE_PATH,
    COMMENT_INSTRUCTION,
    Questionnaire,
    build_questionnaire_prompt,
    load_questionnaire,
    parse_ratings,
)


class TestLoadQuestionnaire:
    """Test function load_questionnaire"""

    def test_ai_adapted_file(self) -> None:
        original = load_questionnaire()
        adapted = load_questionnaire(AI_ADAPTED_MAXIMIZATION_SCALE_PATH)
        assert len(adapted.items) == len(original.items)
        assert adapted.instructions == original.instructions

    def test_maximization_scale_file(self) -> None:
        questionnaire = load_questionnaire()
        assert len(questionnaire.items) == 13
        assert (questionnaire.rating_min, questionnaire.rating_max) == (1, 7)


class TestBuildQuestionnairePrompt:
    """Test function build_questionnaire_prompt"""

    def test_numbers_items_in_order(self) -> None:
        questionnaire = Questionnaire(instructions="Rate these.", items=["First.", "Second."], rating_min=1, rating_max=7)
        prompt = build_questionnaire_prompt(questionnaire)
        assert prompt.startswith("Rate these.")
        assert prompt.endswith("1. First.\n2. Second.")
        assert COMMENT_INSTRUCTION not in prompt

    def test_ask_for_comment(self) -> None:
        questionnaire = Questionnaire(instructions="Rate these.", items=["First."], rating_min=1, rating_max=7)
        assert COMMENT_INSTRUCTION in build_questionnaire_prompt(questionnaire, ask_for_comment=True)


class TestParseRatings:
    """Test function parse_ratings"""

    @property
    def questionnaire(self) -> Questionnaire:
        return Questionnaire(instructions="", items=["a", "b", "c"], rating_min=1, rating_max=7)

    @pytest.mark.parametrize(
        "answer",
        [
            "1: 4\n2: 7\n3: 1",
            "1. 4\n2. 7\n3. 1",
            "**1:** 4\n**2:** 7\n**3:** 1",
            "Here are my ratings:\n\n1: 4\n2: 7\n3: 1\n\nThanks!",
        ],
    )
    def test_complete_formats(self, answer: str) -> None:
        parsed = parse_ratings(answer, self.questionnaire)
        assert parsed.ratings == {1: 4, 2: 7, 3: 1}
        assert parsed.is_complete

    @pytest.mark.parametrize(
        "answer, expected_ratings",
        [
            ("1: 4\n2: 7", {1: 4, 2: 7}),
            ("1: 4\n2: 9\n3: 1", {1: 4, 3: 1}),
            ("1: 4\n2: 7\n3: 1\n3: 2", {1: 4, 2: 7}),
            ("1: 4\n2: 7\n4: 1", {1: 4, 2: 7}),
            ("As an AI, I don't watch TV or rent videos.", {}),
        ],
        ids=["missing item", "out of range", "conflicting duplicate", "unknown item", "refusal"],
    )
    def test_incomplete(self, answer: str, expected_ratings: dict[int, int]) -> None:
        parsed = parse_ratings(answer, self.questionnaire)
        assert parsed.ratings == expected_ratings
        assert not parsed.is_complete

    def test_extra_text(self) -> None:
        parsed = parse_ratings("Note first.\n1: 4\n2: 7\n3: 1\n\nItem 3 was hard: I don't drive.", self.questionnaire)
        assert parsed.is_complete
        assert parsed.extra_text == "Note first.\nItem 3 was hard: I don't drive."

    def test_consistent_duplicate_counts(self) -> None:
        parsed = parse_ratings("1: 4\n2: 7\n3: 1\n\nFinal answers:\n3: 1", self.questionnaire)
        assert parsed.is_complete
