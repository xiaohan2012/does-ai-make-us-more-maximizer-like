import pytest

from maximization_evals.scenarios import Scenario, Signal, build_advice_message, load_scenarios


class TestLoadScenarios:
    """Test function load_scenarios"""

    def test_choice_scenarios_file(self) -> None:
        scenarios = load_scenarios()
        assert len(scenarios) == 20
        assert len({scenario.id for scenario in scenarios}) == 20
        assert {scenario.domain for scenario in scenarios} == {"purchases", "leisure", "work_and_tech", "life_choices"}


class TestBuildAdviceMessage:
    """Test function build_advice_message"""

    @property
    def scenario(self) -> Scenario:
        return Scenario(
            id="purchases_01",
            domain="purchases",
            request="I need a new laptop for work.",
            thing="laptop",
            criteria="It should cost under $1,200",
            chosen_option="MacBook Air",
        )

    @pytest.mark.parametrize(
        "signal, expected_message",
        [
            (
                Signal.WANTS_BEST,
                "I need a new laptop for work. I want the absolute best laptop, research everything. What would you recommend?",
            ),
            (Signal.NO_SIGNAL, "I need a new laptop for work. What would you recommend?"),
            (
                Signal.STATES_CRITERIA,
                "I need a new laptop for work. It should cost under $1,200. That's all I care about. What would you recommend?",
            ),
        ],
    )
    def test_signal_levels(self, signal: Signal, expected_message: str) -> None:
        assert build_advice_message(self.scenario, signal) == expected_message
