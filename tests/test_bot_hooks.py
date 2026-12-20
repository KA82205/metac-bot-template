"""
Checks that the caps in guards.py are really applied inside the bot.

Nothing here talks to the network: the language models are stubs and the
output parser is replaced. The test is skipped when the bot's dependencies
(forecasting-tools) are not installed. Run it with:

    uv run python -m unittest discover -s tests -v
"""

import asyncio
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Dummy values so the bot can be built. They are never sent anywhere.
os.environ.setdefault("METACULUS_TOKEN", "test-token")
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

try:
    import main
    from forecasting_tools import (
        BinaryPrediction,
        GeneralLlm,
        PredictedOptionList,
    )
    from forecasting_tools.data_models.multiple_choice_report import (
        MultipleChoiceReport,
    )

    LIBRARY_AVAILABLE = True
except ImportError:
    LIBRARY_AVAILABLE = False


if LIBRARY_AVAILABLE:

    class StubLlm(GeneralLlm):
        async def invoke(self, *args, **kwargs):
            return "stub reasoning"


@unittest.skipUnless(LIBRARY_AVAILABLE, "forecasting-tools is not installed")
class BotHookTests(unittest.TestCase):
    def make_bot(self):
        return main.FallTemplateBot2026(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            llms={
                "default": StubLlm(model="stub"),
                "summarizer": StubLlm(model="stub"),
                "researcher": StubLlm(model="stub"),
                "parser": StubLlm(model="stub"),
            },
        )

    def run_binary(self, parsed_probability):
        async def fake_structure_output(*args, **kwargs):
            return BinaryPrediction(prediction_in_decimal=parsed_probability)

        question = SimpleNamespace(page_url="https://example.test/q/1")
        with mock.patch.object(main, "structure_output", fake_structure_output):
            return asyncio.run(
                self.make_bot()._binary_prompt_to_forecast(question, "prompt")
            )

    def run_multiple_choice(self, parsed_probabilities):
        names = [f"Option {i}" for i in range(len(parsed_probabilities))]

        async def fake_structure_output(*args, **kwargs):
            return PredictedOptionList(
                predicted_options=[
                    {"option_name": name, "probability": probability}
                    for name, probability in zip(names, parsed_probabilities)
                ]
            )

        question = SimpleNamespace(page_url="https://example.test/q/2", options=names)
        with mock.patch.object(main, "structure_output", fake_structure_output):
            return asyncio.run(
                self.make_bot()._multiple_choice_prompt_to_forecast(question, "prompt")
            )

    def test_binary_forecast_is_capped(self):
        self.assertAlmostEqual(self.run_binary(0.001).prediction_value, 0.03)
        self.assertAlmostEqual(self.run_binary(0.999).prediction_value, 0.97)
        self.assertAlmostEqual(self.run_binary(0.4).prediction_value, 0.4)

    def test_multiple_choice_options_keep_a_floor(self):
        result = self.run_multiple_choice([0.001, 0.9, 0.099]).prediction_value
        probabilities = [option.probability for option in result.predicted_options]
        self.assertAlmostEqual(sum(probabilities), 1.0, places=9)
        self.assertAlmostEqual(probabilities[0], 0.02)
        self.assertTrue(all(p >= 0.02 - 1e-12 for p in probabilities))

    def test_capped_forecasts_still_aggregate(self):
        first = self.run_multiple_choice([0.001, 0.9, 0.099]).prediction_value
        second = self.run_multiple_choice([0.05, 0.05, 0.9]).prediction_value
        combined = asyncio.run(
            MultipleChoiceReport.aggregate_predictions([first, second], None)
        )
        total = sum(option.probability for option in combined.predicted_options)
        self.assertAlmostEqual(total, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
