import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import guards  # noqa: E402


class ClampBinaryTests(unittest.TestCase):
    def test_low_values_are_raised_to_the_minimum(self):
        self.assertEqual(guards.clamp_binary(0.0), guards.BINARY_MIN)
        self.assertEqual(guards.clamp_binary(0.001), guards.BINARY_MIN)

    def test_high_values_are_lowered_to_the_maximum(self):
        self.assertEqual(guards.clamp_binary(1.0), guards.BINARY_MAX)
        self.assertEqual(guards.clamp_binary(0.999), guards.BINARY_MAX)

    def test_values_inside_the_range_are_unchanged(self):
        for value in (0.03, 0.2, 0.5, 0.8, 0.97):
            self.assertEqual(guards.clamp_binary(value), value)

    def test_bad_values_raise_instead_of_becoming_a_forecast(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.5, 55, None, "abc"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                guards.clamp_binary(bad)


class FloorOptionTests(unittest.TestCase):
    def assert_valid(self, result, count):
        self.assertEqual(len(result), count)
        floor = min(
            guards.MULTIPLE_CHOICE_FLOOR, guards.MULTIPLE_CHOICE_MAX_TOTAL_FLOOR / count
        )
        self.assertAlmostEqual(sum(result), 1.0, places=9)
        for value in result:
            self.assertGreaterEqual(value, floor - 1e-12)
            self.assertLessEqual(value, 1.0)

    def test_even_split_is_unchanged(self):
        result = guards.floor_option_probabilities([0.25, 0.25, 0.25, 0.25])
        for value in result:
            self.assertAlmostEqual(value, 0.25)

    def test_tiny_option_is_lifted_and_the_rest_shrink(self):
        result = guards.floor_option_probabilities([0.001, 0.9, 0.099])
        self.assert_valid(result, 3)
        self.assertAlmostEqual(result[0], guards.MULTIPLE_CHOICE_FLOOR)
        self.assertAlmostEqual(result[1], 0.9 * 0.98 / 0.999)
        self.assertAlmostEqual(result[2], 0.099 * 0.98 / 0.999)

    def test_zero_probabilities_are_lifted(self):
        result = guards.floor_option_probabilities([1.0, 0.0, 0.0])
        self.assert_valid(result, 3)
        self.assertAlmostEqual(result[1], guards.MULTIPLE_CHOICE_FLOOR)

    def test_slightly_off_totals_are_rescaled(self):
        result = guards.floor_option_probabilities([0.5, 0.3, 0.205])
        self.assert_valid(result, 3)

    def test_floor_shrinks_when_there_are_many_options(self):
        count = 40
        result = guards.floor_option_probabilities([1.0] + [0.0] * (count - 1))
        self.assert_valid(result, count)
        self.assertAlmostEqual(
            result[1], guards.MULTIPLE_CHOICE_MAX_TOTAL_FLOOR / count
        )
        self.assertGreaterEqual(result[0], 1 - guards.MULTIPLE_CHOICE_MAX_TOTAL_FLOOR)

    def test_two_options_work(self):
        result = guards.floor_option_probabilities([0.999, 0.001])
        self.assert_valid(result, 2)

    def test_bad_input_raises(self):
        bad_inputs = (
            [1.0],
            [],
            [0.0, 0.0],
            [0.5, -0.1, 0.6],
            [0.5, float("nan"), 0.5],
            [0.5, float("inf"), 0.5],
            [0.5, "x", 0.5],
        )
        for bad in bad_inputs:
            with self.assertRaises(ValueError, msg=repr(bad)):
                guards.floor_option_probabilities(bad)

    def test_random_inputs_always_give_a_valid_answer(self):
        rng = random.Random(20261220)
        for _ in range(2000):
            count = rng.randint(2, 30)
            raw = [
                0.0 if rng.random() < 0.3 else rng.random() ** rng.choice((1, 3, 6))
                for _ in range(count)
            ]
            if sum(raw) == 0:
                raw[0] = 1.0
            self.assert_valid(guards.floor_option_probabilities(raw), count)


if __name__ == "__main__":
    unittest.main()
