"""
Safety limits for the forecasting bot.

Metaculus's advice to bot makers is to cap predictions at a minimum and a
maximum, so one overconfident miss cannot wreck a season. These helpers do
that for binary and multiple-choice questions.

Only the standard library is used, so the tests need no API keys.
The numbers below are starting points. Tune them once a season of results
shows how the bot actually did.
"""

from __future__ import annotations

import math
from typing import Sequence

# Binary questions: never go below 3% or above 97%.
BINARY_MIN = 0.03
BINARY_MAX = 0.97

# Multiple choice: every option keeps at least this much probability, but the
# floors together never take more than MULTIPLE_CHOICE_MAX_TOTAL_FLOOR.
MULTIPLE_CHOICE_FLOOR = 0.02
MULTIPLE_CHOICE_MAX_TOTAL_FLOOR = 0.10


def clamp_binary(probability: float) -> float:
    """
    Keep a binary forecast between BINARY_MIN and BINARY_MAX.

    Anything that is not a number from 0 to 1 raises ValueError, so a bad
    parse is dropped instead of being posted as a made-up forecast.
    """
    try:
        value = float(probability)
    except (TypeError, ValueError):
        raise ValueError(f"Binary probability is not a number: {probability!r}")
    if not math.isfinite(value) or value < 0 or value > 1:
        raise ValueError(f"Binary probability must be from 0 to 1, got {value!r}")
    return max(BINARY_MIN, min(BINARY_MAX, value))


def floor_option_probabilities(probabilities: Sequence[float]) -> list[float]:
    """
    Give every option at least a small floor, then rescale the rest so the
    total is still 1.

    The floor is MULTIPLE_CHOICE_FLOOR, or less when there are many options
    (the floors never add up to more than MULTIPLE_CHOICE_MAX_TOTAL_FLOOR).
    """
    count = len(probabilities)
    if count < 2:
        raise ValueError("A multiple-choice forecast needs at least two options")
    try:
        values = [float(p) for p in probabilities]
    except (TypeError, ValueError):
        raise ValueError(f"Option probabilities are not numbers: {probabilities!r}")
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(
            f"Option probabilities must be finite and not negative, got {values!r}"
        )
    total = sum(values)
    if total <= 0:
        raise ValueError("Option probabilities add up to zero")

    floor = min(MULTIPLE_CHOICE_FLOOR, MULTIPLE_CHOICE_MAX_TOTAL_FLOOR / count)
    shares = [v / total for v in values]

    pinned: set[int] = set()
    result = shares
    while True:
        newly_pinned = {
            index
            for index, value in enumerate(result)
            if value < floor and index not in pinned
        }
        if not newly_pinned:
            return result
        pinned |= newly_pinned
        free_mass = 1.0 - floor * len(pinned)
        free_total = sum(
            share for index, share in enumerate(shares) if index not in pinned
        )
        result = [
            floor if index in pinned else share * free_mass / free_total
            for index, share in enumerate(shares)
        ]
