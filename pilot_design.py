"""Exact fixed-mask-budget geometry and reproducible offline pilot selection."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np


def worst_frequency_spread(pilots: np.ndarray, survivors: int) -> float:
    """Minimum centered sum of squares over surviving sets of the given size."""
    ordered = np.sort(pilots).astype(float)
    ordered -= ordered[0]
    prefix = np.r_[0.0, np.cumsum(ordered)]
    squared_prefix = np.r_[0.0, np.cumsum(ordered**2)]
    sums = prefix[survivors:] - prefix[:-survivors]
    squared_sums = squared_prefix[survivors:] - squared_prefix[:-survivors]
    return float(np.min(squared_sums - (sums**2) / survivors))


def phase_table(delay: np.ndarray, n_tones: int) -> np.ndarray:
    return np.remainder(delay[:, None] * np.arange(n_tones), 1.0)


def worst_ambiguity(
    turns: np.ndarray, pilots: np.ndarray, survivors: int, *, witness: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Maximum absolute normalized correlation per delay, over all survivor masks."""
    phases = turns[:, pilots]
    phasors = np.exp(2j * np.pi * phases)
    if survivors == len(pilots):
        values = np.abs(phasors.mean(axis=1))
        return (values, np.broadcast_to(pilots, phases.shape)) if witness else values

    order = np.argsort(phases, axis=1, kind="stable")
    sorted_phasors = np.take_along_axis(phasors, order, axis=1)
    wrapped = np.concatenate((sorted_phasors, sorted_phasors[:, :survivors - 1]), axis=1)
    prefix = np.pad(np.cumsum(wrapped, axis=1), ((0, 0), (1, 0)))
    window_magnitudes = np.abs(prefix[:, survivors:] - prefix[:, :-survivors]) / survivors
    values = np.max(window_magnitudes, axis=1)
    if witness:
        starts = np.argmax(window_magnitudes, axis=1)
        positions = (starts[:, None] + np.arange(survivors)) % len(pilots)
        return values, np.sort(pilots[np.take_along_axis(order, positions, axis=1)], axis=1)
    return values


def ambiguity_certificate(
    delays: np.ndarray, turns: np.ndarray, pilots: np.ndarray, survivors: int
) -> dict:
    """Enclose the continuous maximum from endpoint-inclusive grid samples."""
    profile, witnesses = worst_ambiguity(turns, pilots, survivors, witness=True)
    peak = int(np.argmax(profile))
    lower = min(1.0, float(profile[peak]))
    aperture = int(np.ptp(pilots))
    grid_gap = float(np.max(np.diff(delays)))
    # |d² rho² / d delay²| <= 2 pi² aperture² by the variance bound.
    upper = min(1.0, float(np.sqrt(lower**2 + (np.pi * aperture * grid_gap / 2)**2)))
    return {
        "lower": lower,
        "upper": upper,
        "peak_delay": float(delays[peak]),
        "peak_survivors": witnesses[peak].tolist(),
    }


def check_against_enumeration(turns: np.ndarray, pilots: np.ndarray, survivors: int) -> float:
    """Cross-check both sorting identities against every mask on a supplied grid."""
    masks = np.array(list(combinations(range(len(pilots)), survivors)))
    selector = np.zeros((len(pilots), len(masks)))
    np.put_along_axis(selector, masks.T, 1.0, axis=0)
    phasors = np.exp(2j * np.pi * turns[:, pilots])
    expected = np.max(np.abs(phasors @ selector) / survivors, axis=1)
    error = float(np.max(np.abs(worst_ambiguity(turns, pilots, survivors) - expected)))
    subsets = pilots[masks]
    centered = subsets - subsets.mean(axis=1, keepdims=True)
    expected_spread = float(np.min(np.sum(centered**2, axis=1)))
    if error > 1e-12 or not np.isclose(worst_frequency_spread(pilots, survivors), expected_spread):
        raise AssertionError("Sorting identities disagreed with mask enumeration")
    return error


@dataclass(frozen=True)
class SearchResult:
    pilots: np.ndarray
    score: float
    evaluated: int


def make_starts(
    n_tones: int, uniform: np.ndarray, survivors: int, floor: float, restarts: int, seed: int
) -> list[np.ndarray]:
    """Return feasible starting points with both band edges held fixed."""
    starts = [uniform]
    rng = np.random.default_rng(seed)
    interior = np.arange(1, n_tones - 1)
    for _ in range(100 * restarts):
        if len(starts) == restarts:
            break
        draws = np.sort(rng.choice(interior, len(uniform) - 2, replace=False))
        pilots = np.r_[0, draws, n_tones - 1]
        if worst_frequency_spread(pilots, survivors) >= floor:
            starts.append(pilots)
    if len(starts) != restarts:
        raise ValueError("Unable to generate the requested number of feasible starts")
    return starts


def swap_search(
    objective: Callable[[np.ndarray], float],
    starts: list[np.ndarray],
    survivors: int,
    floor: float,
    proposals: int,
    seed: int,
) -> SearchResult:
    """Run independent hill-climbing restarts and keep the best feasible result."""
    best = SearchResult(starts[0], np.inf, 0)
    evaluations = 0
    for restart, start in enumerate(starts):
        rng = np.random.default_rng(seed + restart)
        current = start.copy()
        score = objective(current)
        evaluations += 1
        for _ in range(proposals):
            location = rng.integers(1, len(current) - 1)
            candidate_tone = rng.integers(1, current[-1])
            if candidate_tone in current:
                continue
            proposal = current.copy()
            proposal[location] = candidate_tone
            proposal.sort()
            if worst_frequency_spread(proposal, survivors) < floor:
                continue
            proposed_score = objective(proposal)
            evaluations += 1
            if proposed_score < score:
                current, score = proposal, proposed_score
        if score < best.score:
            best = SearchResult(current, score, evaluations)
    return SearchResult(best.pilots, best.score, evaluations)
