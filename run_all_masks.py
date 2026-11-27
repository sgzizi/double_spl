"""Screen all hard masks on the fine delay grid, then independently retest the upper tail."""

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from ideal_channel import AwgnDraws, wilson_interval


SCREEN_SEED = 778921
CONFIRM_SEED = 896221
TOP_COUNT = 10
QUANTILES = (0.50, 0.90, 0.95, 0.99)


def describe_mask(pilots: np.ndarray, survivors: np.ndarray) -> dict:
    return {
        "survivors": survivors.tolist(),
        "erased": np.setdiff1d(pilots, survivors, assume_unique=True).tolist(),
    }


def probability_interval(indicators: np.ndarray, lower: float = 0.0, upper: float = 1.0) -> dict:
    rate = float(indicators.mean())
    half = float(1.959963984540054 * indicators.std(ddof=1) / np.sqrt(len(indicators)))
    return {"rate": rate, "ci95_normal": [max(lower, rate - half), min(upper, rate + half)]}


def run(study: dict, screen_trials: int) -> dict:
    settings = study["settings"]
    n_tones = settings["n_tones"]
    pilot_count = settings["pilot_count"]
    erasures = study["erasures"]
    survivors = pilot_count - erasures
    threshold = settings["outlier_samples"]
    delay_max = settings["delay_window_samples"] / n_tones
    snr = settings["fit_snr_db"]
    grid = settings["estimator_grid"]
    confirm_trials = settings["confirm_trials"]
    layouts = {name: np.asarray(row["pilots"]) for name, row in study["methods"].items()}
    indices = np.array(list(combinations(range(pilot_count), survivors)))
    if len(indices) != comb(pilot_count, erasures):
        raise RuntimeError("Mask enumeration omitted an erasure pattern")

    started = perf_counter()
    screen_counts = {name: np.empty(len(indices), dtype=int) for name in layouts}
    for i, seed in enumerate(np.random.SeedSequence(SCREEN_SEED).spawn(len(indices))):
        screen = AwgnDraws(n_tones, delay_max, screen_trials, grid, seed=seed)
        for name, pilots in layouts.items():
            errors = screen.delay_errors(pilots[indices[i]], snr)
            screen_counts[name][i] = np.count_nonzero(np.abs(errors) > threshold)
        if (i + 1) % 100 == 0 or i + 1 == len(indices):
            print(f"Screened {i + 1}/{len(indices)} mask positions in {perf_counter() - started:.1f}s", flush=True)

    del screen
    for name, counts in screen_counts.items():
        quantiles = np.quantile(counts / screen_trials, QUANTILES)
        print(f"{name} screen: P50/90/95/99 {100 * quantiles}; max {100 * counts.max() / screen_trials:.3f}%",
              flush=True)

    confirm = AwgnDraws(n_tones, delay_max, confirm_trials, grid, seed=CONFIRM_SEED)
    methods = {}
    trial_means = {}
    for name, pilots in layouts.items():
        counts = screen_counts[name]
        chosen = np.argsort(-counts, kind="stable")[:TOP_COUNT]
        screening = [
            {"mask_index": i, **describe_mask(pilots, pilots[subscript]), "events": int(count)}
            for i, (subscript, count) in enumerate(zip(indices, counts))
        ]
        quantile_values = np.quantile(counts / screen_trials, QUANTILES)
        selected = []
        confirmed_indicators = []
        for index in chosen:
            active = pilots[indices[index]]
            errors = confirm.delay_errors(active, snr)
            indicators = np.abs(errors) > threshold
            count = int(indicators.sum())
            confirmed_indicators.append(indicators)
            selected.append({
                "mask_index": int(index),
                **describe_mask(pilots, active),
                "screen_events": int(counts[index]),
                "confirm_events": count,
                "confirm_rate": count / confirm_trials,
                "confirm_ci95_wilson": wilson_interval(count, confirm_trials),
            })
        per_trial = np.mean(confirmed_indicators, axis=0)
        trial_means[name] = per_trial
        combined = probability_interval(per_trial)
        methods[name] = {
            "pilots": pilots.tolist(),
            "screen_empirical_quantiles": {f"p{round(p * 100)}": float(value)
                                            for p, value in zip(QUANTILES, quantile_values)},
            "screen_max": float(counts.max() / screen_trials),
            "screen_mean": float(counts.mean() / screen_trials),
            "screen_masks": screening,
            "selected_masks": selected,
            "top10_confirmation": {
                "events": sum(row["confirm_events"] for row in selected),
                **combined,
            },
        }
        print(f"{name} top-{TOP_COUNT}: {combined['rate']:.3%}, interval {combined['ci95_normal']}", flush=True)

    comparisons = {}
    proposed = trial_means["robust"]
    for name, comparator in trial_means.items():
        if name == "robust":
            continue
        comparisons[name] = {
            "proposed_minus_baseline": probability_interval(proposed - comparator, -1.0, 1.0),
            "relative_reduction": float(1.0 - proposed.mean() / comparator.mean())
            if np.any(comparator) else None,
        }

    return {
        "tones": n_tones,
        "pilots": pilot_count,
        "erasures": erasures,
        "snr_db_per_pilot": snr,
        "large_error_threshold_samples": threshold,
        "delay_window_samples": settings["delay_window_samples"],
        "delay_grid_points": grid,
        "mask_count_per_layout": len(indices),
        "screening_trials_per_mask": screen_trials,
        "screening_seed": SCREEN_SEED,
        "screening_protocol": "Independent streams across mask indices, shared physical-tone draws across layouts.",
        "confirmation_trials_per_mask": confirm_trials,
        "confirmation_seed": CONFIRM_SEED,
        "top_count": TOP_COUNT,
        "selection_protocol": (
            "Select the ten largest empirical rates within each layout, using lexicographic survivor-index ties."
        ),
        "confirmation_protocol": (
            "Retest every selected mask on common independent trial draws. "
            "The inference unit for their average and paired comparisons is a trial."
        ),
        "methods": methods,
        "paired_comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--screen-trials", type=int, default=8192)
    args = parser.parse_args()
    if args.screen_trials < 1:
        parser.error("--screen-trials must be positive")
    study = json.loads((args.results / "erasure_baselines.json").read_text())["4"]
    report = run(study, args.screen_trials)
    (args.results / "all_masks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
