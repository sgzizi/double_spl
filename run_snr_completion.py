"""Extend the six fixed difficult-mask confirmations across signal-to-noise ratio."""

import argparse
import json
from pathlib import Path

import numpy as np

from ideal_channel import AwgnDraws, wilson_interval


CONFIRM_SEED = 2211
SCREEN_SEED = 20261127
TARGET_RATE = 0.01


def measure(draws: AwgnDraws, survivors: np.ndarray, snr_db: float, threshold: float):
    errors = draws.delay_errors(survivors, snr_db)
    indicators = np.abs(errors) > threshold
    events = int(np.count_nonzero(indicators))
    trials = len(indicators)
    return {
        "events": events,
        "trials": trials,
        "outlier_rate": events / trials,
        "outlier_ci95": wilson_interval(events, trials),
        "rmse_samples": float(np.sqrt(np.mean(errors**2))),
    }, indicators


def paired_comparison(proposed: np.ndarray, comparator: np.ndarray) -> dict:
    proposed_only = int(np.count_nonzero(proposed & ~comparator))
    comparator_only = int(np.count_nonzero(comparator & ~proposed))
    sample_count = len(proposed)
    difference = (proposed_only - comparator_only) / sample_count
    second_moment = (proposed_only + comparator_only) / sample_count
    half_width = 1.959963984540054 * np.sqrt((second_moment - difference**2) / (sample_count - 1))
    return {
        "proposed_only": proposed_only,
        "comparator_only": comparator_only,
        "proposed_minus_comparator": difference,
        "paired_difference_ci95_wald": [difference - half_width, difference + half_width],
        "relative_reduction": (
            float(1 - proposed.mean() / comparator.mean()) if np.any(comparator) else None
        ),
    }


def crossing_estimates(draws, survivors, methods, plotted_snrs, threshold):
    """Interpolate observed rates only inside locally sampled bracketing intervals."""
    design_grid_db = np.arange(4.0, 6.01, 0.25)
    if 4.0 not in plotted_snrs or 6.0 not in plotted_snrs:
        return {}
    estimates = {}
    for name, method in methods.items():
        rates = method["rates"]
        if not (rates["4.0"]["outlier_rate"] > TARGET_RATE > rates["6.0"]["outlier_rate"]):
            continue
        rate_grid = [rates["4.0"]["outlier_rate"]]
        for snr_db in design_grid_db[1:-1]:
            summary, _ = measure(draws, survivors[name], float(snr_db), threshold)
            rate_grid.append(summary["outlier_rate"])
        rate_grid.append(rates["6.0"]["outlier_rate"])
        for i, (left, right) in enumerate(zip(rate_grid, rate_grid[1:])):
            if left >= TARGET_RATE >= right > 0 and left > right:
                fraction = (np.log(TARGET_RATE) - np.log(left)) / (np.log(right) - np.log(left))
                estimates[name] = {
                    "snr_at_target_db": float(design_grid_db[i] + 0.25 * fraction),
                    "bracket_db": design_grid_db[i:i + 2].tolist(),
                    "bracket_rates": [left, right],
                    "fine_snr_db": design_grid_db.tolist(),
                    "fine_rates": rate_grid,
                }
                break
    return estimates


def complete(study: dict) -> dict:
    settings = study["settings"]
    n_tones = settings["n_tones"]
    pilot_count = settings["pilot_count"]
    trial_count = settings["confirm_trials"]
    grid_points = settings["estimator_grid"]
    threshold = settings["outlier_samples"]
    fitted_snr_db = settings["fit_snr_db"]
    expected_survivors = pilot_count - study["erasures"]
    plotted_snrs = settings["snr_db"]
    draws = AwgnDraws(n_tones, settings["delay_window_samples"] / n_tones, trial_count,
                      grid_points, seed=CONFIRM_SEED)

    methods = {}
    survivors = {}
    indicators = {}
    for name, method in study["methods"].items():
        fixed_survivors = method["screening"]["selected_survivors"]
        if (len(set(fixed_survivors)) != expected_survivors or len(fixed_survivors) != expected_survivors
                or not set(fixed_survivors).issubset(method["pilots"])):
            raise ValueError(f"{name} has an invalid frozen survivor mask")
        survivors[name] = np.asarray(fixed_survivors)
        rates = {}
        indicators[name] = {}
        for snr_db in plotted_snrs:
            result, flags = measure(draws, survivors[name], snr_db, threshold)
            rates[str(snr_db)] = result
            indicators[name][str(snr_db)] = flags
        reproduction = rates[str(fitted_snr_db)]
        prior = method["screened_mask_confirmation"]
        if (reproduction["events"], reproduction["trials"]) != (prior["events"], prior["trials"]):
            raise ValueError(f"{name} does not reproduce the saved {fitted_snr_db:g}-dB confirmation")
        methods[name] = {"selected_survivors": fixed_survivors, "rates": rates}

    comparisons = {}
    for snr_db in plotted_snrs:
        key = str(snr_db)
        baseline_names = [name for name in methods if name != "robust"]
        strongest = min(baseline_names, key=lambda name: methods[name]["rates"][key]["outlier_rate"])
        proposed = indicators["robust"][key]
        comparisons[key] = {
            "lowest_observed_baseline": strongest,
            "against_baseline": {
                name: paired_comparison(proposed, indicators[name][key]) for name in baseline_names
            },
        }
    estimates = crossing_estimates(draws, survivors, methods, plotted_snrs, threshold)
    return {
        "settings": settings,
        "erasures": study["erasures"],
        "mask_screen_seed": SCREEN_SEED,
        "confirmation_seed": CONFIRM_SEED,
        "methods": methods,
        "comparisons": comparisons,
        "target_rate_estimates": {
            "rate": TARGET_RATE,
            "method": "Descriptive interpolation linear in log rate between adjacent 0.25-dB samples.",
            "estimates": estimates,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    study = json.loads((args.results / "erasure_baselines.json").read_text())["4"]
    output = complete(study)
    path = args.results / "snr_completion.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for name, method in output["methods"].items():
        counts = ", ".join(f"{snr} dB: {result['events']}" for snr, result in method["rates"].items())
        print(f"{name}: {counts}")


if __name__ == "__main__":
    main()
