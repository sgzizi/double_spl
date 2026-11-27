"""Compare paired-delay ambiguity with mean and worst fixed-mask ZZB design."""

import argparse
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import roots_legendre

from ideal_channel import AwgnDraws, screen_masks
from pilot_design import ambiguity_certificate, make_starts, phase_table, swap_search, worst_frequency_spread
from run_study import Settings
from zzb import noncoherent_pair_error


def survivor_indices(pilot_count: int, survivors: int) -> np.ndarray:
    return np.array(list(combinations(range(pilot_count), survivors)))


class MaskZzb:
    """Evaluate the conditional noncoherent ZZB for every fixed survivor mask."""

    def __init__(self, settings: Settings, survivors: int, grid_points: int, lookup_size: int = 0):
        index = survivor_indices(settings.pilot_count, survivors)
        selector = np.zeros((settings.pilot_count, len(index)), dtype=complex)
        np.put_along_axis(selector, index.T, 1.0 / survivors, axis=0)
        self.selector = selector
        self.total_snr = survivors * 10 ** (settings.fit_snr_db / 10)
        nodes, weights = roots_legendre(grid_points)
        delays = (nodes + 1) * settings.delay_max / 2
        self.phasors = np.exp(2j * np.pi * delays[:, None] * np.arange(settings.n_tones))
        self.weights = weights * delays * (settings.delay_max - delays) / 2
        self.lookup_size = lookup_size
        if lookup_size:
            distance = np.linspace(0, 1, lookup_size + 1)
            self.table = noncoherent_pair_error(1 - distance**2, self.total_snr)
            self.slope = np.r_[np.diff(self.table), 0]

    def __call__(self, pilots: np.ndarray) -> np.ndarray:
        magnitude = np.abs(self.phasors[:, pilots] @ self.selector)
        if self.lookup_size:
            pos = self.lookup_size * np.sqrt(np.maximum(0, 1 - magnitude))
            base = pos.astype(int)
            probability = self.table[base] + (pos - base) * self.slope[base]
        else:
            probability = noncoherent_pair_error(magnitude, self.total_snr)
        return self.weights @ probability


def evaluate_mask_average(
    patterns: dict[str, np.ndarray], settings: Settings, survivors: int, trials_per_mask: int,
) -> dict:
    """Stratify a fresh AWGN trial set by all equally likely fixed masks."""
    masks = survivor_indices(settings.pilot_count, survivors)
    rng = np.random.default_rng(621793)
    score_grid = np.linspace(0, settings.delay_max, settings.estimator_grid)
    dictionary = np.exp(2j * np.pi * score_grid[:, None] * np.arange(settings.n_tones))
    noise_scale = 10 ** (-settings.fit_snr_db / 20) / np.sqrt(2)
    events = {name: [] for name in patterns}
    squared_error = dict.fromkeys(patterns, 0.0)
    for mask in masks:
        truth = rng.uniform(0, settings.delay_max, size=trials_per_mask)
        noise = noise_scale * (
            rng.standard_normal((settings.n_tones, trials_per_mask))
            + 1j * rng.standard_normal((settings.n_tones, trials_per_mask))
        )
        for name, pilots in patterns.items():
            live = pilots[mask]
            signal = np.exp(-2j * np.pi * live[:, None] * truth)
            estimate = score_grid[np.argmax(np.abs(dictionary[:, live] @ (signal + noise[live])), axis=0)]
            error = (estimate - truth) * settings.n_tones
            events[name].append(np.count_nonzero(np.abs(error) > settings.outlier_samples))
            squared_error[name] += float(np.dot(error, error))
    results = {}
    total = len(masks) * trials_per_mask
    for name, counts in events.items():
        rates = np.asarray(counts) / trials_per_mask
        mean = float(rates.mean())
        half_width = float(1.96 * np.sqrt(np.sum(rates * (1 - rates)) / (len(masks)**2 * (trials_per_mask - 1))))
        results[name] = {
            "trials": total,
            "events": int(np.sum(counts)),
            "outlier_rate": mean,
            "outlier_stratified_ci95": [max(0.0, mean - half_width), min(1.0, mean + half_width)],
            "rmse_samples": float(np.sqrt(squared_error[name] / total)),
        }
    return results


def run(study: dict, smoke: bool) -> dict:
    settings = Settings(**study["settings"])
    if smoke:
        settings = replace(settings, restarts=2, proposals_per_restart=10, screen_trials=64, confirm_trials=256)
    survivors = settings.pilot_count - study["erasures"]
    floor = study["design"]["minimum_spread"]
    original = study["design"]["methods"]
    patterns = {name: np.asarray(row["pilots"]) for name, row in original.items()}
    starts = make_starts(settings.n_tones, patterns["uniform"], survivors, floor, settings.restarts, seed=37)
    lookup_size = 2**15
    approximate = MaskZzb(settings, survivors, settings.zzb_grid, lookup_size)
    metadata = {name: {"search_evaluations": row.get("evaluations")} for name, row in original.items()}
    for name, reduce_masks in {"mean_mask_zzb": np.mean, "max_mask_zzb": np.max}.items():
        t0 = perf_counter()

        def objective(pilots):
            return float(reduce_masks(approximate(pilots)))

        search = swap_search(objective, starts, survivors, floor, settings.proposals_per_restart, seed=117)
        patterns[name] = search.pilots
        metadata[name] = {"search_evaluations": search.evaluated, "search_score_normalized": search.score}
        print(f"r={study['erasures']} {name}: {search.pilots.tolist()} in {perf_counter() - t0:.1f}s", flush=True)

    exact_matched = MaskZzb(settings, survivors, settings.zzb_grid)
    exact_audit = MaskZzb(settings, survivors, 513)
    independent_audit = MaskZzb(settings, survivors, 1025)
    delays = np.linspace(settings.outlier_samples / settings.n_tones, settings.delay_max, settings.certificate_grid)
    turns = phase_table(delays, settings.n_tones)
    for name, pilots in patterns.items():
        values = exact_audit(pilots)
        certificate = ambiguity_certificate(delays, turns, pilots, survivors)
        matched = exact_matched(pilots)
        metadata[name].update({
            "pilots": pilots.tolist(),
            "spread_worst": worst_frequency_spread(pilots, survivors),
            "ambiguity_erased": certificate,
            "max_binary_pep_bounds": noncoherent_pair_error(
                [certificate["lower"], certificate["upper"]], exact_audit.total_snr,
            ).tolist(),
            "mean_mask_zzb_samples_squared": float(np.mean(values) * settings.n_tones**2),
            "max_mask_zzb_samples_squared": float(np.max(values) * settings.n_tones**2),
            "lookup_max_absolute_error_samples_squared": float(
                np.max(np.abs(approximate(pilots) - matched)) * settings.n_tones**2
            ),
            "gauss_audit_max_discrepancy_samples_squared": float(
                np.max(np.abs(independent_audit(pilots) - values)) * settings.n_tones**2
            ),
        })
        print(f"{name:>13} U={certificate['upper']:.4f} "
              f"mean ZZB={metadata[name]['mean_mask_zzb_samples_squared']:.5f} "
              f"max ZZB={metadata[name]['max_mask_zzb_samples_squared']:.5f}", flush=True)

    screen = AwgnDraws(settings.n_tones, settings.delay_max, settings.screen_trials, settings.screen_grid, 20261127)
    confirm = AwgnDraws(settings.n_tones, settings.delay_max, settings.confirm_trials, settings.estimator_grid, 2211)
    for name, pilots in patterns.items():
        if name in original and not smoke:
            metadata[name]["screening"] = study["awgn"][name]["screening"]
            metadata[name]["screened_mask_confirmation"] = study["awgn"][name]["erased"][str(settings.fit_snr_db)]
            continue
        mask, screening = screen_masks(pilots, survivors, screen, settings.fit_snr_db)
        metadata[name]["screening"] = screening
        confirmation = confirm.evaluate(mask, settings.fit_snr_db)
        metadata[name]["screened_mask_confirmation"] = confirmation
        print(f"{name:>13} independently confirmed outliers: {confirmation['outlier_rate']:.4%}", flush=True)

    trials_per_mask = 24 if smoke else 512
    averages = evaluate_mask_average(patterns, settings, survivors, trials_per_mask)
    for name, row in averages.items():
        metadata[name]["uniform_mask_confirmation"] = row
        print(f"{name:>13} independent uniform-mask outliers: {row['outlier_rate']:.4%}", flush=True)

    return {
        "settings": asdict(settings),
        "erasures": study["erasures"],
        "spread_floor": floor,
        "lookup_size": lookup_size,
        "audit_grid": 513,
        "audit_comparison_grid": 1025,
        "uniform_trials_per_mask": trials_per_mask,
        "methods": metadata,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--budget", type=int, choices=(3, 4), nargs="+", default=(4, 3))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    filename = "erasure_baselines_smoke.json" if args.smoke else "erasure_baselines.json"
    path = args.output or args.results / filename
    all_budgets = json.loads(path.read_text()) if path.exists() else {}
    for erased in dict.fromkeys(args.budget):
        source = args.results / f"erasures_{erased}" / "results.json"
        all_budgets[str(erased)] = run(json.loads(source.read_text()), args.smoke)
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_text(json.dumps(all_budgets, indent=2, allow_nan=False) + "\n")
        pending.replace(path)


if __name__ == "__main__":
    main()
