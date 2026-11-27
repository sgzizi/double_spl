"""Compare frozen 12- and 16-pilot layouts at equal retained or transmitted pilot energy."""

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_info, threadpool_limits

from ideal_channel import AwgnDraws, wilson_interval
from run_snr_completion import paired_comparison
from zzb import noncoherent_pair_error


METHODS = ("nominal", "robust")
SCREEN_SEED = 484701
REFINE_SEED = 484702
CONFIRM_SEED = 484703
CHUNK = 4096


def outlier_count(draws, survivors, snr_db, threshold):
    return int(np.count_nonzero(np.abs(draws.delay_errors(survivors, snr_db)) > threshold))


def certainty_scales(record, retained):
    bound = record["ambiguity_erased"]
    return {
        "continuous_ambiguity_lower": bound["lower"],
        "continuous_ambiguity_upper": bound["upper"],
        "weakest_retained_FI_spread": record["spread_worst"],
        "normalized_disturbance_energy_over_signal_energy_at_upper_bound": (1 - bound["upper"]) / 2,
        "guaranteed_disturbance_energy_in_noise_variances": retained * (1 - bound["upper"]) / 2,
        "certified_worst_equiprobable_pair_error_upper": float(noncoherent_pair_error(bound["upper"], retained)),
    }


def screen(study, snr_db, screen_trials, refine_trials, shortlist):
    settings = study["settings"]
    n = settings["n_tones"]
    m = settings["pilot_count"]
    q = m - study["erasures"]
    threshold = settings["outlier_samples"]
    delay = settings["delay_window_samples"] / n
    records = study["design"]["methods"]
    masks = np.asarray(list(combinations(range(m), q)))
    if len(masks) != comb(m, q):
        raise ValueError("Mask enumeration omitted a survivor set")
    coarse = AwgnDraws(n, delay, screen_trials, settings["screen_grid"], np.random.SeedSequence([SCREEN_SEED, m]))
    fine = AwgnDraws(n, delay, refine_trials, settings["estimator_grid"], np.random.SeedSequence([REFINE_SEED, m]))
    chosen = {}
    for method in METHODS:
        started = perf_counter()
        pilots = np.array(records[method]["pilots"])
        counts = np.array([outlier_count(coarse, pilots[mask], snr_db, threshold) for mask in masks])
        considered = np.argsort(-counts, kind="stable")[:shortlist].tolist()
        witness = records[method]["ambiguity_erased"]["peak_survivors"]
        prior = study["awgn"][method]["screening"]["selected_survivors"]
        for extra in (witness, prior):
            idx = int(np.flatnonzero(np.all(pilots[masks] == extra, axis=1)).item())
            if idx not in considered:
                considered.append(idx)
        evaluated = [(idx, outlier_count(fine, pilots[masks[idx]], snr_db, threshold)) for idx in considered]
        best_idx, best_events = min(evaluated, key=lambda pair: (-pair[1], pair[0]))
        chosen[method] = {
            "pilot_indices": pilots.tolist(), "selected_survivors": pilots[masks[best_idx]].tolist(),
            "coarse_counts_by_lexicographic_mask_index": counts.tolist(),
            "refinement_best_events": best_events, "refinement_winning_mask_index": best_idx,
            "refinement_candidates": [
                {"mask_index": i, "survivors": pilots[masks[i]].tolist(), "coarse_events": int(counts[i]),
                 "refinement_events": events} for i, events in evaluated
            ],
        }
        print(f"M={m}, {method}: screened {len(masks)} masks; fine candidate maximum "
              f"{best_events}/{refine_trials} ({100*best_events/refine_trials:.4f}%) in "
              f"{perf_counter()-started:.1f} s", flush=True)
    return chosen


def confirm(study, chosen, snrs, trials):
    settings = study["settings"]
    n = settings["n_tones"]
    m = settings["pilot_count"]
    threshold = settings["outlier_samples"]
    delay = settings["delay_window_samples"] / n
    survivors = {method: np.asarray(chosen[method]["selected_survivors"]) for method in METHODS}
    # Both layouts and both energy definitions reuse the true delays and noise on physical tones in a trial.
    flags = {snr_db: {method: np.empty(trials, dtype=bool) for method in METHODS} for snr_db in snrs}
    squared_error = {snr_db: dict.fromkeys(METHODS, 0.0) for snr_db in snrs}
    batch_seeds = np.random.SeedSequence([CONFIRM_SEED, m]).spawn((trials + CHUNK - 1) // CHUNK)
    for batch_num, (begin, seed) in enumerate(zip(range(0, trials, CHUNK), batch_seeds), start=1):
        end = min(begin + CHUNK, trials)
        draws = AwgnDraws(n, delay, end - begin, settings["estimator_grid"], seed)
        for snr_db in snrs:
            for method in METHODS:
                errors = draws.delay_errors(survivors[method], snr_db)
                flags[snr_db][method][begin:end] = np.abs(errors) > threshold
                squared_error[snr_db][method] += float(np.sum(errors**2))
        if batch_num % 50 == 0 or end == trials:
            print(f"M={m}: confirmed {end}/{trials} paired trials per SNR", flush=True)

    output = {}
    records = study["design"]["methods"]
    for snr_db in snrs:
        retained = (m - study["erasures"]) * 10 ** (snr_db / 10)
        methods = {}
        for method in METHODS:
            events = int(np.count_nonzero(flags[snr_db][method]))
            methods[method] = {
                "events": events, "trials": trials, "outlier_rate": events / trials,
                "outlier_ci95_wilson": wilson_interval(events, trials),
                "delay_rmse_in_samples": np.sqrt(squared_error[snr_db][method] / trials),
                "certificate": certainty_scales(records[method], retained),
            }
        proposed = flags[snr_db]["robust"]
        baseline = flags[snr_db]["nominal"]
        pair = paired_comparison(proposed, baseline)
        discordant = pair["proposed_only"] + pair["comparator_only"]
        pair["mcnemar_exact_two_sided_p"] = (
            float(binomtest(pair["proposed_only"], discordant).pvalue) if discordant else 1.0
        )
        pair["both_outliers"] = int(np.count_nonzero(proposed & baseline))
        pair["neither_outlier"] = trials - discordant - pair["both_outliers"]
        nominal_margin = methods["nominal"]["certificate"]["guaranteed_disturbance_energy_in_noise_variances"]
        robust_margin = methods["robust"]["certificate"]["guaranteed_disturbance_energy_in_noise_variances"]
        output[snr_db] = {
            "per_pilot_snr_db": snr_db, "retained_snr_linear": retained,
            "retained_snr_db": 10 * np.log10(retained), "transmitted_snr_linear": m * 10 ** (snr_db / 10),
            "guaranteed_disturbance_margin_increase_db": 10 * np.log10(robust_margin / nominal_margin),
            "methods": methods, "paired": pair,
        }
        print(f"M={m}, {snr_db:.5f} dB: nominal {methods['nominal']['events']}/{trials}, "
              f"proposed {methods['robust']['events']}/{trials}; paired difference "
              f"{100 * pair['proposed_minus_comparator']:+.5f} pp", flush=True)
    return output


def study_at_energy(study, retained, transmitted, args):
    m = study["settings"]["pilot_count"]
    q = m - study["erasures"]
    snr_retained = float(10 * np.log10(retained / q))
    snr_transmitted = float(10 * np.log10(transmitted / m))
    snrs = list(dict.fromkeys((snr_retained, snr_transmitted)))
    screening = screen(study, snr_retained, args.screen_trials, args.refine_trials, args.shortlist)
    confirmation = confirm(study, screening, snrs, args.confirm_trials)
    if not np.isclose(confirmation[snr_retained]["retained_snr_linear"], retained):
        raise AssertionError("Retained pilot energy match failed")
    if not np.isclose(confirmation[snr_transmitted]["transmitted_snr_linear"], transmitted):
        raise AssertionError("Transmitted pilot energy match failed")
    archive = {method: study["awgn"][method]["erased"][str(study["settings"]["fit_snr_db"])]
               for method in METHODS}
    return {
        "tones": study["settings"]["n_tones"], "pilots": m, "survivors": q, "erasures": m - q,
        "masks_per_layout": comb(m, q), "original_confirmation_at_4db": archive,
        "screening": screening, "matched_retained": confirmation[snr_retained],
        "matched_transmitted_fixed_primary_masks": confirmation[snr_transmitted],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--screen-trials", type=int, default=8192)
    parser.add_argument("--refine-trials", type=int, default=48_000)
    parser.add_argument("--shortlist", type=int, default=40)
    parser.add_argument("--confirm-trials", type=int, default=480_000)
    args = parser.parse_args()
    if min(args.screen_trials, args.refine_trials, args.shortlist) < 1 or args.confirm_trials < 2:
        parser.error("Screening/refinement budgets must be positive, with at least two confirmation trials")
    primary = json.loads((args.results / "erasures_4" / "results.json").read_text())
    densities = json.loads((args.results / "density_study.json").read_text())
    dense = next(row for row in densities if row["settings"]["pilot_count"] == 16 and row["erasures"] == 4)
    m_ref = primary["settings"]["pilot_count"]
    q_ref = m_ref - primary["erasures"]
    gamma_ref = 10 ** (primary["settings"]["fit_snr_db"] / 10)
    with threadpool_limits(limits=1, user_api="blas"):
        info = threadpool_info()
        if not info or any(pool["num_threads"] != 1 for pool in info):
            raise RuntimeError("Unable to verify single-thread BLAS")
        cases = {}
        for study in (dense, primary):
            key = str(study["settings"]["pilot_count"])
            cases[key] = study_at_energy(study, q_ref * gamma_ref, m_ref * gamma_ref, args)
    output = {
        "reference": {"pilots": m_ref, "survivors": q_ref, "per_pilot_snr_db": primary["settings"]["fit_snr_db"],
                      "retained_snr_linear": q_ref * gamma_ref, "transmitted_snr_linear": m_ref * gamma_ref},
        "protocol": {
            "screen_trials_per_mask": args.screen_trials, "screen_grid_points": primary["settings"]["screen_grid"],
            "refinement_trials": args.refine_trials, "refinement_shortlist": args.shortlist,
            "refinement_grid_points": primary["settings"]["estimator_grid"],
            "refinement_candidates": "top coarse-screen masks plus original difficult mask and certificate witness",
            "ties": "break coarse/refined ties by lexicographic physical survivor order",
            "confirmation_trials": args.confirm_trials, "confirmation_grid_points": primary["settings"]["estimator_grid"],
            "outlier_threshold_samples": primary["settings"]["outlier_samples"],
            "confirmation_chunk_size": CHUNK, "seeds": [SCREEN_SEED, REFINE_SEED, CONFIRM_SEED],
            "energy_sensitivity": "same primary masks and held-out draws at equal transmitted pilot energy",
            "paired_interval_units": "probability, not percentage points",
        },
        "blas": info, "cases": cases,
    }
    (args.results / "matched_energy.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
