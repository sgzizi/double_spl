"""Time exact circular-window and fully enumerated ambiguity profiles."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import subprocess
from timeit import Timer

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from pilot_design import ambiguity_certificate, make_starts, phase_table, swap_search, worst_ambiguity


def circular_profile(phases, phasors, survivors):
    """Same circular-window kernel as pilot_design, with supplied phasors."""
    order = np.argsort(phases, axis=1, kind="stable")
    sorted_phasors = np.take_along_axis(phasors, order, axis=1)
    wrapped = np.concatenate((sorted_phasors, sorted_phasors[:, :survivors - 1]), axis=1)
    prefix = np.pad(np.cumsum(wrapped, axis=1), ((0, 0), (1, 0)))
    return np.max(np.abs(prefix[:, survivors:] - prefix[:, :-survivors]), axis=1) / survivors


def enumerator(phasors, survivors):
    """Build a real BLAS evaluator with fixed incidence and scratch storage."""
    grid_size, pilots = phasors.shape
    sets = np.array(list(combinations(range(pilots), survivors)))
    incidence = np.zeros((pilots, len(sets)))
    np.put_along_axis(incidence, sets.T, 1.0, axis=0)
    cartesian = np.ascontiguousarray(np.concatenate((phasors.real, phasors.imag), axis=0))
    scores = np.empty((2 * grid_size, len(sets)))
    real, imag = scores[:grid_size], scores[grid_size:]

    def evaluate():
        np.matmul(cartesian, incidence, out=scores)
        np.square(scores, out=scores)
        np.add(real, imag, out=real)
        return np.sqrt(np.max(real, axis=1)) / survivors

    return evaluate


def time_evaluators(window, dense, rounds, calls):
    timers = {"window": Timer(window), "enumeration": Timer(dense)}
    samples = {method: [] for method in timers}
    for _ in range(10):
        window()
        dense()
    for iteration in range(rounds):
        order = ("window", "enumeration") if iteration % 2 == 0 else ("enumeration", "window")
        for method in order:
            elapsed = timers[method].timeit(number=calls)
            samples[method].append(elapsed * 1e6 / calls)
    return {method: {
        "median_us": float(np.median(values)),
        "iqr_us": np.percentile(values, [25, 75]).tolist(),
        "round_us_per_call": values,
    } for method, values in samples.items()}


def benchmark(study, rounds, calls):
    settings = study["settings"]
    n_tones = settings["n_tones"]
    pilots = np.array(study["design"]["methods"]["robust"]["pilots"])
    erased = study["erasures"]
    survivors = len(pilots) - erased
    delays = design_delays(settings, settings["design_grid"])
    turns = phase_table(delays, n_tones)
    phases = np.ascontiguousarray(turns[:, pilots])
    phasors = np.exp(2j * np.pi * phases)

    def window():
        return circular_profile(phases, phasors, survivors)

    dense = enumerator(phasors, survivors)
    window_values = window()
    enumeration_error = float(np.max(np.abs(window_values - dense())))
    production_error = float(np.max(np.abs(window_values - worst_ambiguity(turns, pilots, survivors))))
    if max(enumeration_error, production_error) > 1e-12:
        raise AssertionError("Benchmark kernels disagree on the exact ambiguity profile")

    timings = time_evaluators(window, dense, rounds, calls)
    return {
        "n_tones": n_tones,
        "pilots": pilots.tolist(),
        "erasures": erased,
        "surviving_masks": math.comb(len(pilots), erased),
        "grid_points": len(delays),
        "max_window_enumeration_error": enumeration_error,
        "max_window_production_error": production_error,
        "timings": timings,
        "median_speedup": timings["enumeration"]["median_us"] / timings["window"]["median_us"],
    }


def design_delays(settings, grid_size):
    n_tones = settings["n_tones"]
    return np.linspace(settings["outlier_samples"] / n_tones, settings["delay_window_samples"] / n_tones,
                       grid_size)


def layout_stats(study):
    settings = study["settings"]
    n_tones = settings["n_tones"]
    methods = study["design"]["methods"]
    survivors = len(methods["robust"]["pilots"]) - study["erasures"]
    nominal_peak = methods["nominal"]["ambiguity_erased"]["peak_delay"]
    common_turns = phase_table(np.array([nominal_peak]), n_tones)
    output = {}
    for key in ("nominal", "robust"):
        record = methods[key]
        pilots = np.array(record["pilots"])
        erased = record["ambiguity_erased"]
        phase = np.sort(np.remainder(erased["peak_delay"] * np.array(erased["peak_survivors"]), 1))
        span = 1.0 - np.max(np.diff(np.r_[phase, phase[0] + 1.0]))
        output[key] = {
            "pilots": pilots.tolist(),
            "neighbor_gaps": np.diff(pilots).tolist(),
            "strongest_erased_lag_samples": erased["peak_delay"] * n_tones,
            "strongest_erased_survivors": erased["peak_survivors"],
            "strongest_erased_phasor_arc_degrees": float(span * 360.0),
            "worst_mask_at_nominal_peak_lag": float(worst_ambiguity(common_turns, pilots, survivors)[0]),
        }
    return output


def restart_audit(study):
    settings = study["settings"]
    n_tones = settings["n_tones"]
    methods = study["design"]["methods"]
    uniform = np.array(methods["uniform"]["pilots"])
    survivors = len(uniform) - study["erasures"]
    floor = study["design"]["minimum_spread"]
    coarse_turns = phase_table(design_delays(settings, settings["design_grid"]), n_tones)
    fine_grid = design_delays(settings, settings["certificate_grid"])
    fine_turns = phase_table(fine_grid, n_tones)
    starts = make_starts(n_tones, uniform, survivors, floor, settings["restarts"], seed=37)

    def objective(pilots):
        return float(worst_ambiguity(coarse_turns, pilots, survivors).max())

    outcomes = []
    for index, start in enumerate(starts):
        seed = 117 + index
        result = swap_search(objective, [start], survivors, floor, settings["proposals_per_restart"], seed)
        outcomes.append({
            "seed": seed,
            "start_pilots": start.tolist(),
            "start_grid_peak": objective(start),
            "terminal_pilots": result.pilots.tolist(),
            "terminal_grid_peak": result.score,
            "terminal_certified_upper": ambiguity_certificate(fine_grid, fine_turns, result.pilots,
                                                               survivors)["upper"],
            "objective_evaluations": result.evaluated,
        })
    best = min(outcomes, key=lambda outcome: outcome["terminal_grid_peak"])
    if best["terminal_pilots"] != methods["robust"]["pilots"]:
        raise AssertionError("Restart audit did not reproduce the published layout")
    return {"winner_seed": best["seed"], "runs": outcomes}


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--calls-per-round", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 4 or args.calls_per_round < 1:
        parser.error("Use at least four timing rounds and one call per round")

    main_study = json.loads((args.results / "erasures_4" / "results.json").read_text())
    densities = json.loads((args.results / "density_study.json").read_text())
    dense_study = next(study for study in densities if study["settings"]["pilot_count"] == 16)
    with threadpool_limits(limits=1, user_api="blas"):
        pools = threadpool_info()
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise RuntimeError("Could not confirm single-thread BLAS execution")
        results = [benchmark(study, args.rounds, args.calls_per_round) for study in (main_study, dense_study)]
        for result in results:
            print(f"M={len(result['pilots'])}, r={result['erasures']}, {result['surviving_masks']} masks: "
                  f"window {result['timings']['window']['median_us']:.1f} us, "
                  f"enumeration {result['timings']['enumeration']['median_us']:.1f} us, "
                  f"{result['median_speedup']:.2f}x", flush=True)
        restarts = restart_audit(main_study)
    output = {
        "environment": {
            "cpu": cpu_name(), "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "blas": pools,
        },
        "method": {
            "rounds": args.rounds, "calls_per_round": args.calls_per_round, "warmup_calls_per_method": 10,
            "order": "alternating", "output": "length-G vector of maximum normalized magnitude",
            "timing_excludes": "pilot selection, phase/phasor tables, dense mask incidence and scratch allocation",
        },
        "benchmarks": results,
        "primary_layout_stats": layout_stats(main_study),
        "primary_robust_restarts": restarts,
    }
    (args.results / "window_benchmark.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
