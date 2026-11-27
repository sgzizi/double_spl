"""Audit stronger pilot searches and profile exact mask evaluation at larger pilot counts."""

import argparse
from collections.abc import Callable
from itertools import combinations, islice
import json
from math import comb
from pathlib import Path
import platform
from time import perf_counter
from timeit import Timer

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from pilot_design import ambiguity_certificate, check_against_enumeration, phase_table, worst_ambiguity
from pilot_design import worst_frequency_spread
from run_window_benchmark import circular_profile, cpu_name, design_delays, time_evaluators


def summarize(values) -> dict:
    return {
        "minimum": float(np.min(values)), "median": float(np.median(values)),
        "maximum": float(np.max(values)), "quartiles": np.percentile(values, [25, 75]).tolist(),
    }


def feasible_layout(n: int, m: int, r: int) -> tuple[np.ndarray, float]:
    uniform = np.rint(np.linspace(0, n - 1, m)).astype(int)
    floor = 0.95 * worst_frequency_spread(uniform, m - r)
    rng = np.random.default_rng(37100 + m)
    while True:
        pilots = uniform.copy()
        pilots[1:-1] += rng.integers(-2, 3, m - 2)
        if worst_frequency_spread(pilots, m - r) >= floor:
            return pilots, floor


def production_profile(n: int, pilots: np.ndarray, r: int, turns: np.ndarray) -> dict:
    q = len(pilots) - r

    def profile():
        return worst_ambiguity(turns, pilots, q)

    timer = Timer(profile)
    timer.timeit(number=10)
    timings = np.array(timer.repeat(repeat=25, number=20)) * 1e6 / 20
    return {
        "tones": n, "pilots": pilots.tolist(), "erasures": r,
        "masks": comb(len(pilots), r), "grid_points": turns.shape[0],
        "max_grid_ambiguity": float(profile().max()),
        "worst_frequency_spread": worst_frequency_spread(pilots, q),
        "timing_us": summarize(timings), "batch_us_per_call": timings.tolist(),
    }


def chunked_enumerator(phasors: np.ndarray, r: int, batch_size: int) -> Callable[[], np.ndarray]:
    grid_size, m = phasors.shape
    q = m - r
    cartesian = np.ascontiguousarray(np.r_[phasors.real, phasors.imag])
    all_sums = cartesian.sum(axis=1, keepdims=True)
    masks = combinations(range(m), r)
    blocks = []
    while True:
        indices = np.asarray(list(islice(masks, batch_size)))
        if not indices.size:
            break
        incidence = np.zeros((m, len(indices)))
        np.put_along_axis(incidence, indices.T, 1.0, axis=0)
        blocks.append(incidence)
    scratch = {block.shape[1]: np.empty((2 * grid_size, block.shape[1])) for block in blocks}

    def evaluate():
        maxima = np.zeros(grid_size)
        for block in blocks:
            values = scratch[block.shape[1]]
            np.matmul(cartesian, block, out=values)
            np.subtract(all_sums, values, out=values)
            np.square(values, out=values)
            real, imag = values[:grid_size], values[grid_size:]
            np.add(real, imag, out=real)
            np.maximum(maxima, np.max(real, axis=1), out=maxima)
        return np.sqrt(maxima) / q

    return evaluate


def medium_enumeration(pilots: np.ndarray, turns: np.ndarray) -> dict:
    r = 4
    q = len(pilots) - r
    phases = np.ascontiguousarray(turns[:, pilots])
    phasors = np.exp(2j * np.pi * phases)

    def window():
        return circular_profile(phases, phasors, q)

    dense = chunked_enumerator(phasors, r, batch_size=2048)
    error = float(np.max(np.abs(window() - dense())))
    production_error = float(np.max(np.abs(window() - worst_ambiguity(turns, pilots, q))))
    if max(error, production_error) > 1e-12:
        raise AssertionError("Chunked mask enumeration failed the pointwise accuracy check")
    timings = time_evaluators(window, dense, rounds=15, calls=8)
    return {
        "pilots": pilots.tolist(), "erasures": r, "masks": comb(len(pilots), r),
        "grid_points": turns.shape[0], "feasible_for_r4_floor": (
            worst_frequency_spread(pilots, q)
            >= 0.95 * worst_frequency_spread(np.rint(np.linspace(0, turns.shape[1] - 1, len(pilots))), q)
        ), "block_size": 2048, "warmup_calls": 10, "rounds": 15, "calls_per_round": 8,
        "precomputed": ["phase table", "phasors", "erasure incidence blocks", "enumeration scratch"],
        "pointwise_max_error": error, "production_window_max_error": production_error, "timings": timings,
        "measured_speedup": timings["enumeration"]["median_us"] / timings["window"]["median_us"],
    }


class FrozenSearch:
    def __init__(self, study: dict):
        settings = study["settings"]
        self.n = settings["n_tones"]
        self.m = settings["pilot_count"]
        self.q = self.m - study["erasures"]
        self.floor = study["design"]["minimum_spread"]
        self.coarse = phase_table(design_delays(settings, settings["design_grid"]), self.n)
        self.delays = design_delays(settings, settings["certificate_grid"])
        self.fine = phase_table(self.delays, self.n)
        self.eps = 1e-12

    def feasible(self, pilots: np.ndarray) -> bool:
        return worst_frequency_spread(pilots, self.q) >= self.floor

    def score(self, pilots: np.ndarray) -> float:
        return float(worst_ambiguity(self.coarse, pilots, self.q).max())

    def certificate(self, pilots: np.ndarray) -> dict:
        return ambiguity_certificate(self.delays, self.fine, pilots, self.q)

    def neighbors(self, pilots: np.ndarray):
        available = np.setdiff1d(np.arange(1, self.n - 1), pilots, assume_unique=True)
        for index in range(1, len(pilots) - 1):
            for tone in available:
                candidate = pilots.copy()
                candidate[index] = tone
                candidate.sort()
                if self.feasible(candidate):
                    yield candidate

    def polish(self, start: np.ndarray) -> dict:
        began = perf_counter()
        current = start.copy()
        initial_score = self.score(current)
        current_score = initial_score
        trials = 1
        trace = [current_score]
        neighbor_values = []
        for sweep in range(1, 61):
            neighbor_values = [(self.score(pilots), pilots) for pilots in self.neighbors(current)]
            trials += len(neighbor_values)
            if not neighbor_values:
                break
            next_score, candidate = min(neighbor_values, key=lambda pair: pair[0])
            if next_score >= current_score - self.eps:
                break
            current_score, current = next_score, candidate
            trace.append(current_score)
        else:
            raise RuntimeError("Neighbor polishing did not converge within 60 sweeps")

        certified = self.certificate(current)
        lower_bounds = [
            score if score > certified["upper"] + self.eps else self.certificate(pilots)["lower"]
            for score, pilots in neighbor_values
        ]
        neighbor_minimum = min(lower_bounds, default=None)
        return {
            "start_pilots": start.tolist(), "start_grid_peak": initial_score,
            "terminal_pilots": current.tolist(), "terminal_grid_peak": current_score,
            "grid_peak_trace": trace, "certificate": certified,
            "worst_frequency_spread": worst_frequency_spread(current, self.q),
            "feasible_objective_evaluations": trials, "neighborhood_sweeps": sweep,
            "terminal_feasible_neighbors": len(neighbor_values),
            "terminal_neighbor_minimum_grid_peak": min((score for score, _ in neighbor_values), default=None),
            "terminal_neighbor_minimum_continuous_lower_bound": neighbor_minimum,
            "one_swap_grid_stationary_within": self.eps,
            "one_swap_continuous_strictly_certified": (
                neighbor_minimum is None or certified["upper"] + self.eps < neighbor_minimum
            ),
            "wall_seconds": perf_counter() - began,
        }

    def anneal(self, start: np.ndarray, seed: int, budget: int) -> dict:
        began = perf_counter()
        rng = np.random.default_rng(seed)
        current = start.copy()
        current_score = self.score(current)
        best, best_score = current.copy(), current_score
        checkpoints = {int(np.ceil((budget - 1) * fraction)) for fraction in (0.25, 0.5, 0.75, 1.0)}
        evaluated = 1
        evaluations_trace = {1: best_score}
        attempted = 0
        increases = 0
        accepted = 0
        for index in range(1, budget):
            while True:
                attempted += 1
                tone = rng.integers(1, self.n - 1)
                index_to_replace = rng.integers(1, self.m - 1)
                if tone in current:
                    continue
                candidate = current.copy()
                candidate[index_to_replace] = tone
                candidate.sort()
                if self.feasible(candidate):
                    break
                if attempted > 1000 * budget:
                    raise RuntimeError("Could not draw feasible annealing proposals")
            new_score = self.score(candidate)
            evaluated += 1
            difference = new_score - current_score
            temperature = 0.025 * (0.0003 / 0.025) ** ((index - 1) / max(1, budget - 2))
            if difference <= 0 or rng.random() < np.exp(-difference / temperature):
                current_score, current = new_score, candidate
                accepted += 1
                increases += difference > 0
                if current_score < best_score:
                    best, best_score = current.copy(), current_score
            if index in checkpoints:
                evaluations_trace[evaluated] = best_score
        seconds = perf_counter() - began
        result = self.polish(best)
        return {
            "seed": seed, "start_pilots": start.tolist(), "best_unpolished_pilots": best.tolist(),
            "best_unpolished_grid_peak": best_score, "evaluations_trace": evaluations_trace,
            "feasible_objective_evaluations": evaluated, "proposals": attempted,
            "accepted_swaps": accepted, "accepted_uphill_swaps": int(increases),
            "anneal_wall_seconds": seconds, "polishing": result,
        }


def audit_search(study: dict, earlier: dict, runs: int, evaluations: int) -> dict:
    model = FrozenSearch(study)
    record = study["design"]["methods"]["robust"]
    previous = earlier["primary_robust_restarts"]["runs"]
    starts = [np.array(row["terminal_pilots"]) for row in previous]
    verified = check_against_enumeration(model.coarse, np.array(record["pilots"]), model.q)
    polished = [model.polish(pilots) for pilots in starts]
    print("Polished robust upper bounds:", [round(row["certificate"]["upper"], 8) for row in polished],
          flush=True)
    annealed = []
    for i in range(runs):
        start = np.array(record["pilots"]) if i == 0 else starts[(i - 1) % len(starts)]
        result = model.anneal(start, seed=31415 + i, budget=evaluations)
        print(f"Anneal {i + 1:02d}: U={result['polishing']['certificate']['upper']:.8f}, "
              f"{result['proposals']} proposals, {result['anneal_wall_seconds']:.2f} s", flush=True)
        annealed.append(result)
    return {
        "frozen_parameters": {
            "n": model.n, "m": model.m, "k": model.q, "frequency_spread_floor": model.floor,
            "fixed_edges": [0, model.n - 1], "grid_points": model.coarse.shape[0],
            "certificate_points": model.fine.shape[0],
        },
        "published_layout": record, "small_matching_enumeration_max_error": verified,
        "published_restart_polishing": polished,
        "annealing": {
            "temperature": {"initial": 0.025, "final": 0.0003, "schedule": "geometric"},
            "evaluations_per_run_including_start": evaluations, "runs": annealed,
        },
        "old_starts_polished_summary": summarize([row["certificate"]["upper"] for row in polished]),
        "annealing_polished_summary": summarize([row["polishing"]["certificate"]["upper"] for row in annealed]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--anneal-runs", type=int, default=12)
    parser.add_argument("--anneal-evaluations", type=int, default=4000)
    args = parser.parse_args()
    if args.anneal_runs < 1 or args.anneal_evaluations < 2:
        parser.error("At least one annealing run and two evaluations are required")

    original = json.loads((args.results / "erasures_4" / "results.json").read_text())
    preceding = json.loads((args.results / "window_benchmark.json").read_text())
    with threadpool_limits(limits=1, user_api="blas"):
        pools = threadpool_info()
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise RuntimeError("Could not confirm single-thread execution")
        scale = []
        for n, m in ((256, 32), (512, 64)):
            r = m // 4
            pilots, floor = feasible_layout(n, m, r)
            turns = phase_table(np.linspace(1 / n, 12 / n, 321), n)
            row = production_profile(n, pilots, r, turns)
            row["frequency_spread_floor"] = floor
            scale.append(row)
            print(f"M={m}, r={r}, {row['masks']:,} masks: "
                  f"{row['timing_us']['median']:.1f} us production median", flush=True)
            if m == 32:
                medium = medium_enumeration(pilots, turns)
                print(f"M=32, r=4 enumerated: {medium['measured_speedup']:.2f}x, "
                      f"pointwise error {medium['pointwise_max_error']:.2e}", flush=True)
        searches = audit_search(original, preceding, args.anneal_runs, args.anneal_evaluations)

    output = {
        "environment": {
            "cpu": cpu_name(), "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "blas": pools,
        },
        "scale_configuration": {
            "warmup_calls_per_layout": 10, "rounds": 25, "calls_per_round": 20,
            "elapsed_scope": "one production profile including gather, phase-to-phasor conversion, sort, and windows",
            "lags": "1 to 12 samples, 321 points with a precomputed table of phase turns",
            "layouts": "rounded uniform with reproducible +/-2-bin jitter, edges fixed and spread floor met",
        },
        "production_scaling": scale, "measured_m32_r4_enumeration": medium, "search": searches,
    }
    (args.results / "search_scaling.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
