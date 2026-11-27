"""Stress-test frozen pilot patterns with energy-driven erasure masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import gamma

from channels import _ErrorTotals, _fft_response
from ideal_channel import wilson_interval
from run_snr_completion import paired_comparison


SNR_DB = 4.0
SEED = 928391
CALIBRATION_SEED = 612134
QUIET_SNAPSHOTS = 8
POOL_WIDTH = 5
FALSE_ALARM_TARGETS = {"energy_0p5pct": 0.005, "energy_5pct": 0.05}
TOTAL_INTERFERENCE_TO_PILOT_DB = 12.0
ECHO_DELAYS_SAMPLES = (1.5, 3.0)


def complex_noise(rng, shape, power):
    draws = rng.standard_normal((*shape, 2))
    return np.sqrt(power / 2) * (draws[..., 0] + 1j * draws[..., 1])


def calibrate_detector(n_fft, noise_power):
    rng = np.random.default_rng(CALIBRATION_SEED)
    calibration_snapshots = 4096
    noise_only_validation_draws = 250_000
    calibration = complex_noise(rng, (calibration_snapshots, n_fft), noise_power)
    estimated_power = float(np.mean(np.abs(calibration) ** 2))
    terms = QUIET_SNAPSHOTS * POOL_WIDTH
    # Each pooled statistic is the average of independent exponential powers
    # in proper complex AWGN. Adjacent sliding windows can overlap.
    null_samples = rng.gamma(terms, scale=noise_power / terms, size=noise_only_validation_draws)
    thresholds = {
        label: float(gamma.isf(target, terms, scale=estimated_power / terms))
        for label, target in FALSE_ALARM_TARGETS.items()
    }
    return {
        "quiet_snapshots": QUIET_SNAPSHOTS,
        "spectral_pool_width_bins": POOL_WIDTH,
        "independent_calibration_snapshots": calibration_snapshots,
        "noise_only_validation_draws": noise_only_validation_draws,
        "true_noise_power": noise_power,
        "estimated_noise_power": estimated_power,
        "operating_points": {
            label: {
                "target_per_bin_noise_only_false_alarm": FALSE_ALARM_TARGETS[label],
                "threshold_relative_to_clean_pilot_power": threshold,
                "observed_noise_only_false_alarm": float(np.mean(null_samples > threshold)),
            }
            for label, threshold in thresholds.items()
        },
    }


def bands_for_study(n_fft, count, bandwidth, oracle_width):
    guard = int(np.ceil(max(bandwidth, oracle_width) / 2))
    middle = n_fft // 2
    if count == 1:
        return [(guard, n_fft - 1 - guard)]
    return [(guard, middle - guard), (middle + guard, n_fft - 1 - guard)]


def interference_observations(
    center_rng, phase_rng, sensing_rng, n_fft, bins, size, center_ranges,
    bandwidth, oracle_width, noise_power,
):
    count = len(center_ranges)
    locations = center_rng.random((size, count))
    limits = np.asarray(center_ranges)
    centers = limits[:, 0] + np.diff(limits, axis=1)[:, 0] * locations
    offsets = np.linspace(-bandwidth / 2, bandwidth / 2, 5)
    frequencies = (centers[:, :, None] + offsets).reshape(size, -1)
    kernels = _fft_response(n_fft, frequencies[:, None, :] - bins[None, :, None])
    # The first record is the ranging observation. The remaining records
    # contain interference and noise while the pilot transmitter is quiet.
    tone_count = frequencies.shape[1]
    phases = phase_rng.random((size, tone_count, QUIET_SNAPSHOTS + 1))
    amplitude = np.sqrt(10 ** (TOTAL_INTERFERENCE_TO_PILOT_DB / 10) / tone_count)
    received = kernels @ (amplitude * np.exp(2j * np.pi * phases))
    quiet = received[:, :, 1:] + complex_noise(
        sensing_rng, (size, n_fft, QUIET_SNAPSHOTS), noise_power
    )
    bin_power = np.mean(np.abs(quiet) ** 2, axis=2)
    radius = POOL_WIDTH // 2
    pooled = sum(np.roll(bin_power, shift, axis=1) for shift in range(-radius, radius + 1))

    distances = bins[None, :, None] - np.rint(centers)[:, None, :]
    half_width = oracle_width / 2
    oracle = np.any((distances >= -half_width) & (distances < half_width), axis=2)
    return received[:, :, 0], pooled / POOL_WIDTH, oracle


class MaskMetrics:
    def __init__(self):
        self.ideal_erased = 0
        self.ideal_live = 0
        self.missed = 0
        self.false_alarm = 0
        self.retained = 0
        self.hot_retained = 0
        self.residual_power = 0.0

    def record(self, erased, oracle, power, noise_power):
        live = ~erased
        self.ideal_erased += int(np.count_nonzero(oracle))
        self.ideal_live += int(oracle.size - np.count_nonzero(oracle))
        self.missed += int(np.count_nonzero(oracle & live))
        self.false_alarm += int(np.count_nonzero(~oracle & erased))
        self.retained += int(np.count_nonzero(live))
        self.hot_retained += int(np.count_nonzero((power > noise_power) & live))
        self.residual_power += float(np.sum(power, where=live))

    def summary(self):
        return {
            "oracle_erased_observations": self.ideal_erased,
            "oracle_live_observations": self.ideal_live,
            "missed_oracle_erased_observations": self.missed,
            "false_alarm_observations": self.false_alarm,
            "miss_rate_relative_to_oracle": self.missed / self.ideal_erased if self.ideal_erased else None,
            "false_alarm_rate_relative_to_oracle": self.false_alarm / self.ideal_live if self.ideal_live else None,
            "retained_observations": self.retained,
            "mean_retained_interference_power_relative_to_pilot": (
                self.residual_power / self.retained if self.retained else None
            ),
            "retained_interference_power_exceeds_noise_fraction": (
                self.hot_retained / self.retained if self.retained else None
            ),
        }


def simulate_case(pilots, setup, thresholds, count, echoes, trials, batch_size):
    n_fft = setup["n_tones"]
    delays = np.linspace(0, setup["delay_window_samples"] / n_fft, setup["estimator_grid"])
    threshold = setup["outlier_samples"]
    budget = setup["erasure_budget"]
    noise_power = 10 ** (-SNR_DB / 10)
    bandwidth, oracle_width = 24 // count, 32 // count
    center_ranges = bands_for_study(n_fft, count, bandwidth, oracle_width)
    bins = np.arange(n_fft)
    steering = {
        name: np.exp(2j * np.pi * indices[:, None] * delays) for name, indices in pilots.items()
    }
    modes = ["geometric_oracle", *thresholds]

    cases = {
        (echo, mode, name): _ErrorTotals(len(indices) + 1)
        for echo in echoes for mode in modes for name, indices in pilots.items()
    }
    indicators = {key: np.zeros(trials, dtype=bool) for key in cases}
    detector_metrics = {
        (mode, name): MaskMetrics() for mode in modes for name in ("all_fft_bins", *pilots)
    }
    path_rng, echo_rng, data_noise_rng, center_rng, phase_rng, sensing_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(SEED).spawn(6)
    )

    for start in range(0, trials, batch_size):
        stop = min(start + batch_size, trials)
        size = stop - start
        path_draws = path_rng.random((size, 2))
        truth = delays[-1] * path_draws[:, 0]
        direct = np.exp(2j * np.pi * (path_draws[:, 1, None] - truth[:, None] * bins))
        echo_draws = echo_rng.random((size, 2))
        echo_lo, echo_hi = ECHO_DELAYS_SAMPLES
        echo_delay = truth + (echo_lo + (echo_hi - echo_lo) * echo_draws[:, 0]) / n_fft
        unit_echo = np.exp(2j * np.pi * (echo_draws[:, 1, None] - echo_delay[:, None] * bins))
        interference, sensing_power, oracle = interference_observations(
            center_rng, phase_rng, sensing_rng, n_fft, bins, size, center_ranges,
            bandwidth, oracle_width, noise_power,
        )
        received = direct + interference + complex_noise(data_noise_rng, (size, n_fft), noise_power)
        interference_power = np.abs(interference) ** 2
        masks = {"geometric_oracle": oracle, **{
            mode: sensing_power > power_threshold for mode, power_threshold in thresholds.items()
        }}
        for mode, erased in masks.items():
            detector_metrics[mode, "all_fft_bins"].record(erased, oracle, interference_power, noise_power)
            for name, indices in pilots.items():
                erased_pilots = erased[:, indices]
                detector_metrics[mode, name].record(
                    erased_pilots, oracle[:, indices], interference_power[:, indices], noise_power
                )
                erased_count = erased_pilots.sum(axis=1)
                retained = ~erased_pilots
                for echo in echoes:
                    echo_amplitude = 10 ** (echo / 20)
                    pilot_data = (received[:, indices] + echo_amplitude * unit_echo[:, indices]) * retained
                    estimate = delays[np.argmax(np.abs(pilot_data @ steering[name]), axis=1)]
                    estimate[erased_count > len(indices) - 2] = delays[-1] / 2
                    error_samples = n_fft * (estimate - truth)
                    key = (echo, mode, name)
                    outliers = cases[key].record(error_samples / threshold, erased_count)
                    indicators[key][start:stop] = outliers

    reports = {}
    for echo in echoes:
        reports[str(echo)] = {}
        for mode in modes:
            methods = {}
            proposed = indicators[echo, mode, "robust"]
            for name in pilots:
                key = (echo, mode, name)
                row = cases[key].summary(budget)
                row["rmse_samples"] *= threshold
                for group in row["by_erasure_count"]:
                    group["rmse_samples"] *= threshold
                row["outlier_ci95"] = wilson_interval(row["outlier_count"], trials)
                if name != "robust":
                    row["proposed_vs_this_method"] = paired_comparison(proposed, indicators[key])
                if mode != "geometric_oracle":
                    # Reuse the generic contrast with the threshold estimator
                    # playing its first-method role.
                    contrast = paired_comparison(indicators[key], indicators[echo, "geometric_oracle", name])
                    row["this_threshold_minus_same_pattern_oracle"] = {
                        "threshold_only": contrast["proposed_only"],
                        "oracle_only": contrast["comparator_only"],
                        "difference": contrast["proposed_minus_comparator"],
                        "paired_difference_ci95_wald": contrast["paired_difference_ci95_wald"],
                    }
                methods[name] = row
            reports[str(echo)][mode] = methods

    return {
        "interferer_count": count,
        "center_support_bins": center_ranges,
        "interferer_bandwidth_bins_each": bandwidth,
        "oracle_erasure_width_bins_each": oracle_width,
        "mask_diagnostics": {
            mode: {name: detector_metrics[mode, name].summary() for name in ("all_fft_bins", *pilots)}
            for mode in modes
        },
        "by_echo_power_db": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trials", type=int, default=80_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    if args.trials < 2 or args.batch_size < 1:
        parser.error("trials must be at least two and batch size must be positive")

    data = json.loads((args.results / "erasure_baselines.json").read_text())["4"]
    setup = {
        **{key: data["settings"][key] for key in (
            "n_tones", "pilot_count", "delay_window_samples", "estimator_grid", "outlier_samples"
        )},
        "erasure_budget": data["erasures"],
        "snr_db": SNR_DB,
        "trials_per_condition": args.trials,
        "interference_to_pilot_db_total": TOTAL_INTERFERENCE_TO_PILOT_DB,
        "echo_delays_samples": ECHO_DELAYS_SAMPLES,
        "simulation_seed": SEED,
        "calibration_seed": CALIBRATION_SEED,
    }
    pilots = {name: np.asarray(method["pilots"]) for name, method in data["methods"].items()}
    calibration = calibrate_detector(setup["n_tones"], 10 ** (-SNR_DB / 10))
    thresholds = {
        mode: values["threshold_relative_to_clean_pilot_power"]
        for mode, values in calibration["operating_points"].items()
    }
    cases = []
    for count, echoes in ((1, (-12,)), (2, (-12, -6))):
        case = simulate_case(pilots, setup, thresholds, count, echoes, args.trials, args.batch_size)
        cases.append(case)
        for echo, modes in case["by_echo_power_db"].items():
            for mode, methods in modes.items():
                rates = ", ".join(f"{key}={row['outlier_rate']:.3%}" for key, row in methods.items())
                print(f"{count} band(s), echo {echo} dB, {mode}: {rates}", flush=True)

    report = {
        "setup": setup,
        "fixed_pilots": {name: indices.tolist() for name, indices in pilots.items()},
        "detector_calibration": calibration,
        "notes": {
            "sensing": (
                "Quiet snapshots carry interference and independent noise, with no desired pilot. "
                "The interference centers and powers are unchanged within a trial and its tone "
                "phases vary independently between snapshots. The energy detector only sees "
                "quiet snapshots and a threshold set from independent noise-only calibration."
            ),
            "oracle": (
                "Predeclared geometric comparison mask, formed as the union of fixed-width "
                "intervals centered on rounded true centers. This is a comparison policy, "
                "and bins outside the intervals still contain off-grid leakage."
            ),
            "fallback": "With fewer than two retained pilots, use the uniform-prior midpoint.",
            "residual": "Residual power uses interference alone in the ranging observation.",
        },
        "cases": cases,
    }
    output = args.output or args.results / "detector_study.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
