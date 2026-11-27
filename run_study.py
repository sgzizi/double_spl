"""Run the equal-energy OFDM pilot comparison and export its measurements."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ideal_channel import AwgnDraws, screen_masks, wilson_interval
from pilot_design import (
    ambiguity_certificate,
    check_against_enumeration,
    make_starts,
    phase_table,
    swap_search,
    worst_ambiguity,
    worst_frequency_spread,
)


@dataclass(frozen=True)
class Settings:
    n_tones: int = 128
    pilot_count: int = 12
    delay_window_samples: int = 12
    outlier_samples: int = 1
    fit_snr_db: float = 4.0
    snr_db: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0)
    min_spread_ratio: float = 0.95
    restarts: int = 7
    proposals_per_restart: int = 2200
    design_grid: int = 321
    zzb_grid: int = 129
    certificate_grid: int = 16385
    screen_trials: int = 8192
    screen_grid: int = 129
    confirm_trials: int = 80000
    estimator_grid: int = 385
    channel_trials: int = 80000
    interference_to_pilot_db: float = 12.0
    interferer_bandwidth_bins: float = 16.0
    erasure_width_bins: float = 24.0
    echo_power_db: float = -12.0
    echo_delay_samples: tuple[float, float] = (1.5, 3.0)

    @property
    def delay_max(self) -> float:
        return self.delay_window_samples / self.n_tones


def design_patterns(settings: Settings, survivors: int, grids_path: Path) -> tuple[dict, dict]:
    from zzb import make_zzb_objective, noncoherent_pair_error

    uniform = np.rint(np.linspace(0, settings.n_tones - 1, settings.pilot_count)).astype(int)
    floor = settings.min_spread_ratio * worst_frequency_spread(uniform, survivors)
    starts = make_starts(settings.n_tones, uniform, survivors, floor, settings.restarts, seed=37)
    first_lag = settings.outlier_samples / settings.n_tones
    design_delays = np.linspace(first_lag, settings.delay_max, settings.design_grid)
    design_turns = phase_table(design_delays, settings.n_tones)

    def nominal(pilots):
        return float(worst_ambiguity(design_turns, pilots, len(pilots)).max())

    def robust(pilots):
        return float(worst_ambiguity(design_turns, pilots, survivors).max())

    zzb = make_zzb_objective(settings.delay_max, settings.fit_snr_db, settings.zzb_grid,
                             tone_count=settings.n_tones)
    objectives = {"nominal": nominal, "zzb": zzb, "robust": robust}
    patterns = {"uniform": uniform}
    records = {"uniform": {}}
    for name, objective in objectives.items():
        started = perf_counter()
        search = swap_search(objective, starts, survivors, floor, settings.proposals_per_restart, seed=117)
        patterns[name] = search.pilots
        records[name] = {"evaluations": search.evaluated, "search_score": float(search.score)}
        print(f"{name:<9} design in {perf_counter() - started:.1f}s: {search.pilots.tolist()}", flush=True)

    certificate_delays = np.linspace(first_lag, settings.delay_max, settings.certificate_grid)
    turns = phase_table(certificate_delays, settings.n_tones)
    curves = {}
    for name, pilots in patterns.items():
        curves[name] = worst_ambiguity(turns, pilots, survivors)
        erased = ambiguity_certificate(certificate_delays, turns, pilots, survivors)
        total_snr = survivors * 10 ** (settings.fit_snr_db / 10)
        records[name].update({
            "pilots": pilots.tolist(),
            "spread_worst": worst_frequency_spread(pilots, survivors),
            "ambiguity_nominal": ambiguity_certificate(certificate_delays, turns, pilots, len(pilots)),
            "ambiguity_erased": erased,
            "max_binary_pep_bounds": [float(noncoherent_pair_error(rho, total_snr))
                                      for rho in (erased["lower"], erased["upper"])],
            "zzb_nominal_delay_mse": float(zzb(pilots)),
            "enumeration_max_error": check_against_enumeration(design_turns, pilots, survivors),
        })
    np.savez_compressed(grids_path, delay_samples=certificate_delays * settings.n_tones, **curves)
    return patterns, {"minimum_spread": floor, "methods": records}


def run_ideal(settings: Settings, patterns: dict, survivors: int) -> dict:
    screen = AwgnDraws(settings.n_tones, settings.delay_max, settings.screen_trials, settings.screen_grid, 20261127)
    confirm = AwgnDraws(settings.n_tones, settings.delay_max, settings.confirm_trials, settings.estimator_grid, 2211)
    results = {}
    for method, pilots in patterns.items():
        hardest, screening = screen_masks(pilots, survivors, screen, settings.fit_snr_db)
        results[method] = {"screening": screening, "erased": {}, "no_erasures": {}}
        for snr in settings.snr_db:
            results[method]["erased"][snr] = confirm.evaluate(hardest, snr)
            results[method]["no_erasures"][snr] = confirm.evaluate(pilots, snr)
        observed = results[method]["erased"][settings.fit_snr_db]["outlier_rate"]
        print(f"{method:<9} AWGN held-out outliers at {settings.fit_snr_db:g} dB: {observed:.3%}", flush=True)
    return results


def run_practical(settings: Settings, patterns: dict, erased: int) -> list[dict]:
    from channels import run_channel_suite

    rows = run_channel_suite(
        patterns, snr_db=settings.snr_db, n_fft=settings.n_tones, delay_max=settings.delay_max,
        trials=settings.channel_trials, delay_grid_points=settings.estimator_grid,
        erasure_budget=erased, seed=271828,
        interference_to_pilot_db=settings.interference_to_pilot_db,
        interferer_bandwidth_bins=settings.interferer_bandwidth_bins,
        erasure_width_bins=settings.erasure_width_bins, echo_power_db=settings.echo_power_db,
        echo_delay_samples=settings.echo_delay_samples, reference_pattern="zzb",
    )
    for row in rows:
        row["outlier_ci95"] = wilson_interval(row["outlier_count"], row["trials"])
    for row in rows:
        if row["snr_db"] == settings.fit_snr_db and row["scenario"] == "narrowband_two_ray":
            print(f"{row['pattern']:<9} interferer + echo outliers at {settings.fit_snr_db:g} dB: "
                  f"{row['outlier_rate']:.3%}", flush=True)
    return rows


def run_notch_sweep(output: Path) -> None:
    """Stress the four-erasure layouts with wider physical blanking bands."""
    from channels import run_channel_suite

    directory = output / "erasures_4"
    study = json.loads((directory / "results.json").read_text())
    settings = Settings(**study["settings"])
    patterns = {method: row["pilots"] for method, row in study["design"]["methods"].items()}
    records = []
    for width in (24, 32, 40):
        rows = run_channel_suite(
            patterns, snr_db=(settings.fit_snr_db,), n_fft=settings.n_tones, delay_max=settings.delay_max,
            trials=settings.channel_trials, delay_grid_points=settings.estimator_grid,
            scenarios=("narrowband_two_ray",), erasure_budget=4, seed=271829,
            interference_to_pilot_db=settings.interference_to_pilot_db,
            interferer_bandwidth_bins=width - 8, erasure_width_bins=width,
            echo_power_db=settings.echo_power_db, echo_delay_samples=settings.echo_delay_samples,
            reference_pattern="nominal", center_regions=8,
        )
        records.append({"blanked_bins": width, "interferer_bins": width - 8, "methods": rows})
        for row in rows:
            print(f"{width} bins, {row['pattern']:<9} outliers: {row['outlier_rate']:.3%}", flush=True)
    (directory / "notch_sweep.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


def quick_settings(settings: Settings) -> Settings:
    return replace(settings, restarts=2, proposals_per_restart=75, zzb_grid=65,
                   certificate_grid=2049, screen_trials=256, confirm_trials=1024, channel_trials=2048)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(3, 4), nargs="+", default=(3, 4))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="Reduce search and Monte Carlo budgets for a smoke run")
    parser.add_argument("--notch-sweep", action="store_true", help="Stress saved four-erasure layouts with moving bands")
    args = parser.parse_args()
    if args.notch_sweep:
        run_notch_sweep(args.output)
        return
    settings = quick_settings(Settings()) if args.quick else Settings()
    args.output.mkdir(parents=True, exist_ok=True)

    for erased in dict.fromkeys(args.budget):
        print(f"\nErasures: {erased} / {settings.pilot_count}", flush=True)
        output = args.output / f"erasures_{erased}"
        output.mkdir(exist_ok=True)
        survivors = settings.pilot_count - erased
        patterns, design = design_patterns(settings, survivors, output / "ambiguity.npz")
        results = {
            "settings": asdict(settings),
            "erasures": erased,
            "design": design,
            "awgn": run_ideal(settings, patterns, survivors),
            "channels": run_practical(settings, patterns, erased),
        }
        (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
