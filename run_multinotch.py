"""Compare contiguous and fragmented blanking in a weak two-ray channel."""

import argparse
import json
from pathlib import Path

from scipy.stats import binomtest

from channels import run_channel_suite
from ideal_channel import wilson_interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--trials", type=int, default=240_000)
    args = parser.parse_args()
    data = json.loads((args.results / "erasures_4" / "results.json").read_text())
    settings = data["settings"]
    n_fft = settings["n_tones"]
    patterns = {name: method["pilots"] for name, method in data["design"]["methods"].items()}
    output = []
    for count in (1, 2):
        channel = {
            "interferer_count": count, "interferer_bandwidth_bins": 24 // count,
            "erasure_width_bins": 32 // count, "full_blanking_width": True,
        }
        rows = run_channel_suite(
            patterns, n_fft=n_fft, trials=args.trials, delay_max=settings["delay_window_samples"] / n_fft,
            delay_grid_points=settings["estimator_grid"], seed=152074, snr_db=(2.0, 4.0, 6.0),
            scenarios=("narrowband_two_ray",), echo_power_db=settings["echo_power_db"],
            echo_delay_samples=settings["echo_delay_samples"], erasure_budget=4,
            interference_to_pilot_db=settings["interference_to_pilot_db"], reference_pattern="nominal",
            **channel,
        )
        for row in rows:
            row["outlier_ci95"] = wilson_interval(row["outlier_count"], row["trials"])
            discordant = row["reference_only_outliers"] + row["pattern_only_outliers"]
            row["paired_pvalue"] = (binomtest(row["pattern_only_outliers"], discordant).pvalue
                                    if discordant else 1.0)
            if row["snr_db"] == 4:
                print(f"{count} intervals | {row['pattern']}: {row['outlier_rate']:.4%}", flush=True)
        output.append({**channel, "methods": rows})
    (args.results / "multinotch.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
