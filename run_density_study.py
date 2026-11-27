"""Test certified erasure robustness at two additional OFDM pilot densities."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from run_study import Settings, design_patterns, quick_settings, run_ideal


CONFIGURATIONS = ((128, 8, 2), (256, 16, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/density_study.json"))
    parser.add_argument("--quick", action="store_true", help="Reduce search and Monte Carlo budgets")
    args = parser.parse_args()
    records = []

    with TemporaryDirectory(prefix="ofdm-density-") as work:
        for n_tones, pilots, erasures in CONFIGURATIONS:
            settings = Settings(n_tones=n_tones, pilot_count=pilots, screen_trials=4096,
                                fit_snr_db=4.0, snr_db=(4.0,))
            if args.quick:
                settings = quick_settings(settings)
            survivors = pilots - erasures
            print(f"\n{n_tones} tones, {pilots} pilots, {erasures} erasures", flush=True)
            patterns, design = design_patterns(settings, survivors, Path(work) / "ambiguity.npz")
            record = {
                "settings": asdict(settings),
                "erasures": erasures,
                "design": design,
                "awgn": run_ideal(settings, patterns, survivors),
            }
            if n_tones == 256:
                # An additional lower-SNR stress check addresses saturation at 4 dB.
                stress = replace(settings, fit_snr_db=0.0, snr_db=(0.0, 2.0))
                record["awgn_low_snr_stress"] = {
                    "screen_snr_db": stress.fit_snr_db,
                    "tested_snr_db": stress.snr_db,
                    "methods": run_ideal(stress, patterns, survivors),
                }
            records.append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
