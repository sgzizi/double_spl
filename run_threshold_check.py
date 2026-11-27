"""Change the error threshold without redesigning pilots or reselecting masks."""

import json
from pathlib import Path

import numpy as np

from ideal_channel import AwgnDraws
from pilot_design import ambiguity_certificate, phase_table


def main():
    results = Path(__file__).resolve().parent / "results"
    study = json.loads((results / "erasure_baselines.json").read_text())["4"]
    settings = study["settings"]
    n_tones = settings["n_tones"]
    end = settings["delay_window_samples"] / n_tones
    snr = settings["fit_snr_db"]
    draws = AwgnDraws(n_tones, end, settings["confirm_trials"], settings["estimator_grid"], seed=2211)
    thresholds = (0.5, 1.0, 2.0, 4.0, 6.0)
    grids = {threshold: np.linspace(threshold / n_tones, end, settings["certificate_grid"])
             for threshold in thresholds}
    turns = {threshold: phase_table(grid, n_tones) for threshold, grid in grids.items()}
    methods = {}
    for name, method in study["methods"].items():
        survivors = np.array(method["screening"]["selected_survivors"])
        pilots = np.array(method["pilots"])
        errors = np.abs(draws.delay_errors(survivors, snr))
        rates = []
        for threshold in thresholds:
            certificate = ambiguity_certificate(grids[threshold], turns[threshold], pilots, len(survivors))
            rates.append({"threshold_samples": threshold,
                          "events": int(np.count_nonzero(errors > threshold)),
                          "ambiguity_upper": certificate["upper"]})
        if rates[1]["events"] != method["screened_mask_confirmation"]["events"]:
            raise AssertionError(f"One-sample threshold did not reproduce the held-out count for {name}")
        methods[name] = rates
    output = {"snr_db": snr, "trials": len(draws.delays), "methods": methods}
    (results / "threshold_sensitivity.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
