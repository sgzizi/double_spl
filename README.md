# Reproducing the OFDM pilot-erasure experiments

This repository contains the experiment code and numerical results for *Certifiable Pilot Placement for OFDM Ranging Under Erasures* by Zijun Wang, Ruining Guo, and Jiahua Xiang.

The experiments evaluate equal-power pilot layouts that tolerate a specified number of erased tones. The measurements distinguish the certified correlation bound, the binary decision bound, and the empirical error rate of the full delay search.

## Setup

The reference run used Python 3.13.9. Install the versions listed in requirements.txt and run the commands from the repository root.

    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

## Rebuild the figures

The input data are included. This command draws vector PDF and PNG figures and regenerates the numeric LaTeX tables.

    python paper/build_assets.py

## Rerun the experiments

    python run_study.py
    python run_erasure_baselines.py
    python run_density_study.py
    python run_multinotch.py
    python run_threshold_check.py
    python run_snr_completion.py
    python run_all_masks.py
    python run_window_benchmark.py
    python run_search_scaling.py
    python run_detector_study.py
    python run_matched_energy.py
    python paper/build_assets.py

Run the commands in order. The later scripts load the pilot layouts saved by the earlier ones. The full runs, especially the maskwise Ziv–Zakai searches and the 495-mask screen, take longer than building the figures from the included data. Use a separate checkout for exploratory runs. The timing script reports the machine and records each timing batch. Absolute timings can differ between computers.

| Result | Data |
| --- | --- |
| Worst correlation envelopes and example masks | [Four-erasure design and receiver results](results/erasures_4/results.json), [correlation envelopes](results/erasures_4/ambiguity.npz) |
| Six design objectives and error rates | [Maskwise Ziv–Zakai comparison](results/erasure_baselines.json) |
| Pilot densities | [Density study](results/density_study.json) |
| Full signal-to-noise ratio sweep | [Fixed-mask sweep](results/snr_completion.json) |
| All 495 masks at 4 dB and the independent top-ten retest | [Mask counts, percentiles, and intervals](results/all_masks.json) |
| Matched erased bandwidth with a weak echo | [Single-band and split-band tests](results/multinotch.json) |
| Error-threshold sensitivity | [Fixed-mask threshold sweep](results/threshold_sensitivity.json) |
| Single-thread timings and restart outcomes | [Window benchmark](results/window_benchmark.json) |
| Timing at 32 and 64 pilots, and a one-swap optimality audit | [Search and scaling results](results/search_scaling.json) |
| Energy-based blanking with a weak or stronger echo | [Detector calibration, erasure diagnostics, and receiver results](results/detector_study.json) |
| Sixteen pilots at matched retained or pre-erasure total SNR | [Screening, independent paired retests, and certificate values](results/matched_energy.json) |

The mask percentiles use the observed screening rates. The top-ten estimates use fresh samples after the masks are fixed. Figure 2(b) uses supplied rounded band centers and retains leakage outside the blanked intervals. The detector study uses pilot-free snapshots to select bins by energy and reports misses and outside-band flags relative to the supplied-band mask. Both receiver studies use the original layouts from the matched searches. The annealed layouts are used for the separate search audit. Enumeration was timed with four erasures through 32 pilots. The quarter-erasure results time the window evaluator alone.

The matched-energy study uses the original 12- and 16-pilot layouts. It screens masks at equal retained total SNR \(q\gamma\), selects one mask per layout, and uses new paired draws to confirm the rates. The equal pre-erasure total SNR \(M\gamma\) sensitivity keeps those masks and draws fixed. Its additional 12-pilot retest uses the same screening protocol as the 16-pilot case.
