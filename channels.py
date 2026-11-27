"""Paired Monte Carlo validation with off-grid interference and a weak echo."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


_SCENARIOS = {
    "clean": (False, False),
    "narrowband": (True, False),
    "two_ray": (False, True),
    "narrowband_two_ray": (True, True),
}


class _ErrorTotals:
    def __init__(self, group_count: int):
        self.counts = np.zeros(group_count, dtype=int)
        self.outliers = np.zeros_like(self.counts)
        self.squared_error = np.zeros(group_count)
        self.reference_only_outliers = np.zeros_like(self.counts)
        self.pattern_only_outliers = np.zeros_like(self.counts)

    def record(self, error_samples: np.ndarray, groups: np.ndarray) -> np.ndarray:
        outliers = np.abs(error_samples) > 1
        self.counts += np.bincount(groups, minlength=self.counts.size)
        self.outliers += np.bincount(groups[outliers], minlength=self.counts.size)
        self.squared_error += np.bincount(
            groups, weights=error_samples**2, minlength=self.counts.size
        )
        return outliers

    def record_pairs(
        self, reference_outliers: np.ndarray, outliers: np.ndarray, groups: np.ndarray
    ) -> None:
        self.reference_only_outliers += np.bincount(
            groups[reference_outliers & ~outliers], minlength=self.counts.size
        )
        self.pattern_only_outliers += np.bincount(
            groups[outliers & ~reference_outliers], minlength=self.counts.size
        )

    def group_summary(self, group: int, show_pairs: bool = False) -> dict:
        trials = int(self.counts[group])
        outliers = int(self.outliers[group])
        row = {
            "trials": trials,
            "outlier_count": outliers,
            "outlier_rate": outliers / trials if trials else None,
            "rmse_samples": float(np.sqrt(self.squared_error[group] / trials)) if trials else None,
        }
        if show_pairs:
            row.update(
                reference_only_outliers=int(self.reference_only_outliers[group]),
                pattern_only_outliers=int(self.pattern_only_outliers[group]),
            )
        return row

    def summary(self, erasure_budget: int) -> dict:
        trials = int(self.counts.sum())
        nonempty = np.flatnonzero(self.counts)
        by_erasure_count = [
            {"erased": int(i), **self.group_summary(i)} for i in nonempty
        ]
        return {
            "trials": trials,
            "outlier_count": int(self.outliers.sum()),
            "outlier_rate": float(self.outliers.sum() / trials),
            "rmse_samples": float(np.sqrt(self.squared_error.sum() / trials)),
            "mean_erased": float(np.arange(self.counts.size) @ self.counts / trials),
            "max_erased": int(nonempty[-1]),
            "fraction_over_budget": float(self.counts[erasure_budget + 1 :].sum() / trials),
            "fewer_than_two_pilots": int(self.counts[-2:].sum()),
            "by_erasure_count": by_erasure_count,
        }


def _fft_response(n_fft: int, offset_bins: np.ndarray) -> np.ndarray:
    """FFT response of a rectangular observation to one unit-amplitude tone.

    Offsets are tone frequency minus FFT bin, expressed in bins. The FFT is
    normalized so a unit tone on a bin has unit response in that bin.
    """
    scaled = offset_bins / n_fft
    return (
        np.exp(1j * np.pi * (n_fft - 1) * scaled)
        * np.sinc(offset_bins)
        / np.sinc(scaled)
    )


def _interference_batch(
    n_fft: int,
    bins: np.ndarray,
    random: np.ndarray,
    bandwidth_bins: float,
    erasure_width_bins: float,
    total_power: float,
    center_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half_bandwidth = bandwidth_bins / 2
    lo, hi = center_range or (half_bandwidth, n_fft - 1 - half_bandwidth)
    center = lo + (hi - lo) * random[:, 0]
    offsets = np.linspace(-half_bandwidth, half_bandwidth, 5)
    if bandwidth_bins == 0:
        offsets = np.zeros(1)

    amplitude = np.sqrt(total_power / offsets.size)
    interference = np.zeros((n_fft, center.size), dtype=complex)
    for i, offset in enumerate(offsets):
        phase = np.exp(2j * np.pi * random[:, i + 1])
        difference = center[None, :] + offset - bins
        interference += _fft_response(n_fft, difference) * (amplitude * phase)

    # One common, coarse band location is supplied to the receiver for all
    # patterns. Leakage outside its fixed-width blanking interval is retained.
    reported_center = np.rint(center)
    from_reported_center = bins - reported_center[None, :]
    radius = erasure_width_bins / 2
    erased = (from_reported_center >= -radius) & (from_reported_center < radius)
    return interference, erased, center


def run_channel_suite(
    pilot_patterns: Mapping[str, Sequence[int]],
    *,
    snr_db: Iterable[float] = (0.0, 2.0, 4.0, 6.0),
    n_fft: int = 128,
    delay_max: float | None = None,
    trials: int = 20_000,
    delay_grid_points: int = 385,
    batch_size: int = 1024,
    seed: int = 20261127,
    scenarios: Iterable[str] = tuple(_SCENARIOS),
    interference_to_pilot_db: float = 12.0,
    interferer_bandwidth_bins: float = 16.0,
    erasure_width_bins: float = 24.0,
    echo_power_db: float = -12.0,
    echo_delay_samples: tuple[float, float] = (1.5, 3.0),
    erasure_budget: int = 3,
    reference_pattern: str | None = None,
    center_regions: int | None = None,
    interferer_count: int = 1,
    full_blanking_width: bool = False,
) -> list[dict]:
    """Evaluate grid ML with common physical conditions across pilot patterns.

    Delay is normalized by subcarrier spacing, and output error is in samples.
    SNR is direct-path pilot power relative to per-bin complex noise power.
    Narrowband trials draw a common center uniformly over centers with support
    inside the FFT band. Five tones with independent phases span the specified
    bandwidth and have the requested total expected power relative to one
    direct-path pilot. A rounded center models a supplied coarse band location,
    with a fixed-width interval blanked by every design. Off-bin leakage outside
    the interval stays in the data. The echo has independent phase, fixed
    relative power, and uniformly drawn additional delay in samples. With two
    interferers, bandwidth and blanking width apply per interferer, centers
    move independently in separate spectral halves, and power is split equally.

    Errors above one sample are counted as outliers. Trials with fewer than two
    remaining pilots use the midpoint of the delay search and are counted
    separately. If a reference is supplied, the report includes counts of
    discordant outliers on the paired trials. Supply ``center_regions`` to
    compute these error statistics in fixed equal-width regions of the
    physical interferer center's sampling range, measured in FFT bins.
    """
    if n_fft < 2 or trials < 1 or batch_size < 1 or delay_grid_points < 2:
        raise ValueError("FFT size, trial count, batch size and delay grid must be valid")
    delay_max = 12 / n_fft if delay_max is None else float(delay_max)
    if not 0 < delay_max < 1:
        raise ValueError("delay_max must be between 0 and 1")
    snr_values = tuple(float(value) for value in snr_db)
    if (
        not snr_values
        or not np.all(np.isfinite(snr_values))
        or len(set(snr_values)) != len(snr_values)
    ):
        raise ValueError("snr_db must contain finite, distinct values")
    cases = tuple(scenarios)
    if (
        not cases
        or any(case not in _SCENARIOS for case in cases)
        or len(set(cases)) != len(cases)
    ):
        raise ValueError("scenarios must contain distinct supported scenario names")
    if not pilot_patterns or (
        reference_pattern is not None and reference_pattern not in pilot_patterns
    ):
        raise ValueError("supply pilot patterns and select a reference from those patterns")
    if erasure_budget < 0:
        raise ValueError("erasure_budget must be nonnegative")
    if center_regions is not None and (
        not isinstance(center_regions, (int, np.integer)) or center_regions < 1 or interferer_count != 1
    ):
        raise ValueError("center_regions requires one interferer and a positive integer")
    if interferer_count not in (1, 2):
        raise ValueError("interferer_count must be one or two")

    patterns = {}
    for name, positions in pilot_patterns.items():
        index = np.asarray(positions)
        if index.ndim != 1 or index.size < 2 or index.dtype.kind not in "iu":
            raise ValueError(f"pilot pattern {name!r} requires at least two integer bins")
        if np.any(index < 0) or np.any(index >= n_fft) or np.unique(index).size != index.size:
            raise ValueError(f"pilot pattern {name!r} requires distinct bins in the FFT band")
        patterns[name] = np.sort(index)

    has_interference = any(_SCENARIOS[case][0] for case in cases)
    has_echo = any(_SCENARIOS[case][1] for case in cases)
    if has_interference and (
        not np.isfinite(interference_to_pilot_db)
        or not 0 <= interferer_bandwidth_bins < n_fft - 1
        or not 0 <= erasure_width_bins <= n_fft
    ):
        raise ValueError("interference power, bandwidth or blanking width is outside its range")
    center_ranges = [None]
    if has_interference and (interferer_count == 2 or full_blanking_width):
        guard = np.ceil(max(interferer_bandwidth_bins, erasure_width_bins) / 2)
        if interferer_count == 2:
            middle = n_fft // 2
            center_ranges = [(guard, middle - guard), (middle + guard, n_fft - 1 - guard)]
        else:
            center_ranges = [(guard, n_fft - 1 - guard)]
        if any(low >= high for low, high in center_ranges):
            raise ValueError("interference and blanking bands must fit in their allocated spectrum")
    echo_min, echo_max = echo_delay_samples
    if has_echo and (
        not np.isfinite(echo_power_db) or not 0 < echo_min <= echo_max < n_fft * (1 - delay_max)
    ):
        raise ValueError("echo power must be finite and the latest echo must fit in one period")

    freq = np.arange(n_fft)[:, None]
    grid = np.linspace(0, delay_max, delay_grid_points)
    dictionaries = {
        name: np.exp(2j * np.pi * grid[:, None] * live_bins)
        for name, live_bins in patterns.items()
    }
    aggregate = {
        (case, name, snr): _ErrorTotals(live_bins.size + 1)
        for case in cases
        for name, live_bins in patterns.items()
        for snr in snr_values
    }
    center_aggregate = {}
    if has_interference and center_regions is not None:
        half_bandwidth = interferer_bandwidth_bins / 2
        center_min, center_max = center_ranges[0] or (half_bandwidth, n_fft - 1 - half_bandwidth)
        center_edges = np.linspace(center_min, center_max, center_regions + 1)
        center_aggregate = {
            key: _ErrorTotals(center_regions) for key in aggregate if _SCENARIOS[key[0]][0]
        }
    noise_amplitudes = {snr: 10 ** (-snr / 20) for snr in snr_values}
    streams = np.random.SeedSequence(seed).spawn(4)
    path_rng, noise_rng, echo_rng, interference_rng = (np.random.default_rng(s) for s in streams)

    for start in range(0, trials, batch_size):
        size = min(batch_size, trials - start)
        direct_random = path_rng.random((size, 2))
        truth = delay_max * direct_random[:, 0]
        direct_phase = np.exp(2j * np.pi * direct_random[:, 1])
        direct = np.exp(-2j * np.pi * freq * truth[None, :]) * direct_phase
        noise_samples = noise_rng.standard_normal((size, n_fft, 2))
        unit_noise = ((noise_samples[:, :, 0] + 1j * noise_samples[:, :, 1]) / np.sqrt(2)).T

        if has_interference:
            power_per_interferer = 10 ** (interference_to_pilot_db / 10) / interferer_count
            random_interference = interference_rng.random((size, interferer_count, 6))
            for i, center_range in enumerate(center_ranges):
                component, blanked, physical_center = _interference_batch(
                    n_fft, freq, random_interference[:, i], interferer_bandwidth_bins,
                    erasure_width_bins, power_per_interferer, center_range,
                )
                if i == 0:
                    interference, mask = component, blanked
                else:
                    interference += component
                    mask |= blanked
            if center_aggregate:
                center_group = np.searchsorted(center_edges[1:-1], physical_center, side="right")
        if has_echo:
            echo_random = echo_rng.random((size, 2))
            offset = (echo_min + (echo_max - echo_min) * echo_random[:, 0]) / n_fft
            echo = 10 ** (echo_power_db / 20) * np.exp(2j * np.pi * echo_random[:, 1])
            echo = np.exp(-2j * np.pi * freq * (truth + offset)[None, :]) * echo

        for case in cases:
            use_interference, use_echo = _SCENARIOS[case]
            record_centers = use_interference and bool(center_aggregate)
            channel = direct + echo if use_echo else direct
            if use_interference:
                channel = channel + interference
            keep = ~mask if use_interference else np.ones_like(channel, dtype=bool)

            for snr in snr_values:
                received = (channel + noise_amplitudes[snr] * unit_noise) * keep
                estimates = {}
                for name, live_bins in patterns.items():
                    remaining = keep[live_bins].sum(axis=0)
                    score = np.abs(dictionaries[name] @ received[live_bins])
                    estimate = grid[np.argmax(score, axis=0)]
                    estimate[remaining < 2] = delay_max / 2
                    error_samples = n_fft * (estimate - truth)
                    key = (case, name, snr)
                    erased_count = live_bins.size - remaining
                    outliers = aggregate[key].record(error_samples, erased_count)
                    estimates[name] = outliers, erased_count
                    if record_centers:
                        center_aggregate[key].record(error_samples, center_group)
                if reference_pattern is not None:
                    reference_outliers, _ = estimates[reference_pattern]
                    for name, (outliers, erased_count) in estimates.items():
                        key = (case, name, snr)
                        aggregate[key].record_pairs(reference_outliers, outliers, erased_count)
                        if record_centers:
                            center_aggregate[key].record_pairs(reference_outliers, outliers, center_group)

    rows = []
    for (case, name, snr), totals in aggregate.items():
        row = {"scenario": case, "pattern": name, "snr_db": snr, **totals.summary(erasure_budget)}
        if reference_pattern is not None:
            row.update(
                reference_pattern=reference_pattern,
                reference_only_outliers=int(totals.reference_only_outliers.sum()),
                pattern_only_outliers=int(totals.pattern_only_outliers.sum()),
            )
        if (case, name, snr) in center_aggregate:
            center_totals = center_aggregate[case, name, snr]
            row["by_center_region"] = [
                {
                    "region": group,
                    "center_lo_bin": float(center_edges[group]),
                    "center_hi_bin": float(center_edges[group + 1]),
                    **center_totals.group_summary(group, show_pairs=reference_pattern is not None),
                }
                for group in range(center_totals.counts.size)
            ]
        rows.append(row)
    return rows
