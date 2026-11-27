"""Independent screening and confirmation for adversarial hard-erasure masks."""

from itertools import combinations

import numpy as np


def wilson_interval(events: int, trials: int) -> list[float]:
    critical = 1.959963984540054
    rate = events / trials
    scale = 1 + critical**2 / trials
    center = (rate + critical**2 / (2 * trials)) / scale
    radius = critical * np.sqrt(rate * (1 - rate) / trials + critical**2 / (4 * trials**2)) / scale
    return [max(0.0, float(center - radius)), min(1.0, float(center + radius))]


class AwgnDraws:
    def __init__(self, n_tones: int, delay_max: float, trials: int, grid_points: int, seed: int):
        self.n_tones = n_tones
        rng = np.random.default_rng(seed)
        self.delays = rng.uniform(0, delay_max, size=trials)
        self.grid = np.linspace(0, delay_max, grid_points)
        indices = np.arange(n_tones)
        self.signal = np.exp(-2j * np.pi * indices[:, None] * self.delays)
        self.dictionary = np.exp(2j * np.pi * self.grid[:, None] * indices)
        noise_real = rng.standard_normal((n_tones, trials))
        noise_imaginary = rng.standard_normal((n_tones, trials))
        self.noise = (noise_real + 1j * noise_imaginary) / np.sqrt(2)

    def delay_errors(self, survivors: np.ndarray, snr_db: float) -> np.ndarray:
        """Return signed delay errors in sample periods on these fixed draws."""
        dictionary = np.ascontiguousarray(self.dictionary[:, survivors])
        signal = self.signal[survivors]
        noise = 10 ** (-snr_db / 20) * self.noise[survivors]
        received = signal + noise
        errors = np.empty_like(self.delays)
        for begin in range(0, len(self.delays), 2048):
            end = begin + 2048
            scores = np.abs(dictionary @ received[:, begin:end])
            estimated = self.grid[np.argmax(scores, axis=0)]
            errors[begin:end] = (estimated - self.delays[begin:end]) * self.n_tones
        return errors

    def evaluate(self, survivors: np.ndarray, snr_db: float) -> dict:
        errors = self.delay_errors(survivors, snr_db)
        events = int(np.count_nonzero(np.abs(errors) > 1.0))
        trials = len(errors)
        return {
            "events": events,
            "trials": trials,
            "outlier_rate": events / trials,
            "outlier_ci95": wilson_interval(events, trials),
            "rmse_samples": float(np.sqrt(np.mean(errors**2))),
        }


def screen_masks(
    pilots: np.ndarray, survivors: int, draws: AwgnDraws, snr_db: float
) -> tuple[np.ndarray, dict]:
    """Select a physical survivor mask from the screening sample only."""
    sets = np.array(list(combinations(pilots, survivors)))
    events = np.array([draws.evaluate(mask, snr_db)["events"] for mask in sets])
    hardest = int(np.argmax(events))
    rates = events / len(draws.delays)
    return sets[hardest], {
        "masks": len(sets),
        "mean_outlier_rate": float(rates.mean()),
        "max_outlier_rate": float(rates[hardest]),
        "selected_survivors": sets[hardest].tolist(),
    }
