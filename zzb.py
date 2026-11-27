"""Noncoherent Ziv–Zakai design criterion for equal-power OFDM pilots."""

from collections.abc import Callable

import numpy as np
from scipy.special import i0e, roots_legendre
from scipy.stats import ncx2


def noncoherent_pair_error(correlation: np.ndarray | float, total_snr: float) -> np.ndarray:
    """Return equal-prior AWGN binary delay error for a normalized ACF magnitude.

    The linear ``total_snr`` sums the received per-tone SNRs. Equations 15–17
    of Graff and Humphreys (IEEE TWC, 2025, doi:10.1109/TWC.2025.3556788)
    express the error using a Marcum Q function and a modified Bessel function.
    """
    if not np.isfinite(total_snr) or total_snr < 0:
        raise ValueError("total_snr must be finite and nonnegative")
    rho = np.clip(np.asarray(correlation, dtype=float), 0.0, 1.0)
    separation = np.sqrt((1.0 - rho) * (1.0 + rho))
    half_snr = total_snr / 2.0
    # Rationalize 1 - separation so the noncentrality stays accurate near rho=0.
    a_squared = half_snr * rho**2 / (1.0 + separation)
    b_squared = half_snr * (1.0 + separation)
    marcum_q = ncx2.sf(b_squared, 2, a_squared)
    bessel_term = 0.5 * np.exp(-half_snr * (1.0 - rho)) * i0e(half_snr * rho)
    return np.clip(marcum_q - bessel_term, 0.0, 0.5)


def make_zzb_objective(
    delay_max: float,
    per_tone_snr_db: float,
    grid_points: int = 129,
    *,
    tone_count: int | None = None,
) -> Callable[[np.ndarray], float]:
    """Build the no-erasure ZZB objective for a uniform prior on [0, delay_max].

    Delay is in units of 1 / subcarrier spacing, so the result is the MSE
    bound in squared normalized delay units. ``pilots`` are physical frequency
    indices in increasing-frequency coordinates, irrespective of FFT storage
    order. When supplied, ``tone_count`` precomputes phasors for indices 0
    through ``tone_count - 1``.
    """
    if not np.isfinite(delay_max) or delay_max <= 0:
        raise ValueError("delay_max must be finite and positive")
    if grid_points < 2:
        raise ValueError("grid_points must be at least two")
    if tone_count is not None and tone_count < 1:
        raise ValueError("tone_count must be positive")

    per_tone_snr = 10.0 ** (per_tone_snr_db / 10.0)
    nodes, weights = roots_legendre(grid_points)
    delays = (nodes + 1.0) * (delay_max / 2.0)
    # Equation 18 after changing the delay coordinate to delta = Delta_f * tau.
    integration_weights = weights * delays * (delay_max - delays) / 2.0
    frequencies = 2j * np.pi * delays[:, None]
    phasors = None if tone_count is None else np.exp(frequencies * np.arange(tone_count))

    def objective(pilots: np.ndarray) -> float:
        pilots = np.asarray(pilots)
        if pilots.ndim != 1 or not pilots.size or not np.issubdtype(pilots.dtype, np.integer):
            raise ValueError("pilots must be a nonempty vector of integer frequency indices")
        if phasors is None:
            selected = np.exp(frequencies * pilots)
        else:
            if pilots.min() < 0 or pilots.max() >= phasors.shape[1]:
                raise ValueError("pilots are outside the precomputed tone range")
            selected = phasors[:, pilots]
        correlation = np.abs(selected.mean(axis=1))
        pair_error = noncoherent_pair_error(correlation, pilots.size * per_tone_snr)
        return float(integration_weights @ pair_error)

    return objective
