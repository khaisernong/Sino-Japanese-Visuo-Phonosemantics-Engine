"""Dynamics / timecourse hooks.

Provides a standard interface for time-resolved data (ERP windows,
fixation-time bins) and time-window RSA or temporal decoding.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TimeWindow:
    """Named time window for temporal analysis."""

    name: str
    start_ms: float
    end_ms: float


# Standard ERP windows
N170 = TimeWindow("N170", 130, 200)
N400 = TimeWindow("N400", 300, 500)
LPC = TimeWindow("LPC", 500, 800)

DEFAULT_WINDOWS = [N170, N400, LPC]


def window_average(
    timeseries: np.ndarray,
    sample_rate_hz: float,
    window: TimeWindow,
) -> np.ndarray:
    """Average a timeseries within a named window.

    Parameters
    ----------
    timeseries : (N, T) array — N items × T time samples.
    sample_rate_hz : sampling rate in Hz.
    window : TimeWindow specifying [start_ms, end_ms).

    Returns
    -------
    (N,) mean amplitude within the window.
    """
    ms_per_sample = 1000.0 / sample_rate_hz
    start_idx = int(window.start_ms / ms_per_sample)
    end_idx = int(window.end_ms / ms_per_sample)
    end_idx = min(end_idx, timeseries.shape[1])
    return timeseries[:, start_idx:end_idx].mean(axis=1)


def time_window_rsa(
    timeseries: np.ndarray,
    sim_target: np.ndarray,
    sample_rate_hz: float,
    windows: list[TimeWindow] | None = None,
) -> dict[str, float]:
    """Compute RSA (Spearman ρ) at each time window.

    Parameters
    ----------
    timeseries : (N, T) neural/behavioral timeseries.
    sim_target : (N, N) target similarity matrix.
    sample_rate_hz : sampling rate.
    windows : list of TimeWindow; defaults to [N170, N400, LPC].

    Returns
    -------
    dict mapping window name → Spearman ρ.
    """
    from cjksem.eval.alignment import cosine_sim_matrix, rsa_spearman

    windows = windows or DEFAULT_WINDOWS
    results: dict[str, float] = {}
    for w in windows:
        amps = window_average(timeseries, sample_rate_hz, w)
        sim_amp = cosine_sim_matrix(amps.reshape(-1, 1))
        rsa_res = rsa_spearman(sim_amp, sim_target)
        results[w.name] = rsa_res["rho"]
    return results
