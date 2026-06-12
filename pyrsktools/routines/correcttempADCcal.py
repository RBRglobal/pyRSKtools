# correcttempADCcal.py — v1.0.0
# SPDX-FileCopyrightText: 2026 RBR Ltd.
# SPDX-License-Identifier: Apache-2.0
"""correcttempADCcal - remove periodic A2D self-calibration outliers from temperature.

Standalone, array-in / array-out routine (no RSK object, no file I/O). RBR
instruments' analogue-to-digital (A2D) converter recalibrates periodically;
while it does, one or more temperature samples are affected and become outliers.
This routine detects those recurring outliers and replaces the affected samples
by interpolation from clean neighbours.

The self-cal event is driven by the instrument's own 60-s clock cycle, and the
same clock stamps every sample, so once the cycle's phase is locked the
contaminated samples in the whole record are determined exactly: the ADC does
not skip cycles, and the timestamps do not drift relative to the cycle (both
come from the same clock). If the phase cannot be locked (the file does not
exhibit the artefact, or is too short to verify) the routine makes no change and
returns the series unchanged rather than fabricating a correction.

This module is intentionally self-contained so it can be lifted into another
repository unchanged; it depends only on ``numpy`` and ``scipy``.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.ndimage import median_filter

__version__ = "1.0.0"

__all__ = ["correcttempADCcal"]

# Input vector type. Each input is a 1-D vector of numbers -- a Python list or
# tuple, or a 1-D numpy array -- and is converted to a float64 numpy array
# internally, so callers need not build numpy arrays themselves. A scalar or a
# 2-D/N-D input is rejected with ValueError: the routine corrects one time series
# (a vector), not a matrix.
Vector = npt.ArrayLike

# --- tuning constants -------------------------------------------------------
K_SIGMA = 5.0
BASELINE_WIN = 5  # samples, centred rolling median -> baseline
MAX_RUN_SECONDS = 2.0  # longest plausible spike+tail (covers slow thermistors with tau <~ 1 s)
PHASE_TOL_SECONDS = 2.0  # +/- tolerance of the learned phase; wide enough to span the
# full spike tail at any sample rate (e.g. 32 Hz -> 64 samples)
MIN_EVENTS_FOR_PHASE = 5  # below this there are too few events to lock a phase
PHASE_PEAK_SIGNIFICANCE = 3.0  # peak bin must beat the median bin by this ratio
PHASE_PEAK_VS_BEST_OUTSIDE = 1.8  # peak bin must also be >= this many times the largest bin
# OUTSIDE the phase-tolerance window. Catches sample-tick
# aliasing on slow loggers (e.g. ~0.1 Hz, where every
# 10-s tick has near-equal noise counts: the median-based
# significance check still passes, but peak/best-outside ~ 1
# and this check rejects).

# Amplitude-threshold bounds. The per-sample threshold is K*sigma, clipped to
# [THRESHOLD_MIN_C, THRESHOLD_MAX_C]:
#   - THRESHOLD_MIN_C (0.15 mK) stops the threshold collapsing to 0 on
#     heavily-quantised quiet-water data where the local MAD is exactly 0.
#   - THRESHOLD_MAX_C (0.5 mK) stops it climbing past the typical spike
#     amplitude when the local MAD is inflated by slow trends or turbulence.
THRESHOLD_MIN_C = 1.5e-4
THRESHOLD_MAX_C = 5.0e-4

# Per-sample cap on how far the interpolated replacement may pull a sample down.
# A real self-cal spike is ~1-2 mK; anything larger is the interpolator reaching
# across a ramp or step edge.
MAX_CORRECTION_C = 2.0e-3


def correcttempADCcal(temperature: Vector, time: Vector) -> Tuple[npt.NDArray, npt.NDArray]:
    """Remove the periodic A2D self-calibration outliers from a temperature vector.

    Version: 1.0.0

    Args:
        temperature: 1-D vector of temperature samples in degrees C (a list, tuple,
            or 1-D numpy array).
        time: matching 1-D vector of sample times in **seconds** (same length as
            ``temperature``). Elapsed or absolute both work: the routine phase-locks on
            the 60-s self-cal cycle, so it only needs the 60-s periodicity and a
            consistent phase -- not an absolute wall-clock reference. The intervals must
            be the true sample spacing.

    Returns:
        tuple: ``(temperature_corrected, mask)`` -- both are 1-D ``numpy.ndarray`` the
        same length as the inputs. ``temperature_corrected`` (float) is the cleaned series
        (still a valid temperature, a drop-in replacement) and ``mask`` (bool) is True for
        the samples that were actually corrected. A detected run that was skipped (no
        finite neighbour, or the whole series) or whose interpolated proposal clamped to no
        change is excluded, so ``mask.sum()`` is the number of samples genuinely modified.
        If the periodic self-cal signature cannot be confirmed (the file does not exhibit
        it, or is too short to verify), the series is returned unchanged with an all-False
        ``mask`` -- the routine never fabricates a correction.

    Raises:
        ValueError: if the inputs are not matched 1-D vectors (a scalar or a 2-D/N-D
            input, or two different lengths), or if ``time`` decreases.

    Example:

    >>> from pyrsktools import routines
    >>> temperature_corrected, mask = routines.correcttempADCcal(temperature, time)
    """
    temperature = np.asarray(temperature, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)

    if temperature.ndim != 1 or time.ndim != 1:
        raise ValueError("temperature and time must be 1-D arrays")
    if temperature.shape != time.shape:
        raise ValueError(
            f"temperature and time must be the same length " f"({temperature.size} vs {time.size})"
        )
    if time.size >= 2 and np.any(np.diff(time) < 0):
        raise ValueError("time must be non-decreasing (sort the inputs first)")

    # Work in integer microseconds: the routine phase-locks on the 60-s self-cal
    # cycle, so only the 60-s periodicity matters (not an absolute reference) —
    # rounding to us keeps the phase grid exact and tie-break-stable.
    t_us = np.rint(time * 1e6).astype(np.int64)

    runs = detect_spike_runs(t_us, temperature)
    temperature_corrected = apply_replacement(temperature, runs)

    # Mask the samples whose value was actually changed. apply_replacement skips a
    # run with no finite neighbour (and a whole-series run) and clamps upward /
    # over-large proposals to no change, so a sample in a detected run is not
    # necessarily corrected. Deriving the mask from the realised change (finite and
    # value differs) keeps mask.sum() equal to the number of samples truly modified
    # and never marks a skipped or clamped sample.
    mask = np.isfinite(temperature) & (temperature_corrected != temperature)
    return temperature_corrected, mask


# --- detection --------------------------------------------------------------
def detect_spike_runs(
    t_us: npt.NDArray, temperature: npt.NDArray, k_sigma: float = K_SIGMA
) -> List[Tuple[int, int]]:
    """Return contiguous-index runs ``[(s, e), ...]`` identified as self-cal outliers.

    The self-cal event fires on the instrument's fixed 60-s cycle and the same
    clock stamps every sample, so once the phase is locked the event is known to
    fire on every 60-s slot of the record. Detection therefore reduces to:

      1. Lock the phase via :func:`_learn_phase` - succeeds iff amplitude-flagged
         events cluster at a single minute-offset clearly above the noise floor.
         Fails -> return ``[]`` (no runs; the caller leaves the series unchanged).
      2. Stamp every 60-s grid slot with a run of the modal length measured from
         amplitude-confirmed events. Amplitude is not consulted when deciding
         whether any individual slot is an outlier.
    """
    t = t_us  # integer microseconds
    y = temperature
    n = len(y)
    if n < 3:
        return []  # too short to lock a phase -> no correction

    # Median-of-diffs, not mean-across-record: mid-record gaps (logging pauses,
    # battery swaps) would inflate a mean-based estimate and wreck every
    # rate-aware threshold downstream. t is integer microseconds.
    diffs_s = np.diff(t).astype(np.float64) / 1e6
    dt_s = float(np.median(diffs_s))
    if dt_s <= 0:
        return []  # cannot determine sample rate -> no correction
    noise_win = max(9, int(round(60.0 / dt_s)))  # ~1 minute
    max_run_samples = max(1, int(round(MAX_RUN_SECONDS / dt_s)))  # rate-aware cap
    phase_tol_samples = max(1, int(round(PHASE_TOL_SECONDS / dt_s)))

    baseline = _rolling_median(y, window=BASELINE_WIN, min_periods=1)
    residual = y - baseline

    # Local robust sigma (rolling MAD of |residual|). The K*sigma threshold is
    # clipped between THRESHOLD_MIN_C and THRESHOLD_MAX_C so a collapsed sigma
    # (quantised quiet data) cannot drop it to 0, and an inflated sigma cannot
    # push it past the typical spike amplitude. Used ONLY to seed phase-learning.
    rolling_mad = _rolling_median(np.abs(residual), window=noise_win, min_periods=noise_win // 3)
    local_sigma = 1.4826 * rolling_mad
    local_sigma = np.where(np.isnan(local_sigma), np.nanmedian(local_sigma), local_sigma)
    threshold = np.clip(k_sigma * local_sigma, THRESHOLD_MIN_C, THRESHOLD_MAX_C)

    amplitude_flag = residual > threshold

    phase_s = _learn_phase(t, amplitude_flag)
    if phase_s is None:
        return []  # no 60-s self-cal pattern detected -> no correction

    # Measure modal run length from amplitude-flagged runs whose start sample
    # sits within phase tolerance. Typically 1 sample at <= 1 Hz, 2 at 2 Hz, more
    # at higher rates (tau ~ 225 ms for a standard thermistor).
    amp_runs_all = _group_runs(amplitude_flag)
    modal_len = 1
    if amp_runs_all:
        lengths = np.fromiter(
            (e - s + 1 for s, e in amp_runs_all), dtype=int, count=len(amp_runs_all)
        )
        starts = np.fromiter((s for s, _ in amp_runs_all), dtype=int, count=len(amp_runs_all))
        tol_s = phase_tol_samples * dt_s
        start_offsets = _minute_offset_seconds(t[starts])
        keep = (_mod60_distance(start_offsets, phase_s) <= tol_s) & (lengths <= max_run_samples)
        if keep.any():
            modal_len = int(np.bincount(lengths[keep]).argmax())

    return _grid_runs(t, phase_s, modal_len)


def apply_replacement(temperature: npt.NDArray, runs: List[Tuple[int, int]]) -> npt.NDArray:
    """Linear-interpolate across each flagged run, returning the cleaned array.

    - Interior run (both neighbours present): linear interpolation from
      ``y[s-1]`` to ``y[e+1]``.
    - Run touching index 0 (no left neighbour): hold ``y[e+1]``.
    - Run touching the last index (no right neighbour): hold ``y[s-1]``.
    - A run covering the entire series: left unchanged.

    The proposed replacement is clipped per-sample to ``[-MAX_CORRECTION_C, 0]``
    so the self-cal artefact's always-positive shape is preserved (upward
    corrections collapse to zero) and no single sample is shifted by more than
    the physically-plausible spike amplitude.
    """
    y = np.asarray(temperature, dtype=np.float64)
    cleaned = y.copy()
    n = len(y)
    for s, e in runs:
        width = e - s + 1
        # Only interpolate from FINITE neighbours: a NaN/inf bracketing sample
        # must never be propagated into the correction (it would turn a
        # correctable spike into NaN). Fall back to the finite side, or skip the
        # run if neither neighbour is usable.
        left_ok = s > 0 and np.isfinite(y[s - 1])
        right_ok = e < n - 1 and np.isfinite(y[e + 1])
        raw_slice = y[s : e + 1]
        if left_ok and right_ok:
            y0, y1 = y[s - 1], y[e + 1]
            alpha = np.arange(1, width + 1) / (width + 1)
            proposed = (1.0 - alpha) * y0 + alpha * y1
        elif right_ok:
            proposed = np.full(width, y[e + 1])
        elif left_ok:
            proposed = np.full(width, y[s - 1])
        else:
            continue  # no finite neighbour to interpolate from: leave unchanged
        # Per-sample clip: keep only downward pulls, bounded at MAX_CORRECTION_C.
        # An upward proposal (proposed > raw) gives delta = 0 -> sample unchanged.
        delta = np.clip(proposed - raw_slice, -MAX_CORRECTION_C, 0.0)
        cleaned[s : e + 1] = raw_slice + delta
    return cleaned


# --- helpers ----------------------------------------------------------------
def _rolling_median(x: npt.NDArray, window: int, min_periods: int) -> npt.NDArray:
    """Centred rolling median matching pandas' ``Series.rolling(window,
    center=True, min_periods=...).median()`` for odd windows and NaN-free input.
    Interior uses scipy's C ``median_filter``; boundary samples use a
    shrinking-window median (pandas' ``min_periods`` semantics) or NaN below the
    ``min_periods`` floor. Avoids pandas as a runtime dependency.
    """
    size = window if window % 2 == 1 else window + 1  # enforce odd for exact centring
    half = size // 2
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out: npt.NDArray = median_filter(x, size=size, mode="nearest").astype(np.float64, copy=True)
    for i in list(range(min(half, n))) + list(range(max(n - half, half), n)):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        k = hi - lo
        out[i] = np.median(x[lo:hi]) if k >= min_periods else np.nan
    return out


def _group_runs(flagged: npt.NDArray) -> List[Tuple[int, int]]:
    idxs = np.where(flagged)[0]
    if len(idxs) == 0:
        return []
    runs: List[Tuple[int, int]] = []
    s = int(idxs[0])
    prev = s
    for ix in idxs[1:]:
        ix = int(ix)
        if ix == prev + 1:
            prev = ix
        else:
            runs.append((s, prev))
            s = ix
            prev = ix
    runs.append((s, prev))
    return runs


def _mod60_distance(a: npt.NDArray, b: float) -> npt.NDArray:
    d = np.abs(a - b)
    # Annotated local so the declared return type holds even when numpy's stubs
    # type np.minimum as Any (avoids mypy's no-any-return across numpy versions).
    closest: npt.NDArray = np.minimum(d, 60.0 - d)
    return closest


def _minute_offset_seconds(t_us: npt.NDArray) -> npt.NDArray:
    """Offset-into-minute in seconds (0..60) for each integer-microsecond time."""
    return (t_us % 60_000_000) / 1e6


def _learn_phase(t: npt.NDArray, amplitude_flag: npt.NDArray) -> Optional[float]:
    """Find the spike phase (offset-within-minute, seconds) by histogramming the
    minute-offset of every amplitude-flagged run across the full record.

    Real self-cal events cluster at one offset; noise spikes ideally distribute
    uniformly across all 60 s. Two gates, both must pass:

    1. **Significance** - peak >= PHASE_PEAK_SIGNIFICANCE * median(other bins).
    2. **Peak vs best-outside** - peak >= PHASE_PEAK_VS_BEST_OUTSIDE * max of bins
       outside the +/- tol window (catches sample-tick aliasing on slow loggers).

    Returns the phase in seconds, or ``None`` if no phase locks.
    """
    runs = _group_runs(amplitude_flag)
    if len(runs) < MIN_EVENTS_FOR_PHASE:
        return None

    first_idx = np.array([s for s, _ in runs], dtype=int)
    offsets = _minute_offset_seconds(t[first_idx])

    hist, edges = np.histogram(offsets, bins=np.arange(61))
    peak_bin = int(np.argmax(hist))
    peak_count = int(hist[peak_bin])

    other_bins = np.delete(hist, peak_bin)
    noise_floor = max(float(np.median(other_bins)), 1.0)
    if peak_count < PHASE_PEAK_SIGNIFICANCE * noise_floor:
        return None

    # One histogram bin spans one second (bins = np.arange(61) above), so the seconds
    # tolerance PHASE_TOL_SECONDS maps 1:1 to a bin count here. Keep these in step if
    # the histogram bin width ever changes.
    tol_bins = max(1, int(round(PHASE_TOL_SECONDS)))
    distances = np.minimum(np.abs(np.arange(60) - peak_bin), 60 - np.abs(np.arange(60) - peak_bin))
    outside = distances > tol_bins
    if outside.any():
        best_outside = max(float(hist[outside].max()), 1.0)
        if peak_count < PHASE_PEAK_VS_BEST_OUTSIDE * best_outside:
            return None

    in_peak = (offsets >= edges[peak_bin]) & (offsets < edges[peak_bin + 1])
    return float(np.median(offsets[in_peak]))


def _grid_runs(t: npt.NDArray, phase_s: float, run_length: int) -> List[Tuple[int, int]]:
    """Emit one run per 60-s grid slot across the full record.

    For each minute boundary, land on the sample whose minute-offset is closest
    to the learned phase, then flag ``run_length`` contiguous samples starting
    there. Amplitude is not consulted - once the phase is locked and verified,
    every grid slot is a self-cal event regardless of whether its signature
    happens to rise above the local noise floor.
    """
    t_us = t  # already integer microseconds
    n = len(t_us)
    if n == 0:
        return []

    phase_us = int(round(phase_s * 1e6))
    first_minute_us = (int(t_us[0]) // 60_000_000) * 60_000_000
    # If the first would-be slot lands before the record starts, advance to the
    # next minute - otherwise np.searchsorted clips to 0 and sample 0 is wrongly
    # flagged.
    first_grid_us = first_minute_us + phase_us
    if first_grid_us < int(t_us[0]):
        first_grid_us += 60_000_000
    # np.arange stop is exclusive, so use t_us[-1] + 1 to include the last
    # sample's minute while excluding the next minute past the record.
    grid_us = np.arange(first_grid_us, int(t_us[-1]) + 1, 60_000_000, dtype=np.int64)
    if grid_us.size == 0:
        return []

    idx = np.searchsorted(t_us, grid_us)
    left = np.clip(idx - 1, 0, n - 1)
    right = np.clip(idx, 0, n - 1)
    pick_left = np.abs(t_us[left] - grid_us) <= np.abs(t_us[right] - grid_us)
    chosen = np.where(pick_left, left, right)

    # Data gaps can map multiple grid times to the same sample; np.unique
    # collapses those into one run.
    starts = np.unique(chosen)
    ends = np.minimum(starts + run_length - 1, n - 1)
    return list(zip(starts.tolist(), ends.tolist()))


# Expose the routine version on the function object too, so a caller can record
# it (e.g. in an RSK log) via the function it already holds, without importing
# this module by its (function-colliding) name.
correcttempADCcal.__version__ = __version__  # type: ignore[attr-defined]
