# vehicledynamiccorrection.py — v1.0.0
# SPDX-FileCopyrightText: 2026 RBR Ltd.
# SPDX-License-Identifier: Apache-2.0
"""vehicledynamiccorrection - thermal-mass (dynamic) correction for a CTD on a vehicle.

Standalone, array-in / array-out routine (no RSK object, no file I/O), ported from
mRSKtools ``RSKthermalmasscorrection.m``. It corrects the conductivity cell's thermal
inertia for an RBR CTD mounted on a **vehicle** (Argo float, glider) and returns the
adjusted *cell* temperature -- the temperature to use **in place of in-situ temperature
when recomputing salinity**. It is NOT the true water temperature and it does NOT
recompute salinity (that is the user's scientific call).

Three adjustments are combined: a C-T lag re-alignment (``Tcor``), a long-term cell
thermal-mass anomaly from the internal cell temperature (``Tlong``), and a short-term
anomaly from the Lueck & Picklo (1990) / Morison et al. (1994) recursive filter
(``Tshort``); the result is ``Tcor + Tlong - Tshort``.

CAUTION -- use at your own risk. The correction is calibrated only for the speed range
tested in the lab; its uncertainty is about the size of the correction itself, and
improper application (wrong speed regime, wrong cell model) can DEGRADE data. Apply it
only when you understand your deployment. This is why it ships as a routine with no RSK
wrapper.

numpy-only, so it can be lifted into another repository (e.g. Argo DMQC) unchanged.
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np
import numpy.typing as npt

__version__ = "1.0.0"

__all__ = ["vehicledynamiccorrection"]

# Input vector type: a 1-D list/tuple or 1-D numpy array, converted to float64 internally.
Vector = npt.ArrayLike

# Minimum profiling speed (m/s); slower samples are floored to this before the
# speed-dependent coefficients are evaluated (matches the MATLAB source).
MIN_PROFILING_VELOCITY = 0.03

# The seven explicit-path parameters (six multipliers + ct_lag).
_EXPLICIT_KEYS = ("ctcoeff_a", "ctcoeff_b", "alpha_a", "alpha_b", "tau_a", "tau_b", "ct_lag")

# Public Argo DMQC cell models only (v1.0.0). Coefficient multipliers are in m/s units
# (coeff = a * Vp_m**b); ct_lag is the positive C-T lag in seconds. Values verified
# against the ENGPD-47 controlled table (Inline 2k OSP current/pre2025, Inline 6k Ti).
MODEL_COEFFS: Dict[str, Dict[str, float]] = {
    "RBRargo|2k_CTcell_2025": {
        "ctcoeff_a": 0.001014,
        "ctcoeff_b": -1.07,
        "alpha_a": 0.01497,
        "alpha_b": -0.54,
        "tau_a": 3.733,
        "tau_b": -0.50,
        "ct_lag": 0.35,
    },
    "RBRargo|2k_CTcell_pre2025": {
        "ctcoeff_a": 0.0014,
        "ctcoeff_b": -1.00,
        "alpha_a": 0.003223,
        "alpha_b": -1.03,
        "tau_a": 4.837963,
        "tau_b": -0.26,
        "ct_lag": 0.35,
    },
    "RBRargo|6k_CTcell": {
        "ctcoeff_a": 0.0004114,
        "ctcoeff_b": -1.17,
        "alpha_a": 0.008941,
        "alpha_b": -0.74,
        "tau_a": 11.4515,
        "tau_b": -0.22,
        "ct_lag": 0.35,
    },
}


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _resolve_coefficients(
    cell_model: Optional[str], explicit: Dict[str, Optional[float]]
) -> Dict[str, float]:
    """Return the resolved coefficient set from EXACTLY ONE of cell_model or the seven
    explicit parameters. Raises ValueError on both / neither / partial / unknown-model /
    non-numeric."""
    n_explicit = sum(explicit[k] is not None for k in _EXPLICIT_KEYS)
    model_provided = cell_model is not None

    if model_provided and n_explicit > 0:
        raise ValueError(
            "Provide either cell_model OR all seven coefficients "
            "(ctcoeff_a, ctcoeff_b, alpha_a, alpha_b, tau_a, tau_b, ct_lag), not both."
        )
    if not model_provided and n_explicit == 0:
        raise ValueError(
            "You must provide either cell_model OR all seven coefficients "
            "(ctcoeff_a, ctcoeff_b, alpha_a, alpha_b, tau_a, tau_b, ct_lag)."
        )
    if not model_provided and n_explicit < len(_EXPLICIT_KEYS):
        missing = [k for k in _EXPLICIT_KEYS if explicit[k] is None]
        raise ValueError(
            "Incomplete coefficient set; the explicit path needs all seven. "
            f"Missing: {', '.join(missing)}."
        )

    if model_provided:
        if cell_model not in MODEL_COEFFS:
            raise ValueError(
                f"{cell_model!r} is not a recognised or public cell model. Choose one of "
                f"{', '.join(MODEL_COEFFS)}, or pass all seven coefficients explicitly."
            )
        return dict(MODEL_COEFFS[cell_model])

    if not all(_is_real_number(explicit[k]) for k in _EXPLICIT_KEYS):
        raise ValueError("All seven coefficients must be real numeric scalars.")
    resolved: Dict[str, float] = {}
    for k in _EXPLICIT_KEYS:
        value = explicit[k]
        assert value is not None  # narrowed by the checks above; for the type checker
        resolved[k] = float(value)
    return resolved


def vehicledynamiccorrection(
    temperature: Vector,
    conductivity_cell_temperature: Vector,
    profiling_velocity: Vector,
    time: Vector,
    sampling_rate: float,
    cell_model: Optional[str] = None,
    ctcoeff_a: Optional[float] = None,
    ctcoeff_b: Optional[float] = None,
    alpha_a: Optional[float] = None,
    alpha_b: Optional[float] = None,
    tau_a: Optional[float] = None,
    tau_b: Optional[float] = None,
    ct_lag: Optional[float] = None,
) -> npt.NDArray:
    """Thermal-mass (dynamic) correction for an RBR CTD on a vehicle.

    Version: 1.0.0

    Returns the adjusted conductivity-cell water temperature to use **in place of
    in-situ temperature when recomputing salinity** (e.g. ``gsw.SP_from_C(C, this, P)``).
    It is NOT the true water temperature and does not recompute salinity.

    Supply EXACTLY ONE of: ``cell_model`` (a public Argo DMQC model), OR all seven
    explicit parameters (``ctcoeff_a``, ``ctcoeff_b``, ``alpha_a``, ``alpha_b``,
    ``tau_a``, ``tau_b``, ``ct_lag``). Passing both, neither, or a partial explicit set
    raises ``ValueError``. In the ``cell_model`` path ``ct_lag`` comes from the model;
    do not also pass it.

    Args:
        temperature: 1-D vector, water temperature [°C, ITS-90].
        conductivity_cell_temperature: 1-D vector, instrument internal cell temperature
            [°C], same length as ``temperature``.
        profiling_velocity: 1-D vector of per-sample speed [m/s], or a scalar broadcast
            to all samples (a scalar emits a ``UserWarning``). Floored at 0.03 m/s.
        time: 1-D vector of elapsed sample times [s], strictly increasing and unique.
        sampling_rate: scalar sampling frequency [Hz].
        cell_model: one of ``"RBRargo|2k_CTcell_2025"``, ``"RBRargo|2k_CTcell_pre2025"``,
            ``"RBRargo|6k_CTcell"``. Any other value raises ``ValueError``.
        ctcoeff_a, ctcoeff_b, alpha_a, alpha_b, tau_a, tau_b: explicit coefficient
            multipliers (m/s units; ``coeff = a * speed**b``).
        ct_lag: positive C-T lag [s]; required in the explicit path.

    Returns:
        ``numpy.ndarray`` (float64), the adjusted cell water temperature [°C], same length
        as ``temperature``.

    Raises:
        ValueError: on the coefficient-resolution rule above, unequal/non-1-D inputs, or
            non-increasing/non-unique ``time``.

    Caution:
        Use at your own risk. The correction is calibrated only for the lab speed range;
        its uncertainty is about the size of the correction itself, and improper
        application (wrong speed regime or cell model) can DEGRADE data. Apply it only
        when you understand your deployment. Scope is vehicle-mounted CTDs only.

    Example:
        >>> from pyrsktools.routines import vehicledynamiccorrection
        >>> # Using a built-in public cell model:
        >>> conductivity_cell_water_temperature = vehicledynamiccorrection(
        ...     temperature, conductivity_cell_temperature, profiling_velocity,
        ...     time, sampling_rate=1.0, cell_model="RBRargo|6k_CTcell")
        >>> # Or with explicit coefficients (all seven are required):
        >>> conductivity_cell_water_temperature = vehicledynamiccorrection(
        ...     temperature, conductivity_cell_temperature, profiling_velocity,
        ...     time, sampling_rate=1.0,
        ...     ctcoeff_a=0.0004114, ctcoeff_b=-1.17, alpha_a=0.008941, alpha_b=-0.74,
        ...     tau_a=11.4515, tau_b=-0.22, ct_lag=0.35)
        >>> # Use it in place of in-situ temperature to recompute salinity.
    """
    explicit = {
        "ctcoeff_a": ctcoeff_a,
        "ctcoeff_b": ctcoeff_b,
        "alpha_a": alpha_a,
        "alpha_b": alpha_b,
        "tau_a": tau_a,
        "tau_b": tau_b,
        "ct_lag": ct_lag,
    }
    coeff = _resolve_coefficients(cell_model, explicit)

    temperature = np.asarray(temperature, dtype=np.float64)
    cell_temp = np.asarray(conductivity_cell_temperature, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    for name, arr in (
        ("temperature", temperature),
        ("conductivity_cell_temperature", cell_temp),
        ("time", time),
    ):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1-D vector.")
    n = temperature.size
    if cell_temp.size != n or time.size != n:
        raise ValueError(
            "temperature, conductivity_cell_temperature, and time must be the same length."
        )
    if n == 0:
        raise ValueError("temperature, conductivity_cell_temperature, and time must be non-empty.")
    if not _is_real_number(sampling_rate) or not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate must be a positive, finite number (Hz).")

    velocity = np.asarray(profiling_velocity, dtype=np.float64)
    if velocity.size == 1:
        warnings.warn("profiling_velocity is scalar; broadcasting it to every sample.", UserWarning)
        Vp = np.full(n, float(velocity))
    else:
        if velocity.ndim != 1 or velocity.size != n:
            raise ValueError(
                "profiling_velocity must be a scalar or a 1-D vector the same length as temperature."
            )
        Vp = velocity

    dt = np.diff(time)
    if np.any(dt < 0):
        raise ValueError("time must be strictly increasing (sort the inputs first).")
    if np.any(dt == 0):
        raise ValueError("time values must be unique.")

    Vp = np.maximum(Vp, MIN_PROFILING_VELOCITY)

    ctcoeff = coeff["ctcoeff_a"] * Vp ** coeff["ctcoeff_b"]
    alpha = coeff["alpha_a"] * Vp ** coeff["alpha_b"]
    if coeff["tau_b"] == 0:
        tau = coeff["tau_a"] * np.ones_like(Vp)
    else:
        tau = coeff["tau_a"] * Vp ** coeff["tau_b"]

    # C-T lag re-alignment. ct_lag is the positive lag in seconds; the routine applies
    # the sign by sampling temperature at (time + ct_lag). MATLAB interp1 returns NaN
    # outside the data range, so use left/right=nan (numpy.interp would otherwise clamp).
    lag = coeff["ct_lag"]
    Tcor = np.interp(time + lag, time, temperature, left=np.nan, right=np.nan)

    # Long-term cell thermal-mass anomaly.
    Tlong = ctcoeff * (cell_temp - Tcor)

    # Short-term anomaly: regrid to 1 Hz, Lueck & Picklo (1990) recursive filter, regrid back.
    good = np.isfinite(temperature) & np.isfinite(time)
    tg = time[good]
    if tg.size == 0:
        # No finite (temperature, time) samples to build the 1 Hz grid from, so the
        # short-term anomaly is undefined; the output is all-NaN (no correction possible).
        Tshort = np.full(n, np.nan)
    else:
        grid_t = np.arange(tg[0], tg[-1] + 2.0, 1.0)  # min:1:max+1
        grid_T = np.interp(grid_t, tg, temperature[good], left=np.nan, right=np.nan)

        fn = sampling_rate / 2.0  # Nyquist frequency
        a = 4.0 * fn * alpha * tau / (1.0 + 4.0 * fn * tau)
        b = 1.0 - 2.0 * a / alpha
        grid_a = np.interp(grid_t, tg, a[good], left=np.nan, right=np.nan)
        grid_b = np.interp(grid_t, tg, b[good], left=np.nan, right=np.nan)

        grid_Tshort = np.zeros_like(grid_T)
        for tt in range(1, grid_T.size):
            grid_Tshort[tt] = -grid_b[tt] * grid_Tshort[tt - 1] + grid_a[tt] * (
                grid_T[tt] - grid_T[tt - 1]
            )
        if grid_Tshort.size > 1:
            grid_Tshort[0] = grid_Tshort[1]  # first sample taken while still settling

        Tshort = np.full(n, np.nan)
        Tshort[good] = np.interp(tg, grid_t, grid_Tshort, left=np.nan, right=np.nan)

    conductivity_cell_water_temperature: npt.NDArray = Tcor + Tlong - Tshort
    return conductivity_cell_water_temperature
