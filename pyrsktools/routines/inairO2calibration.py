# inairO2calibration.py — v1.0.0
# SPDX-FileCopyrightText: 2026 RBR Ltd.
# SPDX-License-Identifier: Apache-2.0
"""inairO2calibration - in-air calibration gain for an optical dissolved-oxygen (ODO) sensor.

Standalone, array-in / array-out routine (no RSK object, no file I/O). When the
optode foil sits in air at a known atmospheric pressure, temperature, and
relative humidity, the partial pressure of O2 it *should* read (``po2_air``) is
computable from atmospheric physics. Comparing it against what the optode
reports (``pO2`` from the measured concentration) gives a per-sample gain
``m = po2_air / pO2``; the mean over the in-air period is the scalar calibration
``gain`` that brings the optode's outputs onto the reference.

Caution:
    The concentration MUST be salinity-uncompensated (S = 0). RBR ODO firmware
    salinity-compensates all data; that compensation must be stripped before
    calling, or the gain is biased. The routine cannot detect compensated input,
    so it emits a ``UserWarning`` on every call. The RSK wrapper
    (``RSK.inairO2calibration``) performs the un-compensation automatically.

This module is self-contained so it can be lifted into another repository
unchanged; it depends only on ``numpy``. The oxygen conversions are the SCOR
WG 142 (Bittig) helpers, with the Garcia & Gordon (1992) solubility re-fit and
the Weiss & Price (1980) water-vapour pressure (full citations in the
:func:`inairO2calibration` docstring).
"""
from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np
import numpy.typing as npt

__version__ = "1.0.0"

__all__ = ["inairO2calibration"]

Vector = npt.ArrayLike

# --- physical constants (identical to the SCOR WG 142 MATLAB package) -------
XO2 = 0.20946  # mole fraction of O2 in dry air (Glueckauf 1951)
P_ATM_STD = 1013.25  # standard sea-level atmospheric pressure (mbar)
VM = 0.317  # molar volume term (Enns et al. 1965)
R = 8.314  # universal gas constant, J mol^-1 K^-1


def _saturation_solubility(temp: Vector, sal: Vector) -> npt.NDArray:
    """Garcia & Gordon (1992) O2 solubility (umol/L) at 1 atm total pressure."""
    temp = np.asarray(temp, dtype=float)
    sal = np.asarray(sal, dtype=float)
    sca_t = np.log((298.15 - temp) / (273.15 + temp))
    tcorr = 44.6596 * np.exp(
        2.00907
        + 3.22014 * sca_t
        + 4.05010 * sca_t**2
        + 4.94457 * sca_t**3
        - 2.56847e-1 * sca_t**4
        + 3.88767 * sca_t**5
    )
    scorr = np.exp(
        sal * (-6.24523e-3 - 7.37614e-3 * sca_t - 1.03410e-2 * sca_t**2 - 8.17083e-3 * sca_t**3)
        - 4.88682e-7 * sal**2
    )
    solubility: npt.NDArray = tcorr * scorr
    return solubility


def water_vapor_pressure(temp: Vector, sal: Vector) -> npt.NDArray:
    """Saturated water-vapour partial pressure pH2O (mbar), Weiss & Price (1980)."""
    temp = np.asarray(temp, dtype=float)
    sal = np.asarray(sal, dtype=float)
    t_abs = temp + 273.15
    ph2o: npt.NDArray = P_ATM_STD * np.exp(
        24.4543 - 67.4509 * (100.0 / t_abs) - 4.8489 * np.log(t_abs / 100.0) - 5.44e-4 * sal
    )
    return ph2o


def O2ctoO2p(o2_conc: Vector, temp: Vector, sal: Vector, pres_dbar: Vector = 0.0) -> npt.NDArray:
    """Molar O2 concentration (umol/L) -> O2 partial pressure pO2 (mbar)."""
    o2_conc = np.asarray(o2_conc, dtype=float)
    temp = np.asarray(temp, dtype=float)
    pres_dbar = np.asarray(pres_dbar, dtype=float)
    solubility = _saturation_solubility(temp, sal)
    ph2o = water_vapor_pressure(temp, sal)
    pressure_term = np.exp(VM * pres_dbar / (R * (temp + 273.15)))
    po2: npt.NDArray = o2_conc * (XO2 * (P_ATM_STD - ph2o)) / solubility * pressure_term
    return po2


def O2ctoO2s(
    o2_conc: Vector, temp: Vector, sal: Vector, pres_dbar: Vector = 0.0, p_atm: float = P_ATM_STD
) -> npt.NDArray:
    """Molar O2 concentration (umol/L) -> O2 saturation (%)."""
    o2_conc = np.asarray(o2_conc, dtype=float)
    temp = np.asarray(temp, dtype=float)
    pres_dbar = np.asarray(pres_dbar, dtype=float)
    solubility = _saturation_solubility(temp, sal)
    ph2o = water_vapor_pressure(temp, sal)
    pressure_term = np.exp(VM * pres_dbar / (R * (temp + 273.15)))
    o2sat: npt.NDArray = (
        o2_conc * 100.0 / solubility / (p_atm - ph2o) * (P_ATM_STD - ph2o) * pressure_term
    )
    return o2sat


def inairO2calibration(
    dissolved_o2_concentration: Vector,
    odotemperature: Vector,
    patm: Vector,
    humidity: Vector,
) -> Tuple[float, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """In-air calibration gain for an optical dissolved-oxygen (ODO) sensor.

    Version: 1.0.0

    Computes the multiplicative gain that brings an optode's in-air readings onto the
    atmospheric reference, following the SCOR WG 142 / Bittig in-air procedure. For each
    in-air sample the reference partial pressure ``po2_air`` is computed from atmospheric
    physics and compared with the optode's partial pressure ``pO2``; the per-sample ratio
    is ``m = po2_air / pO2`` and the returned ``gain`` is its nan-mean.

    This is a pure, standalone routine (no RSK object, no file I/O). The RSK-aware
    wrapper :meth:`pyrsktools.RSK.inairO2calibration` prepares the inputs (in-air window
    selection and salinity un-compensation) and writes the results back to the file.

    Caution:
        ``dissolved_o2_concentration`` MUST be salinity-uncompensated (S = 0). RBR ODO
        firmware salinity-compensates its output; that compensation must be stripped
        first, or the gain is biased. The routine cannot detect compensated input, so it
        emits a :class:`UserWarning` on every call.

    Args:
        dissolved_o2_concentration: dissolved O2 concentration (µmol/L),
            salinity-uncompensated (S = 0); a 1-D vector (list, tuple, or numpy array).
        odotemperature: the optode's own temperature (°C); a 1-D vector the same length
            as ``dissolved_o2_concentration``.
        patm: atmospheric (sea-surface) pressure (dbar); a scalar or a matching 1-D vector.
        humidity: relative humidity (%); a scalar or a matching 1-D vector.

    Returns:
        tuple: ``(gain, dissolved_o2_concentration_corrected,
        dissolved_o2_saturation_corrected, gain_series, po2_air)``

        * **gain** (*float*) -- scalar calibration, ``nanmean(po2_air / pO2_optode)``.
        * **dissolved_o2_concentration_corrected** (*ndarray*, µmol/L) -- ``gain`` x concentration.
        * **dissolved_o2_saturation_corrected** (*ndarray*, %) -- ``gain`` x optode saturation.
        * **gain_series** (*ndarray*) -- per-sample gain ``m = po2_air / pO2`` (a stability
          check); non-finite ratios (e.g. from a sample reading 0) are set to NaN and
          excluded from ``gain``.
        * **po2_air** (*ndarray*, mbar) -- reference atmospheric pO2.

        The four arrays have the same length as ``dissolved_o2_concentration``.

    Raises:
        ValueError: if ``odotemperature`` is not the same length as
            ``dissolved_o2_concentration``, or if ``patm`` / ``humidity`` are neither
            scalar nor that length.

    Example:

    >>> from pyrsktools import routines
    >>> gain, conc_corrected, sat_corrected, m, po2_air = routines.inairO2calibration(
    ...     dissolved_o2_concentration, odotemperature, patm=10.1325, humidity=80.0
    ... )

    References:
        * Bittig, H. C., et al. (2018), SCOR WG 142 in-air calibration procedure.
        * Garcia, H. E., & Gordon, L. I. (1992), Limnol. Oceanogr. 37(6), 1307-1312.
        * Weiss, R. F., & Price, B. A. (1980), Mar. Chem. 8, 347-359.
    """
    warnings.warn(
        "inairO2calibration expects salinity-UNCOMPENSATED O2 concentration at S = 0; "
        "strip any firmware/Ruskin salinity compensation before calling, or the gain "
        "will be biased.",
        UserWarning,
        stacklevel=2,
    )
    o2 = np.asarray(dissolved_o2_concentration, dtype=float).ravel()
    temp = np.asarray(odotemperature, dtype=float).ravel()
    patm = np.asarray(patm, dtype=float).ravel()
    rh = np.asarray(humidity, dtype=float).ravel()

    n = o2.size
    if temp.size != n:
        raise ValueError(
            f"dissolved_o2_concentration and odotemperature must be the same length "
            f"({n} vs {temp.size})"
        )
    if patm.size == 1:
        patm = np.full(n, patm.item())
    if rh.size == 1:
        rh = np.full(n, rh.item())
    if patm.size != n or rh.size != n:
        raise ValueError("patm and humidity must be scalar or match the concentration length")

    sal = 0.0  # foil in air
    ph2o = water_vapor_pressure(temp, sal)
    po2_air = XO2 * (patm * 100.0 - (rh / 100.0) * ph2o)  # dbar->mbar via *100

    po2 = O2ctoO2p(o2, temp, sal, 0.0)
    o2sat = O2ctoO2s(o2, temp, sal, 0.0)

    gain_series = po2_air / po2
    # Treat non-finite per-sample gains as unusable so they are ignored by the mean,
    # just like NaN gaps: e.g. a dropout that reads exactly 0 makes pO2 = 0 and the
    # ratio +/-inf, which would otherwise poison nanmean (which ignores NaN, not inf).
    gain_series = np.where(np.isfinite(gain_series), gain_series, np.nan)
    gain = float(np.nanmean(gain_series)) if np.isfinite(gain_series).any() else float("nan")

    dissolved_o2_concentration_corrected = gain * o2
    dissolved_o2_saturation_corrected = gain * o2sat
    return (
        gain,
        dissolved_o2_concentration_corrected,
        dissolved_o2_saturation_corrected,
        gain_series,
        po2_air,
    )


inairO2calibration.__version__ = __version__  # type: ignore[attr-defined]
