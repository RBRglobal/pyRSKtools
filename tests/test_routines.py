#!/usr/bin/env python3
"""Tests for pyrsktools.routines.

These are self-contained: each routine is a standalone array-in/array-out
function, so the tests build synthetic numpy data and need no .rsk fixtures.
"""
import unittest
import warnings

import numpy as np

import importlib

from pyrsktools import routines
from pyrsktools.routines import correcttempADCcal
from pyrsktools.routines import inairO2calibration

# The package re-exports the FUNCTION `inairO2calibration`, which shadows the
# submodule of the same name on attribute access; grab the real module from the
# import system so the conversion helpers (e.g. `_saturation_solubility`) stay
# reachable as `inair_mod`.
inair_mod = importlib.import_module("pyrsktools.routines.inairO2calibration")


def _series(n_minutes=10, hz=1, base=10.0):
    """A flat temperature series with an elapsed-seconds time axis (the routine
    phase-locks on the 60-s cycle, so elapsed seconds are sufficient)."""
    n = int(n_minutes * 60 * hz)
    time = np.arange(n, dtype=np.float64) / hz  # elapsed seconds
    y = np.full(n, base, dtype=np.float64)
    return time, y


class TestCorrectADCSelfCalibrationOutlier(unittest.TestCase):
    def test_detects_and_removes_periodic_spike(self):
        # Inject a +1.5 mK spike at offset 30 s within every clock minute.
        time, y = _series(n_minutes=10, hz=1)
        spike_idx = np.where((np.arange(y.size) % 60) == 30)[0]
        y[spike_idx] += 1.5e-3
        y_before = y.copy()

        corrected, mask = correcttempADCcal(y, time)

        self.assertEqual(corrected.shape, y.shape)
        self.assertEqual(mask.shape, y.shape)
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(np.where(mask)[0], spike_idx)
        np.testing.assert_allclose(corrected[spike_idx], 10.0, atol=1e-9)
        np.testing.assert_array_equal(corrected[~mask], y[~mask])
        np.testing.assert_array_equal(y, y_before)  # input not mutated

    def test_grid_stamp_corrects_subthreshold_slot(self):
        # Phase locks on the strong once-per-minute spikes; the design claim is that
        # EVERY 60-s slot is then grid-stamped and corrected, including one whose
        # residual sits below the amplitude threshold (which amplitude-only detection
        # would miss). This protects the reason grid-stamping exists.
        time, y = _series(n_minutes=20, hz=1)
        offset = 30
        sub_idx = 10 * 60 + offset  # one weak slot among the strong ones
        for i in np.where((np.arange(y.size) % 60) == offset)[0]:
            y[i] += 8.0e-5 if i == sub_idx else 1.5e-3  # 8e-5 < THRESHOLD_MIN_C (1.5e-4)
        raw_sub = y[sub_idx]

        corrected, mask = correcttempADCcal(y, time)

        # the sub-threshold slot is still flagged and pulled down toward baseline
        self.assertTrue(mask[sub_idx])
        self.assertLess(corrected[sub_idx], raw_sub)
        self.assertAlmostEqual(corrected[sub_idx], 10.0, places=6)

    def test_clean_data_left_unchanged(self):
        # No self-cal signature -> no error, series returned unchanged (matches correcthold).
        time, y = _series(n_minutes=10, hz=1)
        y_before = y.copy()
        corrected, mask = correcttempADCcal(y, time)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(corrected, y_before)

    def test_nonclustered_spikes_left_unchanged(self):
        # Spikes present but smeared across many minute-offsets (no single phase) ->
        # no phase locks, so no correction and no error.
        time, y = _series(n_minutes=12, hz=1)
        for minute in range(12):
            offset = (minute * 7) % 60  # 0,7,14,... — never clusters at one offset
            y[minute * 60 + offset] += 3.0e-3
        y_before = y.copy()
        corrected, mask = correcttempADCcal(y, time)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(corrected, y_before)

    def test_too_short_record_left_unchanged(self):
        time = np.array([0.0, 1.0])
        y = np.array([10.0, 10.0])
        corrected, mask = correcttempADCcal(y, time)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(corrected, y)

    def test_input_validation_length_mismatch(self):
        time, y = _series(n_minutes=5, hz=1)
        with self.assertRaises(ValueError):
            correcttempADCcal(y[:-1], time)

    def test_rejects_non_monotonic_time(self):
        time, y = _series(n_minutes=5, hz=1)
        time = time.copy()
        time[10], time[11] = time[11], time[10]  # a decreasing step
        with self.assertRaises(ValueError):
            correcttempADCcal(y, time)

    def test_nan_neighbour_is_not_propagated(self):
        # A NaN beside a spike must never turn the (finite) spike into NaN.
        time, y = _series(n_minutes=10, hz=1)
        spike_idx = np.where((np.arange(y.size) % 60) == 30)[0]
        y[spike_idx] += 1.5e-3
        victim = int(spike_idx[5])
        y[victim - 1] = np.nan  # NaN immediately left of a spike
        corrected, mask = correcttempADCcal(y, time)
        self.assertTrue(np.isfinite(corrected[victim]))
        self.assertEqual(int(np.isnan(corrected).sum()), 1)  # only the pre-existing NaN

    def test_absolute_seconds_match_elapsed(self):
        # Elapsed vs absolute seconds must flag the same samples (phase-relative).
        time, y = _series(n_minutes=10, hz=1)
        spike_idx = np.where((np.arange(y.size) % 60) == 30)[0]
        y[spike_idx] += 1.5e-3
        _, mask_elapsed = correcttempADCcal(y, time)
        _, mask_absolute = correcttempADCcal(y, time + 1.6e9 + 17.0)
        np.testing.assert_array_equal(mask_elapsed, mask_absolute)

    def test_namespace_and_version(self):
        self.assertTrue(callable(routines.correcttempADCcal))
        self.assertIs(routines.correcttempADCcal, correcttempADCcal)
        self.assertRegex(correcttempADCcal.__version__, r"^\d+\.\d+\.\d+$")


class TestInairO2Conversions(unittest.TestCase):
    def test_water_vapor_pressure_at_20C_S0(self):
        # Weiss & Price (1980) saturated water-vapour pressure at 20 C, S=0.
        ph2o = inair_mod.water_vapor_pressure(20.0, 0.0)
        self.assertAlmostEqual(float(ph2o), 23.36, delta=0.1)  # mbar

    def test_o2ctoO2p_air_saturated_water_is_air_pO2(self):
        # If concentration equals the air-equilibrium solubility at (T,S),
        # the partial pressure is XO2*(P_ATM_STD - pH2O).
        T, S = 20.0, 0.0
        sol = inair_mod._saturation_solubility(T, S)
        po2 = inair_mod.O2ctoO2p(sol, T, S, 0.0)
        expected = inair_mod.XO2 * (inair_mod.P_ATM_STD - inair_mod.water_vapor_pressure(T, S))
        self.assertAlmostEqual(float(po2), float(expected), places=6)

    def test_o2ctoO2s_air_saturated_water_is_100pct(self):
        T, S = 20.0, 0.0
        sol = inair_mod._saturation_solubility(T, S)
        o2sat = inair_mod.O2ctoO2s(sol, T, S, 0.0)
        self.assertAlmostEqual(float(o2sat), 100.0, places=6)


class TestInairO2Calibration(unittest.TestCase):
    def _air_equilibrium_inputs(self, n=20, T=20.0):
        # Concentration = air-equilibrium solubility at (T, S=0); with patm=10.1325
        # dbar (1013.25 mbar) and RH=100, po2_air == optode pO2 => gain ~ 1.
        sol = inair_mod._saturation_solubility(T, 0.0)
        o2 = np.full(n, float(sol))
        temp = np.full(n, T)
        return o2, temp

    def test_gain_unity_for_air_equilibrium(self):
        o2, temp = self._air_equilibrium_inputs()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gain, conc_c, sat_c, gseries, po2air = inairO2calibration(o2, temp, 10.1325, 100.0)
        self.assertAlmostEqual(gain, 1.0, places=6)
        self.assertEqual(gseries.shape, o2.shape)
        self.assertEqual(po2air.shape, o2.shape)
        np.testing.assert_allclose(conc_c, gain * o2)

    def test_gain_scales_inversely_with_concentration(self):
        o2, temp = self._air_equilibrium_inputs()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            g1, *_ = inairO2calibration(o2, temp, 10.1325, 100.0)
            g2, *_ = inairO2calibration(2.0 * o2, temp, 10.1325, 100.0)
        self.assertAlmostEqual(g2, g1 / 2.0, places=6)

    def test_emits_salinity_warning(self):
        o2, temp = self._air_equilibrium_inputs()
        with self.assertWarns(UserWarning):
            inairO2calibration(o2, temp, 10.1325, 100.0)

    def test_scalar_patm_humidity_broadcast(self):
        o2, temp = self._air_equilibrium_inputs(n=5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gain, *_ = inairO2calibration(o2, temp, np.full(5, 10.1325), np.full(5, 100.0))
        self.assertAlmostEqual(gain, 1.0, places=6)

    def test_length_mismatch_raises(self):
        o2, temp = self._air_equilibrium_inputs(n=10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with self.assertRaises(ValueError):
                inairO2calibration(o2, temp[:5], 10.1325, 100.0)
            with self.assertRaises(ValueError):
                inairO2calibration(o2, temp, [10.1, 10.2, 10.3], 100.0)

    def test_input_not_mutated(self):
        o2, temp = self._air_equilibrium_inputs()
        o2_before = o2.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            inairO2calibration(o2, temp, 10.1325, 100.0)
        np.testing.assert_array_equal(o2, o2_before)

    def test_namespace_and_version(self):
        self.assertTrue(callable(routines.inairO2calibration))
        self.assertIs(routines.inairO2calibration, inairO2calibration)
        self.assertEqual(inairO2calibration.__version__, "1.0.0")


if __name__ == "__main__":
    unittest.main()
