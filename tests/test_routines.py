#!/usr/bin/env python3
"""Tests for pyrsktools.routines.

These are self-contained: each routine is a standalone array-in/array-out
function, so the tests build synthetic numpy data and need no .rsk fixtures.
"""
import unittest

import numpy as np

from pyrsktools import routines
from pyrsktools.routines import correcttempADCcal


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


from pyrsktools.routines import vehicledynamiccorrection
from pyrsktools.routines.vehicledynamiccorrection import MODEL_COEFFS, _resolve_coefficients


class TestVehicleDynamicCorrectionResolve(unittest.TestCase):
    EXPL = dict(
        ctcoeff_a=0.06,
        ctcoeff_b=-0.73,
        alpha_a=1.44,
        alpha_b=-1.47,
        tau_a=9.44,
        tau_b=0.0,
        ct_lag=0.35,
    )

    def test_public_models_present(self):
        self.assertEqual(
            set(MODEL_COEFFS),
            {"RBRargo|2k_CTcell_2025", "RBRargo|2k_CTcell_pre2025", "RBRargo|6k_CTcell"},
        )

    def test_model_path_resolves_to_table(self):
        c = _resolve_coefficients("RBRargo|6k_CTcell", {k: None for k in self.EXPL})
        self.assertAlmostEqual(c["ctcoeff_a"], 0.0004114)
        self.assertAlmostEqual(c["ct_lag"], 0.35)

    def test_explicit_path_resolves(self):
        c = _resolve_coefficients(None, dict(self.EXPL))
        self.assertEqual(c["ctcoeff_a"], 0.06)
        self.assertEqual(c["ct_lag"], 0.35)

    def test_both_raises(self):
        with self.assertRaises(ValueError):
            _resolve_coefficients("RBRargo|6k_CTcell", dict(self.EXPL))

    def test_neither_raises(self):
        with self.assertRaises(ValueError):
            _resolve_coefficients(None, {k: None for k in self.EXPL})

    def test_partial_raises(self):
        partial = dict(self.EXPL)
        partial["ct_lag"] = None  # 6 of 7
        with self.assertRaises(ValueError):
            _resolve_coefficients(None, partial)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            _resolve_coefficients("RBRtransverse|2k", {k: None for k in self.EXPL})

    def test_non_numeric_coeff_raises(self):
        bad = dict(self.EXPL)
        bad["tau_a"] = "nine"
        with self.assertRaises(ValueError):
            _resolve_coefficients(None, bad)


class TestVehicleDynamicCorrectionValidation(unittest.TestCase):
    def _inputs(self, n=300):
        time = np.arange(n, dtype=np.float64)
        temp = 10.0 + np.linspace(0.0, 5.0, n)
        cell = temp + 0.1
        vel = np.full(n, 1.0)
        return temp, cell, vel, time

    KW = dict(cell_model="RBRargo|6k_CTcell")

    def test_unequal_length_raises(self):
        temp, cell, vel, time = self._inputs()
        with self.assertRaises(ValueError):
            vehicledynamiccorrection(temp, cell[:-1], vel, time, 1.0, **self.KW)

    def test_non_increasing_time_raises(self):
        temp, cell, vel, time = self._inputs()
        time2 = time.copy()
        time2[100] = time2[99] - 1.0
        with self.assertRaises(ValueError):
            vehicledynamiccorrection(temp, cell, vel, time2, 1.0, **self.KW)

    def test_duplicate_time_raises(self):
        temp, cell, vel, time = self._inputs()
        time2 = time.copy()
        time2[100] = time2[99]
        with self.assertRaises(ValueError):
            vehicledynamiccorrection(temp, cell, vel, time2, 1.0, **self.KW)

    def test_2d_input_raises(self):
        temp, cell, vel, time = self._inputs()
        with self.assertRaises(ValueError):
            vehicledynamiccorrection(temp.reshape(-1, 1), cell, vel, time, 1.0, **self.KW)


class TestVehicleDynamicCorrectionMath(unittest.TestCase):
    def _inputs(self, n=300):
        time = np.arange(n, dtype=np.float64)
        temp = 10.0 + np.linspace(0.0, 5.0, n)
        vel = np.full(n, 1.0)
        return temp, vel, time

    def test_flat_temperature_zero_correction(self):
        # Flat water temp AND cell temp equal to it -> Tlong=0, Tshort~0, Tcor=temp.
        n = 300
        time = np.arange(n, dtype=np.float64)
        temp = np.full(n, 12.0)
        out = vehicledynamiccorrection(
            temp, temp, np.full(n, 1.0), time, 1.0, cell_model="RBRargo|6k_CTcell"
        )
        finite = np.isfinite(out)
        np.testing.assert_allclose(out[finite], 12.0, atol=1e-9)

    def test_shape_and_nan_tail(self):
        temp, vel, time = self._inputs()
        out = vehicledynamiccorrection(
            temp, temp + 0.1, vel, time, 1.0, cell_model="RBRargo|6k_CTcell"
        )
        self.assertEqual(out.shape, temp.shape)
        # ct_lag=0.35 shifts the last query past the data end -> trailing NaN.
        self.assertTrue(np.isnan(out[-1]))
        self.assertTrue(np.isfinite(out[0]))

    def test_model_path_equals_explicit(self):
        temp, vel, time = self._inputs()
        cell = temp + 0.1
        c = MODEL_COEFFS["RBRargo|6k_CTcell"]
        a = vehicledynamiccorrection(temp, cell, vel, time, 1.0, cell_model="RBRargo|6k_CTcell")
        b = vehicledynamiccorrection(
            temp,
            cell,
            vel,
            time,
            1.0,
            ctcoeff_a=c["ctcoeff_a"],
            ctcoeff_b=c["ctcoeff_b"],
            alpha_a=c["alpha_a"],
            alpha_b=c["alpha_b"],
            tau_a=c["tau_a"],
            tau_b=c["tau_b"],
            ct_lag=c["ct_lag"],
        )
        np.testing.assert_array_equal(a, b)

    def test_does_not_mutate_input(self):
        temp, vel, time = self._inputs()
        before = temp.copy()
        vehicledynamiccorrection(temp, temp + 0.1, vel, time, 1.0, cell_model="RBRargo|6k_CTcell")
        np.testing.assert_array_equal(temp, before)

    def test_scalar_velocity_warns(self):
        temp, vel, time = self._inputs()
        with self.assertWarns(UserWarning):
            vehicledynamiccorrection(
                temp, temp + 0.1, 1.0, time, 1.0, cell_model="RBRargo|6k_CTcell"
            )


class TestVehicleDynamicCorrectionGolden(unittest.TestCase):
    """Self-contained MATLAB-parity check.

    A small deterministic synthetic profile run through the MATLAB source
    ``RSKthermalmasscorrection.m`` (R2025a) with the ``RBRargo|6k_CTcell``
    coefficients; the expected output is embedded here so the test needs no data
    file or ``.rsk`` fixture. The last sample is NaN because the ct_lag forward
    shift falls past the end of the record.
    """

    EXPECTED = np.array(
        [
            10.527320603026661,
            12.018856415721295,
            13.300643367202014,
            14.260355211455918,
            14.804599399346715,
            14.879388059733424,
            14.477329057841857,
            13.637713396220567,
            12.442668638491925,
            11.009119233811173,
            9.47734071799644,
            7.997228182668548,
            6.713623147380067,
            5.752135140034679,
            5.206845865628331,
            5.131099562688382,
            5.532281049421031,
            6.371092618898,
            7.565400564082729,
            8.998274806434514,
            10.529434651768915,
            12.008980281707078,
            13.292065845433356,
            14.25307784618431,
            14.797930942184683,
            14.873277562422626,
            14.471729835041439,
            13.632582668822431,
            12.43796720678037,
            11.00481117796972,
            9.47339312367375,
            7.993610889506604,
            6.710308518583429,
            5.7490978512201885,
            5.2040627113421,
            5.128549279111789,
            5.529944151911174,
            6.368951253121386,
            7.563438369604833,
            np.nan,
        ]
    )

    @staticmethod
    def _inputs():
        time = np.arange(40, dtype=np.float64)
        temperature = 10.0 + 5.0 * np.sin(2 * np.pi * time / 20.0)
        cell_temp = np.interp(time - 3.0, time, temperature)  # internal cell lags ~3 s
        velocity = np.full(40, 1.0)
        return temperature, cell_temp, velocity, time

    def test_matches_matlab_source(self):
        temperature, cell_temp, velocity, time = self._inputs()
        out = vehicledynamiccorrection(
            temperature, cell_temp, velocity, time, 1.0, cell_model="RBRargo|6k_CTcell"
        )
        np.testing.assert_allclose(out, self.EXPECTED, rtol=1e-9, atol=1e-9, equal_nan=True)


class TestVehicleDynamicCorrectionEdgeCases(unittest.TestCase):
    M = "RBRargo|6k_CTcell"

    def _inputs(self, n=300):
        time = np.arange(n, dtype=np.float64)
        temp = 10.0 + 5.0 * np.sin(2 * np.pi * time / 120.0)
        cell = temp + 0.1
        vel = np.full(n, 1.0)
        return temp, cell, vel, time

    # --- degenerate sizes ---
    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            vehicledynamiccorrection([], [], [], [], 1.0, cell_model=self.M)

    def test_single_sample_no_crash(self):
        temp, cell, vel, time = self._inputs(1)
        out = vehicledynamiccorrection(temp, cell, vel, time, 1.0, cell_model=self.M)
        self.assertEqual(out.shape, (1,))

    def test_two_samples_no_crash(self):
        temp, cell, vel, time = self._inputs(2)
        out = vehicledynamiccorrection(temp, cell, vel, time, 1.0, cell_model=self.M)
        self.assertEqual(out.shape, (2,))

    # --- NaN handling ---
    def test_all_nan_temperature_returns_all_nan(self):
        temp, cell, vel, time = self._inputs()
        out = vehicledynamiccorrection(
            np.full(time.size, np.nan), cell, vel, time, 1.0, cell_model=self.M
        )
        self.assertEqual(out.shape, time.shape)
        self.assertTrue(np.isnan(out).all())

    def test_nan_in_cell_temperature_propagates(self):
        temp, cell, vel, time = self._inputs()
        cell2 = cell.copy()
        cell2[150] = np.nan
        out = vehicledynamiccorrection(temp, cell2, vel, time, 1.0, cell_model=self.M)
        self.assertTrue(np.isnan(out[150]))
        self.assertTrue(np.isfinite(out[0]))

    def test_nan_in_temperature_interior_no_crash(self):
        temp, cell, vel, time = self._inputs()
        temp2 = temp.copy()
        temp2[150] = np.nan
        out = vehicledynamiccorrection(temp2, cell, vel, time, 1.0, cell_model=self.M)
        self.assertEqual(out.shape, time.shape)
        self.assertTrue(np.isfinite(out).any())

    # --- velocity floor and broadcast ---
    def test_velocity_floored_at_min(self):
        temp, cell, _, time = self._inputs()
        n = time.size
        below = vehicledynamiccorrection(
            temp, cell, np.full(n, 0.005), time, 1.0, cell_model=self.M
        )
        at_floor = vehicledynamiccorrection(
            temp, cell, np.full(n, 0.03), time, 1.0, cell_model=self.M
        )
        np.testing.assert_array_equal(below, at_floor)

    def test_zero_and_negative_velocity_floored(self):
        temp, cell, _, time = self._inputs()
        n = time.size
        at_floor = vehicledynamiccorrection(
            temp, cell, np.full(n, 0.03), time, 1.0, cell_model=self.M
        )
        for bad in (np.zeros(n), np.full(n, -2.0)):
            out = vehicledynamiccorrection(temp, cell, bad, time, 1.0, cell_model=self.M)
            np.testing.assert_array_equal(out, at_floor)

    def test_scalar_velocity_equals_vector(self):
        temp, cell, _, time = self._inputs()
        n = time.size
        with self.assertWarns(UserWarning):
            scalar_out = vehicledynamiccorrection(temp, cell, 1.0, time, 1.0, cell_model=self.M)
        vector_out = vehicledynamiccorrection(
            temp, cell, np.full(n, 1.0), time, 1.0, cell_model=self.M
        )
        np.testing.assert_array_equal(scalar_out, vector_out)

    # --- sampling_rate validation ---
    def test_invalid_sampling_rate_raises(self):
        temp, cell, vel, time = self._inputs()
        for fs in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                vehicledynamiccorrection(temp, cell, vel, time, fs, cell_model=self.M)

    # --- array-likes / dtypes ---
    def test_accepts_python_lists(self):
        temp, cell, vel, time = self._inputs()
        out_list = vehicledynamiccorrection(
            temp.tolist(), cell.tolist(), vel.tolist(), time.tolist(), 1.0, cell_model=self.M
        )
        out_arr = vehicledynamiccorrection(temp, cell, vel, time, 1.0, cell_model=self.M)
        np.testing.assert_array_equal(out_list, out_arr)

    def test_accepts_integer_inputs(self):
        n = 120
        time_i = np.arange(n)
        temp_i = (np.arange(n) % 5) + 10
        cell_i = temp_i + 1
        vel_i = np.ones(n, dtype=int)
        out_i = vehicledynamiccorrection(temp_i, cell_i, vel_i, time_i, 1, cell_model=self.M)
        out_f = vehicledynamiccorrection(
            temp_i.astype(float),
            cell_i.astype(float),
            vel_i.astype(float),
            time_i.astype(float),
            1.0,
            cell_model=self.M,
        )
        np.testing.assert_array_equal(out_i, out_f)

    # --- explicit tau_b == 0 (constant-tau) branch ---
    def test_tau_b_zero_branch_runs(self):
        temp, cell, vel, time = self._inputs()
        out = vehicledynamiccorrection(
            temp,
            cell,
            vel,
            time,
            1.0,
            ctcoeff_a=0.00208,
            ctcoeff_b=-0.73,
            alpha_a=0.001653,
            alpha_b=-1.47,
            tau_a=9.44,
            tau_b=0.0,
            ct_lag=0.35,
        )
        self.assertEqual(out.shape, time.shape)
        self.assertTrue(np.isfinite(out[:-1]).all())

    # --- ct_lag beyond the record -> all NaN, no crash ---
    def test_ct_lag_beyond_record_all_nan(self):
        temp, cell, vel, time = self._inputs()
        out = vehicledynamiccorrection(
            temp,
            cell,
            vel,
            time,
            1.0,
            ctcoeff_a=0.001,
            ctcoeff_b=-1.0,
            alpha_a=0.001,
            alpha_b=-1.0,
            tau_a=9.0,
            tau_b=0.0,
            ct_lag=1.0e5,
        )
        self.assertTrue(np.isnan(out).all())

    # --- inputs must not be mutated ---
    def test_inputs_not_mutated(self):
        temp, cell, vel, time = self._inputs()
        t0, c0, v0, x0 = temp.copy(), cell.copy(), vel.copy(), time.copy()
        vehicledynamiccorrection(temp, cell, vel, time, 1.0, cell_model=self.M)
        np.testing.assert_array_equal(temp, t0)
        np.testing.assert_array_equal(cell, c0)
        np.testing.assert_array_equal(vel, v0)
        np.testing.assert_array_equal(time, x0)


if __name__ == "__main__":
    unittest.main()
