#!/usr/bin/env python3
"""Extensive synthetic-data tests for the in-air ODO calibration (RSKTOOLS-475).

These tests build synthetic data (no .rsk fixtures) so the full math chain can be
exercised against *known* answers:

* the routine recovers an injected gain across a grid of T / patm / RH / gain;
* the RSK wrapper, fed a synthetic CTD+ODO deployment with a known optode gain,
  recovers that gain end-to-end for every supported path:
    - saturation channel (the salinity-independent route),
    - concentration channel with a CTD (un-compensate with measured salinity),
    - concentration channel with no conductivity (un-compensate as PSAL = 35),
    - a single auto-detected window, and multiple user windows with linear drift.

The synthetic optode reading is constructed so that the wrapper's gain is exactly
the injected value: gain = po2_air / pO2_optode, and we set the optode saturation
(or concentration) to make pO2_optode = po2_air / gain.
"""
import dataclasses
import unittest
import warnings

import numpy as np

from pyrsktools import RSK, routines
from pyrsktools.routines.inairO2calibration import (
    O2ctoO2p,
    P_ATM_STD,
    XO2,
    _saturation_solubility,
    water_vapor_pressure,
)

T0 = np.datetime64(1651550400000, "ms")


# --------------------------------------------------------------------------- #
# Synthetic-data helpers (the "known answer" generators)
# --------------------------------------------------------------------------- #
def _sat_for_gain(gain, temp, patm_dbar, rh):
    """In-air saturation (%) that makes the wrapper recover exactly ``gain``."""
    ph2o = float(water_vapor_pressure(temp, 0.0))
    po2_air = XO2 * (patm_dbar * 100.0 - (rh / 100.0) * ph2o)
    # The routine computes pO2_optode = (sat/100) * XO2 * (P_ATM_STD - pH2O); choosing
    # sat below makes pO2_optode = po2_air / gain, hence gain = po2_air / pO2_optode.
    return 100.0 * po2_air / (gain * XO2 * (P_ATM_STD - ph2o))


def _conc_s0_for_gain(gain, temp, patm_dbar, rh):
    """In-air S=0 concentration (umol/L) corresponding to ``_sat_for_gain``."""
    sat = _sat_for_gain(gain, temp, patm_dbar, rh)
    return sat / 100.0 * float(_saturation_solubility(temp, 0.0))


def _fcs(salinity, temp):
    """Firmware salinity-compensation factor (matches comp2uncomp's Fcs)."""
    ts = np.log((298.15 - temp) / (273.15 + temp))
    return np.exp(
        salinity * (-6.24097e-3 - 6.93498e-3 * ts - 6.90358e-3 * ts**2 - 4.29155e-3 * ts**3)
        - 3.1168e-7 * salinity**2
    )


def _make_deployment(
    segments,
    temp=15.0,
    patm=10.1325,
    rh=80.0,
    o2="saturation",
    with_conductivity=True,
    fw_psal=0.0,
    hz=1.0,
):
    """Build a synthetic CTD+ODO deployment as an RSK and derive salinity.

    ``segments`` is a list of ``("air", n, gain)`` / ``("water", n, None)`` tuples.
    Air segments inject the optode reading for the requested ``gain``; water segments
    use high conductivity (so salinity > 25). ``o2`` selects which O2 channel exists
    ("saturation" or "concentration"). For the concentration channel the stored value
    is the firmware-compensated value (compensated with ``fw_psal``), so the wrapper
    must un-compensate it. ``with_conductivity=False`` omits conductivity (=> no
    salinity channel; the no-CTD path).
    """
    kinds = []
    for kind, n, gain in segments:
        kinds.extend([(kind, gain)] * n)
    nsamp = len(kinds)
    dt_ms = int(round(1000.0 / hz))
    ts = [T0 + np.timedelta64(i * dt_ms, "ms") for i in range(nsamp)]

    cond = np.empty(nsamp)
    pres = np.empty(nsamp)
    o2vals = np.empty(nsamp)
    depth_in_water = 0.0
    for i, (kind, gain) in enumerate(kinds):
        if kind == "air":
            cond[i] = 0.0005  # ~0 => TEOS-10 salinity NaN, as in real in-air data
            pres[i] = patm
            if o2 == "saturation":
                o2vals[i] = _sat_for_gain(gain, temp, patm, rh)
            else:
                # Stored concentration = firmware-compensated (compensated at fw_psal).
                o2vals[i] = _conc_s0_for_gain(gain, temp, patm, rh) * float(_fcs(fw_psal, temp))
        else:  # water
            cond[i] = 42.0  # ~ S=38 at 15 C
            depth_in_water += 0.5
            pres[i] = patm + depth_in_water
            o2vals[i] = 95.0 if o2 == "saturation" else 250.0

    temp_arr = np.full(nsamp, temp)
    rinko = np.full(nsamp, temp)

    channels = ["temperature", "rinko_temperature", "pressure"]
    units = ["°C", "°C", "dbar"]
    cols = [temp_arr, rinko, pres]
    if with_conductivity:
        channels.insert(0, "conductivity")
        units.insert(0, "mS/cm")
        cols.insert(0, cond)
    o2_long = "dissolved_o2_saturation" if o2 == "saturation" else "dissolved_o2_concentration"
    o2_unit = "%" if o2 == "saturation" else "µmol/l"
    channels.append(o2_long)
    units.append(o2_unit)
    cols.append(o2vals)

    values = [np.array([col[i] for col in cols], "double") for i in range(nsamp)]
    rsk = RSK.create(timestamps=ts, values=values, channels=channels, units=units)
    # RSK.create assigns "cnt_00" to the unknown longName "rinko_temperature"; give it a
    # shortName the wrapper recognises as an optode-temperature channel.
    rsk.channels = [
        dataclasses.replace(c, shortName="temp01") if c.longName == "rinko_temperature" else c
        for c in rsk.channels
    ]
    rsk.deriveseapressure()
    if with_conductivity:
        rsk.derivesalinity()
    return rsk


def _recovered_ratio(rsk):
    """Per-sample corrected/raw ratio for whichever corrected channel exists."""
    d = rsk.data
    for raw_name, corr_name in (
        ("dissolved_o2_saturation", "dissolved_o2_saturation_corrected"),
        ("dissolved_o2_concentration", "dissolved_o2_concentration_corrected"),
    ):
        if corr_name in d.dtype.names:
            raw = d[raw_name].astype(float)
            corr = d[corr_name].astype(float)
            f = np.isfinite(raw) & np.isfinite(corr) & (raw != 0)
            return corr[f] / raw[f]
    raise AssertionError("no corrected channel was added")


# --------------------------------------------------------------------------- #
# Routine-level round trip (pure, no RSK)
# --------------------------------------------------------------------------- #
class TestInairRoutineRoundTrip(unittest.TestCase):
    def test_recovers_known_gain_over_grid(self):
        for temp in (2.0, 15.0, 28.0):
            for patm in (9.9, 10.1325, 10.4):
                for rh in (0.0, 50.0, 100.0):
                    for g in (0.85, 1.0, 1.07, 1.25):
                        conc = np.full(8, _conc_s0_for_gain(g, temp, patm, rh))
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            gain, *_ = routines.inairO2calibration(conc, np.full(8, temp), patm, rh)
                        self.assertAlmostEqual(
                            gain, g, places=6, msg=f"T={temp} patm={patm} rh={rh} g={g}"
                        )

    def test_gain_is_nanmean_over_noisy_window(self):
        # Per-sample gains scattered around g; the routine returns their nan-mean.
        temp, patm, rh, g = 15.0, 10.1325, 80.0, 1.05
        base = _conc_s0_for_gain(g, temp, patm, rh)
        rng = np.random.default_rng(0)
        conc = base * (1.0 + rng.normal(0, 0.02, 200))
        conc[::25] = np.nan  # some dropouts
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gain, _, _, gseries, _ = routines.inairO2calibration(conc, np.full(200, temp), patm, rh)
        self.assertAlmostEqual(gain, float(np.nanmean(gseries)), places=9)
        self.assertAlmostEqual(gain, g, delta=0.01)

    def test_pO2_optode_matches_construction(self):
        # Sanity: the constructed concentration yields pO2_optode = po2_air / g.
        temp, patm, rh, g = 12.0, 10.2, 60.0, 1.1
        conc = _conc_s0_for_gain(g, temp, patm, rh)
        po2 = float(O2ctoO2p(conc, temp, 0.0, 0.0))
        ph2o = float(water_vapor_pressure(temp, 0.0))
        po2_air = XO2 * (patm * 100.0 - (rh / 100.0) * ph2o)
        self.assertAlmostEqual(po2, po2_air / g, places=6)


# --------------------------------------------------------------------------- #
# Wrapper end-to-end round trip (synthetic deployments)
# --------------------------------------------------------------------------- #
class TestInairWrapperSynthetic(unittest.TestCase):
    def test_auto_single_window_saturation(self):
        for g in (0.92, 1.0, 1.08):
            rsk = _make_deployment([("air", 200, g), ("water", 400, None)])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rsk.inairO2calibration(humidity=80.0, patm=10.1325)
            ratio = _recovered_ratio(rsk)
            self.assertTrue(np.allclose(ratio, ratio[0]))  # constant gain
            self.assertAlmostEqual(float(ratio[0]), g, places=4)

    def test_auto_adds_both_channels_for_ctd_saturation_file(self):
        rsk = _make_deployment([("air", 200, 1.05), ("water", 400, None)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325)
        names = rsk.data.dtype.names
        self.assertIn("dissolved_o2_saturation_corrected", names)
        self.assertIn("dissolved_o2_concentration_corrected", names)  # derived for output

    # Both concentration-path tests inject the SAME gain so the only variable is the
    # un-compensation route (measured ~0 salinity vs. PSAL=35); both must recover it.
    _CONC_GAIN = 1.05

    def test_concentration_only_ctd(self):
        # Concentration channel, CTD present: firmware compensated with ~0 in air.
        rsk = _make_deployment(
            [("air", 200, self._CONC_GAIN), ("water", 400, None)], o2="concentration", fw_psal=0.0
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325)
        ratio = _recovered_ratio(rsk)
        self.assertAlmostEqual(float(ratio[0]), self._CONC_GAIN, places=4)

    def test_concentration_only_no_conductivity_psal35(self):
        # No conductivity => no salinity. Firmware compensated the stored concentration
        # at PSAL=35; the wrapper must un-compensate at 35 to recover the same gain. Auto
        # detection is unavailable (no salinity), so window_start is required.
        rsk = _make_deployment(
            [("air", 60, self._CONC_GAIN), ("water", 200, None)],
            o2="concentration",
            with_conductivity=False,
            fw_psal=35.0,
        )
        ws = rsk.data["timestamp"][5]  # a timestamp inside the in-air segment
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325, window_start=[ws])
        ratio = _recovered_ratio(rsk)
        self.assertAlmostEqual(float(ratio[0]), self._CONC_GAIN, places=4)

    def test_no_conductivity_emits_psal35_warning(self):
        rsk = _make_deployment(
            [("air", 60, 1.0), ("water", 200, None)],
            o2="concentration",
            with_conductivity=False,
        )
        ws = rsk.data["timestamp"][5]
        with self.assertWarns(UserWarning):
            rsk.inairO2calibration(humidity=80.0, patm=10.1325, window_start=[ws])

    def test_multi_window_linear_drift(self):
        # Four surfacings with a gain that increases linearly in time -> the wrapper
        # fits a time-dependent (linear) gain and applies it across the record.
        gains = [1.00, 1.02, 1.04, 1.06]
        segs = []
        for i, g in enumerate(gains):
            segs.append(("air", 20, g))
            segs.append(("water", 40, None))
        rsk = _make_deployment(segs, o2="saturation")
        # window_start at the 2nd sample of each in-air segment (already equilibrated).
        starts = []
        pos = 0
        for kind, n, _ in segs:
            if kind == "air":
                starts.append(rsk.data["timestamp"][pos + 1])
            pos += n
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325, window_start=starts)
        ratio = _recovered_ratio(rsk)
        # A non-constant (drifting) correction was applied.
        self.assertGreater(float(np.nanmax(ratio) - np.nanmin(ratio)), 0.01)
        # The applied gain is monotonically increasing in time (positive drift).
        d = rsk.data
        raw = d["dissolved_o2_saturation"].astype(float)
        corr = d["dissolved_o2_saturation_corrected"].astype(float)
        f = np.isfinite(raw) & (raw != 0)
        gain_t = corr[f] / raw[f]
        self.assertGreater(gain_t[-1], gain_t[0])

    def test_user_window_validation_rejects_in_water_points(self):
        # window_start pointing into the water cast (salinity present) -> error.
        rsk = _make_deployment([("air", 200, 1.0), ("water", 400, None)])
        ws = rsk.data["timestamp"][400]  # well into the water
        with self.assertRaises(ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rsk.inairO2calibration(humidity=80.0, patm=10.1325, window_start=[ws])

    def test_auto_without_salinity_raises(self):
        rsk = _make_deployment(
            [("air", 60, 1.0), ("water", 200, None)],
            o2="concentration",
            with_conductivity=False,
        )
        with self.assertRaises(ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rsk.inairO2calibration(humidity=80.0, patm=10.1325)  # no window_start

    def test_patm_humidity_scalar_broadcast(self):
        rsk = _make_deployment([("air", 200, 1.03), ("water", 400, None)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325)  # scalars -> all windows
        self.assertAlmostEqual(float(_recovered_ratio(rsk)[0]), 1.03, places=4)

    def test_patm_list_length_mismatch_raises(self):
        rsk = _make_deployment([("air", 200, 1.0), ("water", 400, None)])
        with self.assertRaises(ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                # one auto window but two patm values
                rsk.inairO2calibration(humidity=80.0, patm=[10.1, 10.2])

    def test_missing_o2_channel_raises(self):
        # A CTD with no O2 channel at all.
        rsk = _make_deployment([("air", 200, 1.0), ("water", 400, None)])
        # drop the O2 channel from the data + channels
        names = [n for n in rsk.data.dtype.names if n != "dissolved_o2_saturation"]
        rsk.data = rsk.data[names]
        rsk.channels = [c for c in rsk.channels if c.longName != "dissolved_o2_saturation"]
        with self.assertRaises(ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rsk.inairO2calibration(humidity=80.0, patm=10.1325)

    def test_no_pressure_channel_uses_patm(self):
        # No absolute pressure channel -> comp2uncomp falls back to P = Patm (Fcp = 1),
        # so the concentration path still recovers the gain (here via the PSAL=35 route).
        rsk = _make_deployment(
            [("air", 60, self._CONC_GAIN), ("water", 200, None)],
            o2="concentration",
            with_conductivity=False,
            fw_psal=35.0,
        )
        ws = rsk.data["timestamp"][5]
        # drop the absolute pressure channel
        names = [n for n in rsk.data.dtype.names if n != "pressure"]
        rsk.data = rsk.data[names]
        rsk.channels = [c for c in rsk.channels if c.longName != "pressure"]
        self.assertNotIn("pressure", rsk.data.dtype.names)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325, window_start=[ws])
        self.assertAlmostEqual(float(_recovered_ratio(rsk)[0]), self._CONC_GAIN, places=4)


class TestInairEdgeCases(unittest.TestCase):
    def test_routine_ignores_zero_dropout(self):
        # A sample reading exactly 0 makes pO2=0 and the ratio inf; it must be ignored
        # (like a NaN), not poison the mean.
        T = 15.0
        conc = np.full(6, _conc_s0_for_gain(1.05, T, 10.1325, 80.0))
        conc[2] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gain, *_ = routines.inairO2calibration(conc, np.full(6, T), 10.1325, 80.0)
        self.assertTrue(np.isfinite(gain))
        self.assertAlmostEqual(gain, 1.05, places=3)

    def test_routine_all_unusable_is_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gain, *_ = routines.inairO2calibration(np.zeros(5), np.full(5, 15.0), 10.1325, 80.0)
        self.assertTrue(np.isnan(gain))

    def test_wrapper_one_zero_in_window_is_ignored(self):
        rsk = _make_deployment([("air", 200, 1.05), ("water", 400, None)])
        rsk.data["dissolved_o2_saturation"][195] = 0.0  # one dropout in the auto window
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325)
        self.assertAlmostEqual(float(_recovered_ratio(rsk)[0]), 1.05, places=3)

    def test_wrapper_all_nan_window_raises(self):
        rsk = _make_deployment([("air", 200, 1.05), ("water", 400, None)])
        # NaN the entire in-air O2 so the window is all-NaN regardless of which points
        # the >= MIN_SAMPLE_GAP_S subsample keeps.
        rsk.data["dissolved_o2_saturation"][:200] = np.nan
        with self.assertRaises(ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rsk.inairO2calibration(humidity=80.0, patm=10.1325)

    def test_wrapper_window_start_past_end_raises(self):
        rsk = _make_deployment([("air", 200, 1.05), ("water", 400, None)])
        ws = rsk.data["timestamp"][-2]  # fewer than MIN_POINTS samples remain
        with self.assertRaises(ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rsk.inairO2calibration(humidity=80.0, patm=10.1325, window_start=[ws])

    def test_wrapper_duplicate_window_start_averages(self):
        # Duplicate timestamps -> two identical windows -> averaged, no error.
        rsk = _make_deployment([("air", 200, 1.05), ("water", 400, None)])
        ws = rsk.data["timestamp"][100]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rsk.inairO2calibration(humidity=80.0, patm=10.1325, window_start=[ws, ws])
        self.assertAlmostEqual(float(_recovered_ratio(rsk)[0]), 1.05, places=3)


if __name__ == "__main__":
    unittest.main()
