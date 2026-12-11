#!/usr/bin/env python3
"""
Tests for pyRSKtools RSK post-processor methods.
"""
# Standard/external imports
from ast import With
import profile
from re import I
from statistics import median
import unittest
from unittest import mock
import numpy as np

# Module imports
from pyrsktools import RSK, utils
from pyrsktools import channels
from pyrsktools._rsk.read import getprofilesindices
from pyrsktools._rsk import _utils
from pyrsktools.channels import *
from pyrsktools.channels import (
    DissolvedO2ConcentrationCorrected,
    DissolvedO2SaturationCorrected,
)
from pyrsktools.datatypes import *
from common import RSK_FILES, RSK_FILES_PROFILING
from common import MATLAB_RSK, GOLDEN_RSK, MATLAB_RSK_MOOR, BPR_RSK
from common import INAIR_ODO_RSK
from common import (
    readMatlabFile,
    readMatlabChannelDataByName,
    Timer,
    getProfileData,
    readMatlabIndices,
    readMatlabProfileDataWithNaN,
)
from datetime import datetime, timedelta


class TestPostProcessors(unittest.TestCase):
    def test_calculateCTlag(self):
        # ----- Matlab RSK tests -----

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()

            # Test 1, values come from Matlab: RSKreadprofiles(RSK, 'profile', 1:15, 'direction', 'down');
            expected = [1] * 15
            lags = rsk.calculateCTlag(profiles=range(15), direction="down")
            self.assertEqual(lags, expected)

            # Test 2, values come from Matlab: RSKreadprofiles(RSK, 'profile', 1:15);
            expected = [
                int(i)
                for i in "1,0,1,0,1,0,1,0,1,20,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0".split(",")
            ]
            lags = rsk.calculateCTlag(profiles=range(15))
            self.assertEqual(lags, expected)

        # ----- Generic RSK tests -----
        for f in RSK_FILES_PROFILING:
            # print(f)
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                rsk.deriveseapressure()
                lags = rsk.calculateCTlag(direction="both")
                # print(lags)

    def test_alignchannel(self):
        # ----- Matlab RSK tests -----

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            # ---- Test 1: shift temperature channel of first four profiles with the same lag value. ----
            # ---- RSKalignchannel(RSK_prof, 'channel', 'Temperature1', 'lag', 2)
            rsk.readdata()
            mRSK = readMatlabFile("RSKalignchannel_test1.json")

            rsk.alignchannel(channel=Temperature.longName, lag=2)
            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(np.equal(pyProfileData, mProfileData).all())
                # self.assertTrue(np.allclose(pyProfileData, mProfileData, atol=1e-3, equal_nan=True))

            # ---- Test 2: shift oxygen channel of first 4 profiles with profile-specific lags. ----
            # ---- RSKalignchannel(RSK_prof, 'channel', 'Dissolved O2', 'lag', [2 1 -1 0], 'direction','down','profile',1:4)
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            mRSK = readMatlabFile("RSKalignchannel_test2.json")

            rsk.alignchannel(
                channel=DissolvedO2Saturation.longName,
                lag=[2, 1, -1, 0],
                direction="down",
                profiles=range(4),
            )

            # Only downcasts are aligned, so each upcast's first sample (shared
            # with the aligned downcast before it) differs from mRSKtools'
            # separate copy.
            for pyProfileData, mProfileData in getProfileData(rsk, mRSK, lead=1):
                self.assertTrue(np.equal(pyProfileData, mProfileData).all())

            # ---- Test 3: shift conductivity channel from all downcasts with optimal lag from RSKcalculateCTlag.m ----
            # ---- lag = RSKcalculateCTlag(RSK_prof)
            # ---- RSKalignchannel(RSK_prof, 'channel', 'Conductivity', 'lag', lag)
            channelName = Conductivity.longName

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            lag = rsk.calculateCTlag()
            rsk.alignchannel(channel=channelName, lag=lag)

            mRSK = readMatlabFile("RSKalignchannel_test3.json")

            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(np.equal(pyProfileData, mProfileData).all())

        # ----- Generic RSK tests -----
        for f in RSK_FILES_PROFILING:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                rsk.deriveseapressure()
                if rsk.channelexists(Conductivity):
                    lags = rsk.calculateCTlag(direction="both")
                    rsk.alignchannel(channel=Conductivity.longName, lag=lags)

    def test_alignchannel_union_positive_lag_truncation(self):
        # shiftfill="union" must truncate every channel + the
        # timestamps by |lag| samples per cast. Reference is mRSKtools
        # RSKalignchannel.m (lines ~172-189): a positive lag drops the FIRST
        # |lag| rows of each cast. Golden per-cast numbers for the first four
        # downcasts of the profiling fixture (lag=2) come from MATLAB:
        #   [846, 1041, 1277, 926] -> [844, 1039, 1275, 924].
        LAG = 2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts_before = rsk.getprofilesindicessortedbycast(direction="down")
            counts_before = [len(c) for c in casts_before]
            n_casts = len(casts_before)
            total_before = rsk.data.shape[0]

            # Capture the first cast's aligned-channel values before
            # the shift so we can assert them afterwards.
            first_cast_idx = np.array(casts_before[0])
            orig_first_temp = rsk.data[Temperature.longName][first_cast_idx].copy()

            rsk.alignchannel(
                channel=Temperature.longName, lag=LAG, direction="down", shiftfill="union"
            )

            total_after = rsk.data.shape[0]
            casts_after = rsk.getprofilesindicessortedbycast(direction="down")
            counts_after = [len(c) for c in casts_after]

            # The schedule-wide array shrinks by lag * n_aligned_casts rows.
            self.assertEqual(total_before - total_after, LAG * n_casts)
            # Every cast loses exactly LAG rows (MATLAB parity).
            self.assertEqual(counts_after, [c - LAG for c in counts_before])
            # Explicit MATLAB golden numbers for the first four downcasts.
            self.assertEqual(counts_before[:4], [846, 1041, 1277, 926])
            self.assertEqual(counts_after[:4], [844, 1039, 1275, 924])

            # Aligned-channel VALUE assertions for the first cast.
            # A positive lag shifts the channel forward in time and union drops
            # the leading LAG samples, so the value now surviving at cast row k
            # is the original value from k samples earlier -> the surviving rows
            # (a forward shift by LAG) equal the original cast values. Only
            # downcasts are selected, so each one also owns (and shifts) its
            # last sample, the turning sample it shares with the next upcast.
            surviving_temp = rsk.data[Temperature.longName][np.array(casts_after[0])]
            self.assertEqual(surviving_temp.size, counts_after[0])
            self.assertTrue(np.array_equal(surviving_temp, orig_first_temp[: surviving_temp.size]))

    def test_alignchannel_union_both_direction_total_shrink(self):
        # With the default direction ("both") the union
        # branch previously left the data length unchanged. It must now shrink
        # by lag * n_aligned_casts rows.
        LAG = 2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            n_casts = len(rsk.getprofilesindicessortedbycast())
            total_before = rsk.data.shape[0]

            rsk.alignchannel(channel=Temperature.longName, lag=LAG, shiftfill="union")

            self.assertEqual(total_before - rsk.data.shape[0], LAG * n_casts)

    def test_alignchannel_union_both_direction_per_cast_documented(self):
        # Pin the per-cast behaviour under the
        # default direction="both" so future changes are deliberate.
        # getprofilesindicessortedbycast lists down then up per profile, and the
        # casts form one continuous chain: every cast's last row is the next
        # cast's first row (a shared turnaround). A positive-lag union drops each
        # cast's first LAG rows; the drop set is lag * n_casts UNIQUE rows, so
        # the schedule-wide array shrinks by exactly lag * n_casts. But a per-cast
        # re-count reads lag + 1 at each junction, because the neighbouring cast's
        # dropped boundary row still falls inside this cast's (unadjusted) region.
        LAG = 2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts_before = rsk.getprofilesindicessortedbycast()
            counts_before = [len(c) for c in casts_before]
            n_casts = len(casts_before)
            total_before = rsk.data.shape[0]

            rsk.alignchannel(channel=Temperature.longName, lag=LAG, shiftfill="union")

            counts_after = [len(c) for c in rsk.getprofilesindicessortedbycast()]

            # Total removed is exactly lag * n_casts (no double counting).
            self.assertEqual(total_before - rsk.data.shape[0], LAG * n_casts)
            # Measured per-cast lengths for the first six casts (MATLAB fixture),
            # pinned as they actually are under the flat-array semantics.
            self.assertEqual(counts_before[:6], [846, 2119, 1041, 2096, 1277, 2908])
            self.assertEqual(counts_after[:6], [843, 2116, 1038, 2093, 1274, 2905])
            # Each of those junction casts loses lag + 1, not lag.
            self.assertEqual(
                [b - a for b, a in zip(counts_before, counts_after)][:6], [LAG + 1] * 6
            )

    def test_alignchannel_union_negative_lag_drops_cast_ends(self):
        # A negative lag drops the LAST |lag| rows of each cast.
        LAG = -2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts_before = rsk.getprofilesindicessortedbycast(direction="down")
            counts_before = [len(c) for c in casts_before]
            n_casts = len(casts_before)
            total_before = rsk.data.shape[0]

            ts = rsk.data["timestamp"]
            first_ts = [ts[c[0]] for c in casts_before]
            # After dropping the last |lag| rows the surviving last sample is the
            # original (N - |lag|)-th, i.e. index N + LAG - 1 (LAG is negative).
            expected_last_ts = [ts[c[len(c) + LAG - 1]] for c in casts_before]

            rsk.alignchannel(
                channel=Temperature.longName, lag=LAG, direction="down", shiftfill="union"
            )

            casts_after = rsk.getprofilesindicessortedbycast(direction="down")
            counts_after = [len(c) for c in casts_after]
            ts2 = rsk.data["timestamp"]

            self.assertEqual(total_before - rsk.data.shape[0], abs(LAG) * n_casts)
            self.assertEqual(counts_after, [c - abs(LAG) for c in counts_before])
            for i, c in enumerate(casts_after):
                # The first sample of each cast is preserved (the drop is at the end).
                self.assertEqual(ts2[c[0]], first_ts[i])
                # The last surviving sample is the original (N - |lag|)-th sample.
                self.assertEqual(ts2[c[-1]], expected_last_ts[i])

    def test_alignchannel_union_preserves_other_channels(self):
        # Union only shifts the aligned channel; every OTHER
        # channel keeps its original values at the surviving rows (they are not
        # shifted, only the truncated rows are removed).
        LAG = 2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts_before = rsk.getprofilesindicessortedbycast(direction="down")
            cond_before = rsk.data[Conductivity.longName].copy()
            # For a positive lag the surviving rows of each cast are idx[LAG:].
            expected_cond = [cond_before[np.array(c[LAG:])] for c in casts_before]

            rsk.alignchannel(
                channel=Temperature.longName, lag=LAG, direction="down", shiftfill="union"
            )

            casts_after = rsk.getprofilesindicessortedbycast(direction="down")
            cond_after = rsk.data[Conductivity.longName]
            for i, c in enumerate(casts_after):
                got = cond_after[np.array(c)]
                self.assertEqual(got.size, expected_cond[i].size)
                self.assertTrue(np.array_equal(got, expected_cond[i], equal_nan=True))

    def test_alignchannel_nonunion_length_unchanged(self):
        # Regression guard: non-union shiftfills never change the
        # number of samples.
        for fill in ("nan", "zeroorderhold", "mirror"):
            with RSK(MATLAB_RSK.as_posix()) as rsk:
                rsk.readdata()
                total_before = rsk.data.shape[0]
                rsk.alignchannel(
                    channel=Temperature.longName, lag=2, direction="down", shiftfill=fill
                )
                self.assertEqual(rsk.data.shape[0], total_before)

    def test_alignchannel_union_seconds(self):
        # The lagunits="seconds" union path must trim
        # each cast by the number of samples spanned by the time lag and must not
        # leave any NaN in the surviving rows. The "seconds" path interpolates
        # onto the shifted timestamps, which introduces leading NaNs; union then
        # drops exactly those samples. The MATLAB fixture samples at 8 Hz, so a
        # 1-second lag trims 8 samples per downcast.
        SECLAG = 1.0
        TRIM = 8
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts_before = rsk.getprofilesindicessortedbycast(direction="down")
            counts_before = [len(c) for c in casts_before]
            n_casts = len(casts_before)
            total_before = rsk.data.shape[0]

            rsk.alignchannel(
                channel=Temperature.longName,
                lag=SECLAG,
                direction="down",
                shiftfill="union",
                lagunits="seconds",
            )

            casts_after = rsk.getprofilesindicessortedbycast(direction="down")
            counts_after = [len(c) for c in casts_after]

            # Correct per-cast shrink: every downcast loses TRIM samples.
            self.assertEqual(total_before - rsk.data.shape[0], TRIM * n_casts)
            self.assertEqual(counts_after, [c - TRIM for c in counts_before])
            self.assertEqual(counts_before[:4], [846, 1041, 1277, 926])
            self.assertEqual(counts_after[:4], [838, 1033, 1269, 918])

            # No NaN leaked into any surviving row of the aligned channel.
            for c in casts_after:
                surviving = rsk.data[Temperature.longName][np.array(c)]
                self.assertFalse(np.isnan(surviving).any())
    def test_alignchannel_log(self):
        # A scalar lag broadcast across many casts must collapse to
        # the single value with units, not repeat once per cast.
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.alignchannel(channel=Temperature.longName, lag=2)
            log = rsk.logs[max(rsk.logs)]
            self.assertIn("a lag of 2 samples", log)
            self.assertNotIn("2,2", log)

        # Genuinely differing lags are listed per cast, still naming the units.
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.alignchannel(
                channel=DissolvedO2Saturation.longName,
                lag=[2, 1, -1, 0],
                direction="down",
                profiles=range(4),
            )
            log = rsk.logs[max(rsk.logs)]
            self.assertIn("lags of 2, 1, -1, 0 samples", log)

        # A fractional seconds lag is reported with the seconds unit.
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.alignchannel(channel=Temperature.longName, lag=-0.045, lagunits="seconds")
            log = rsk.logs[max(rsk.logs)]
            self.assertIn("a lag of -0.045 seconds", log)

    def test_correcthold(self):
        mRSK = readMatlabProfileDataWithNaN("RSKcorrecthold_nan_corrected.json")
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            pyholdpts = rsk.correcthold()  # , channels="conductivity")

            for pyData, mData in getProfileData(rsk, mRSK):
                mask = ~(np.isnan(mData) | np.isnan(pyData) | np.ma.getmask(pyData))
                self.assertGreater(len(pyData[mask]), 10000)
                self.assertTrue(np.allclose(pyData[mask], mData[mask], atol=1e-08, equal_nan=True))
            print("RSKcorrecthold with action nan passed")

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            pyholdpts = rsk.correcthold(action="interp")
            pyChannels = rsk.channelNames

            mChannels = ["Conductivity", "Temperature1", "Pressure", "Temperature2", "Dissolved O2"]
            pyProfileIndices = rsk.getprofilesindices()

            for chan in range(len(mChannels)):
                mRSK = readMatlabChannelDataByName(
                    readMatlabProfileDataWithNaN("RSKcorrecthold_corrected.json"), mChannels[chan]
                )
                for i in range(len(pyProfileIndices)):
                    mData = mRSK[i]
                    pyData = rsk.data[pyChannels[chan]][pyProfileIndices[i]]
                    mask = ~(np.isnan(mData) | np.isnan(pyData) | np.ma.getmask(pyData))
                    self.assertGreater(len(pyData[mask]), 1000)
                    self.assertTrue(
                        np.allclose(mData[mask], pyData[mask], atol=1e-6, equal_nan=True)
                    )
                print("pass (action interp)", pyChannels[chan])

        # ----- Generic RSK tests (profiling) -----
        for f in RSK_FILES_PROFILING:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                _ = rsk.correcthold(action="interp")

    def test_correctTM(self):
        mRSK = readMatlabFile("RSKcorrectTM.json")
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.correctTM(alpha=0.04, beta=0.1)
            for pyData, mData in getProfileData(rsk, mRSK, trim=2):
                mask = ~(np.isnan(mData) | np.isnan(pyData) | np.ma.getmask(pyData))
                self.assertTrue(np.allclose(pyData[mask], mData[mask], atol=1e-02, equal_nan=True))
        # Discrepancies come from the loop of profiles in pyRSK virsus casts in mRSK

        # ----- Matlab RSK tests -----
        mRSK = readMatlabChannelDataByName(readMatlabFile("RSKcorrectTM.json"), "Conductivity")
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()

            before = rsk.data[Conductivity.longName].copy()
            rsk.correctTM(alpha=0.04, beta=0.1)
            after = rsk.data[Conductivity.longName]

            pyProfileIndices = rsk.getprofilesindices()

            for i in range(len(pyProfileIndices)):
                mData = mRSK[i]
                pyData = after[pyProfileIndices[i]]
                pyDataBefore = before[pyProfileIndices[i]]

                # for ii in range(len(mData)):
                # print(mData[ii],pyData[ii],pyDataBefore[ii])

                mask = ~(
                    np.isnan(mData)
                    | np.isnan(pyData)  # (rsk.data[channelName])
                    | np.ma.getmask(pyData)  # (rsk.data[channelName])
                )
                self.assertGreater(len(pyData[mask]), 1000)
                self.assertTrue(np.allclose(mData[mask], pyData[mask], atol=1e-02, equal_nan=True))

        # ----- Generic RSK tests (profiling) -----
        for f in RSK_FILES_PROFILING:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                rsk.correctTM(alpha=0.04, beta=0.1)

    def test_correcttau(self):
        # ----- Matlab RSK tests -----
        # This function required the user to specify a channel
        channelName = DissolvedO2Saturation.longName

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.correcttau(channel=channelName, tauResponse=8)

            mRSK = readMatlabFile("RSKcorrecttau_corrected.json")

            for pyData, mData in getProfileData(rsk, mRSK):
                # self.assertTrue(np.equal(pyProfileData,mProfileData).all())
                self.assertTrue(np.allclose(pyData, mData, atol=1e-08, equal_nan=True))

        # ----- Generic RSK tests (profiling) -----
        channelName = Temperature.longName
        for f in RSK_FILES_PROFILING:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                rsk.correcttau(channel=channelName, tauResponse=2)

    def test_centrebursttimestamp(self):
        # ----- Matlab RSK tests -----
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            # The Matlab RSK does not contain wave/burst data, expect an error
            with self.assertRaises(TypeError):
                rsk.centrebursttimestamp()

        # ----- Golden RSK tests -----
        mRSK = readMatlabFile("RSKcentrebursttimestamp.json")
        mTSTAMP = np.array(mRSK["data"]["tstamp"])

        mAFTER = []
        for ii in range(len(mTSTAMP)):
            a = (
                datetime.fromordinal(int(mTSTAMP[ii]))
                + timedelta(days=mTSTAMP[ii] % 1)
                - timedelta(days=366)
            )
            # a = a.strftime("%Y-%m-%d %H:%M:%S.%f")#[:-3]
            mAFTER.append(np.datetime64(a, "ms").astype(np.uint64))

        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            rsk.readdata()
            before = rsk.data["timestamp"].copy()
            rsk.centrebursttimestamp()
            pyAFTER = rsk.data["timestamp"].astype(np.uint64)
            self.assertTrue((abs(pyAFTER - mAFTER) <= 1).all())

    def test_centrebursttimestamp_accepts_burstinfo(self):
        # Regression: a v3.x BURST schedule maps to a BurstInfo (not a WaveInfo).
        # centrebursttimestamp used to detect burst schedules then reject them
        # with `if not isinstance(scheduleInfo, WaveInfo): raise TypeError`, so a
        # genuine burst file raised "This method only applies to wave data."
        # BurstInfo must now be accepted and produce the same centred shift as
        # the equivalent WaveInfo.

        # Reference shift via the WaveInfo on the golden wave file.
        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            rsk.readdata()
            before = rsk.data["timestamp"].astype(np.uint64).copy()
            rsk.centrebursttimestamp()
            waveAfter = rsk.data["timestamp"].astype(np.uint64).copy()

        # Same data, but present the schedule as a BurstInfo, exactly as the
        # v3.x readers build it for a BURST-mode schedule.
        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            rsk.readdata()
            wave = rsk.scheduleInfos[0]
            rsk.scheduleInfos[0] = BurstInfo(
                scheduleID=wave.scheduleID,
                burstID=wave.waveID,
                samplingPeriod=wave.samplingPeriod,
                repetitionPeriod=wave.repetitionPeriod,
                samplingCount=wave.samplingCount,
            )
            # Must not raise (pre-fix raised TypeError on the BurstInfo).
            rsk.centrebursttimestamp()
            burstAfter = rsk.data["timestamp"].astype(np.uint64)

            # Identical shift to the WaveInfo path, and timestamps actually moved.
            self.assertTrue((burstAfter == waveAfter).all())
            self.assertFalse((burstAfter == before).all())

    def test_trim(self):
        # ----- Matlab RSK tests -----
        # ----- Trim by timestamps -----
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()

            previous = rsk.data[Conductivity.longName].copy()
            trimmedIndices = rsk.trim(
                "time",
                (
                    np.datetime64("2021-10-30T05:21:25.750"),
                    np.datetime64("2021-10-30T05:27:29.125"),
                ),
                channels=Conductivity.longName,
                action="interp",
            )

            self.assertTrue(
                not np.equal(
                    previous[trimmedIndices], rsk.data[Conductivity.longName][trimmedIndices]
                ).all()
            )

            channels = [Conductivity.longName, Temperature.longName]

            trimmedIndices = rsk.trim(
                "time",
                (
                    np.datetime64("2021-10-30T05:21:20.750"),
                    np.datetime64("2021-10-30T05:27:31.125"),
                ),
                channels=channels,
                action="nan",
            )

            for channel in channels:
                self.assertTrue(np.isnan(rsk.data[channel][trimmedIndices]).all())

            originalSize = rsk.data.size
            trimmedIndices = rsk.trim(
                "time",
                (
                    np.datetime64("2021-10-30T05:21:20.750"),
                    np.datetime64("2021-10-30T05:27:31.125"),
                ),
                action="remove",
            )
            self.assertEqual(rsk.data.size, originalSize - len(trimmedIndices))

        # ----- Comparison test: trim by sea pressure -----
        # --- action = nan ---
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            mRSK = readMatlabProfileDataWithNaN("RSKtrim_corrected.json")
            rsk.trim(reference=SeaPressure.longName, range=[-1, 1], action="nan")
            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(
                    np.allclose(pyProfileData, mProfileData, atol=1e-12, equal_nan=True)
                )
        # --- action = remove ---
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            mRSK = readMatlabProfileDataWithNaN("RSKtrim_corrected_remove.json")
            rsk.trim(reference=SeaPressure.longName, range=[-1, 1], action="remove")
            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(
                    np.allclose(pyProfileData, mProfileData, atol=1e-12, equal_nan=True)
                )

    def test_binaverage(self):
        # ----- Matlab RSK tests -----

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()

            # Boundary must be of length of len(binSize) or len(binSize) + 1
            with self.assertRaises(ValueError):
                rsk.binaverage(binSize=[10.0, 20.0, 30.0], boundary=[10.0])

            # Only allow "up" or "down"
            with self.assertRaises(ValueError):
                rsk.binaverage(direction="both")

            # If no scheduleInfo, we can not determine sampling period. Expect error.
            if not rsk.scheduleInfo:
                with self.assertRaises(ValueError):
                    rsk.binaverage()

            # Default binBy is sea pressure, so expect error if missing
            if not rsk.channelexists(SeaPressure):
                with self.assertRaises(ValueError):
                    rsk.binaverage()
                # Now derive it so we can continue testing
                rsk.deriveseapressure()

            samplesinbin = rsk.binaverage()
            # TODO: sampleinbins match mRSK (manually check). However, there's a bug in mRSK that the output sampleinbin
            # only returns the last profile ones. mRSK needs to be fixed first.

        # ------ Comparison test1 ------
        # [rsk, samplesinbin] = RSKbinaverage(RSK, 'direction', 'down', 'binSize', [10 50], 'boundary', [10 50 300]);

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            _ = rsk.binaverage(direction="down", binSize=[10, 50], boundary=[10, 50, 300])

            pyChannels = rsk.channelNames
            mChannels = [
                "Conductivity",
                "Temperature1",
                "Pressure",
                "Temperature2",
                "Dissolved O2",
                "Backscatter1",
                "Backscatter2",
                "Chlorophyll",
            ]
            pyProfileIndices = rsk.getprofilesindices()
            for i in range(len(mChannels)):
                mRSK = readMatlabChannelDataByName(
                    readMatlabFile("RSKbinaverage_corrected.json"), mChannels[i], direction="down"
                )
                for ii in range(len(pyProfileIndices)):
                    mData = mRSK[ii]
                    pyData = rsk.data[pyChannels[i]][pyProfileIndices[ii]]
                    self.assertTrue(np.allclose(pyData, mData, atol=1e-7, equal_nan=True))
                print("test1 pass: ", pyChannels[i])

        # ------ Comparison test2: binByTime ------
        # [rsk, samplesinbinbytime] = RSKbinaverage(RSK, 'binBy','Time', 'binSize', 3600);

        with RSK(BPR_RSK.as_posix()) as rsk:
            rsk.readdata()
            samplesinbin = rsk.binaverage(binBy="time", binSize=3600)

            pyChannels = rsk.channelNames
            mChannels = [
                "Temperature",
                "Barometer pressure period",
                "Barometer temperature period",
                "Period1",
                "Period2",
                "Period3",
                "Period4",
            ]
            for i in range(len(mChannels)):
                mData = readMatlabChannelDataByName(
                    readMatlabFile("RSKbinaverage_binbytime.json"), mChannels[i]
                )
                pyData = rsk.data[pyChannels[i]]
                self.assertTrue(np.allclose(pyData, mData, atol=1e-7, equal_nan=True))
                print("test2 pass: ", mChannels[i])

        # ----- Generic RSK tests (profiling) -----
        for f in RSK_FILES_PROFILING:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                rsk.deriveseapressure()
                _ = rsk.binaverage(direction="down", binSize=[10, 50], boundary=[10, 50, 300])

    def test_generate2D(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            # rsk.deriveseapressure()
            # samplesinbin = rsk.binaverage()
            # img = rsk.generate2D()

        # TODO: how to compare against mValues?

    def test_smooth(self):
        # ----- MATLAB RSK tests -----

        # --- Test 1: profiling data, method: default boxcar
        # --- RSK = RSKreadprofiles(RSK);
        # --- rsk = RSKsmooth(RSK, 'channel', {'Temperature1', 'Conductivity'}, 'windowLength', 17);
        mRSK = readMatlabFile("RSKsmooth_profile_boxcar_corrected.json")
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            channelName = [Temperature.longName, Conductivity.longName]
            rsk.smooth(channels=channelName, windowLength=17)
            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(np.allclose(pyProfileData, mProfileData, atol=1e-7, equal_nan=True))
        print("Test1 pass")

        # --- Test 2: profiling data, method: median
        # --- RSK = RSKreadprofiles(RSK);
        # --- rsk = RSKsmooth(RSK, 'channel', {'Temperature1', 'Conductivity'}, 'windowLength', 17,'filter','median');
        mRSK = readMatlabFile("RSKsmooth_profile_median_corrected.json")
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            channelName = [Temperature.longName, Conductivity.longName]
            rsk.smooth(channels=channelName, windowLength=17, filter="median")
            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(np.allclose(pyProfileData, mProfileData, atol=1e-7, equal_nan=True))
        print("Test2 pass")

        # --- Test 3: profiling data, method: triangle
        # --- RSK = RSKreadprofiles(RSK);
        # --- rsk = RSKsmooth(RSK, 'channel', {'Temperature1', 'Conductivity'}, 'windowLength', 17,'filter','triangle');
        mRSK = readMatlabFile("RSKsmooth_profile_triangle_corrected.json")
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            channelName = [Temperature.longName, Conductivity.longName]
            rsk.smooth(channels=channelName, windowLength=17, filter="triangle")
            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(np.allclose(pyProfileData, mProfileData, atol=1e-7, equal_nan=True))
        print("Test3 pass")

        # --- Test 4: moored data, method: default
        # --- RSK = RSKreaddata(RSK);
        # --- rsk = RSKsmooth(RSK, 'channel', {'Temperature','Conductivity','Pressure'}, 'windowLength', 1);
        channelName = [Temperature.longName, Conductivity.longName, Pressure.longName]
        with RSK(MATLAB_RSK_MOOR.as_posix()) as rsk:
            rsk.readdata()
            rsk.smooth(channels=channelName, windowLength=17)

            pyChannels = rsk.channelNames
            mChannels = [
                "Conductivity",
                "Temperature",
                "Pressure",
            ]
            for i in range(1):  # len(mChannels)):
                mData = readMatlabChannelDataByName(
                    readMatlabFile("RSKsmooth_moored_boxcar_corrected.json"), mChannels[i]
                )
                pyData = rsk.data[pyChannels[i]]
                # self.assertTrue(np.allclose(pyData[:-1], mData[:-1], atol=1e-8, equal_nan=True))
                self.assertTrue(np.allclose(pyData, mData, atol=1e-8, equal_nan=True))

        # ----- Generic RSK tests -----
        for f in RSK_FILES:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                rsk.smooth(channels=rsk.channelNames[0])

    def test_despikes(self):

        # test1: action = nan
        # [RSK,spikepts] = RSKdespike(RSK,'action','nan','threshold',4,'windowLength',11,'channel','conductivity');
        channelName = Conductivity.longName
        mRSK = readMatlabChannelDataByName(
            readMatlabProfileDataWithNaN("RSKdespike_nan_corrected.json"), "Conductivity"
        )
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            spikepts = rsk.despike(action="nan", threshold=4, windowLength=11, channels=channelName)
            pyProfileIndices = rsk.getprofilesindices()
            for i in range(len(pyProfileIndices)):
                mData = mRSK[i]
                pyData = rsk.data[channelName][pyProfileIndices[i]]
                mask = ~(np.isnan(mData) | np.isnan(pyData) | np.ma.getmask(pyData))
                self.assertGreater(len(pyData[mask]), 1000)
                self.assertTrue(np.equal(mData[mask], pyData[mask]).all())

            # test2: action = replace
            # [RSK,~] = RSKdespike(RSK,'action','replace','threshold',4,'windowLength',11,'channel','conductivity');
        channelName = Conductivity.longName
        mRSK = readMatlabChannelDataByName(
            readMatlabProfileDataWithNaN("RSKdespike_replace_corrected.json"), "Conductivity"
        )
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            spikepts = rsk.despike(
                action="replace", threshold=4, windowLength=11, channels=channelName
            )
            pyProfileIndices = rsk.getprofilesindices()
            for i in range(len(pyProfileIndices)):
                mData = mRSK[i]
                pyData = rsk.data[channelName][pyProfileIndices[i]]
                self.assertTrue(np.allclose(mData, pyData, atol=1e-10, equal_nan=True))

            # test3: action = interp
            # [RSK,~] = RSKdespike(RSK,'action','interp','threshold',4,'windowLength',11,'channel','conductivity');
        channelName = Conductivity.longName
        mRSK = readMatlabChannelDataByName(
            readMatlabProfileDataWithNaN("RSKdespike_interp_corrected.json"), "Conductivity"
        )
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            spikepts = rsk.despike(
                action="interp", threshold=4, windowLength=11, channels=channelName
            )
            pyProfileIndices = rsk.getprofilesindices()
            for i in range(len(pyProfileIndices)):
                mData = mRSK[i]
                pyData = rsk.data[channelName][pyProfileIndices[i]]
                mask = ~(np.isnan(mData) | np.isnan(pyData) | np.ma.getmask(pyData))
                self.assertGreater(len(pyData[mask]), 1000)
                self.assertTrue(np.allclose(mData[mask], pyData[mask], atol=1e-10, equal_nan=True))

        # ----- Generic RSK tests -----
        for f in RSK_FILES:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                _ = rsk.despike(
                    channels=rsk.channelNames[0], action="interp", threshold=4, windowLength=11
                )

    def test_removeloops(self):
        # there's no channelIDs for derived channels in mRSK file, get errors when using getProfileData, so manually loop the channels
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivedepth()
            rsk.derivevelocity()
            pyIdx = rsk.removeloops(threshold=0.1)

            pyChannels = rsk.channelNames
            mChannels = [
                "Conductivity",
                "Temperature1",
                "Pressure",
                "Temperature2",
                "Dissolved O2",
                "Backscatter1",
                "Backscatter2",
                "Chlorophyll",
            ]
            pyProfileIndices = rsk.getprofilesindices()

            for chan in range(len(mChannels)):
                mRSK = readMatlabChannelDataByName(
                    readMatlabProfileDataWithNaN("RSKremoveloops_corrected.json"), mChannels[chan]
                )
                for i in range(len(pyProfileIndices)):
                    mData = mRSK[i]
                    pyData = rsk.data[pyChannels[chan]][pyProfileIndices[i]]
                    mask = ~(np.isnan(mData) | np.isnan(pyData) | np.ma.getmask(pyData))
                    self.assertGreater(len(pyData[mask]), 1000)
                    self.assertTrue(
                        np.allclose(mData[mask], pyData[mask], atol=1e-10, equal_nan=True)
                    )
                print("pass ", pyChannels[chan])

        # ----- Generic RSK tests -----
        for f in RSK_FILES_PROFILING:
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
                rsk.deriveseapressure()
                rsk.derivedepth()
                rsk.derivevelocity()
                _ = rsk.removeloops(threshold=0.1)


class TestCastTurningSample(unittest.TestCase):
    """Adjacent casts share their turning sample. When both casts are
    processed the later cast owns it; when only one is, that cast does. So
    with direction="down" (no adjacent casts selected) every sample of every
    downcast, including the last, must be processed."""

    def _downcasts(self, rsk):
        casts = [np.array(c) for c in rsk.getprofilesindices(direction="down")]
        self.assertGreater(len(casts), 2)
        return casts

    def test_despike_processes_last_sample_of_each_selected_cast(self):
        name = Temperature.longName
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            lasts = [int(c[-1]) for c in self._downcasts(rsk)]
            rsk.data[name][lasts] += 100.0

            # With a 3-sample window, mirror padding repeats the end sample,
            # so a spike on a cast's last sample is its own median and can't
            # be seen; 5 samples reach past it.
            spikes = rsk.despike(channels=name, direction="down", windowLength=5)

            self.assertTrue(set(lasts) <= set(int(i) for i in spikes[name]))
            self.assertTrue(np.all(np.isnan(rsk.data[name][lasts])))

    def test_correcthold_processes_last_sample_of_each_selected_cast(self):
        name = Temperature.longName
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts = self._downcasts(rsk)
            lasts = [int(c[-1]) for c in casts]
            for c in casts:
                rsk.data[name][c[-1]] = rsk.data[name][c[-2]]

            holds = rsk.correcthold(channels=name, direction="down")

            self.assertTrue(set(lasts) <= set(int(i) for i in holds[name]))
            self.assertTrue(np.all(np.isnan(rsk.data[name][lasts])))

    def test_correctTM_processes_last_sample_of_each_selected_cast(self):
        from pyrsktools._rsk.post_processors import _correctTM

        alpha, beta = 0.04, 0.1
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts = self._downcasts(rsk)
            temperature = rsk.data[Temperature.longName].copy()
            before = rsk.data[Conductivity.longName].copy()
            fs = round(1 / rsk.scheduleInfos[0].samplingperiod())
            a = 4 * fs / 2 * alpha / beta * 1 / (1 + 4 * fs / 2 / beta)
            b = 1 - 2 * a / alpha

            rsk.correctTM(alpha=alpha, beta=beta, direction="down")

            applied = rsk.data[Conductivity.longName] - before
            for k, c in enumerate(casts):
                with self.subTest(cast=k):
                    expected = _correctTM(temperature[c], rsk.data["timestamp"][c], a, b, 1.0)
                    self.assertNotEqual(expected[-1], 0.0)
                    np.testing.assert_allclose(applied[c], expected, rtol=1e-9, atol=1e-12)

    def test_correcthold_hold_on_turning_sample_is_corrected(self):
        # Only the earlier cast can see a hold on the turning sample (the later
        # cast starts with it), so with both casts processed that correction
        # must still be written and reported. The turning sample is the
        # earlier cast's last, so "interp" has nothing after it and gives NaN.
        name = Temperature.longName
        for action in ("nan", "interp"):
            with self.subTest(action=action), RSK(MATLAB_RSK.as_posix()) as rsk:
                rsk.readdata()
                casts = [np.array(c) for c in rsk.getprofilesindicessortedbycast(direction="both")]
                turning = [int(c[-1]) for k, c in enumerate(casts[:-1]) if casts[k + 1][0] == c[-1]]
                self.assertGreater(len(turning), 2)
                rsk.data[name][turning] = rsk.data[name][[t - 1 for t in turning]]

                holdpts = rsk.correcthold(channels=name, direction="both", action=action)

                self.assertTrue(set(turning) <= set(holdpts[name].tolist()))
                self.assertTrue(np.all(np.isnan(rsk.data[name][turning])))

    def test_alignchannel_processes_last_sample_of_each_selected_cast(self):
        name = Temperature.longName
        lag = 2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts = self._downcasts(rsk)
            original = rsk.data[name].copy()

            rsk.alignchannel(channel=name, lag=lag, direction="down")

            for k, c in enumerate(casts):
                with self.subTest(cast=k):
                    expected = utils.shiftarray(original[c], lag, "zeroorderhold")
                    np.testing.assert_array_equal(rsk.data[name][c], expected)

    def test_alignchannel_turning_sample_takes_later_cast_value(self):
        name = Temperature.longName
        lag = 2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts = [np.array(c) for c in rsk.getprofilesindicessortedbycast(direction="both")]
            original = rsk.data[name].copy()

            rsk.alignchannel(channel=name, lag=lag, direction="both")

            for k, c in enumerate(casts):
                expected = utils.shiftarray(original[c], lag, "zeroorderhold")
                nextStartsHere = k + 1 < len(casts) and casts[k + 1][0] == c[-1]
                owned = slice(0, -1) if nextStartsHere else slice(None)
                with self.subTest(cast=k):
                    np.testing.assert_array_equal(rsk.data[name][c][owned], expected[owned])

    def test_smooth_processes_last_sample_of_each_selected_cast(self):
        name = Temperature.longName
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts = self._downcasts(rsk)
            rsk.data[name][[int(c[-1]) for c in casts]] += 100.0
            original = rsk.data[name].copy()

            rsk.smooth(channels=name, filter="median", windowLength=5, direction="down")

            for k, c in enumerate(casts):
                with self.subTest(cast=k):
                    expected = utils.runmed(original[c], 5)
                    np.testing.assert_array_equal(rsk.data[name][c], expected)

    def test_correcttau_processes_last_sample_of_each_selected_cast(self):
        from pyrsktools._rsk.post_processors import _correcttau

        name = Temperature.longName
        tauResponse = 2
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            casts = self._downcasts(rsk)
            original = rsk.data[name].copy()
            dt = rsk.scheduleInfos[0].samplingperiod()
            r = np.exp(-dt / tauResponse)
            s = 0.0  # tauSmooth = 0

            rsk.correcttau(channel=name, tauResponse=tauResponse, direction="down")

            for k, c in enumerate(casts):
                with self.subTest(cast=k):
                    expected = _correcttau(original[c], rsk.data["timestamp"][c], r, s)
                    self.assertNotEqual(expected[-1], original[c][-1])
                    np.testing.assert_allclose(rsk.data[name][c], expected, rtol=1e-12)

    def test_empty_cast_is_skipped(self):
        # A cast whose time range holds no samples in the schedule arrives as
        # an empty index list; per-cast functions must pass over it.
        name = Temperature.longName
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            cast = rsk.getprofilesindicessortedbycast(profiles=1, direction="down")[0]
            with mock.patch.object(RSK, "getprofilesindicessortedbycast", return_value=[[], cast]):
                rsk.alignchannel(channel=name, lag=2, direction="down")
                rsk.alignchannel(channel=name, lag=0.5, lagunits="seconds", direction="down")
                rsk.correctTM(alpha=0.04, beta=0.1, direction="down")
                rsk.smooth(channels=name, windowLength=5, direction="down")
                rsk.correcttau(channel=name, tauResponse=2, direction="down")
                rsk.despike(channels=name, direction="down")
                rsk.correcthold(channels=name, direction="down")
                # union deletes rows, so it runs last
                rsk.alignchannel(channel=name, lag=2, shiftfill="union", direction="down")


class TestCorrectedO2Channels(unittest.TestCase):
    def test_corrected_channel_longnames_and_units(self):
        self.assertEqual(
            DissolvedO2ConcentrationCorrected.longName, "dissolved_o2_concentration_corrected"
        )
        self.assertEqual(DissolvedO2ConcentrationCorrected.units, "µmol/l")
        self.assertEqual(
            DissolvedO2SaturationCorrected.longName, "dissolved_o2_saturation_corrected"
        )
        self.assertEqual(DissolvedO2SaturationCorrected.units, "%")


class TestInairHelpers(unittest.TestCase):
    def test_comp2uncomp_zero_salinity_atm_pressure_is_identity(self):
        # At S=0 and P=Patm, Fcs=Fcp=1 => uncompensated == compensated.
        o2 = np.array([250.0, 251.0, 252.0])
        out = _utils.comp2uncomp(
            salinity=np.zeros(3),
            optode_temperature=np.full(3, 20.0),
            abs_pressure=np.full(3, 10.1325),
            o2comp=o2,
            patm=10.1325,
        )
        np.testing.assert_allclose(out, o2)

    def test_comp2uncomp_positive_salinity_increases_value(self):
        # Removing salinity compensation (Fcs<1 for S>0) divides => larger value.
        o2 = np.array([250.0])
        out = _utils.comp2uncomp(
            salinity=np.array([35.0]),
            optode_temperature=np.array([20.0]),
            abs_pressure=np.array([10.1325]),
            o2comp=o2,
            patm=10.1325,
        )
        self.assertGreater(float(out[0]), 250.0)

    def test_inair_conc_saturation_branch_ignores_salinity(self):
        # Saturation present => conc = sat/100 * solubility(Topt, 0); salinity unused.
        from pyrsktools.routines.inairO2calibration import _saturation_solubility

        sat = np.array([97.0, 98.0])
        topt = np.array([15.0, 15.0])
        out = _utils.inair_uncompensated_concentration(
            sat, None, topt, np.array([10.1, 10.1]), None, 10.1325
        )
        np.testing.assert_allclose(out, sat / 100.0 * _saturation_solubility(topt, 0.0))

    def test_inair_conc_uses_psal35_when_no_salinity(self):
        # Concentration path, no salinity => un-compensate assuming PSAL=35 (real work),
        # vs S=0 which is the identity.
        conc = np.array([250.0])
        topt = np.array([15.0])
        p = np.array([10.1325])
        out35 = _utils.inair_uncompensated_concentration(None, conc, topt, p, None, 10.1325)
        out0 = _utils.inair_uncompensated_concentration(
            None, conc, topt, p, np.array([0.0]), 10.1325
        )
        self.assertAlmostEqual(float(out0[0]), 250.0)  # S=0 => identity
        self.assertGreater(float(out35[0]), 250.0)  # PSAL=35 removes salinity comp

    def test_inair_conc_requires_an_o2_channel(self):
        with self.assertRaises(ValueError):
            _utils.inair_uncompensated_concentration(
                None, None, np.array([15.0]), np.array([10.1]), None, 10.1325
            )

    def test_find_windows_auto_takes_run_before_water(self):
        # idx 0..149 in air (S=0, 150 s at 1 Hz), 150.. in water (S=35). The air
        # run spans > 60 s, so the equilibration lead-in is genuinely dropped
        # (idx 0..59), the remainder is subsampled to >= MIN_SAMPLE_GAP_S (2 s)
        # spacing, and the last <=10 of the spaced points are kept. On 1 Hz data
        # that keeps every other sample, so the final point is 148 (149 is a
        # < 2 s near-duplicate dropped by the subsample).
        n = 200
        S = np.full(n, 35.0)
        S[:150] = 0.0
        t = np.arange(n, dtype=float)  # 1 Hz => seconds
        air, water = _utils.salinity_air_water_masks(S)
        windows = _utils.find_inair_windows_auto(air, water, t)
        self.assertEqual(len(windows), 1)
        win = windows[0]
        self.assertTrue(np.all(S[win] < _utils.S_AIR))
        self.assertEqual(win.size, _utils.MAX_AUTO_POINTS)  # 10 points kept
        self.assertGreaterEqual(win.size, _utils.MIN_POINTS)
        self.assertEqual(int(win[-1]), 148)  # last spaced point before the water entry at 150
        self.assertTrue(np.all(np.diff(t[win]) >= _utils.MIN_SAMPLE_GAP_S))  # >= 2 s apart
        self.assertGreaterEqual(float(t[win[0]] - t[0]), _utils.EQUILIBRATION_S)  # lead-in dropped

    def test_find_windows_auto_too_few_points_raises(self):
        n = 70
        S = np.full(n, 35.0)
        t = np.arange(n, dtype=float)
        S[:61] = 0.0  # air for 0..60 s; after 60 s drop only idx 60 (t>=60) remains -> <5
        S[61:] = 35.0
        air, water = _utils.salinity_air_water_masks(S)
        with self.assertRaises(ValueError):
            _utils.find_inair_windows_auto(air, water, t)

    def test_find_windows_auto_treats_nan_salinity_as_air(self):
        # In air, conductivity ~ 0 so TEOS-10 salinity is NaN, not < 1. NaN must
        # count as in-air or the in-air window is missed entirely.
        n = 200
        S = np.full(n, 35.0)
        S[:150] = np.nan  # in air: salinity undefined
        t = np.arange(n, dtype=float)
        air, water = _utils.salinity_air_water_masks(S)
        windows = _utils.find_inair_windows_auto(air, water, t)
        self.assertEqual(len(windows), 1)
        self.assertEqual(int(windows[0][-1]), 148)  # 1 Hz subsampled to 2 s: last spaced point
        self.assertEqual(windows[0].size, _utils.MAX_AUTO_POINTS)

    def test_find_windows_user_takes_5_from_timestamp(self):
        # User path: MIN_POINTS samples starting at the timestamp, subsampled to
        # >= MIN_SAMPLE_GAP_S (2 s). On 1 Hz data that is every other sample, so
        # the first 5 spaced points from t=100 are 100, 102, 104, 106, 108.
        n = 200
        t = np.arange(n, dtype=float)
        windows = _utils.find_inair_windows_user(t, np.array([100.0]))
        self.assertEqual(len(windows), 1)
        np.testing.assert_array_equal(windows[0], np.array([100, 102, 104, 106, 108]))
        self.assertTrue(np.all(np.diff(t[windows[0]]) >= _utils.MIN_SAMPLE_GAP_S))

    def test_find_windows_user_validates_salinity_is_zero(self):
        # With a salinity mask, a window whose points are not in-air is rejected.
        n = 200
        S = np.full(n, 35.0)  # all in water
        t = np.arange(n, dtype=float)
        air, _ = _utils.salinity_air_water_masks(S)
        with self.assertRaises(ValueError):
            _utils.find_inair_windows_user(t, np.array([100.0]), air=air)

    def test_find_windows_user_no_salinity_skips_validation(self):
        # Without a salinity mask, the 5 samples are taken on trust (no validation).
        n = 200
        t = np.arange(n, dtype=float)
        windows = _utils.find_inair_windows_user(t, np.array([100.0]), air=None)
        self.assertEqual(windows[0].size, _utils.MIN_POINTS)

    def test_find_windows_user_too_few_samples_raises(self):
        n = 103
        t = np.arange(n, dtype=float)
        with self.assertRaises(ValueError):
            _utils.find_inair_windows_user(t, np.array([100.0]))  # only 3 samples remain

    def test_fit_gain_single_window_is_constant(self):
        model = _utils.fit_gain(np.array([1.05]), np.array([100.0]))
        self.assertEqual(model[0], "constant")
        self.assertAlmostEqual(model[1], 1.05)

    def test_fit_gain_two_windows_is_linear(self):
        # RSKTOOLS-482: two windows define the drift line through them (the
        # significance/R^2 gates need >= 3 points, so they're skipped here).
        # The model also carries the window time range [t_lo, t_hi] so that
        # apply_gain can clamp (hold the endpoint gain outside the windows)
        # rather than extrapolate the line across the whole record.
        model = _utils.fit_gain(np.array([1.0, 1.2]), np.array([0.0, 100.0]))
        self.assertEqual(model[0], "linear")
        slope, intercept, t_lo, t_hi = model[1]
        self.assertAlmostEqual(slope, 0.002, places=8)  # (1.2-1.0)/(100-0)
        self.assertAlmostEqual(intercept, 1.0, places=8)
        self.assertAlmostEqual(t_lo, 0.0)
        self.assertAlmostEqual(t_hi, 100.0)

    def test_fit_gain_two_windows_same_time_falls_back_to_mean(self):
        # Degenerate: two windows at the same time have no slope -> mean.
        model = _utils.fit_gain(np.array([1.0, 1.2]), np.array([100.0, 100.0]))
        self.assertEqual(model[0], "constant")
        self.assertAlmostEqual(model[1], 1.1)

    def test_fit_gain_three_identical_times_falls_back_to_mean(self):
        # Degenerate: >= 3 windows all at the same time. polyfit(..., cov=True)
        # would raise on the zero-residual covariance; guard -> mean gain.
        model = _utils.fit_gain(
            np.array([1.0, 1.1, 1.2]), np.array([100.0, 100.0, 100.0])
        )
        self.assertEqual(model[0], "constant")
        self.assertAlmostEqual(model[1], 1.1)

    def test_fit_gain_clean_linear_drift_accepted(self):
        t = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
        g = 1.0 + 1e-4 * t  # perfectly linear, strong slope
        model = _utils.fit_gain(g, t)
        self.assertEqual(model[0], "linear")
        slope, intercept, t_lo, t_hi = model[1]
        self.assertAlmostEqual(slope, 1e-4, places=8)
        self.assertAlmostEqual(intercept, 1.0, places=6)
        self.assertAlmostEqual(t_lo, 0.0)
        self.assertAlmostEqual(t_hi, 400.0)

    def test_fit_gain_noisy_falls_back_to_mean(self):
        t = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
        g = np.array([1.0, 1.3, 0.9, 1.4, 1.05])  # no real trend
        model = _utils.fit_gain(g, t)
        self.assertEqual(model[0], "constant")

    def test_apply_gain_constant_and_linear(self):
        value = np.array([100.0, 200.0])
        t = np.array([0.0, 100.0])
        np.testing.assert_allclose(_utils.apply_gain(("constant", 1.1), value, t), 1.1 * value)
        # Within the fitted window range [0, 100] the line applies unchanged.
        np.testing.assert_allclose(
            _utils.apply_gain(("linear", (1e-3, 1.0, 0.0, 100.0)), value, t),
            (1.0 + 1e-3 * t) * value,
        )

    def test_apply_gain_linear_clamps_outside_window_range(self):
        # RSKTOOLS-482: the drift line is held constant at its endpoint values
        # outside [t_lo, t_hi] instead of extrapolating across the full record.
        value = np.ones(5)
        t = np.array([-100.0, 0.0, 50.0, 100.0, 1000.0])
        model = ("linear", (1e-3, 1.0, 0.0, 100.0))
        got = _utils.apply_gain(model, value, t)
        # t < 0 -> gain(0) = 1.0 ; t > 100 -> gain(100) = 1.1 ; interior linear.
        expected = np.array([1.0, 1.0, 1.05, 1.1, 1.1])
        np.testing.assert_allclose(got, expected)


class TestInairO2CalibrationWrapper(unittest.TestCase):
    # This EcoCTD fixture begins with > 1 min in air (conductivity ~ 0, so the
    # derived salinity there is NaN, which the detector treats as in-air) before
    # the first water entry, so auto-detection finds a valid in-air window.

    def test_adds_corrected_channels_and_logs(self):
        with RSK(INAIR_ODO_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()
            rsk.inairO2calibration(humidity=80.0, patm=10.1325)  # auto-detect window
            names = rsk.data.dtype.names
            self.assertIn("dissolved_o2_concentration_corrected", names)
            self.assertIn("dissolved_o2_saturation_corrected", names)
            corr = rsk.data["dissolved_o2_saturation_corrected"].astype(float)
            raw = rsk.data["dissolved_o2_saturation"].astype(float)
            # The corrected channel is a finite, positive rescaling of the raw one.
            finite = np.isfinite(corr) & np.isfinite(raw) & (raw != 0)
            self.assertTrue(finite.any())
            ratio = corr[finite] / raw[finite]
            self.assertTrue(np.all(ratio > 0))
            self.assertTrue(np.allclose(ratio, ratio[0]))  # constant gain (single window)
            self.assertAlmostEqual(float(ratio[0]), 1.0, delta=0.5)  # gain near unity in air
            self.assertTrue(any("inairO2calibration" in e for e in rsk.logs.values()))

    def test_missing_salinity_raises(self):
        with RSK(INAIR_ODO_RSK.as_posix()) as rsk:
            rsk.readdata()  # no derivesalinity
            with self.assertRaises(ValueError):
                rsk.inairO2calibration(humidity=80.0, patm=10.1325)

    def test_patm_list_longer_than_windows_raises(self):
        with RSK(INAIR_ODO_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()
            with self.assertRaises(ValueError):
                # auto-detect finds 1 window but two patm values are given -> error
                rsk.inairO2calibration(humidity=80.0, patm=[10.1, 10.2])


if __name__ == "__main__":
    unittest.main()
