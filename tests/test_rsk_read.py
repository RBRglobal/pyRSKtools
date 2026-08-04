#!/usr/bin/env python3
"""
Tests for pyRSKtools RSK read methods.
"""
# Standard/external imports
import unittest
import numpy as np

# Module imports
from pyrsktools import RSK, utils
from pyrsktools.datatypes import *
from pyrsktools.channels import *
from pyrsktools.utils import semver2int
from common import RSK_FILES, GOLDEN_RSK, GOLDEN_RSK_TYPE, GOLDEN_RSK_VERSION
from common import CSV_FILES, GOLDEN_CSV, RSK_FILES_VERSION
from common import MATLAB_RSK, APT_CERVELLO_RSK, RSK_FILES_PROFILING
from common import readMatlabFile, Timer, getProfileData

GOLDEN_RSK_CHANNEL_INFO = [
    ("conductivity", "mS/cm"),
    ("temperature", "°C"),
    ("pressure", "dbar"),
    ("sea_pressure", "dbar"),
    ("depth", "m"),
    ("salinity", "PSU"),
    ("speed_of_sound", "m/s"),
    ("specific_conductivity", "µS/cm"),
    ("tidal_slope", "m/hour"),
    ("significant_wave_height", "m"),
    ("significant_wave_period", "s"),
    ("one_tenth_wave_height", "m"),
    ("one_tenth_wave_period", "s"),
    ("maximum_wave_height", "m"),
    ("maximum_wave_period", "s"),
    ("average_wave_height", "m"),
    ("average_wave_period", "s"),
    ("wave_energy", "J/m²"),
]


class TestRead(unittest.TestCase):
    def test_open(self):
        # ----- Golden RSK tests -----
        self.assertTrue(GOLDEN_RSK.is_file())
        rsk = RSK(GOLDEN_RSK.as_posix())
        self.assertEqual(rsk.filename, GOLDEN_RSK.as_posix())
        self.assertEqual(rsk._db, None)
        # Open RSK
        rsk.open()
        # Db info
        self.assertEqual(rsk._reader.TYPE, GOLDEN_RSK_TYPE)
        self.assertEqual(rsk._reader.version, utils.semver2int(GOLDEN_RSK_VERSION))
        # Instrument
        self.assertEqual(rsk.instrument.serialID, 204571)
        self.assertEqual(rsk.instrument.model, "RBRconcerto³")
        self.assertEqual(rsk.instrument.firmwareVersion, "1.116")
        self.assertEqual(rsk.instrument.firmwareType, 104)
        # Part number doesn't exist for 2.0.0
        self.assertEqual(rsk.instrument.partNumber, None)
        # Deployment
        self.assertIsNotNone(rsk.deployment.deploymentID)
        self.assertIsNotNone(rsk.deployment.instrumentID)
        self.assertEqual(rsk.deployment.timeOfDownload, utils.rsktime2datetime(1603763961894))
        # Channels
        self.assertEqual(len(rsk.channels), 18)
        for i, channel in enumerate(rsk.channels):
            longName, units = GOLDEN_RSK_CHANNEL_INFO[i]
            self.assertEqual(channel.longName, longName)
            self.assertEqual(channel.units, units)
        # Epoch
        self.assertIsNotNone(rsk.epoch.deploymentID)
        self.assertEqual(rsk.epoch.startTime, utils.rsktime2datetime(946684800000))
        self.assertEqual(rsk.epoch.endTime, utils.rsktime2datetime(4102358400000))
        # Schedule
        self.assertEqual(rsk.schedule.scheduleID, 1)
        self.assertIsNotNone(rsk.schedule.instrumentID)
        self.assertEqual(rsk.schedule.mode, "wave")
        self.assertEqual(rsk.schedule.gate, "twist activation")
        # Calibrations
        self.assertEqual(len(rsk.calibrations), 1)
        self.assertEqual(rsk.calibrations[0].calibrationID, 1)
        self.assertEqual(rsk.calibrations[0].channelOrder, 9)
        self.assertIsNotNone(rsk.calibrations[0].instrumentID)
        self.assertEqual(rsk.calibrations[0].type, "factory")
        self.assertEqual(rsk.calibrations[0].equation, "deri_tideslope")
        self.assertEqual(len(rsk.calibrations[0].c), 9)
        self.assertEqual(len(rsk.calibrations[0].x), 11)
        self.assertEqual(len(rsk.calibrations[0].n), 4)

        rsk.close()
        self.assertEqual(rsk._db, None)

        # ----- Generic RSK tests -----
        for f in RSK_FILES:
            with RSK(f.as_posix()) as rsk:
                # DbInfo
                self.assertIsNotNone(rsk.dbInfo)
                # Instrument
                self.assertIsNotNone(rsk.instrument)
                if semver2int(rsk.dbInfo.version) >= semver2int("2.10.0"):
                    self.assertIsNotNone(rsk.instrument.partNumber)

                # Deployment
                if semver2int(rsk.dbInfo.version) < semver2int(
                    "3.0.0"
                ):  # Deployment table is discarded in new schema (v3.0.0 and later)
                    self.assertIsNotNone(rsk.deployment)
                    self.assertIsNotNone(rsk.deployment.deploymentID)
                    self.assertIsNotNone(rsk.deployment.instrumentID)
                    self.assertIsInstance(rsk.deployment.timeOfDownload, np.datetime64)
                    if rsk.dbInfo.type == "full":
                        if semver2int(rsk.dbInfo.version) >= semver2int("2.16.0"):
                            self.assertIsNotNone(rsk.deployment.dataStorage)
                            self.assertIsNotNone(rsk.deployment.loggerInitialStatus)

                # Channels
                self.assertIsNotNone(rsk.channels)
                self.assertTrue(rsk.channels != [])
                # Epoch
                self.assertIsNotNone(rsk.epoch)
                # Epoch table is discarded in new schema (v3.0.0 and later). startTime and endTime exist in dataset table.
                if semver2int(rsk.dbInfo.version) < 3000000:
                    self.assertIsNotNone(rsk.epoch.deploymentID)
                self.assertIsInstance(rsk.epoch.startTime, np.datetime64)
                self.assertIsInstance(rsk.epoch.endTime, np.datetime64)
                # Schedule
                self.assertIsNotNone(rsk.schedule)
                self.assertEqual(rsk.schedule.scheduleID, 1)
                self.assertIsNotNone(rsk.schedule.instrumentID)
                # Calibrations
                self.assertIsNotNone(rsk.calibrations)
                if rsk.dbInfo.type == "EPdesktop":
                    if semver2int(rsk.dbInfo.version) >= semver2int("2.10.0"):
                        self.assertIsNotNone(rsk.calibrations[0].c)
                # InstrumentChannels
                self.assertTrue(
                    not any(item.channelStatus == 12 for item in rsk.instrumentChannels)
                )

        # ----- RSK version tests -----
        for f in RSK_FILES_VERSION:
            with RSK(f.as_posix()) as rsk:
                # DbInfo
                self.assertIsNotNone(rsk.dbInfo)
                # Instrument
                self.assertIsNotNone(rsk.instrument)
                if semver2int(rsk.dbInfo.version) >= semver2int("2.10.0"):
                    self.assertIsNotNone(rsk.instrument.partNumber)

                # Deployment
                self.assertIsNotNone(rsk.deployment)
                self.assertIsNotNone(rsk.deployment.deploymentID)
                self.assertIsNotNone(rsk.deployment.instrumentID)
                self.assertIsInstance(rsk.deployment.timeOfDownload, np.datetime64)
                if rsk.dbInfo.type == "full":
                    if semver2int(rsk.dbInfo.version) >= semver2int("2.16.0"):
                        self.assertIsNotNone(rsk.deployment.dataStorage)
                        self.assertIsNotNone(rsk.deployment.loggerInitialStatus)

                # Channels
                self.assertIsNotNone(rsk.channels)
                self.assertTrue(rsk.channels != [])
                # Epoch
                self.assertIsNotNone(rsk.epoch)
                self.assertIsNotNone(rsk.epoch.deploymentID)
                self.assertIsInstance(rsk.epoch.startTime, np.datetime64)
                self.assertIsInstance(rsk.epoch.endTime, np.datetime64)
                # Schedule
                self.assertIsNotNone(rsk.schedule)
                self.assertEqual(rsk.schedule.scheduleID, 1)
                self.assertIsNotNone(rsk.schedule.instrumentID)
                # Calibrations
                self.assertIsNotNone(rsk.calibrations)
                if rsk.dbInfo.type == "EPdesktop":
                    if semver2int(rsk.dbInfo.version) >= semver2int("2.10.0"):
                        self.assertIsNotNone(rsk.calibrations[0].c)

    def test_readdata(self):
        # ----- Golden RSK tests -----
        columnNames = tuple(
            ["timestamp"] + [channelName for channelName, _ in GOLDEN_RSK_CHANNEL_INFO]
        )
        data0_known = np.array(
            (
                np.datetime64(1601661600000, "ms"),
                -0.000404497346607968,
                15.4990234375,
                10.1325635910034,
                6.38961791992187e-05,
                6.33751260465942e-05,
                0.0,
                1467.67993164063,
                -0.494174540042877,
                np.nan,
                0.0,
                0.520258064516129,
                0.000782294405515432,
                0.8225,
                0.0010668166893748,
                3.654,
                0.00042476968846357,
                0.324770053475936,
                0.000576556426802489,
            )
        )

        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            rsk.readdata()
            data0_loaded = np.array(rsk.data[0].tolist())
            self.assertGreater(len(rsk.data), 0)
            self.assertEqual(rsk.data.dtype.names, columnNames)
            self.assertEqual(data0_loaded.size, len(columnNames))

            self.assertTrue(
                np.allclose(
                    data0_loaded[1:].astype(np.double),
                    data0_known[1:].astype(np.double),
                    equal_nan=True,
                )
            )

        # ----- Generic RSK tests -----
        for f in RSK_FILES:
            with RSK(f.as_posix()) as rsk:
                self.assertIsInstance(rsk.data, np.ndarray)
                self.assertEqual(len(rsk.data), 0)
                rsk.readdata()
                self.assertIsInstance(rsk.data, np.ndarray)
                self.assertIsInstance(rsk.data["timestamp"][0], np.datetime64)
                self.assertIsInstance(rsk.data[0][1], np.double)
                self.assertGreater(len(rsk.data.dtype.names), 0)
                self.assertGreater(len(rsk.data), 0)

        # ----- RSK version tests -----
        for f in RSK_FILES_VERSION:
            with RSK(f.as_posix()) as rsk:
                self.assertIsInstance(rsk.data, np.ndarray)
                self.assertEqual(len(rsk.data), 0)
                rsk.readdata()
                self.assertIsInstance(rsk.data, np.ndarray)
                self.assertIsInstance(rsk.data["timestamp"][0], np.datetime64)
                self.assertIsInstance(rsk.data[0][1], np.double)
                self.assertGreater(len(rsk.data.dtype.names), 0)
                self.assertGreater(len(rsk.data), 0)

        # ----- CERVELLO RSK tests -----
        with RSK(APT_CERVELLO_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertEqual(len(rsk.diagnosticsChannels), 4)
            self.assertEqual(len(rsk.diagnosticsData), 51)
        # TODO: more comparison to be done in RSKderiveAPT

    def test_readdata_falls_back_when_epoch_missing(self):
        # RSKTOOLS-476: a file with no deployment/epoch metadata (e.g. a barometer
        # reference export) yields an all-NaT epoch. readdata() used to silently
        # return 0 samples because it filtered "timestamp BETWEEN NaT AND NaT". It
        # must instead fall back to a wide window (with a UserWarning) and still read
        # the data. EPd_baro_3.2.0_no_deployment.rsk is a real such file (a Mensor
        # reference-barometer export: v3.2.0 EPdesktop, no deployment/epoch rows).
        from pathlib import Path

        fixture = (
            Path(__file__).parent.resolve()
            / "rsks"
            / "rsktools"
            / "EPd_baro_3.2.0_no_deployment.rsk"
        )
        if not fixture.is_file():
            self.skipTest(f"fixture not present: {fixture.name}")

        with RSK(fixture.as_posix()) as rsk:
            with self.assertWarns(UserWarning):
                rsk.readdata()
            self.assertGreater(len(rsk.data), 0)

    def test_getdataseriesindices_full_series_when_epoch_missing(self):
        # RSKTOOLS-482: getdataseriesindices must return the whole series (not an
        # empty index list) for a no-deployment/NaT-epoch file, so downstream
        # callers that index indices[-1] (smooth/despike) don't crash. Same
        # empty-epoch fallback family as readdata (RSKTOOLS-476).
        from pathlib import Path

        fixture = (
            Path(__file__).parent.resolve()
            / "rsks"
            / "rsktools"
            / "EPd_baro_3.2.0_no_deployment.rsk"
        )
        if not fixture.is_file():
            self.skipTest(f"fixture not present: {fixture.name}")

        with RSK(fixture.as_posix()) as rsk:
            rsk.readdata()
            self.assertGreater(rsk.data.size, 0)
            indices = rsk.getdataseriesindices()
            self.assertEqual(len(indices), 1)
            self.assertEqual(len(indices[0]), rsk.data.size)
            # smooth() must not raise IndexError on a no-deployment file.
            rsk.smooth(channels=rsk.channelNames[0])

    def test_computeprofiles_oddcast_unique_regionids(self):
        # Regression: a deployment ending mid-cast (unequal up/down counts) must not
        # produce duplicate region.regionID. The trailing single-cast block used a
        # stale id formula (n*3-2) that collided with the last full profile's ids,
        # crashing RSK2RSK export with a UNIQUE-constraint error.
        import os
        from pathlib import Path
        from random import randint

        oddcast = (
            Path(__file__).parent.resolve()
            / "rsks"
            / "rsktools"
            / "ful_cont_2.18.2_upcastFirst_oddCast_profiling.rsk"
        )
        with RSK(oddcast.as_posix()) as rsk:
            rsk.readdata()
            rsk.computeprofiles()
            ids = [r.regionID for r in rsk.regions]
            self.assertEqual(len(ids), len(set(ids)), f"duplicate region.regionID: {ids}")
            # the duplicate previously crashed this export with a UNIQUE-constraint error
            name = rsk.RSK2RSK(outputDir="/tmp", suffix=f"oddcast_{randint(0, 10 ** 6)}")
            self.assertTrue(os.path.isfile(f"/tmp/{name}"))

    def test_computeprofiles(self):
        # ----- Golden RSK tests -----
        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            self.assertEqual(len(rsk.regions), 49)
            self.assertEqual(len(rsk.getregionsbytypes([RegionComment])), 1)
            self.assertEqual(len(rsk.getregionsbytypes([RegionGeoData])), 1)
            self.assertEqual(len(rsk.getregionsbytypes([RegionCal])), 1)
            self.assertEqual(len(rsk.getregionsbytypes([RegionExclude])), 1)

            prepopulatedProfileRegions = rsk.getregionsbytypes([RegionProfile, RegionCast])
            self.assertEqual(len(prepopulatedProfileRegions), 45)

            rsk.readdata()
            rsk.computeprofiles()
            self.assertEqual(len(rsk.regions), 49)

            # print("Number of prepopulated regions:", len(prepopulatedProfileRegions))
            # print("Number of detected regions:", len(rsk.regions))
            # TODO: See if you can get Qi to use matlabs rsktools findprofiles, so I can compare
            for i in range(min(len(rsk.regions), len(prepopulatedProfileRegions))):
                pass
                # if rsk.regions[i] != prepopulatedProfileRegions[i]:
                #     print("X ", end="")

                # print(
                #     type(rsk.regions[i]).__name__,
                #     rsk.regions[i].tstamp1.astype("uint64"),
                #     rsk.regions[i].tstamp2.astype("uint64"),
                #     type(prepopulatedProfileRegions[i]).__name__,
                #     prepopulatedProfileRegions[i].tstamp1.astype("uint64"),
                #     prepopulatedProfileRegions[i].tstamp2.astype("uint64"),
                # )
                # print(
                #     type(rsk.regions[i]),
                #     rsk.regions[i].tstamp1.astype("uint64"),
                #     rsk.regions[i].tstamp2.astype("uint64"),
                # )
                # print(
                #     type(prepopulatedProfileRegions[i]),
                #     prepopulatedProfileRegions[i].tstamp1.astype("uint64"),
                #     prepopulatedProfileRegions[i].tstamp2.astype("uint64"),
                # )

            # TODO: read profiles again but with a bunch of different combinations of
            #  pressureThreshold and conductivityThreshold, assert what we expect

        # ----- Generic RSK tests -----
        for f in RSK_FILES:
            with RSK(f.as_posix()) as rsk:
                pass  # TODO

    def test_getprofilesindices(self):
        # ----- Matlab RSK tests -----
        mRSK = readMatlabFile("RSKreadprofiles_corrected.json")
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()

            for pyProfileData, mProfileData in getProfileData(rsk, mRSK):
                self.assertTrue(np.equal(pyProfileData, mProfileData).all())

        # ----- Golden RSK tests -----
        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            self.assertEqual(len(rsk.regions), 49)
            rsk.readdata()

            # There are 15 profiles in the golden RSK dataset
            both = rsk.getprofilesindices()
            up = rsk.getprofilesindices(direction="up")
            down = rsk.getprofilesindices(direction="down")
            self.assertEqual(len(both), 15)
            self.assertEqual(len(up), 15)
            self.assertEqual(len(down), 15)
            self.assertEqual(len(rsk.getprofilesindices(profiles=0)), 1)
            self.assertEqual(len(rsk.getprofilesindices(profiles=[0, 1, 6])), 3)
            # Index starts at 0, 15 is out of range. Expect an error to be raised
            with self.assertRaises(ValueError):
                rsk.getprofilesindices(profiles=15)

            # Ya, ya...inefficient
            # profiles = rsk.getprofilesorerror() #TODO: this line was from the feature branch created by Yusef, need to review
            # if the next 9 lines can be replaced by this one line.
            rP = [region for region in rsk.regions if type(region) in [RegionCast, RegionProfile]]
            profiles: List[Tuple[RegionCast, RegionCast, RegionProfile]] = [
                rP[i : i + 3]
                for i in range(0, len(rP), 3)
                if isinstance(rP[i], RegionCast)
                and isinstance(rP[i + 1], RegionCast)
                and isinstance(rP[i + 2], RegionProfile)
            ]
            self.assertEqual(len(profiles), len(both))
            if len(profiles) > 0:
                if profiles[0][0].isdowncast():
                    downIndex, upIndex = 0, 1
                else:
                    upIndex, downIndex = 0, 1

            # Go through each profile index list and check that the
            # first and last index actually match the profile start and end times.
            for i in range(len(both)):
                self.assertEqual(rsk.data["timestamp"][both[i][0]], profiles[i][2].tstamp1)
                self.assertEqual(rsk.data["timestamp"][both[i][-1]], profiles[i][2].tstamp2)
                self.assertEqual(rsk.data["timestamp"][up[i][0]], profiles[i][upIndex].tstamp1)
                self.assertEqual(rsk.data["timestamp"][up[i][-1]], profiles[i][upIndex].tstamp2)
                self.assertEqual(rsk.data["timestamp"][down[i][0]], profiles[i][downIndex].tstamp1)
                self.assertEqual(rsk.data["timestamp"][down[i][-1]], profiles[i][downIndex].tstamp2)

        # ----- Generic RSK tests -----
        for f in RSK_FILES_PROFILING:
            print(f)
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()

                # If no pressure, we can't proceed, so expect an error then move on
                if not rsk.channelexists(Pressure):
                    with self.assertRaises(ValueError):
                        rsk.computeprofiles()
                    continue

                prepopulatedProfiles = [
                    region for region in rsk.regions if isinstance(region, RegionProfile)
                ]
                if prepopulatedProfiles:
                    self.assertEqual(len(rsk.getprofilesindices()), len(prepopulatedProfiles))

                # Test cast directions
                Idx_upcast = rsk.getprofilesindices(direction="up")
                for idx in Idx_upcast:
                    p_upcast = rsk.data["pressure"][idx]
                    self.assertTrue(p_upcast[0] > p_upcast[-1])
                Idx_downcast = rsk.getprofilesindices(direction="down")
                for idx in Idx_downcast:
                    p_downcast = rsk.data["pressure"][idx]
                    self.assertTrue(p_downcast[0] < p_downcast[-1])
                Idx_bothcast = rsk.getprofilesindices(
                    direction="both"
                )  # just ensure idx ordered by time
                for idx in Idx_bothcast:
                    self.assertTrue(rsk.data["timestamp"][idx[0]] < rsk.data["timestamp"][idx[-1]])

                rsk.computeprofiles()
                if rsk.regions:
                    nonProfileRegions = [
                        r for r in rsk.regions if type(r) not in [RegionCast, RegionProfile]
                    ]
                    # deal with the odd cast scenario
                    regionsN = (
                        (len(rsk.regions) - len(nonProfileRegions)) / 3
                        if (len(rsk.regions) - len(nonProfileRegions)) % 3 == 0
                        else (1 + len(rsk.regions) - len(nonProfileRegions)) / 3
                    )

                    self.assertEqual(
                        len(rsk.getprofilesindices()),
                        regionsN,
                    )

    def test_getprofilesindices_oddcast_direction_error(self):
        # Selecting ONLY the lone (odd trailing) cast with the cast direction
        # it does NOT have used to dereference a None cast partner and crash
        # with:
        #     AttributeError: 'NoneType' object has no attribute 'isdowncast'
        # It must instead raise a clear ValueError telling the user what to
        # change, while the direction the lone cast DOES have keeps working.
        from pathlib import Path

        oddcast = (
            Path(__file__).parent.resolve()
            / "rsks"
            / "rsktools"
            / "ful_cont_2.18.2_upcastFirst_oddCast_profiling.rsk"
        )
        with RSK(oddcast.as_posix()) as rsk:
            rsk.readdata()

            profileRegions = rsk.getprofilesorerror()
            lastProfile = len(profileRegions) - 1
            # The last profile is the odd trailing cast: exactly one of its
            # (downcast, upcast) slots is present, the other is None.
            downRegion, upRegion, _ = profileRegions[-1]
            self.assertTrue((downRegion is None) != (upRegion is None))
            present = "up" if downRegion is None else "down"
            missing = "down" if downRegion is None else "up"

            # The missing direction must now raise a clear ValueError (not
            # AttributeError), and the message must name the requested direction
            # and point at the "both" alternative.
            with self.assertRaises(ValueError) as cm:
                rsk.getprofilesindices(profiles=[lastProfile], direction=missing)
            msg = str(cm.exception)
            self.assertIn(missing, msg)
            self.assertIn("both", msg)

            # Mirror case: the direction the lone cast DOES have keeps returning
            # a single cast's indices.
            idx = rsk.getprofilesindices(profiles=[lastProfile], direction=present)
            self.assertEqual(len(idx), 1)
            self.assertGreater(len(idx[0]), 0)

            # "both" always includes the lone cast (regression guard).
            both = rsk.getprofilesindices(profiles=[lastProfile], direction="both")
            self.assertEqual(len(both), 1)
            self.assertGreater(len(both[0]), 0)

            # Bulk selections (e.g. all profiles) must be untouched: the lone
            # cast is silently skipped for the missing direction, and the valid
            # profiles still come back.
            allMissing = rsk.getprofilesindices(direction=missing)
            allPresent = rsk.getprofilesindices(direction=present)
            self.assertEqual(len(allMissing), lastProfile)  # lone cast skipped
            self.assertEqual(len(allPresent), lastProfile + 1)  # lone cast kept

    def test_getprofilesindicessortedbycast_oddcast_both_degrades(self):
        # The composite direction="both" path of getprofilesindicessortedbycast
        # re-queries "up" and "down" separately. For a selection that reduced
        # to the lone (odd trailing) cast, the sub-query for the missing
        # direction raises the missing-direction ValueError, which used to
        # propagate with the circular advice "...or use
        # direction='both'" even though the caller already asked for "both".
        # getprofilesindices(profiles=[N], "both") handles the lone cast fine;
        # sortedbycast must too, and alignchannel(direction="both") (which goes
        # through sortedbycast) must complete instead of crashing.
        from pathlib import Path

        oddcast = (
            Path(__file__).parent.resolve()
            / "rsks"
            / "rsktools"
            / "ful_cont_2.18.2_upcastFirst_oddCast_profiling.rsk"
        )
        with RSK(oddcast.as_posix()) as rsk:
            rsk.readdata()

            profileRegions = rsk.getprofilesorerror()
            lastProfile = len(profileRegions) - 1

            # getprofilesindices already returns the lone cast for "both".
            direct = rsk.getprofilesindices(profiles=[lastProfile], direction="both")
            self.assertEqual(len(direct), 1)

            # sortedbycast must degrade gracefully and return that same lone
            # cast rather than propagating the missing-direction ValueError.
            sorted_both = rsk.getprofilesindicessortedbycast(
                profiles=[lastProfile], direction="both"
            )
            self.assertEqual(len(sorted_both), 1)
            self.assertEqual(sorted_both[0], direct[0])

            # alignchannel(direction="both") on the lone cast (its real-world
            # trigger) must now complete without raising.
            rsk.alignchannel(
                channel=rsk.channelNames[1],
                lag=1,
                profiles=[lastProfile],
                direction="both",
            )

    def test_readprocesseddata(self):
        # ----- Golden RSK tests -----
        # Only first 8 channels are contained in burstData
        columnNames = tuple(
            ["timestamp"] + [channelName for channelName, _ in GOLDEN_RSK_CHANNEL_INFO[:8]]
        )
        data0_known = np.array(
            (
                np.datetime64(1601661600000, "ms"),
                -0.000404497346607968,
                15.4990234375,
                10.1325635910034,
                6.38961791992187e-05,
                6.33751260465942e-05,
                0.0,
                1467.67993164063,
                -0.494174540042877,
            )
        )

        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            # Golden RSK has 3.5 million rows, let's just read 50_000
            rsk.readprocesseddata(t2=np.datetime64(1601690452938, "ms"))
            data0_loaded = np.array(rsk.processedData[0].tolist())
            self.assertGreater(rsk.processedData.size, 0)
            self.assertEqual(rsk.processedData.size, 50000)
            self.assertEqual(rsk.processedData.dtype.names, columnNames)
            self.assertEqual(data0_loaded.size, len(columnNames))

            self.assertTrue(
                np.allclose(
                    data0_loaded[1:].astype(np.double),
                    data0_known[1:].astype(np.double),
                    equal_nan=True,
                )
            )

        # ----- Generic RSK tests -----
        for f in RSK_FILES:
            with RSK(f.as_posix()) as rsk:
                self.assertIsInstance(rsk.processedData, np.ndarray)
                self.assertEqual(rsk.processedData.size, 0)
                if f == GOLDEN_RSK:
                    # Golden RSK is big.
                    rsk.readprocesseddata(t2=np.datetime64(1601690452938, "ms"))
                else:
                    # Let's hope the other test RSKs aren't as big =).
                    rsk.readprocesseddata()
                self.assertIsInstance(rsk.processedData, np.ndarray)
                self.assertGreater(len(rsk.processedData.dtype.names), 0)
                if len(rsk.processedData) > 0:
                    self.assertIsInstance(rsk.processedData["timestamp"][0], np.datetime64)
                    self.assertIsInstance(rsk.processedData[0][1], np.double)

    def test_csv2rsk(self):
        # ----- Golden CSV tests -----
        rsk = RSK.csv2rsk(GOLDEN_CSV.as_posix())
        self.assertEqual(len(rsk.channels), 3)
        self.assertEqual(len(rsk.data), 3)
        for i, info in enumerate(
            [
                ("conductivity", "mS/cm"),
                ("temperature", "°C"),
                ("pressure", "dbar"),
            ]
        ):
            name, unit = info[0], info[1]
            self.assertEqual(rsk.channels[i].channelID, i + 1)
            self.assertEqual(rsk.channels[i].longName, name)
            self.assertEqual(rsk.channels[i].shortName, name)
            self.assertEqual(rsk.channels[i].units, unit)
        rsk.close()

        # ----- Generic CSV tests -----
        for f in CSV_FILES:
            rsk = RSK.csv2rsk(f.as_posix())
            self.assertIsNotNone(rsk.dbInfo)
            self.assertIsNotNone(rsk.instrument)
            self.assertIsNotNone(rsk.channels)
            self.assertIsNotNone(rsk.deployment)
            self.assertIsNotNone(rsk.epoch)
            # Make sure we can access "timestamp" data column
            rsk.data["timestamp"]
            self.assertIsNotNone(rsk.data)
            self.assertEqual(rsk.epoch.startTime, np.min(rsk.data["timestamp"]))
            self.assertEqual(rsk.epoch.endTime, np.max(rsk.data["timestamp"]))
            rsk.close()


if __name__ == "__main__":
    unittest.main()
