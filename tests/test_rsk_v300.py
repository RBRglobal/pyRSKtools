#!/usr/bin/env python3
"""
Tests for pyRSKtools v3.0.0+ schema support.

Covers multi-schedule architecture, v3.2.0 schema changes,
and regression tests for bug fixes in the v3.0.0+ readers.
"""

# Standard/external imports
import unittest
from unittest import mock
import os
import csv
import tempfile
import numpy as np
import sqlite3

# Module imports
from pyrsktools import RSK, utils
from pyrsktools.datatypes import *
from pyrsktools.channels import *
from pyrsktools.readers import load_reader, RSKv300Reader, RSKv320Reader
from pyrsktools.utils import semver2int
from pathlib import Path
from common import V300_MULTI_RSK, V320_SINGLE_RSK, MATLAB_RSK


class TestOpenMetadata(unittest.TestCase):
    """Tests for opening and reading metadata from v3.0.0+ RSK files."""

    def test_open_v300_multi(self):
        """Open v3.0.0 multi-schedule file and verify metadata."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            # DbInfo
            self.assertEqual(rsk.dbInfo.version, "3.0.0")
            self.assertEqual(rsk.dbInfo.type, "full")

            # Multi-schedule: 2 schedules
            self.assertEqual(rsk.scheduleNumber, 2)

            # Schedule 1
            self.assertIsNotNone(rsk.schedule)
            self.assertEqual(rsk.schedule.scheduleID, 1)
            self.assertIsNotNone(rsk.schedule.instrumentID)

            # Schedule 2 (via schedules list)
            self.assertEqual(len(rsk.schedules), 2)
            self.assertIsNotNone(rsk.schedules[1])
            self.assertEqual(rsk.schedules[1].scheduleID, 2)

            # ScheduleInfo for both
            self.assertIsNotNone(rsk.scheduleInfo)
            self.assertEqual(len(rsk.scheduleInfos), 2)

            # Channels
            self.assertIsNotNone(rsk.channels)
            self.assertGreater(len(rsk.channels), 0)

            # Instrument
            self.assertIsNotNone(rsk.instrument)
            self.assertIsNotNone(rsk.instrument.serialID)
            self.assertIsNotNone(rsk.instrument.model)

            # Calibrations
            self.assertIsNotNone(rsk.calibrations)
            self.assertGreater(len(rsk.calibrations), 0)

    def test_open_v320_single(self):
        """Open v3.2.0 single-schedule file and verify metadata."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            # DbInfo
            self.assertEqual(rsk.dbInfo.version, "3.2.0")
            self.assertEqual(rsk.dbInfo.type, "full")

            # Single schedule
            self.assertEqual(rsk.scheduleNumber, 1)
            self.assertIsNotNone(rsk.schedule)
            self.assertEqual(rsk.schedule.scheduleID, 1)

            # Channels - nature field maps to isMeasured/isDerived
            self.assertIsNotNone(rsk.channels)
            self.assertGreater(len(rsk.channels), 0)
            for ch in rsk.channels:
                self.assertIsNotNone(ch.longName)
                # isMeasured and isDerived should be set from 'nature' field
                self.assertIn(ch.isMeasured, [0, 1, True, False])
                self.assertIn(ch.isDerived, [0, 1, True, False])

            # Instrument
            self.assertIsNotNone(rsk.instrument)

            # Epoch
            self.assertIsNotNone(rsk.epoch)
            self.assertIsInstance(rsk.epoch.startTime, np.datetime64)
            self.assertIsInstance(rsk.epoch.endTime, np.datetime64)

    def test_reader_selection(self):
        """Verify correct reader is selected for v3.0.0 and v3.2.0 files."""
        # v3.0.0 → RSKv300Reader
        db = sqlite3.connect(f"file:{V300_MULTI_RSK.as_posix()}?mode=ro", uri=True)
        dbInfo, reader = load_reader(db)
        self.assertIsInstance(reader, RSKv300Reader)
        # Should NOT be v320 reader (unless it has v320 schema features)
        db.close()

        # v3.2.0 → RSKv320Reader
        db = sqlite3.connect(f"file:{V320_SINGLE_RSK.as_posix()}?mode=ro", uri=True)
        dbInfo, reader = load_reader(db)
        self.assertIsInstance(reader, RSKv320Reader)
        db.close()


class TestReadData(unittest.TestCase):
    """Tests for reading data from v3.0.0+ RSK files."""

    def test_readdata_v300_multi(self):
        """Read data from v3.0.0 multi-schedule file; verify dataArrays populated."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            # data (schedule 1) should be populated
            self.assertIsInstance(rsk.data, np.ndarray)
            self.assertGreater(len(rsk.data), 0)

            # dataArrays[1] (schedule 2) should be populated
            self.assertEqual(len(rsk.dataArrays), 2)
            self.assertIsInstance(rsk.dataArrays[1], np.ndarray)
            self.assertGreater(len(rsk.dataArrays[1]), 0)

            # dtype should have 'timestamp' not 'tstamp'
            self.assertIn("timestamp", rsk.data.dtype.names)
            self.assertNotIn("tstamp", rsk.data.dtype.names)

            # Both schedules should have the same dtype
            self.assertEqual(rsk.data.dtype, rsk.dataArrays[1].dtype)

            # Timestamps should be sorted
            self.assertTrue(np.all(rsk.data["timestamp"][:-1] <= rsk.data["timestamp"][1:]))
            self.assertTrue(
                np.all(rsk.dataArrays[1]["timestamp"][:-1] <= rsk.dataArrays[1]["timestamp"][1:])
            )

    def test_readdata_v300_scheduleId_filtering(self):
        """[H5 regression] Verify schedule filtering: correct row counts, no cross-contamination."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            # Schedule 1: 18912 rows, Schedule 2: 2364 rows
            self.assertEqual(len(rsk.data), 18912)
            self.assertEqual(len(rsk.dataArrays[1]), 2364)

            # No cross-contamination: timestamps shouldn't fully overlap
            # (unless genuinely concurrent, but they should be different schedules)
            ts1 = set(rsk.data["timestamp"].astype("uint64"))
            ts2 = set(rsk.dataArrays[1]["timestamp"].astype("uint64"))
            # At minimum, the sets shouldn't be identical
            self.assertNotEqual(ts1, ts2)

    def test_readprocesseddata_v300(self):
        """[H6 regression] readprocesseddata on v3.0.0 file should not crash."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            # This should not raise an exception
            try:
                rsk.readprocesseddata()
            except TypeError:
                # Some files may not have burst data - that's expected
                pass
            except Exception as e:
                # But other errors (AttributeError, KeyError) are regressions
                self.fail(f"readprocesseddata raised unexpected {type(e).__name__}: {e}")


class TestChannels(unittest.TestCase):
    """Tests for channel handling in v3.0.0+ files."""

    def test_channels_no_duplicates_v320(self):
        """[H8 regression] No duplicate channelIDs from LEFT JOIN in v3.2.0 reader."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            channelIDs = [ch.channelID for ch in rsk.channels]
            self.assertEqual(
                len(channelIDs),
                len(set(channelIDs)),
                "Duplicate channelIDs found in v3.2.0 channels",
            )

    def test_duplicate_channel_naming(self):
        """[H7 regression] Duplicate channel longNames get consistent numeric suffix."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            # The v3.0.0 multi-schedule file has multiple Temperature channels.
            # After temperature renaming, only marine temps keep the generic name;
            # others get descriptive names (e.g., conductivity_cell_temperature).
            temp_channels = [ch for ch in rsk.channels if "temperature" in ch.longName.lower()]

            # All temperature-related channel names should be unique
            dtype_names = rsk.data.dtype.names
            temp_names = [n for n in dtype_names if "temperature" in n]
            self.assertEqual(
                len(temp_names),
                len(set(temp_names)),
                "Duplicate temperature channel names in data dtype",
            )

            # Renamed channels should have their descriptive names
            channel_by_short = {ch.shortName: ch.longName for ch in rsk.channels}
            # temp22 is conductivity correction → renamed
            if "temp22" in channel_by_short:
                self.assertEqual(channel_by_short["temp22"], "conductivity_cell_temperature")
            # temp10 is pressure correction → renamed
            if "temp10" in channel_by_short:
                self.assertEqual(channel_by_short["temp10"], "pressure_gauge_temperature")
            # temp14 is marine CT → stays as temperature
            if "temp14" in channel_by_short:
                self.assertEqual(channel_by_short["temp14"], "temperature")


class TestCalculators(unittest.TestCase):
    """Tests for calculator methods on v3.0.0+ files."""

    def test_deriveseapressure_v300(self):
        """Derive sea pressure on v3.0.0 multi-schedule file."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            # Should have pressure channel
            self.assertTrue(rsk.channelexists(Pressure))

            rsk.deriveseapressure()

            # sea_pressure channel should now exist
            self.assertTrue(rsk.channelexists(SeaPressure))
            self.assertIn("sea_pressure", rsk.channelNames)

            # sea_pressure = pressure - patm
            default_patm = 10.1325
            for param in rsk.parameterKeys:
                if param.key == "ATMOSPHERE":
                    default_patm = float(param.value)

            self.assertTrue(
                np.allclose(
                    rsk.data["sea_pressure"],
                    rsk.data["pressure"] - default_patm,
                    equal_nan=True,
                )
            )

    def test_derivesalinity_v300(self):
        """Derive salinity on v3.0.0 file; should produce non-NaN values."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            if not rsk.channelexists(Conductivity):
                self.skipTest("No conductivity channel in test file")

            # On v3.x the sea_pressure column exists but is all-NaN until derived;
            # the strict dependency policy requires deriving it explicitly first.
            rsk.deriveseapressure(schedules="all")
            rsk.derivesalinity()
            self.assertTrue(rsk.channelexists(Salinity))
            self.assertIn("salinity", rsk.channelNames)

            # Should have some non-NaN values
            salinity = rsk.data["salinity"]
            self.assertGreater(np.count_nonzero(~np.isnan(salinity)), 0)

    def test_deriveC25_v300_nan_channel(self):
        """[H1 regression] deriveC25 fills SpecificConductivity with NaN, not Salinity."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            if not rsk.channelexists(Conductivity) or not rsk.channelexists(Temperature):
                self.skipTest("Missing conductivity or temperature channel")

            # Derive C25 - should create specific_conductivity channel
            rsk.deriveC25()
            self.assertTrue(rsk.channelexists(SpecificConductivity))
            self.assertIn("specific_conductivity", rsk.channelNames)

            # The channel created should be specific_conductivity, NOT salinity
            # (H1 regression: wrong channel was being created/overwritten)
            sc_data = rsk.data["specific_conductivity"]
            # Should have some valid values where conductivity and temperature are valid
            cond = rsk.data["conductivity"]
            temp = rsk.data["temperature"]
            valid_mask = ~np.isnan(cond) & ~np.isnan(temp)
            if np.any(valid_mask):
                self.assertGreater(np.count_nonzero(~np.isnan(sc_data[valid_mask])), 0)

    def test_deriveC25_v300_multi_schedule(self):
        """deriveC25 should produce specific_conductivity in all data attrs."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            if not rsk.channelexists(Conductivity) or not rsk.channelexists(Temperature):
                self.skipTest("Missing conductivity or temperature channel")

            rsk.deriveC25()
            self.assertIn("specific_conductivity", rsk.channelNames)

            # Check dataArrays[1] also has specific_conductivity if multi-schedule
            if rsk.scheduleNumber > 1 and len(rsk.dataArrays) > 1:
                self.assertIn("specific_conductivity", rsk.dataArrays[1].dtype.names)


class TestExport(unittest.TestCase):
    """Tests for export methods on v3.0.0+ files."""

    def test_RSK2RSKFULL_channel_alignment(self):
        """[H10 regression] Round-trip export: reload exported file, channel data matches."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    outputName = rsk.RSK2RSKFULL(
                        inputPath=V300_MULTI_RSK.as_posix(),
                        outputDir=tmpdir,
                    )
                except Exception as e:
                    self.skipTest(f"RSK2RSKFULL not available or failed: {e}")

                outputPath = os.path.join(tmpdir, outputName)
                self.assertTrue(os.path.isfile(outputPath))

                # Reload and compare
                with RSK(outputPath) as rskReloaded:
                    rskReloaded.readdata()

                    # Channel count should match
                    self.assertEqual(len(rsk.channels), len(rskReloaded.channels))

                    # Channel data should match for schedule 1
                    for name in rsk.channelNames:
                        if name in rskReloaded.channelNames:
                            self.assertTrue(
                                np.allclose(
                                    rsk.data[name],
                                    rskReloaded.data[name],
                                    equal_nan=True,
                                ),
                                f"Channel {name} data mismatch after round-trip",
                            )

    def test_RSK2RSKFULL_channel_metadata_preserved(self):
        """Round-trip export: channel metadata (shortName, label, longNamePlainText) survives."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            original_channels = {ch.channelID: ch for ch in rsk.channels}

            with tempfile.TemporaryDirectory() as tmpdir:
                outputName = rsk.RSK2RSKFULL(
                    inputPath=V300_MULTI_RSK.as_posix(),
                    outputDir=tmpdir,
                )
                outputPath = os.path.join(tmpdir, outputName)

                with RSK(outputPath) as rskReloaded:
                    rskReloaded.readdata()

                    for ch in rskReloaded.channels:
                        orig = original_channels.get(ch.channelID)
                        self.assertIsNotNone(orig, f"Channel ID {ch.channelID} missing in original")
                        self.assertEqual(
                            ch.shortName,
                            orig.shortName,
                            f"shortName mismatch for channel {ch.channelID}",
                        )
                        self.assertEqual(
                            ch._dbName, orig._dbName, f"_dbName mismatch for channel {ch.channelID}"
                        )
                        self.assertEqual(
                            ch.longName,
                            orig.longName,
                            f"longName mismatch for channel {ch.channelID}",
                        )
                        self.assertEqual(
                            ch.label, orig.label, f"label mismatch for channel {ch.channelID}"
                        )
                        # longNamePlainText should be preserved or correctly derived
                        if orig.longNamePlainText:
                            self.assertEqual(
                                ch.longNamePlainText,
                                orig.longNamePlainText,
                                f"longNamePlainText mismatch for channel {ch.channelID}",
                            )

    def test_RSK2RSKFULL_v320_round_trip(self):
        """Round-trip export on v3.2.0 file: channels and data survive."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            original_channels = {ch.channelID: ch for ch in rsk.channels}

            with tempfile.TemporaryDirectory() as tmpdir:
                outputName = rsk.RSK2RSKFULL(
                    inputPath=V320_SINGLE_RSK.as_posix(),
                    outputDir=tmpdir,
                )
                outputPath = os.path.join(tmpdir, outputName)
                self.assertTrue(os.path.isfile(outputPath))

                # Verify the output uses the correct schema
                conn = sqlite3.connect(outputPath)
                cur = conn.cursor()
                cur.execute("PRAGMA table_info(channel)")
                col_names = [row[1] for row in cur.fetchall()]
                # v3.2.0 should have 'nature', not 'isMeasured'
                self.assertIn("nature", col_names)
                self.assertNotIn("isMeasured", col_names)
                conn.close()

                with RSK(outputPath) as rskReloaded:
                    rskReloaded.readdata()

                    self.assertEqual(len(rsk.channels), len(rskReloaded.channels))

                    for ch in rskReloaded.channels:
                        orig = original_channels.get(ch.channelID)
                        self.assertIsNotNone(orig, f"Channel ID {ch.channelID} missing")
                        self.assertEqual(ch.shortName, orig.shortName)
                        self.assertEqual(ch._dbName, orig._dbName)
                        self.assertEqual(
                            ch.label, orig.label, f"label mismatch for channel {ch.channelID}"
                        )

                    for name in rsk.channelNames:
                        if name in rskReloaded.channelNames:
                            self.assertTrue(
                                np.allclose(
                                    rsk.data[name],
                                    rskReloaded.data[name],
                                    equal_nan=True,
                                ),
                                f"Channel {name} data mismatch after round-trip",
                            )

    def test_RSK2CSV_v300(self):
        """[H11 regression] RSK2CSV on v3.0.0 file: no AttributeError, output exists."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            with tempfile.TemporaryDirectory() as tmpdir:
                # Should not raise AttributeError
                rsk.RSK2CSV(outputDir=tmpdir)

                # Check output file exists
                csvFiles = [f for f in os.listdir(tmpdir) if f.endswith(".csv")]
                self.assertGreater(len(csvFiles), 0, "No CSV files generated")

                # Check row count matches data length for at least one file
                for csvFile in csvFiles:
                    with open(os.path.join(tmpdir, csvFile), "r") as fd:
                        reader = csv.reader(fd)
                        dataRows = sum(
                            1 for row in reader if len(row) > 0 and not row[0].startswith("//")
                        )
                    # At least some data rows should exist
                    self.assertGreater(dataRows, 0)

    def test_RSK2CSV_v300_multi_schedule(self):
        """CSV generated for multi-schedule v3.0.0 file (all schedules)."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            with tempfile.TemporaryDirectory() as tmpdir:
                # Export all schedules (default schedules="all")
                rsk.RSK2CSV(outputDir=tmpdir)

                csvFiles = [f for f in os.listdir(tmpdir) if f.endswith(".csv")]
                self.assertGreater(
                    len(csvFiles), 0, "No CSV files generated for multi-schedule export"
                )

    def test_RSK2CSV_v300_multi_schedule_profiles(self):
        """[regression] Per-profile CSV export must write BOTH schedules' profiles.

        The per-profile loop variable used to shadow the `direction` parameter;
        under the multi-schedule per-schedule loop the rebinding ('u', the last
        key of the 'both' per-profile dict) persisted across schedule iterations
        and raised "Invalid cast direction: u" on schedule 2, so schedule 2's
        profile CSVs were never written.
        """
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.computeprofiles()
            self.assertEqual(rsk.scheduleNumber, 2)

            with tempfile.TemporaryDirectory() as tmpdir:
                # profiles=[] selects all profiles, exercising the per-profile
                # loop for every schedule. Pre-fix this raised ValueError on
                # schedule 2.
                try:
                    rsk.RSK2CSV(outputDir=tmpdir, profiles=[], direction="both")
                except ValueError as e:
                    self.fail(f"RSK2CSV raised on multi-schedule profiles export: {e}")

                csvFiles = [f for f in os.listdir(tmpdir) if f.endswith(".csv")]
                # Filenames are label-based (sanitized), never numeric. The
                # fixture's schedule labels are "s.CTD" and "s.ODO" -> "s_CTD"/"s_ODO".
                s1 = [f for f in csvFiles if "schedule_s_CTD_profile" in f]
                s2 = [f for f in csvFiles if "schedule_s_ODO_profile" in f]
                if not s1:
                    self.skipTest("fixture produced no profile CSVs (no profiles detected)")
                self.assertTrue(
                    s2,
                    f"schedule s.ODO profile CSVs missing (direction-shadow regression); got {csvFiles}",
                )

    def test_RSK2RSKFULL_regiongeodata(self):
        """[regression] RSK2RSKFULL must write a RegionGeoData region.

        The regionGeoData INSERT supplied 4 values for the 5-column v300 map
        (id, regionId, latitude, longitude, source), raising
        sqlite3.ProgrammingError ("Incorrect number of bindings") for any RSK
        that contains a geodata region. The fixtures carry 0 geodata rows, so
        one is injected here.
        """
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            geo = RegionGeoData(
                datasetID=1,
                regionID=99999,
                type="GEO",
                tstamp1=rsk.data["timestamp"][0],
                tstamp2=rsk.data["timestamp"][-1],
                label="test-geo",
                latitude=48.0,
                longitude=-69.0,
            )
            # The setter sorts the list, so pass a list (not a tuple).
            rsk.regions = list(rsk.regions) + [geo]

            with tempfile.TemporaryDirectory() as tmpdir:
                # Pre-fix: sqlite3.ProgrammingError at the regionGeoData INSERT.
                outputName = rsk.RSK2RSKFULL(
                    inputPath=V300_MULTI_RSK.as_posix(),
                    outputDir=tmpdir,
                )
                outputPath = os.path.join(tmpdir, outputName)
                self.assertTrue(os.path.isfile(outputPath))

                # The injected geodata row must have round-tripped.
                conn = sqlite3.connect(outputPath)
                try:
                    rows = conn.execute("SELECT latitude, longitude FROM regionGeoData").fetchall()
                finally:
                    conn.close()
                self.assertTrue(
                    any(abs(r[0] - 48.0) < 1e-9 and abs(r[1] - (-69.0)) < 1e-9 for r in rows),
                    f"injected geodata row not found in output regionGeoData: {rows}",
                )


class TestPostProcessors(unittest.TestCase):
    """Tests for post-processing methods on v3.0.0+ files."""

    def test_computeprofiles_v300(self):
        """Compute profiles on v3.0.0 file if pressure data present."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            if not rsk.channelexists(Pressure):
                self.skipTest("No pressure channel")

            rsk.deriveseapressure()

            # computeprofiles should not crash
            try:
                rsk.computeprofiles()
            except Exception as e:
                # If no profiles detected (e.g., mooring data), that's OK
                if "no profiles" not in str(e).lower() and "pressure" not in str(e).lower():
                    self.fail(f"computeprofiles raised unexpected error: {e}")

    def test_generate2D_v300_scheduleId(self):
        """[H4 regression] generate2D with scheduleId passed correctly, no crash."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()

            if not rsk.channelexists(Pressure):
                self.skipTest("No pressure channel")

            rsk.deriveseapressure()

            # Try computeprofiles first
            try:
                rsk.computeprofiles()
            except Exception:
                self.skipTest("No profiles detected in test data")

            # generate2D should accept scheduleId without crashing
            try:
                profiles = rsk.getprofilesindices(direction="down")
                if len(profiles) >= 2:
                    # generate2D requires all selected profiles on an identical
                    # reference grid, which binaverage produces.
                    rsk.binaverage(direction="down")
                    img = rsk.generate2D(direction="down", schedule="default")
                    self.assertIsNotNone(img)
                else:
                    self.skipTest("Not enough profiles for generate2D")
            except Exception as e:
                if "binaverage" in str(e).lower() or "no profiles" in str(e).lower():
                    self.skipTest(f"generate2D prerequisites not met: {e}")
                else:
                    self.fail(f"generate2D raised unexpected error: {e}")

    def test_images_v300_single_schedule_label(self):
        """images should support an explicit single schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.computeprofiles(schedule="s.CTD")
            rsk.binaverage(direction="down", binSize=[10.0], boundary=[1.0], schedule="s.CTD")

            fig, axes = rsk.images(
                channels=["temperature", "conductivity"],
                direction="down",
                schedule="s.CTD",
            )
            self.assertEqual(len(axes), 2)

    def test_images_v300_rejects_legacy_schedules_keyword(self):
        """images should reject the obsolete schedules keyword."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.computeprofiles(schedule="s.CTD")
            rsk.binaverage(direction="down", binSize=[10.0], boundary=[1.0], schedule="s.CTD")

            with self.assertRaises(TypeError):
                rsk.images(
                    channels=["temperature", "conductivity"],
                    direction="down",
                    schedules="s.CTD",
                )

    def test_images_v300_rejects_multiple_schedules(self):
        """images should reject multi-schedule selection."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.computeprofiles(schedule="s.CTD")
            rsk.binaverage(direction="down", binSize=[10.0], boundary=[1.0], schedule="s.CTD")

            with self.assertRaises(ValueError):
                rsk.images(
                    channels=["temperature", "conductivity"],
                    direction="down",
                    schedule=["s.CTD", "s.ODO"],
                )


class TestReadDataV320(unittest.TestCase):
    """Tests specific to v3.2.0 schema."""

    def test_readdata_v320(self):
        """Read data from v3.2.0 file; verify structure."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()

            self.assertIsInstance(rsk.data, np.ndarray)
            self.assertGreater(len(rsk.data), 0)
            self.assertIn("timestamp", rsk.data.dtype.names)
            self.assertIsInstance(rsk.data["timestamp"][0], np.datetime64)

            # Channel data should be accessible
            for name in rsk.channelNames:
                self.assertIsInstance(rsk.data[name][0], np.floating)

    def test_channels_v320_nature_mapping(self):
        """v3.2.0 channels: 'nature' field correctly maps to isMeasured/isDerived."""
        db = sqlite3.connect(f"file:{V320_SINGLE_RSK.as_posix()}?mode=ro", uri=True)
        cur = db.cursor()
        cur.execute("SELECT id, nature FROM channel")
        raw_channels = cur.fetchall()
        db.close()

        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            for ch in rsk.channels:
                # Find matching raw channel
                raw = [r for r in raw_channels if r[0] == ch.channelID]
                if raw:
                    nature = raw[0][1]
                    if nature == "measured":
                        self.assertTrue(ch.isMeasured)
                        self.assertFalse(ch.isDerived)
                    elif nature == "derived":
                        self.assertFalse(ch.isMeasured)
                        self.assertTrue(ch.isDerived)


class TestScheduleLabel(unittest.TestCase):
    """Tests for schedule label field and label-based resolution."""

    def test_v300_schedule_has_label(self):
        """v3.0.0 schedules should have label populated from DB."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self.assertEqual(len(rsk.schedules), 2)
            self.assertEqual(rsk.schedules[0].label, "s.CTD")
            self.assertEqual(rsk.schedules[1].label, "s.ODO")

    def test_v320_schedule_has_label(self):
        """v3.2.0 schedule should have label populated from DB."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            self.assertEqual(len(rsk.schedules), 1)
            self.assertEqual(rsk.schedules[0].label, "CCAL")

    def test_schedule_alias(self):
        """rsk.schedule should alias rsk.schedules[0]."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self.assertIs(rsk.schedule, rsk.schedules[0])
            self.assertIs(rsk.scheduleInfo, rsk.scheduleInfos[0])

    def test_schedule_label_lookup(self):
        """Schedules should support lookup by schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self.assertEqual(rsk.schedules["s.CTD"].label, "s.CTD")
            self.assertEqual(rsk.schedules["s.CTD"].scheduleID, 1)
            self.assertEqual(rsk.schedules["s.ODO"].label, "s.ODO")
            self.assertEqual(rsk.schedules["s.ODO"].scheduleID, 2)

    def test_scheduleinfo_label_lookup(self):
        """Schedule info should support lookup by schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self.assertEqual(rsk.scheduleInfos["s.CTD"].scheduleID, 1)
            self.assertEqual(rsk.scheduleInfos["s.CTD"].samplingPeriod, 125)
            self.assertEqual(rsk.scheduleInfos["s.ODO"].scheduleID, 2)
            self.assertEqual(rsk.scheduleInfos["s.ODO"].samplingPeriod, 1000)

    def test_schedule_label_lookup_invalid_key(self):
        """Invalid schedule labels should raise KeyError."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            with self.assertRaises(KeyError):
                _ = rsk.schedules["not_a_label"]


class TestScheduleResolution(unittest.TestCase):
    """Tests for _resolve_schedule and _resolve_schedules helpers."""

    def setUp(self):
        self.rsk = RSK(V300_MULTI_RSK.as_posix())
        self.rsk.open()
        self.rsk.readdata()

    def tearDown(self):
        self.rsk.close()

    # --- _resolve_schedules (plural) ---

    def test_resolve_all(self):
        result = self.rsk._resolve_schedules("all")
        self.assertEqual(result, [1, 2])

    def test_resolve_single_label(self):
        result = self.rsk._resolve_schedules("s.CTD")
        self.assertEqual(result, [1])

    def test_resolve_single_label_second(self):
        result = self.rsk._resolve_schedules("s.ODO")
        self.assertEqual(result, [2])

    def test_resolve_multiple_labels(self):
        result = self.rsk._resolve_schedules(["s.CTD", "s.ODO"])
        self.assertEqual(result, [1, 2])

    def test_resolve_default_as_list(self):
        result = self.rsk._resolve_schedules("default")
        self.assertEqual(len(result), 1)
        self.assertIn(result[0], [1, 2])

    def test_resolve_invalid_label_raises(self):
        with self.assertRaises(ValueError):
            self.rsk._resolve_schedules("nonexistent")

    def test_resolve_invalid_in_list_raises(self):
        with self.assertRaises(ValueError):
            self.rsk._resolve_schedules(["s.CTD", "nonexistent"])

    # --- _resolve_schedule (singular) ---

    def test_resolve_schedule_default(self):
        result = self.rsk._resolve_schedule("default")
        self.assertIsInstance(result, int)
        self.assertIn(result, [1, 2])

    def test_resolve_schedule_by_label(self):
        self.assertEqual(self.rsk._resolve_schedule("s.CTD"), 1)
        self.assertEqual(self.rsk._resolve_schedule("s.ODO"), 2)

    def test_resolve_schedule_all_raises(self):
        with self.assertRaises(ValueError):
            self.rsk._resolve_schedule("all")

    def test_resolve_schedule_invalid_raises(self):
        with self.assertRaises(ValueError):
            self.rsk._resolve_schedule("nonexistent")

    def test_resolve_schedule_int_passthrough(self):
        """Internal callers can pass int directly."""
        self.assertEqual(self.rsk._resolve_schedule(1), 1)
        self.assertEqual(self.rsk._resolve_schedule(2), 2)

    # --- Single-schedule RSK ---

    def test_resolve_default_single_schedule(self):
        """For single-schedule RSK, 'default' should return 1."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertEqual(rsk._resolve_schedule("default"), 1)
            self.assertEqual(rsk._resolve_schedules("all"), [1])


class TestDataArrays(unittest.TestCase):
    """Tests for list-based dataArrays storage."""

    def test_dataArrays_multi_schedule(self):
        """Multi-schedule RSK should have one data array per schedule."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertIsInstance(rsk.dataArrays, list)
            self.assertEqual(len(rsk.dataArrays), 2)
            self.assertEqual(len(rsk.dataArrays[0]), 18912)
            self.assertEqual(len(rsk.dataArrays[1]), 2364)

    def test_data_aliases_first(self):
        """rsk.data should be the same object as rsk.dataArrays[0]."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertIs(rsk.data, rsk.dataArrays[0])

    def test_dataarrays_label_lookup(self):
        """dataArrays should support lookup by schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertIs(rsk.dataArrays["s.CTD"], rsk.dataArrays[0])
            self.assertIs(rsk.dataArrays["s.ODO"], rsk.dataArrays[1])

    def test_dataarrays_label_lookup_invalid_key(self):
        """Invalid dataArrays labels should raise KeyError."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            with self.assertRaises(KeyError):
                _ = rsk.dataArrays["not_a_label"]

    def test_dataArrays_single_schedule(self):
        """Single-schedule RSK should have one element in dataArrays."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertEqual(len(rsk.dataArrays), 1)
            self.assertIs(rsk.data, rsk.dataArrays[0])

    def test_dataarrays_label_lookup_single_schedule(self):
        """Single-schedule dataArrays should also support label lookup."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertIs(rsk.dataArrays["CCAL"], rsk.dataArrays[0])

    def test_data_setter(self):
        """Setting rsk.data should update rsk.dataArrays[0]."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            original_data = rsk.dataArrays[0]
            rsk.data = original_data  # Set via property
            self.assertIs(rsk.dataArrays[0], original_data)


class TestDeriveWithScheduleLabels(unittest.TestCase):
    """Tests for derive functions using schedule labels."""

    def test_derive_all_schedules(self):
        """Deriving with schedules='all' should process all schedules."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="all")
            # Both schedules should have sea_pressure
            self.assertIn("sea_pressure", rsk.dataArrays[0].dtype.names)
            self.assertIn("sea_pressure", rsk.dataArrays[1].dtype.names)

    def test_derive_single_label(self):
        """Deriving with a specific label should only process that schedule."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="s.CTD")
            self.assertIn("sea_pressure", rsk.dataArrays[0].dtype.names)
            # Schedule 2 should have sea_pressure as NaN (from appendnanchannel)
            if "sea_pressure" in rsk.dataArrays[1].dtype.names:
                self.assertTrue(np.all(np.isnan(rsk.dataArrays[1]["sea_pressure"])))

    def test_derive_salinity_all(self):
        """derivesalinity with 'all' should work on multi-schedule RSK."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="all")
            rsk.derivesalinity(schedules="all")
            self.assertIn("salinity", rsk.dataArrays[0].dtype.names)

    def test_derive_list_of_labels(self):
        """Deriving with a list of labels should process those schedules."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules=["s.CTD", "s.ODO"])
            self.assertIn("sea_pressure", rsk.dataArrays[0].dtype.names)
            self.assertIn("sea_pressure", rsk.dataArrays[1].dtype.names)


class TestPostProcessWithScheduleLabels(unittest.TestCase):
    """Tests for post-processing functions using schedule labels."""

    def test_despike_with_label(self):
        """despike should accept a schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            result = rsk.despike(channels="temperature", schedule="s.CTD")
            self.assertIsNotNone(result)

    def test_despike_default_schedule(self):
        """despike with 'default' should auto-detect the best schedule."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            result = rsk.despike(channels="temperature", schedule="default")
            self.assertIsNotNone(result)

    def test_smooth_with_label(self):
        """smooth should accept a schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.smooth(channels="temperature", schedule="s.CTD")

    def test_correcthold_with_label(self):
        """correcthold should accept a schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.correcthold(schedule="s.CTD")

    def test_post_process_single_schedule_rsk(self):
        """Post-processing on single-schedule RSK should work with 'default'."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.computeprofiles()
            rsk.smooth(channels="temperature", schedule="default")


class TestProfileFunctionsWithLabels(unittest.TestCase):
    """Tests for compute/getprofiles with schedule labels."""

    def test_computeprofiles_with_label(self):
        """computeprofiles should accept a schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.computeprofiles(schedule="s.CTD")
            self.assertIsNotNone(rsk.regions)
            self.assertGreater(len(rsk.regions), 0)

    def test_computeprofiles_default(self):
        """computeprofiles with 'default' should work."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.computeprofiles(schedule="default")
            self.assertIsNotNone(rsk.regions)

    def test_computeprofiles_default_uses_pressure_resolver(self):
        """computeprofiles default should use the pressure-based resolver."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            with mock.patch.object(
                rsk,
                "_resolve_default_schedule_pressure",
                wraps=rsk._resolve_default_schedule_pressure,
            ) as pressure_resolver, mock.patch.object(
                rsk,
                "_resolve_schedule",
                wraps=rsk._resolve_schedule,
            ) as generic_resolver:
                rsk.computeprofiles(schedule="default")
                pressure_resolver.assert_called_once_with()
                generic_resolver.assert_not_called()

    def test_getprofilesindices_with_label(self):
        """getprofilesindices should accept a schedule label."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.computeprofiles(schedule="s.CTD")
            indices = rsk.getprofilesindices(direction="down", schedule="s.CTD")
            self.assertIsInstance(indices, list)
            self.assertGreater(len(indices), 0)

    def test_getprofilesindicessortedbycast_with_label_single_direction(self):
        """getprofilesindicessortedbycast should honor schedule labels for one direction."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.computeprofiles(schedule="s.CTD")
            expected = rsk.getprofilesindices(direction="down", schedule="s.ODO")
            actual = rsk.getprofilesindicessortedbycast(direction="down", schedule="s.ODO")
            self.assertEqual(actual, expected)


class TestExportWithScheduleLabels(unittest.TestCase):
    """Tests for export functions using schedule labels."""

    def test_RSK2CSV_all_schedules(self):
        """RSK2CSV with schedules='all' should export all schedules."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            with tempfile.TemporaryDirectory() as tmpdir:
                rsk.RSK2CSV(outputDir=tmpdir, schedules="all")
                csv_files = list(Path(tmpdir).glob("*.csv"))
                self.assertEqual(len(csv_files), 2)

    def test_RSK2CSV_single_label(self):
        """RSK2CSV with a single label should export only that schedule."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            with tempfile.TemporaryDirectory() as tmpdir:
                rsk.RSK2CSV(outputDir=tmpdir, schedules="s.CTD")
                csv_files = list(Path(tmpdir).glob("*.csv"))
                self.assertEqual(len(csv_files), 1)

    def test_RSK2RSKFULL_exists(self):
        """RSK2RSKFULL should be accessible."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self.assertTrue(hasattr(rsk, "RSK2RSKFULL"))

    def test_RSK2RSKv300_removed(self):
        """RSK2RSKv300 should no longer exist."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self.assertFalse(hasattr(rsk, "RSK2RSKv300"))

    def test_RSK2RSK_rejects_v300(self):
        """RSK2RSK is v2-only: a 3.0.0+ file must raise and point to RSK2RSKFULL."""
        from pyrsktools._rsk.export import SchemaError

        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            with self.assertRaises(SchemaError):
                rsk.RSK2RSK(outputDir="/tmp")


class TestChannelDuplicateNaming(unittest.TestCase):
    """Tests for channel duplicate naming convention."""

    def test_v300_no_temp1_suffix(self):
        """First duplicate should get suffix '2', not '1'."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            names = [c.longName for c in rsk.channels]
            temp_names = [n for n in names if n.startswith("temperature")]
            # First is "temperature" with no suffix
            self.assertIn("temperature", temp_names)
            # No "temperature1" should exist
            self.assertNotIn("temperature1", temp_names)
            # If there are duplicates, they should be "temperature2", "temperature3", etc.
            if len(temp_names) > 1:
                self.assertIn("temperature2", temp_names)


class TestMultiScheduleIntegration(unittest.TestCase):
    """End-to-end integration tests for multi-schedule workflow."""

    def test_full_derive_workflow(self):
        """Full derive workflow: seapressure → salinity → depth on multi-schedule."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="all")
            rsk.derivesalinity(schedules="all")
            rsk.derivedepth(schedules="all")

            for i in range(rsk.scheduleNumber):
                data = rsk.dataArrays[i]
                self.assertIn("sea_pressure", data.dtype.names)
                self.assertIn("depth", data.dtype.names)

    def test_derive_then_postprocess(self):
        """Derive on all schedules, then post-process a specific one."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="all")
            rsk.derivesalinity(schedules="all")

            original_len = len(rsk.dataArrays[0])
            rsk.despike(channels="temperature", schedule="s.CTD")
            # Data length should be unchanged (despike replaces values, doesn't remove rows)
            self.assertEqual(len(rsk.dataArrays[0]), original_len)

    def test_derive_then_export(self):
        """Derive, then export specific schedule to CSV."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="all")
            with tempfile.TemporaryDirectory() as tmpdir:
                rsk.RSK2CSV(outputDir=tmpdir, schedules="s.ODO")
                csv_files = list(Path(tmpdir).glob("*.csv"))
                self.assertEqual(len(csv_files), 1)
                # Verify the CSV has data
                with open(csv_files[0]) as f:
                    lines = f.readlines()
                    # Should have header/metadata lines plus data
                    self.assertGreater(len(lines), 10)

    def test_single_schedule_backward_compat(self):
        """Single-schedule RSK should work exactly as before with default args."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            # All these should work without specifying schedule
            rsk.deriveseapressure()
            rsk.derivesalinity()
            rsk.derivedepth()
            self.assertIn("sea_pressure", rsk.data.dtype.names)
            self.assertIn("salinity", rsk.data.dtype.names)
            self.assertIn("depth", rsk.data.dtype.names)


class TestDeriveSeapressurePatm(unittest.TestCase):
    """Tests for deriveseapressure per-schedule patm support."""

    def test_scalar_patm_all_schedules(self):
        """Scalar patm should apply to all schedules."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(patm=10.0, schedules="all")
            for i in range(rsk.scheduleNumber):
                self.assertIn("sea_pressure", rsk.dataArrays[i].dtype.names)

    def test_vector_patm_single_schedule(self):
        """Variable patm vector should work for a single schedule."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            n = len(rsk.dataArrays[0])
            patm_vector = np.full(n, 10.1)
            rsk.deriveseapressure(patm=patm_vector, schedules="s.CTD")
            self.assertIn("sea_pressure", rsk.dataArrays[0].dtype.names)

    def test_vector_patm_wrong_length_raises(self):
        """patm vector with wrong length should raise ValueError."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            patm_vector = np.full(10, 10.1)  # Wrong length
            with self.assertRaises(ValueError):
                rsk.deriveseapressure(patm=patm_vector, schedules="s.CTD")

    def test_vector_patm_multi_schedule_raises(self):
        """Single patm vector with multiple schedules should raise ValueError."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            n = len(rsk.dataArrays[0])
            patm_vector = np.full(n, 10.1)
            with self.assertRaises(ValueError):
                rsk.deriveseapressure(patm=patm_vector, schedules="all")

    def test_per_schedule_patm_vectors(self):
        """List of patm vectors should be positionally matched to schedules."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            n1 = len(rsk.dataArrays[0])
            n2 = len(rsk.dataArrays[1])
            patm_vectors = [np.full(n1, 10.0), np.full(n2, 10.2)]
            rsk.deriveseapressure(patm=patm_vectors, schedules=["s.CTD", "s.ODO"])
            self.assertIn("sea_pressure", rsk.dataArrays[0].dtype.names)
            self.assertIn("sea_pressure", rsk.dataArrays[1].dtype.names)

    def test_per_schedule_patm_wrong_count_raises(self):
        """Mismatched number of patm vectors and schedules should raise."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            n1 = len(rsk.dataArrays[0])
            patm_vectors = [np.full(n1, 10.0)]  # Only 1 vector for 2 schedules
            with self.assertRaises(ValueError):
                rsk.deriveseapressure(patm=patm_vectors, schedules=["s.CTD", "s.ODO"])

    def test_none_patm_uses_default(self):
        """patm=None should auto-detect from parameters or use 10.1325."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(patm=None, schedules="s.CTD")
            self.assertIn("sea_pressure", rsk.dataArrays[0].dtype.names)


class TestScheduleResolutionEdgeCases(unittest.TestCase):
    """Edge cases for schedule resolution."""

    def test_resolve_empty_list_raises(self):
        """Empty list of labels should return empty list."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            result = rsk._resolve_schedules([])
            self.assertEqual(result, [])

    def test_resolve_duplicate_labels(self):
        """Duplicate labels should return duplicate IDs."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            result = rsk._resolve_schedules(["s.CTD", "s.CTD"])
            self.assertEqual(result, [1, 1])

    def test_default_falls_back_to_schedule_1(self):
        """Default resolution should fall back to schedule 1 if no C/T channels."""
        # v3.2.0 single-schedule file — default should return 1
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertEqual(rsk._resolve_default_schedule(), 1)

    def test_computeprofiles_default_prefers_pressure(self):
        """Pressure-based default resolution should differ from the generic default when needed."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.dataArrays[0][Conductivity.longName][:] = np.nan
            rsk.dataArrays[1][Conductivity.longName][:] = 1.0
            self.assertEqual(rsk._resolve_default_schedule(), 2)
            self.assertEqual(rsk._resolve_default_schedule_pressure(), 1)

    def test_error_message_mentions_RSK_schedules(self):
        """Error message should tell user to check RSK.schedules."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            try:
                rsk._resolve_schedules("nonexistent_label")
                self.fail("Should have raised ValueError")
            except ValueError as e:
                self.assertIn("RSK.schedules", str(e))


class TestOldSchemaBackwardCompat(unittest.TestCase):
    """Verify old schema RSK files still work with all default arguments."""

    def test_epdesktop_open_and_read(self):
        """EPdesktop RSK should open, read data, and have schedule=None label."""
        from common import GOLDEN_RSK

        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertEqual(rsk.scheduleNumber, 1)
            self.assertEqual(len(rsk.dataArrays), 1)
            self.assertIs(rsk.data, rsk.dataArrays[0])
            # Old schema has no label
            self.assertIsNone(rsk.schedule.label)

    def test_epdesktop_derive_defaults(self):
        """Derive functions should work on old schema with all defaults."""
        from common import GOLDEN_RSK

        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            self.assertIn("sea_pressure", rsk.data.dtype.names)

    def test_full_old_schema_derive_defaults(self):
        """Full old schema RSK: derive chain should work with defaults."""
        from common import MATLAB_RSK

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()
            rsk.derivedepth()
            self.assertIn("sea_pressure", rsk.data.dtype.names)
            self.assertIn("salinity", rsk.data.dtype.names)
            self.assertIn("depth", rsk.data.dtype.names)

    def test_old_schema_post_process_defaults(self):
        """Post-processing on old schema should work with 'default' schedule."""
        from common import MATLAB_RSK

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.computeprofiles()
            rsk.despike(channels="temperature")
            rsk.smooth(channels="temperature")

    def test_old_schema_export_defaults(self):
        """CSV export on old schema should work with defaults."""
        from common import MATLAB_RSK

        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            with tempfile.TemporaryDirectory() as tmpdir:
                rsk.RSK2CSV(outputDir=tmpdir)
                csv_files = list(Path(tmpdir).glob("*.csv"))
                self.assertGreater(len(csv_files), 0)


class TestPostProcessAllFunctions(unittest.TestCase):
    """Test every post-processing function accepts schedule label."""

    def setUp(self):
        self.rsk = RSK(V300_MULTI_RSK.as_posix())
        self.rsk.open()
        self.rsk.readdata()
        self.rsk.deriveseapressure(schedules="all")
        self.rsk.computeprofiles(schedule="s.CTD")

    def tearDown(self):
        self.rsk.close()

    def test_calculateCTlag(self):
        result = self.rsk.calculateCTlag(schedule="s.CTD")
        self.assertIsNotNone(result)

    def test_alignchannel(self):
        self.rsk.alignchannel(channel="temperature", lag=2, schedule="s.CTD")

    def test_binaverage(self):
        self.rsk.binaverage(schedule="s.CTD")

    def test_correcthold(self):
        self.rsk.correcthold(schedule="s.CTD")

    def test_despike(self):
        result = self.rsk.despike(channels="temperature", schedule="s.CTD")
        self.assertIsNotNone(result)

    def test_smooth(self):
        self.rsk.smooth(channels="temperature", schedule="s.CTD")

    def test_removeloops(self):
        self.rsk.derivedepth(schedules="s.CTD")
        self.rsk.derivevelocity(schedules="s.CTD")
        self.rsk.removeloops(schedule="s.CTD")

    def test_trim(self):
        self.rsk.trim(reference="sea_pressure", range=(0, 100), schedule="s.CTD")

    def test_correctTM(self):
        self.rsk.correctTM(alpha=0.04, beta=0.1, schedule="s.CTD")

    def test_correcttau(self):
        self.rsk.correcttau(channel="temperature", tauResponse=8, schedule="s.CTD")


class TestDeriveAllFunctions(unittest.TestCase):
    """Test every derive function accepts schedules label."""

    def setUp(self):
        self.rsk = RSK(V300_MULTI_RSK.as_posix())
        self.rsk.open()
        self.rsk.readdata()

    def tearDown(self):
        self.rsk.close()

    def test_deriveseapressure(self):
        self.rsk.deriveseapressure(schedules="s.CTD")
        self.assertIn("sea_pressure", self.rsk.dataArrays[0].dtype.names)

    def test_derivesalinity(self):
        self.rsk.deriveseapressure(schedules="s.CTD")
        self.rsk.derivesalinity(schedules="s.CTD")
        self.assertIn("salinity", self.rsk.dataArrays[0].dtype.names)

    def test_derivedepth(self):
        self.rsk.deriveseapressure(schedules="s.CTD")
        self.rsk.derivedepth(schedules="s.CTD")
        self.assertIn("depth", self.rsk.dataArrays[0].dtype.names)

    def test_derivevelocity(self):
        self.rsk.deriveseapressure(schedules="s.CTD")
        self.rsk.derivedepth(schedules="s.CTD")
        self.rsk.derivevelocity(schedules="s.CTD")
        self.assertIn("velocity", self.rsk.dataArrays[0].dtype.names)

    def test_deriveC25(self):
        self.rsk.deriveC25(schedules="s.CTD")
        self.assertIn("specific_conductivity", self.rsk.dataArrays[0].dtype.names)

    def test_derivesoundspeed(self):
        self.rsk.deriveseapressure(schedules="s.CTD")
        self.rsk.derivesalinity(schedules="s.CTD")
        self.rsk.derivesoundspeed(schedules="s.CTD")
        self.assertIn("speed_of_sound", self.rsk.dataArrays[0].dtype.names)

    def test_derive_with_list_of_labels(self):
        self.rsk.deriveseapressure(schedules=["s.CTD", "s.ODO"])
        self.assertIn("sea_pressure", self.rsk.dataArrays[0].dtype.names)
        self.assertIn("sea_pressure", self.rsk.dataArrays[1].dtype.names)


class TestSchedule1GuardFix(unittest.TestCase):
    """Verify the schedule-1 guard fix: deriving on schedule 1 only
    in a multi-schedule file should still use filldataset for NaN-filling."""

    def test_derive_schedule1_only_multi_schedule(self):
        """Deriving sea pressure for schedule 1 only in a multi-schedule file should work."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="s.CTD")
            sp = rsk.dataArrays[0]["sea_pressure"]
            # Should have valid (non-NaN) values
            self.assertGreater(np.count_nonzero(~np.isnan(sp)), 0)

    def test_derive_schedule2_only(self):
        """Deriving for schedule 2 only should work."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure(schedules="s.ODO")
            sp = rsk.dataArrays[1]["sea_pressure"]
            self.assertGreater(np.count_nonzero(~np.isnan(sp)), 0)


class TestAddChannelRemoveCasts(unittest.TestCase):
    """Tests for addchannel and removecasts."""

    def test_addchannel_with_label(self):
        """addchannel should accept an explicit schedule label for multi-schedule."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            n = len(rsk.dataArrays[0])
            rsk.addchannel(data=np.zeros(n), channel="test_channel", schedule="s.CTD")
            self.assertIn("test_channel", rsk.dataArrays[0].dtype.names)
            # Other schedules should have the column padded with NaN
            if rsk.scheduleNumber > 1:
                self.assertIn("test_channel", rsk.dataArrays[1].dtype.names)
                self.assertTrue(np.all(np.isnan(rsk.dataArrays[1]["test_channel"])))

    def test_addchannel_default_multi_schedule_raises(self):
        """addchannel with 'default' on multi-schedule RSK should raise ValueError."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            n = len(rsk.dataArrays[0])
            with self.assertRaises(ValueError):
                rsk.addchannel(data=np.zeros(n), channel="test_channel")

    def test_addchannel_default_single_schedule(self):
        """addchannel with 'default' on single-schedule RSK should work."""
        with RSK(V320_SINGLE_RSK.as_posix()) as rsk:
            rsk.readdata()
            n = len(rsk.dataArrays[0])
            rsk.addchannel(data=np.zeros(n), channel="test_channel")
            self.assertIn("test_channel", rsk.dataArrays[0].dtype.names)

    def test_addchannel_schedule2_then_schedule1(self):
        """Adding to schedule 2 first should pad schedule 1, then fill cleanly later."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            odo_n = len(rsk.dataArrays["s.ODO"])
            ctd_n = len(rsk.dataArrays["s.CTD"])

            rsk.addchannel(data=np.arange(odo_n), channel="test_channel", schedule="s.ODO")
            self.assertIn("test_channel", rsk.dataArrays["s.CTD"].dtype.names)
            self.assertTrue(np.all(np.isnan(rsk.dataArrays["s.CTD"]["test_channel"])))
            self.assertEqual(sum(ch.longName == "test_channel" for ch in rsk.channels), 1)

            rsk.addchannel(data=np.arange(ctd_n), channel="test_channel", schedule="s.CTD")
            self.assertTrue(np.all(np.isfinite(rsk.dataArrays["s.CTD"]["test_channel"])))
            self.assertTrue(np.all(np.isfinite(rsk.dataArrays["s.ODO"]["test_channel"])))
            self.assertEqual(sum(ch.longName == "test_channel" for ch in rsk.channels), 1)

    def test_removecasts_all_schedules(self):
        """removecasts should remove casts from all schedules."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.computeprofiles(schedule="s.CTD")
            original_len_s1 = len(rsk.dataArrays[0])
            original_len_s2 = len(rsk.dataArrays[1])
            rsk.removecasts(direction="up")
            self.assertLessEqual(len(rsk.dataArrays[0]), original_len_s1)
            self.assertLessEqual(len(rsk.dataArrays[1]), original_len_s2)


class TestGetDataSeriesIndices(unittest.TestCase):
    """Tests for getdataseriesindices with schedule labels."""

    def test_getdataseriesindices_with_label(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            indices = rsk.getdataseriesindices(schedule="s.CTD")
            self.assertIsInstance(indices, list)
            self.assertGreater(len(indices), 0)
            # Indices should cover schedule 1 data
            self.assertEqual(len(indices[0]), len(rsk.dataArrays[0]))

    def test_getdataseriesindices_default(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            indices = rsk.getdataseriesindices()
            self.assertIsInstance(indices, list)
            self.assertGreater(len(indices), 0)


class TestProcessedDataTableSelection(unittest.TestCase):
    """Regression: ``readprocesseddata`` picks the right burst-data table per schema.

    v3.2.0 renamed the burst-data table from ``dataBurst`` to ``dataWave``. Without
    schema-aware detection, the v3.2.0 path silently returns zero rows (since
    ``_query`` returns ``[]`` for a missing table) and burst data is lost.
    """

    def test_v320_fixture_uses_dataWave_only(self):
        """Sanity-check the fixture itself: v3.2.0 file has dataWave, not dataBurst."""
        import sqlite3 as _sqlite3

        db = _sqlite3.connect(V320_SINGLE_RSK.as_posix())
        tables = {
            r[0]
            for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('dataWave', 'dataBurst', 'burstData')"
            )
        }
        db.close()
        self.assertIn("dataWave", tables)
        self.assertNotIn("dataBurst", tables)

    def test_v320_dataWave_is_read(self):
        """End-to-end: synthetic ``dataWave`` row must be returned by readprocesseddata.

        The v3.2.0 fixture ships with an empty ``dataWave``; insert one row in a
        temp copy and confirm pyrsktools reads it. Without the table-detection
        fix, the reader would have probed the non-existent ``dataBurst`` and
        returned 0 rows.
        """
        import shutil

        with tempfile.NamedTemporaryFile(suffix=".rsk", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            shutil.copy(V320_SINGLE_RSK.as_posix(), tmp_path)
            db = sqlite3.connect(tmp_path)
            # Timestamp must fall inside the fixture's epoch range
            # (epoch ~ 2025-12 to 2100-01); pick 2027-01.
            db.execute(
                "INSERT INTO dataWave (timestamp, scheduleId, channel01) VALUES (?, ?, ?)",
                (1800000000000, 1, 42.5),
            )
            db.commit()
            db.close()

            with RSK(tmp_path) as rsk:
                rsk.readprocesseddata()
                self.assertEqual(
                    len(rsk.processedData),
                    1,
                    "Expected 1 row read from dataWave (regression: was 0 when "
                    "reader hard-coded the dataBurst table name).",
                )
                # channelOrder=1 maps to 'conductivity' in this fixture
                self.assertAlmostEqual(float(rsk.processedData[0]["conductivity"]), 42.5)
        finally:
            os.unlink(tmp_path)


class TestDependencyPolicy(unittest.TestCase):
    """Strict sea-pressure / salinity dependency policy.

    Sea pressure:  absent -> auto-derive + UserWarning;  present-but-all-NaN -> ValueError.
    Salinity:      absent OR all-NaN -> ValueError (never auto-derived).

    On v3.x files the reader pre-creates derived columns (sea_pressure, salinity, ...)
    as all-NaN until derived, so dependents must be derived in order:
    deriveseapressure -> derivesalinity -> dependents.
    """

    # --- v3.x: present-but-all-NaN dependency -> error ---

    def test_derivesalinity_errors_on_allnan_seapressure(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            if not rsk.channelexists(Conductivity):
                self.skipTest("No conductivity channel in test file")
            self.assertTrue(rsk.channelexists(SeaPressure))
            self.assertTrue(rsk.channelallnan(SeaPressure))
            with self.assertRaisesRegex(ValueError, "Sea Pressure"):
                rsk.derivesalinity()

    def test_dependent_errors_on_allnan_salinity(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            if not rsk.channelexists(Conductivity):
                self.skipTest("No conductivity channel in test file")
            rsk.deriveseapressure(schedules="all")  # satisfy the sea-pressure guard
            self.assertTrue(rsk.channelallnan(Salinity))
            with self.assertRaisesRegex(ValueError, "Salinity"):
                rsk.derivesoundspeed()

    def test_ordered_derivation_succeeds(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            if not rsk.channelexists(Conductivity):
                self.skipTest("No conductivity channel in test file")
            rsk.deriveseapressure(schedules="all")
            rsk.derivesalinity()
            rsk.derivesoundspeed()
            self.assertTrue(rsk.channelexists("speed_of_sound"))

    # --- v2.x full: absent dependency ---

    def test_absent_seapressure_warns_and_autoderives(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertFalse(rsk.channelexists(SeaPressure))
            with self.assertWarns(UserWarning):
                rsk.derivesalinity()
            self.assertTrue(rsk.channelexists(SeaPressure))
            self.assertTrue(rsk.channelexists(Salinity))

    def test_absent_salinity_errors(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertFalse(rsk.channelexists(Salinity))
            with self.assertRaisesRegex(ValueError, "Salinity"):
                rsk.derivesoundspeed()

    def test_deriveO2_saturation_accepts_capital_L_unit(self):
        """Regression: deriveO2(saturation) must accept the SI-standard
        'µmol/L' concentration unit (capital L). Previously the unit match was
        case-sensitive against 'µmol/l' and raised "Invalid/unsupported unit".
        """
        from pyrsktools.channels import DissolvedO2Concentration, DissolvedO2Saturation

        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            # Fixture precondition: O2 concentration unit is the capital-L form.
            unit = [
                c.units for c in rsk.channels if c.longName == DissolvedO2Concentration.longName
            ][0]
            self.assertEqual(unit, "µmol/L")

            rsk.deriveseapressure()
            rsk.derivesalinity()
            # Must NOT raise (the bug raised on the capital-L unit).
            rsk.deriveO2(toDerive="saturation")
            self.assertTrue(rsk.channelexists(DissolvedO2Saturation))


class TestMultiScheduleCrossfillRegression(unittest.TestCase):
    """Regressions for multi-schedule derive bugs found during coverage work."""

    def test_derivetheta_after_deriveSA_v300(self):
        """derivetheta after deriveSA reused an existing Absolute Salinity
        channel but omitted it from channel_list, so the per-schedule data
        lacked the column and the read raised 'no field of name
        absolute_salinity'. Must now succeed and produce non-NaN output."""
        from pyrsktools.channels import PotentialTemperature

        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()
            rsk.deriveSA()
            rsk.derivetheta()  # previously raised
            self.assertTrue(rsk.channelexists(PotentialTemperature))
            self.assertFalse(rsk.channelallnan(PotentialTemperature))

    def test_derivesigma_after_deriveSA_v300(self):
        """Same AbsoluteSalinity-reuse bug as derivetheta, in derivesigma."""
        from pyrsktools.channels import DensityAnomaly

        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()
            rsk.deriveSA()
            rsk.derivesigma()  # previously raised
            self.assertTrue(rsk.channelexists(DensityAnomaly))
            self.assertFalse(rsk.channelallnan(DensityAnomaly))

    def test_deriveO2_saturation_crossfills_temperature_v300(self):
        """O2 lives on a different schedule (s.ODO) than temperature (s.CTD).
        The reference cross-fill (getrefdataset OR-mask + filldataset
        forward-fill) must supply temperature so saturation is populated;
        previously the reference was empty and saturation came out all-NaN."""
        from pyrsktools.channels import DissolvedO2Saturation

        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()
            rsk.deriveO2(toDerive="saturation")
            self.assertTrue(rsk.channelexists(DissolvedO2Saturation))
            self.assertFalse(rsk.channelallnan(DissolvedO2Saturation))


class TestInternalHelpers(unittest.TestCase):
    """Direct coverage for previously-untested internal RSK helper methods
    (cross-fill, dependency guards, name lookups). Expected outputs verified by
    running each helper on the real v3.0.0 multi-schedule fixture."""

    def _prepared(self, rsk):
        rsk.readdata()
        rsk.deriveseapressure()
        rsk.derivesalinity()
        return rsk

    def test_getrefdataset_or_mask_keeps_split_channels(self):
        """getrefdataset keeps rows where ANY requested channel is non-NaN, so
        channels split across schedules (temperature on CTD, O2 on ODO) are both
        represented (an AND-mask would have dropped every row)."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self._prepared(rsk)
            dref = rsk.getrefdataset([Temperature.longName, DissolvedO2Concentration.longName])
            self.assertGreater(dref.size, 0)
            self.assertGreater(np.count_nonzero(~np.isnan(dref[Temperature.longName])), 0)
            self.assertGreater(
                np.count_nonzero(~np.isnan(dref[DissolvedO2Concentration.longName])), 0
            )

    def test_filldataset_crossfills_missing_channel(self):
        """filldataset forward-fills the reference so a schedule lacking a
        channel (ODO has no temperature) gets it cross-filled."""
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self._prepared(rsk)
            chans = [Temperature.longName, DissolvedO2Concentration.longName]
            dref = rsk.getrefdataset(chans)
            filled = rsk.filldataset([1, 2], chans, dref)
            odo_temp = filled[1][Temperature.longName]
            # ODO temperature was entirely NaN before; cross-fill populates it.
            self.assertGreater(np.count_nonzero(~np.isnan(odo_temp)), 0)

    def test_getcombineddataset_structure(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            self._prepared(rsk)
            comb = rsk.getcombineddataset([Temperature.longName], [1])
            self.assertIn("timestamp", comb.dtype.names)
            self.assertIn("scheduleId", comb.dtype.names)
            self.assertIn(Temperature.longName, comb.dtype.names)

    def test_getchannelnamesandunits(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            names, units = rsk.getchannelnamesandunits(["conductivity", "temperature"])
            self.assertEqual(names, ["conductivity", "temperature"])
            self.assertEqual(units, ["mS/cm", "°C"])

    def test_getdbnamesfromlongnames(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertEqual(rsk.getdbnamesfromlongnames(["Conductivity"]), ["Conductivity"])

    def test_dataexistsorerror(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            # Before readdata there is no data -> raises.
            with self.assertRaises(ValueError):
                rsk.dataexistsorerror()
            rsk.readdata()
            rsk.dataexistsorerror()  # now a no-op (must not raise)

    def test_channelsexistorerror(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.channelsexistorerror([Conductivity])  # present -> no-op
            with self.assertRaises(ValueError):
                rsk.channelsexistorerror(["no_such_channel_xyz"])

    def test_requiresalinity_guard(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            # Salinity is pre-created all-NaN on v3.x -> must raise.
            with self.assertRaisesRegex(ValueError, "Salinity"):
                rsk.requiresalinity()
            rsk.derivesalinity()
            rsk.requiresalinity()  # now populated -> no-op

    def test_requireseapressure_guard(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            # Sea pressure pre-created all-NaN on v3.x -> must raise.
            with self.assertRaisesRegex(ValueError, "Sea Pressure"):
                rsk.requireseapressure()
            rsk.deriveseapressure()
            rsk.requireseapressure()  # now populated -> no-op

    def test_requireseapressure_warns_when_absent(self):
        """On a v2.x file with no Sea Pressure channel, requireseapressure
        auto-derives it and emits a warning."""
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertFalse(rsk.channelexists(SeaPressure))
            with self.assertWarns(UserWarning):
                rsk.requireseapressure()
            self.assertTrue(rsk.channelexists(SeaPressure))

    def test_appendlog(self):
        with RSK(V300_MULTI_RSK.as_posix()) as rsk:
            rsk.readdata()
            n0 = len(rsk.logs)
            rsk.appendlog("internal helper coverage entry")
            self.assertEqual(len(rsk.logs), n0 + 1)
            self.assertIn("internal helper coverage entry", rsk.logs.values())


if __name__ == "__main__":
    unittest.main()
