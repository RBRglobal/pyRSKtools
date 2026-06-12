#!/usr/bin/env python3
"""
Tests for pyRSKtools internally used reader classes.
"""

# Standard/external imports
import unittest
import sqlite3
import numpy as np

# Module imports
from pyrsktools import RSK, utils
from pyrsktools.readers import load_reader, RSKv300Reader, RSKv320Reader
from common import RSK_FILES, GOLDEN_RSK, GOLDEN_RSK_TYPE, GOLDEN_RSK_VERSION
from common import V300_MULTI_RSK, V320_SINGLE_RSK


class TestRead(unittest.TestCase):
    def test_reader(self):
        # Open the RSK (sqlite3) file
        db = sqlite3.connect(f"file:{GOLDEN_RSK.as_posix()}?mode=ro", uri=True)
        dbInfo, reader = load_reader(db)
        self.assertEqual(dbInfo.type, "EPdesktop")
        # List of tuples containing known longName and _dbName
        names = [
            ("conductivity", "Conductivity"),
            ("temperature", "Temperature"),
            ("pressure", "Pressure"),
            ("sea_pressure", "Sea pressure"),
            ("depth", "Depth"),
            ("salinity", "Salinity"),
            ("speed_of_sound", "Speed of sound"),
            ("specific_conductivity", "Specific conductivity"),
            ("tidal_slope", "Tidal slope"),
            ("significant_wave_height", "Significant wave height"),
            ("significant_wave_period", "Significant wave period"),
            ("one_tenth_wave_height", "1/10 wave height"),
            ("one_tenth_wave_period", "1/10 wave period"),
            ("maximum_wave_height", "Maximum wave height"),
            ("maximum_wave_period", "Maximum wave period"),
            ("average_wave_height", "Average wave height"),
            ("average_wave_period", "Average wave period"),
            ("wave_energy", "Wave energy"),
        ]
        for i, channel in enumerate(reader.channels()):
            self.assertEqual(channel.longName, names[i][0])
            self.assertEqual(channel._dbName, names[i][1])

        db.close()

    def test_full_reader(self):
        pass

    def test_epdesktop_reader(self):
        pass

    def test_v300_reader(self):
        """Test v3.0.0 reader: channels, deployment, epoch from v3.0.0 schema."""
        db = sqlite3.connect(f"file:{V300_MULTI_RSK.as_posix()}?mode=ro", uri=True)
        dbInfo, reader = load_reader(db)

        self.assertIsInstance(reader, RSKv300Reader)
        self.assertEqual(dbInfo.version, "3.0.0")

        # Channels
        channels = reader.channels()
        self.assertIsNotNone(channels)
        self.assertGreater(len(channels), 0)
        for ch in channels:
            self.assertIsNotNone(ch.channelID)
            self.assertIsNotNone(ch.longName)
            self.assertIsNotNone(ch.shortName)

        # Deployment (from dataset table in v3.0.0)
        deployment = reader.deployment()
        self.assertIsNotNone(deployment)
        self.assertIsNotNone(deployment.deploymentID)
        self.assertIsNotNone(deployment.instrumentID)

        # Epoch (from dataset table in v3.0.0)
        epoch = reader.epoch()
        self.assertIsNotNone(epoch)
        self.assertIsInstance(epoch.startTime, np.datetime64)
        self.assertIsInstance(epoch.endTime, np.datetime64)

        db.close()

    def test_v320_reader(self):
        """Test v3.2.0 reader: channels with nature field, schedule with gate."""
        db = sqlite3.connect(f"file:{V320_SINGLE_RSK.as_posix()}?mode=ro", uri=True)
        dbInfo, reader = load_reader(db)

        self.assertIsInstance(reader, RSKv320Reader)

        # Channels - should handle 'nature' field
        channels = reader.channels()
        self.assertIsNotNone(channels)
        self.assertGreater(len(channels), 0)
        for ch in channels:
            self.assertIsNotNone(ch.channelID)
            self.assertIsNotNone(ch.longName)
            # isMeasured/isDerived should be derived from 'nature'
            self.assertIn(ch.isMeasured, [0, 1, True, False])
            self.assertIn(ch.isDerived, [0, 1, True, False])

        # Schedule - gate should come from dataset table in v3.2.0
        schedule = reader.schedule()
        self.assertIsNotNone(schedule)
        self.assertEqual(schedule.scheduleID, 1)

        db.close()

    def test_channel_order_populated(self):
        """channelOrder is populated from instrumentChannel for v3.0.0+ RSKs."""
        for rsk_path in [V300_MULTI_RSK, V320_SINGLE_RSK]:
            db = sqlite3.connect(rsk_path.as_posix())
            dbInfo, reader = load_reader(db)
            channels = reader.channels()
            for ch in channels:
                self.assertIsNotNone(
                    ch.channelOrder,
                    f"channelOrder is None for {ch.shortName} in {rsk_path.name}",
                )
                self.assertEqual(ch._col_index, ch.channelOrder)
            db.close()

    def test_v300_data_scheduleId_conditional(self):
        """[H5 regression] v300 reader._data() filters by schedule correctly."""
        db = sqlite3.connect(f"file:{V300_MULTI_RSK.as_posix()}?mode=ro", uri=True)
        dbInfo, reader = load_reader(db)

        channels = reader.channels()
        epoch = reader.epoch()

        # Read schedule 1 data (default)
        data1 = reader.data(channels, epoch.startTime, epoch.endTime)
        self.assertIsNotNone(data1)
        self.assertEqual(len(data1), 18912)

        # Read schedule 2 data
        data2 = reader.data(channels, epoch.startTime, epoch.endTime, schedule=2)
        self.assertIsNotNone(data2)
        self.assertEqual(len(data2), 2364)

        # Verify different row counts
        self.assertNotEqual(len(data1), len(data2))

        db.close()


if __name__ == "__main__":
    unittest.main()
