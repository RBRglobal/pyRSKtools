#!/usr/bin/env python3
"""
Tests for pyRSKtools RSK export methods.
"""
# Standard/external imports
import unittest
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
import inspect
from random import randint

# Module imports
from pyrsktools import RSK, utils
from pyrsktools.channels import *
from pyrsktools.datatypes import *
from common import GOLDEN_RSK
from common import MATLAB_RSK, MATLAB_DATA_DIR


class TestExport(unittest.TestCase):
    OUTPUT_DIR = "/tmp"

    def test_RSK2CSV(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()

            # Test 1: test that all arguments works
            # TODO: add additional tests here, this just just that it actually runs unless
            # the tester manually examines the output
            rsk.RSK2CSV(
                outputDir=self.OUTPUT_DIR, channels=["temperature", "pressure"], profiles=[0, 2]
            )

            # Test 2: test data is same length when exporting the entire struct to CSV
            rsk.RSK2CSV(outputDir=self.OUTPUT_DIR)
            expectedOutputFile = f"{self.OUTPUT_DIR}/{MATLAB_RSK.stem}.csv"
            self.assertTrue(os.path.isfile(expectedOutputFile))

            with open(expectedOutputFile, "r") as fd:
                reader = csv.reader(fd)
                csvDataSize = sum(
                    1 for row in reader if len(row) > 0 and not row[0].startswith("//")
                )
                self.assertEqual(rsk.data.size, csvDataSize)

    def test_RSK2RSK(self):
        outputDir = "/tmp"

        attrs = {
            "instrumentSensors",
            "ranging",
            "deployment",
            "channels",
            "calibrations",
            "schedule",
            "scheduleInfo",
            "parameters",
            "version",
            "appSettings",
            "instrument",
            "epoch",
            "instrumentChannels",
            "parameterKeys",
            "power",
            "processedData",
            "data",
        }

        with RSK(MATLAB_RSK.as_posix(), readHiddenChannels=True) as rsk:
            rsk.readdata()
            rsk.readprocesseddata()
            suffix = randint(0, 1000000)
            generatedRskName = rsk.RSK2RSK(outputDir=outputDir, suffix=f"{suffix}")

            with RSK(f"{outputDir}/{generatedRskName}", readHiddenChannels=True) as rskReloaded:
                rskReloaded.readdata()
                rskReloaded.readprocesseddata()

                for attr in attrs:
                    if isinstance(getattr(rsk, attr), np.ndarray):
                        rskArray = getattr(rsk, attr)
                        rskReloadedArray = getattr(rskReloaded, attr)
                        if attr == "data":
                            allequal = np.all(
                                [
                                    np.allclose(
                                        rskArray[name], rskReloadedArray[name], equal_nan=True
                                    )
                                    for name in rsk.channelNames
                                ]
                            )
                        elif attr == "processedData":
                            allequal = np.all(
                                [
                                    np.allclose(
                                        rskArray[name], rskReloadedArray[name], equal_nan=True
                                    )
                                    for name in rsk.processedChannelNames
                                ]
                            )
                        else:
                            raise ValueError(f"Unknown array attribute: {attr}")

                        self.assertTrue(allequal)
                    else:
                        self.assertEqual(getattr(rsk, attr), getattr(rskReloaded, attr))

                # RSK2RSK is v2-only and always writes the EPdesktop type; the
                # source version is preserved.
                self.assertEqual(rskReloaded.dbInfo.version, rsk.dbInfo.version)
                self.assertEqual(rskReloaded.dbInfo.type, "EPdesktop")

    def test_RSK2RSK_called_twice_in_same_process(self):
        # Regression test for RSKTOOLS-472: _STATIC_TABLE_MAP was mutated by
        # create_rsk_table_map, so the second RSK2RSK call in the same process
        # tripped an assertion because leftover "channel**" columns from the
        # first RSK accumulated in the shared blueprint. We exercise this by
        # calling RSK2RSK on two different RSKs where the second has a proper
        # subset of the first's channel IDs — without the fix, the assertion
        # `1 + len(channelNames) == len(columns)` fails on the second call.
        outputDir = self.OUTPUT_DIR
        suffix = randint(0, 1_000_000)
        rsk_paths = [GOLDEN_RSK, MATLAB_RSK]  # first has more channel IDs
        for i, path in enumerate(rsk_paths):
            with RSK(path.as_posix(), readHiddenChannels=True) as rsk:
                rsk.readdata()
                rsk.readprocesseddata()
                name = rsk.RSK2RSK(outputDir=outputDir, suffix=f"{suffix}_{i}")
                self.assertTrue(os.path.isfile(f"{outputDir}/{name}"))

    def test_RSK2RSK_added_channel_has_ruskin_metadata(self):
        # Regression: a channel added in memory (e.g. via addchannel) must be
        # written into instrumentChannels + ranging and given a label on export,
        # else Ruskin (which enumerates channels from instrumentChannels and
        # requires a matching ranging row) silently hides it. RSK2RSKFULL does
        # the equivalent for the 3.0.0+ schema.
        import sqlite3

        suffix = randint(0, 1_000_000)
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.addchannel(
                data=np.zeros(rsk.data.size, dtype=np.float64),
                channel="my_derived_channel",
                units="°C",
                isMeasured=0,
                isDerived=1,
            )
            newID = next(c.channelID for c in rsk.channels if c.longName == "my_derived_channel")
            name = rsk.RSK2RSK(outputDir=self.OUTPUT_DIR, suffix=f"{suffix}")

        con = sqlite3.connect(f"{self.OUTPUT_DIR}/{name}")
        try:
            ic = con.execute(
                "SELECT channelStatus FROM instrumentChannels WHERE channelID = ?", (newID,)
            ).fetchall()
            rng = con.execute(
                "SELECT channelID FROM ranging WHERE channelID = ?", (newID,)
            ).fetchall()
            label = con.execute(
                "SELECT label FROM channels WHERE channelID = ?", (newID,)
            ).fetchone()[0]
        finally:
            con.close()

        self.assertEqual(len(ic), 1, "added channel missing from instrumentChannels")
        self.assertEqual(ic[0][0], 0, "added channel should be visible (channelStatus == 0)")
        self.assertEqual(len(rng), 1, "added channel missing from ranging")
        self.assertTrue(label, "added channel should have a non-empty label")


if __name__ == "__main__":
    unittest.main()
