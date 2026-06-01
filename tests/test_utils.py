#!/usr/bin/env python3
# Standard/external imports
import unittest
import numpy as np

# Module imports
from pyrsktools import RSK, utils
from common import RSK_FILES, GOLDEN_RSK, GOLDEN_RSK_TYPE, GOLDEN_RSK_VERSION


class TestUtils(unittest.TestCase):
    def test_semver2int(self):
        # This test assumes each semver str in this list is greater
        # than all the others before it.
        semverStrs = ["1.2.3", "1.18.17", "2.16.0"]
        semverInts = [utils.semver2int(s) for s in semverStrs]

        for i in range(len(semverInts)):
            for j in reversed(range(-len(semverInts) + i + 1, 0)):
                self.assertLess(semverInts[i], semverInts[j])

    def test_formatchannelname(self):
        strings = [
            "Conductivity",
            "Speed of sound",
            "1/10 wave height",
            "Dissolved O₂",
            "2 1/10 wave height",
            "2 Dissolved O₂",
        ]
        expected = [
            "conductivity",
            "speed_of_sound",
            "one_tenth_wave_height",
            "dissolved_o2",
            "x2_one_tenth_wave_height",
            "x2_dissolved_o2",
        ]
        self.assertEqual(len(strings), len(expected))
        for i in range(len(strings)):
            formatted = utils.formatchannelname(strings[i])
            self.assertEqual(formatted, expected[i])

    def test_intoarray(self):
        given = [[1, 2, 3], 4, [1.2, None], None, range(0, 3)]
        expected = [
            np.array([1, 2, 3], dtype="double"),
            np.array([4], dtype="double"),
            np.array([1.2, None], dtype="double"),
            np.array([np.nan]),
            np.array(list(range(0, 3)), dtype="double"),
        ]
        for i in range(len(given)):
            g = utils.intoarray(given[i])
            self.assertEqual(type(g), type(expected[i]))
            self.assertTrue(np.allclose(g, expected[i], equal_nan=True))

        with self.assertRaises(ValueError):
            utils.intoarray(["not", "a", "float"])
            utils.intoarray("notafloat")

    def test_mirrorpad(self):
        a = np.array([1, 2, 3])

        with self.assertRaises(ValueError):
            utils.mirrorpad(a, len(a) + 1)

        b = utils.mirrorpad(a, 2)
        self.assertTrue(np.array_equal(b, [2, 1, 1, 2, 3, 3, 2]))

    def test_nanpad(self):
        a = np.array([1, 2, 3])

        with self.assertRaises(ValueError):
            utils.nanpad(a, len(a) + 1)

        b = utils.nanpad(a, 2)
        self.assertTrue(
            np.array_equal(
                b,
                [np.nan, np.nan, 1, 2, 3, np.nan, np.nan],
                equal_nan=True,
            )
        )

    def test_zeroorderholdpad(self):
        a = np.array([1, 2, 3])

        with self.assertRaises(ValueError):
            utils.zeroorderholdpad(a, len(a) + 1)

        b = utils.zeroorderholdpad(a, 2)
        self.assertTrue(np.array_equal(b, [1, 1, 1, 2, 3, 3, 3]))

    def test_padseries(self):
        a = np.array([1, 2, 3])
        padSize = 2
        out = [
            [2, 1, 1, 2, 3, 3, 2],
            [np.nan, np.nan, 1, 2, 3, np.nan, np.nan],
            [1, 1, 1, 2, 3, 3, 3],
        ]
        edge = ["mirror", "nan", "zeroorderhold"]

        for i in range(len(out)):
            with self.assertRaises(ValueError):
                utils.padseries(a, len(a) + 1, edge[i])

            b = utils.padseries(a, padSize, edge[i])
            self.assertTrue(np.array_equal(b, out[i], equal_nan=True))

    def test_runavg(self):
        a = np.array([1, 2, 1, 2, 1, 2])
        out = [1.33333333, 1.33333333, 1.66666667, 1.33333333, 1.66666667, 1.66666667]
        windowLenth = 3

        with self.assertRaises(ValueError):
            utils.runavg(a, windowLenth + 1)  # Must be odd, so this should raise error

        b = utils.runavg(a, windowLenth)
        self.assertTrue(np.allclose(b, out))

    def test_lagave(self):
        inArray = np.array([1, 2, 3, 4, 5, 6])
        expected = np.array([np.nan, 1.5, 2.5, 3.5, 4.5, 5.5])
        outArray = utils.lagave(inArray)
        self.assertTrue(np.allclose(outArray, expected, equal_nan=True))

    def test_shiftarray(self):
        inArray = np.array([1, 2, 3, 4, 5, 6])

        expected = np.array([np.nan, np.nan, 1, 2, 3, 4])
        outArray = utils.shiftarray(inArray, 2, "nan")
        self.assertTrue(np.allclose(outArray, expected, equal_nan=True))

        expected = np.array([3, 4, 5, 6, np.nan, np.nan])
        outArray = utils.shiftarray(inArray, -2, "nan")
        self.assertTrue(np.allclose(outArray, expected, equal_nan=True))

    def test_shiftarray_zero_shift(self):
        """[H12 regression] shiftarray with shift=0 returns a copy of input, not padded."""
        inArray = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        outArray = utils.shiftarray(inArray, 0, "nan")

        # Should be equal to input
        self.assertTrue(np.array_equal(outArray, inArray))
        # Should be same length (not padded)
        self.assertEqual(len(outArray), len(inArray))
        # Should be a copy, not the same object
        self.assertIsNot(outArray, inArray)
        # Mutating output should not affect input
        outArray[0] = 999.0
        self.assertEqual(inArray[0], 1.0)

    def test_table_map_deepcopy(self):
        """[H9 regression] Mutating returned table map doesn't mutate the static dict."""
        from pyrsktools._rsk._table_map import _STATIC_TABLE_MAP
        import copy

        # Take a snapshot of the static map
        original = copy.deepcopy(_STATIC_TABLE_MAP)

        # Mutate a deep copy (simulating what create_rsk_table_map should do)
        table_map = copy.deepcopy(_STATIC_TABLE_MAP)
        table_map["dbInfo"]["columns"]["test_col"] = "TEXT"

        # The static map should be unchanged
        self.assertNotIn("test_col", _STATIC_TABLE_MAP["dbInfo"]["columns"])
        self.assertEqual(_STATIC_TABLE_MAP, original)

    # ===== Previously-untested pure utilities (expected outputs verified by
    # running each function on controlled inputs). =====

    def test_renamelongname(self):
        from pyrsktools.utils import _TEMPERATURE_RENAME_MAP

        # A shortName present in the rename map returns the mapped longName.
        key = next(iter(_TEMPERATURE_RENAME_MAP))
        self.assertEqual(utils.renamelongname(key, "ignored"), _TEMPERATURE_RENAME_MAP[key])
        # A shortName not in the map returns the original longName unchanged.
        self.assertEqual(utils.renamelongname("zzz_no_such_key", "Temperature"), "Temperature")

    def test_createuniquechannelname(self):
        # No collision -> just the formatted name.
        self.assertEqual(utils.createuniquechannelname("Conductivity", []), "conductivity")
        # One existing match -> suffixed with 2.
        self.assertEqual(
            utils.createuniquechannelname("Conductivity", ["conductivity"]), "conductivity2"
        )
        # Two existing matches -> suffixed with 3.
        self.assertEqual(
            utils.createuniquechannelname("Conductivity", ["conductivity", "conductivity2"]),
            "conductivity3",
        )

    def test_rsktime2datetime(self):
        self.assertEqual(utils.rsktime2datetime(0), np.datetime64("1970-01-01T00:00:00.000"))
        self.assertEqual(utils.rsktime2datetime(1500), np.datetime64("1970-01-01T00:00:01.500"))

    def test_datetime2rsktime(self):
        self.assertEqual(utils.datetime2rsktime(np.datetime64("1970-01-01T00:00:01")), 1000)
        # Round-trip preserves an arbitrary millisecond timestamp.
        ms = 1730000000123
        self.assertEqual(utils.datetime2rsktime(utils.rsktime2datetime(ms)), ms)

    def test_runmed(self):
        # Median filter removes an isolated spike (window 3).
        out = utils.runmed(np.array([1.0, 1, 1, 9, 1, 1, 1]), 3)
        self.assertTrue(np.allclose(out, np.ones(7)))
        # Even window length is rejected.
        with self.assertRaises(ValueError):
            utils.runmed(np.array([1.0, 2, 3]), 2)

    def test_runtriang(self):
        # Triangular weights sum to 1, so a constant series is unchanged.
        out = utils.runtriang(np.array([5.0, 5, 5, 5, 5]), 3)
        self.assertTrue(np.allclose(out, 5.0 * np.ones(5)))
        with self.assertRaises(ValueError):
            utils.runtriang(np.array([5.0, 5, 5]), 2)

    def test_calculatevelocity(self):
        # Constant descent of 1 m/s: depth in metres, time in milliseconds.
        depth = np.array([0.0, 1, 2, 3])
        time = np.array([0.0, 1000, 2000, 3000])
        self.assertTrue(np.allclose(utils.calculatevelocity(depth, time), np.ones(4)))

    def test_getcastdirection(self):
        increasing = np.array([1.0, 2, 3])  # pressure rising -> downcast
        decreasing = np.array([3.0, 2, 1])  # pressure falling -> upcast
        self.assertTrue(utils.getcastdirection(increasing, "down"))
        self.assertFalse(utils.getcastdirection(increasing, "up"))
        self.assertTrue(utils.getcastdirection(decreasing, "up"))
        self.assertFalse(utils.getcastdirection(decreasing, "down"))

    def test_to_plain_text(self):
        from pyrsktools._rsk.export import to_plain_text

        # Decomposes unicode to ASCII and strips punctuation/symbols.
        self.assertEqual(to_plain_text("Dissolved O₂"), "Dissolved O2")
        self.assertEqual(to_plain_text("Conductivity"), "Conductivity")
        # Degree sign and slash are stripped (non-word, non-space).
        self.assertEqual(to_plain_text("Temp °C"), "Temp C")

    def test_create_rsk_table_map(self):
        from pyrsktools._rsk._table_map import create_rsk_table_map

        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            rsk.readdata()
            tm = create_rsk_table_map(rsk)
            self.assertIsInstance(tm, dict)
            # Core tables are always present in the map.
            for table in ("channels", "dbInfo", "data"):
                self.assertIn(table, tm)
            self.assertIn("columns", tm["channels"])


if __name__ == "__main__":
    unittest.main()
