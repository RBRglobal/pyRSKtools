#!/usr/bin/env python3
"""Tests for RSKTOOLS-465 barometric correction feature."""
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from pyrsktools import RSK
from pyrsktools import channels
from pyrsktools.channels import AtmosphericPressure, SeaPressure, Pressure, Depth
from pyrsktools.datatypes import Barometer, BarometerData
from pyrsktools._rsk.other import _parse_barometer_csv
from pyrsktools.utils import semver2int


def _rsk2rskfull_to(rsk, out_path) -> None:
    """Export via RSK2RSKFULL to an exact ``out_path`` using the 1.2.0 API.

    RSK2RSKFULL takes the original file as ``inputPath`` and writes to
    ``outputDir`` with a generated ``<stem>_<suffix>.rsk`` name; this helper
    runs it into ``out_path``'s directory and renames the result onto
    ``out_path`` so tests can assert against a fixed path.
    """
    out_path = Path(out_path)
    name = rsk.RSK2RSKFULL(inputPath=rsk.filename, outputDir=out_path.parent.as_posix())
    produced = out_path.parent / name
    if out_path.exists():
        out_path.unlink()
    produced.replace(out_path)


RSK_TESTS_DIR = Path(__file__).parent / "rsks" / "rsktools"
MARINE_PRE = RSK_TESTS_DIR / "RSK-13583-pre-barometer.rsk"
MARINE_GOLDEN = RSK_TESTS_DIR / "RSK-13583-golden.rsk"
BAROMETER_RSK = RSK_TESTS_DIR / "RBRbarometer_partial.rsk"
BAROMETER_CSV = RSK_TESTS_DIR / "csv" / "barometer-partial.csv"
# Schema 2.18.2, dbType=full, carries a non-derived pres24 channel (2021 data).
V2_FULL_RSK = RSK_TESTS_DIR / "ful_cont_2.18.2_profiling.rsk"

# RSKTOOLS-465 real Ruskin goldens (corrected by Ruskin 2.26). Two sets:
# SL4 = RBRsolo Gen4 (v3 path), SL3 = Gen3 (v2 path). Each set has the marine
# deployment to correct, Ruskin's corrected output, and the barometer source.
SL4_UNC = RSK_TESTS_DIR / "baro_sl4_uncorrected_full_3.3.0.rsk"
SL4_COR = RSK_TESTS_DIR / "baro_sl4_corrected_full_3.3.0.rsk"
SL4_SRC = RSK_TESTS_DIR / "baro_sl4_source_full_3.2.0.rsk"
SL3_UNC = RSK_TESTS_DIR / "baro_sl3_uncorrected_EPd_2.18.2.rsk"
SL3_COR = RSK_TESTS_DIR / "baro_sl3_corrected_EPd_2.19.0.rsk"  # schema 2.19.0 (no reader yet)
SL3_SRC = RSK_TESTS_DIR / "baro_sl3_source_full_3.2.0.rsk"


class TestImportBarometerSmoke(unittest.TestCase):
    def test_module_imports(self):
        self.assertTrue(BAROMETER_RSK.exists(), f"missing fixture {BAROMETER_RSK}")
        self.assertTrue(MARINE_PRE.exists(), f"missing fixture {MARINE_PRE}")
        self.assertTrue(MARINE_GOLDEN.exists(), f"missing fixture {MARINE_GOLDEN}")


class TestAtmosphericPressureChannel(unittest.TestCase):
    def test_channel_attributes(self):
        # shortName=pres002, longName='Atmospheric pressure',
        # unit='dbar', nature='measured'. _dbName mirrors the longName (matches the
        # 'Atmospheric pressure' string Ruskin writes into the channel.longName column).
        ch = AtmosphericPressure
        self.assertEqual(ch.shortName, "pres002")
        self.assertEqual(ch.units, "dbar")
        # longName conventionally lowercase_underscore in pyRSKtools; _dbName is the
        # Ruskin-facing label.
        self.assertEqual(ch.longName, "atmospheric_pressure")
        self.assertEqual(ch._dbName, "Atmospheric pressure")


class TestBarometerDataclasses(unittest.TestCase):
    def test_barometer_fields(self):
        b = Barometer(
            id=1,
            serialId="0",
            name="mensor.612676.Barometer",
            sourceFile=r"C:\\Users\\foo\\barometer.rsk",
            importTimestamp=1779387742499,
        )
        self.assertEqual(b.id, 1)
        self.assertEqual(b.serialId, "0")
        self.assertEqual(b.name, "mensor.612676.Barometer")
        self.assertEqual(b.sourceFile, r"C:\\Users\\foo\\barometer.rsk")
        self.assertEqual(b.importTimestamp, 1779387742499)

    def test_barometer_data_fields(self):
        bd = BarometerData(
            id=1,
            barometerId=1,
            timestamp=1773950520750,
            pressure=10.1325,
        )
        self.assertEqual(bd.id, 1)
        self.assertEqual(bd.barometerId, 1)
        self.assertEqual(bd.timestamp, 1773950520750)
        self.assertEqual(bd.pressure, 10.1325)


class TestRSKBarometerDefaults(unittest.TestCase):
    def test_fresh_rsk_has_no_barometer(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            self.assertIsNone(rsk.barometer)
            self.assertEqual(list(rsk.barometerData), [])


from pyrsktools._rsk._table_map import _STATIC_TABLE_MAP_v300


class TestTableMapRegistration(unittest.TestCase):
    def test_barometer_table_registered(self):
        self.assertIn("barometer", _STATIC_TABLE_MAP_v300)
        cols = _STATIC_TABLE_MAP_v300["barometer"]["columns"]
        self.assertEqual(
            list(cols.keys()), ["id", "serialId", "name", "sourceFile", "importTimestamp"]
        )
        self.assertIn("PRIMARY KEY", cols["id"])

    def test_barometer_data_table_registered(self):
        self.assertIn("barometerData", _STATIC_TABLE_MAP_v300)
        cols = _STATIC_TABLE_MAP_v300["barometerData"]["columns"]
        self.assertEqual(list(cols.keys()), ["id", "barometerId", "timestamp", "pressure"])
        self.assertIn("NOT NULL", cols["barometerId"])
        self.assertIn(
            "REFERENCES barometer(id)", _STATIC_TABLE_MAP_v300["barometerData"]["constraints"][0]
        )

    def test_barometer_data_index_registered(self):
        self.assertIn(
            "idx_barometerData_timestamp",
            _STATIC_TABLE_MAP_v300["barometerData"].get("indexes", {}),
        )

    def test_runtime_table_map_includes_barometer(self):
        from pyrsktools._rsk._table_map import create_rsk_table_map_v300

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            tmap = create_rsk_table_map_v300(rsk)
        self.assertIn("barometer", tmap)
        self.assertIn("barometerData", tmap)


import numpy as np


def _lookup_pk(rsk, key, default=None):
    """Helper: look up a value from rsk.parameterKeys by key name."""
    for pk in rsk.parameterKeys or []:
        if pk.key == key:
            return pk.value
    return default


class TestImportBarometerStub(unittest.TestCase):
    def test_method_exists(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            self.assertTrue(callable(getattr(rsk, "importbarometer", None)))
            self.assertTrue(callable(getattr(rsk, "removebarometer", None)))


class TestImportBarometerTupleSource(unittest.TestCase):
    """Tuple source: (timestamps_utc_ns, pressures_dbar). No file I/O."""

    def _make_tuple_covering(self, rsk, value=10.10):
        """Build a constant-pressure barometer tuple covering ALL marine schedules (UTC ns).

        Uses two bracketing timestamps (first and last UTC ms across all
        schedules) so np.interp receives a properly sorted xp and every
        marine sample falls within the source window (no fallback is applied).
        Uses _read_offset_from_utc_ms so the UTC offset is read from whichever
        table the RSK fixture stores OFFSET_FROM_UTC in, with the correct sign.
        """
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        offset_ms = _read_offset_from_utc_ms(rsk)
        # Find the global min and max native ms across all non-None schedules.
        all_native_ms = np.concatenate(
            [da["timestamp"].astype("int64") for da in rsk.dataArrays if da is not None]
        )
        utc_min = int(all_native_ms.min()) + offset_ms
        utc_max = int(all_native_ms.max()) + offset_ms
        # Two-point constant source: sorted, spans the full marine window.
        ts_utc_ns = np.array([utc_min * 10**6, utc_max * 10**6], dtype="int64")
        p = np.full(2, value, dtype="float64")
        return ts_utc_ns, p

    def test_tuple_source_populates_barometer_and_data(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            ts, p = self._make_tuple_covering(rsk, value=10.10)
            rsk.importbarometer(source=(ts, p))
            self.assertIsNotNone(rsk.barometer)
            self.assertEqual(rsk.barometer.serialId, "")
            self.assertEqual(rsk.barometer.sourceFile, "")
            self.assertGreater(rsk.barometer.importTimestamp, 0)
            # One barometerData row per marine sample on the FIRST
            # pressure-bearing schedule only (single-schedule scope,
            # mirroring Ruskin's readMarineSamples). Schedules whose pressure
            # column is all-NaN (e.g. chlorophyll-only) are not eligible.
            from pyrsktools._rsk._utils import _schedule_has_pressure

            first_idx = next(
                i
                for i, da in enumerate(rsk.dataArrays)
                if da is not None and _schedule_has_pressure(da)
            )
            expected_n = len(rsk.dataArrays[first_idx])
            self.assertEqual(len(rsk.barometerData), expected_n)
            # all applied patm = the constant we set
            applied = np.array([bd.pressure for bd in rsk.barometerData])
            np.testing.assert_allclose(applied, 10.10, rtol=1e-6)

    def test_double_import_blocked(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            ts, p = self._make_tuple_covering(rsk)
            rsk.importbarometer(source=(ts, p))
            with self.assertRaisesRegex(RuntimeError, "already attached"):
                rsk.importbarometer(source=(ts, p))


class TestSingleScheduleScope(unittest.TestCase):
    """The correction applies to exactly ONE
    schedule: the first, in schedule order, with finite pressure samples
    (mirrors Ruskin's readMarineSamples). Additional pressure-bearing
    schedules are left uncorrected and a warning names the corrected one.
    """

    def _make_tuple_covering(self, rsk, value=10.10):
        """Constant-pressure tuple source spanning the full marine range (UTC ns)."""
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        offset_ms = _read_offset_from_utc_ms(rsk)
        all_native_ms = np.concatenate(
            [da["timestamp"].astype("int64") for da in rsk.dataArrays if da is not None]
        )
        utc_min = int(all_native_ms.min()) + offset_ms
        utc_max = int(all_native_ms.max()) + offset_ms
        ts_utc_ns = np.array([utc_min * 10**6, utc_max * 10**6], dtype="int64")
        p = np.full(2, value, dtype="float64")
        return ts_utc_ns, p

    def _add_second_pressure_schedule(self, rsk):
        """Fabricate a second pressure-bearing schedule by cloning the first.

        The MARINE_PRE fixture has exactly one pressure schedule (index 0,
        'sch_Pressure'); duplicating its dataArray/Schedule/ScheduleInfo gives
        an in-memory RSK with two pressure-bearing schedules.
        """
        from dataclasses import replace

        rsk.dataArrays.append(rsk.dataArrays[0].copy())
        rsk.schedules.append(replace(rsk.schedules[0], scheduleID=99, label="sch_Pressure2"))
        rsk.scheduleInfos.append(replace(rsk.scheduleInfos[0], scheduleID=99))
        rsk.scheduleNumber = len(rsk.schedules)

    def test_second_pressure_schedule_left_uncorrected(self):
        from unittest.mock import patch

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            self._add_second_pressure_schedule(rsk)
            ts, p = self._make_tuple_covering(rsk)
            with patch.object(RSK, "printwarning") as warn:
                rsk.importbarometer(source=(ts, p))
            # barometerData covers ONLY the first pressure schedule's samples —
            # not doubled by the fabricated second pressure schedule.
            self.assertEqual(len(rsk.barometerData), len(rsk.dataArrays[0]))
            warn.assert_called_once()

    def test_warning_names_corrected_schedule(self):
        from unittest.mock import patch

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            first_label = rsk.schedules[0].label
            self._add_second_pressure_schedule(rsk)
            ts, p = self._make_tuple_covering(rsk)
            with patch.object(RSK, "printwarning") as warn:
                rsk.importbarometer(source=(ts, p))
            warn.assert_called_once()
            message = warn.call_args[0][0]
            self.assertIn(f"'{first_label}'", message)
            self.assertIn("Multiple pressure-bearing schedules", message)
            self.assertIn("left uncorrected", message)

    def test_uncorrected_pressure_schedule_gets_constant_patm_not_nan(self):
        # RSKTOOLS-482 regression: a SECOND pressure-bearing schedule whose sample
        # times differ from the corrected schedule's has no barometerData rows, so
        # the barometer join misses every sample. It must fall back to constant
        # atmospheric pressure (i.e. left uncorrected) rather than producing an
        # all-NaN sea pressure for that schedule.
        from unittest.mock import patch

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            self._add_second_pressure_schedule(rsk)
            # The pressure clone is appended last (the fixture's other schedules
            # carry no pressure). Shift its timestamps by +1 h so none of them are
            # keys in barometerData (which is built from the first schedule only).
            clone_idx = len(rsk.dataArrays) - 1
            shifted = rsk.dataArrays[clone_idx].copy()
            shifted["timestamp"] = shifted["timestamp"] + np.timedelta64(1, "h")
            rsk.dataArrays[clone_idx] = shifted
            raw_clone = shifted[Pressure.longName].copy()

            ts, p = self._make_tuple_covering(rsk, value=10.10)
            with patch.object(RSK, "printwarning"):
                rsk.importbarometer(source=(ts, p))
            rsk.deriveseapressure()  # patm=None -> barometer path

            sp0 = rsk.dataArrays[0][SeaPressure.longName]
            sp_clone = rsk.dataArrays[clone_idx][SeaPressure.longName]
            # corrected schedule: barometer (10.10 dbar) subtracted
            self.assertTrue(np.all(np.isfinite(sp0)))
            # uncorrected pressure schedule: finite everywhere its pressure is
            # finite (constant-patm fallback), NOT all-NaN.
            finite_p = np.isfinite(raw_clone)
            self.assertTrue(finite_p.any())
            self.assertTrue(np.all(np.isfinite(sp_clone[finite_p])))


class TestDeriveSeaPressureWithBarometer(unittest.TestCase):
    def _make_tuple_covering(self, rsk, value=9.5):
        """Build a constant-pressure barometer tuple covering the entire marine range.

        Uses _read_offset_from_utc_ms so the offset is read from whichever
        table the RSK fixture actually stores OFFSET_FROM_UTC in (parameterKey
        or setting), with the correct sign convention already applied.
        """
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        ts_native_ms = rsk.dataArrays[0]["timestamp"].astype("int64")
        offset_ms = _read_offset_from_utc_ms(rsk)
        ts_utc_ms = ts_native_ms + offset_ms
        ts_utc_ns = (ts_utc_ms * 10**6).astype("int64")
        p = np.full(ts_utc_ns.shape, value, dtype="float64")
        return ts_utc_ns, p

    def test_auto_apply_when_patm_none(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            ts_utc_ns, p = self._make_tuple_covering(rsk, value=9.5)
            rsk.importbarometer(source=(ts_utc_ns, p))
            rsk.deriveseapressure()  # patm=None -> should use imported barometer
            sp = rsk.dataArrays[0][SeaPressure.longName]
            raw = rsk.dataArrays[0][Pressure.longName]
            np.testing.assert_allclose(sp, raw - 9.5, rtol=1e-9)

    def test_explicit_patm_overrides_barometer(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            ts_utc_ns, p = self._make_tuple_covering(rsk, value=9.5)
            rsk.importbarometer(source=(ts_utc_ns, p))
            rsk.deriveseapressure(patm=10.1)  # explicit -> barometer ignored
            sp = rsk.dataArrays[0][SeaPressure.longName]
            raw = rsk.dataArrays[0][Pressure.longName]
            np.testing.assert_allclose(sp, raw - 10.1, rtol=1e-9)

    def test_varying_pressure_resolves_correctly_via_dict_join(self):
        """Regression: with the truncation bug, all marine samples shared one
        truncated key; only the last BarometerData row for that key survived
        the dict-join, so SeaPressure was wrong for varying-pressure barometers."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            # Linearly varying source pressure across the marine timespan.
            marine_ts_native_ms = rsk.dataArrays[0]["timestamp"].astype("int64")
            # Real UTC ms = local + correction. For OFFSET_FROM_UTC=-4:
            # correction = -(-4) * 3_600_000 = +14_400_000 ms.
            offset_ms = +14_400_000
            marine_utc_ms = marine_ts_native_ms + offset_ms
            ts_utc_ns = (marine_utc_ms * 10**6).astype("int64")
            # Vary pressure linearly from 9.0 to 11.0 across the window.
            p = np.linspace(9.0, 11.0, ts_utc_ns.size).astype("float64")
            rsk.importbarometer(source=(ts_utc_ns, p))
            rsk.deriveseapressure()
            sp = rsk.dataArrays[0][SeaPressure.longName]
            raw = rsk.dataArrays[0][Pressure.longName]
            # SeaPressure = raw - varying_p, so diff = raw - sp = applied patm.
            # The applied patm varies linearly, so max-min should be ~ 2.0 dbar.
            diff = raw - sp
            self.assertGreater(
                diff.max() - diff.min(),
                1.5,
                "If the truncation bug recurs, diff will be constant (all samples "
                "share one collapsed key, only the last write survives).",
            )


class TestRemoveBarometer(unittest.TestCase):
    """Tests for rsk.removebarometer()."""

    def _make_tuple_covering(self, rsk, value=10.10):
        """Build a constant-pressure barometer tuple covering the entire marine range (UTC ns)."""
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        ts_native_ms = rsk.dataArrays[0]["timestamp"].astype("int64")
        offset_ms = _read_offset_from_utc_ms(rsk)
        ts_utc_ms = ts_native_ms + offset_ms
        ts_utc_ns = (ts_utc_ms * 10**6).astype("int64")
        p = np.full(ts_utc_ns.shape, value, dtype="float64")
        return ts_utc_ns, p

    def test_remove_clears_state(self):
        """import → removebarometer → barometer is None, barometerData is empty,
        sea pressure and depth re-derived with the legacy constant."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            raw_pressure = rsk.data[Pressure.longName].copy()
            ts, p = self._make_tuple_covering(rsk)
            rsk.importbarometer(source=(ts, p))
            self.assertIsNotNone(rsk.barometer)
            rsk.removebarometer()
            self.assertIsNone(rsk.barometer)
            self.assertEqual(list(rsk.barometerData), [])
            # Sea pressure re-derived via the legacy constant-atmosphere path
            # (no ATMOSPHERE parameter on this fixture → 10.1325 dbar, plain float).
            np.testing.assert_allclose(
                rsk.data[SeaPressure.longName], raw_pressure - 10.1325, rtol=1e-9
            )
            # The fixture has a pre-existing depth channel (dpth000) — depth is
            # recomputed from the refreshed sea pressure, not left stale/NaN.
            self.assertTrue(np.isfinite(rsk.data[Depth.longName]).all())

    def test_remove_rederives_depth_only_if_present(self):
        """A removal must not introduce a depth channel that was never there."""
        import numpy.lib.recfunctions as rfn

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            # Strip the pre-existing depth channel BEFORE import.
            rsk.channels = [c for c in rsk.channels if c.longName != Depth.longName]
            for i in range(len(rsk.dataArrays)):
                da = rsk.dataArrays[i]
                if da is not None and Depth.longName in da.dtype.names:
                    rsk.dataArrays[i] = rfn.drop_fields(da, Depth.longName, usemask=False)
            ts, p = self._make_tuple_covering(rsk)
            rsk.importbarometer(source=(ts, p))
            rsk.removebarometer()
            # Sea pressure re-derived, but no depth channel was (re)introduced.
            self.assertNotIn(Depth.longName, [c.longName for c in rsk.channels])
            for da in rsk.dataArrays:
                if da is not None:
                    self.assertNotIn(Depth.longName, da.dtype.names)

    def test_remove_log_line(self):
        """The removal log line is appended when the re-derive ran."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            ts, p = self._make_tuple_covering(rsk)
            rsk.importbarometer(source=(ts, p))
            rsk.removebarometer()
            self.assertIn(
                "Imported barometer removed; sea_pressure and depth re-derived "
                "with constant atmospheric pressure",
                rsk.logs.values(),
            )

    def test_remove_noop_when_nothing_attached(self):
        """removebarometer on a fresh RSK must not raise and must leave barometer as None."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            # No readdata, no importbarometer — barometer starts as None
            self.assertIsNone(rsk.barometer)
            rsk.removebarometer()  # must not raise
            self.assertIsNone(rsk.barometer)

    def test_re_import_after_remove(self):
        """import → remove → import again must succeed (guard not tripped after removal)."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            ts, p = self._make_tuple_covering(rsk)
            rsk.importbarometer(source=(ts, p))
            rsk.removebarometer()
            rsk.importbarometer(source=(ts, p))
            self.assertIsNotNone(rsk.barometer)


class TestImportBarometerRSKSource(unittest.TestCase):
    def test_import_from_rsk_path(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            self.assertIsNotNone(rsk.barometer)
            self.assertEqual(rsk.barometer.serialId, "0")
            self.assertEqual(rsk.barometer.name, "mensor.612676.Barometer")
            self.assertEqual(rsk.barometer.sourceFile, str(BAROMETER_RSK))
            # One barometerData row per marine pressure sample across ALL
            # the corrected (first pressure-bearing) schedule.
            from pyrsktools._rsk._utils import _schedule_has_pressure

            total_marine_n = sum(
                len(da) for da in rsk.dataArrays if da is not None and _schedule_has_pressure(da)
            )
            self.assertEqual(len(rsk.barometerData), total_marine_n)

    def test_import_from_open_rsk_instance(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with RSK(str(BAROMETER_RSK)) as src:
                src.readdata()
                rsk.importbarometer(source=src)
            self.assertIsNotNone(rsk.barometer)
            self.assertEqual(rsk.barometer.serialId, "0")

    def test_tz_auto_detect_yields_expected_overlap(self):
        # Marine RSK: EDT (OFFSET_FROM_UTC=-4.0). Barometer source: UTC.
        # Auto-detect should align them into a partial overlap.
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            # Inspect only the first marine schedule's applied patm values
            n_schedule0 = len(rsk.dataArrays[0])
            applied_sched0 = np.array([bd.pressure for bd in rsk.barometerData[:n_schedule0]])
            # A partial overlap yields varying in-overlap values; if the tz
            # alignment failed there would be no overlap and every sample
            # would hold a single closest reading.
            self.assertGreater(
                np.unique(applied_sched0).size, 2, "expected varying in-overlap samples"
            )
            # Tails hold the source's first/last readings (10.0743 / 10.0732).
            self.assertEqual(applied_sched0[0], 10.0743)
            self.assertEqual(applied_sched0[-1], 10.0732)
            # Total samples on first marine schedule = 2454 (fixture-known)
            self.assertEqual(n_schedule0, 2454)


class TestSameRSKSource(unittest.TestCase):
    """Same-RSK channel source — a pyRSKtools extension
    (Ruskin's workflow explicitly ignores its case 2a)."""

    def test_same_rsk_channel_by_shortname(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source="pres000")
            self.assertIsNotNone(rsk.barometer)
            # Metadata: name = the channel's longName; serial = own instrument;
            # no source file (the source is this RSK itself).
            self.assertEqual(rsk.barometer.name, "pressure")
            self.assertEqual(rsk.barometer.serialId, str(rsk.instrument.serialID))
            self.assertEqual(rsk.barometer.sourceFile, "")
            # Self-correction: the applied patm interpolates the RSK's own
            # pressure at its own timestamps, i.e. applied == raw pressure,
            # so sea pressure ~= 0 everywhere on the pressure schedule.
            rsk.deriveseapressure()
            sp = rsk.dataArrays[0][SeaPressure.longName]
            np.testing.assert_allclose(sp, 0.0, atol=1e-9)

    def test_same_rsk_channel_by_longname(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source="pressure")
            self.assertIsNotNone(rsk.barometer)
            self.assertEqual(rsk.barometer.name, "pressure")
            self.assertEqual(rsk.barometer.serialId, str(rsk.instrument.serialID))
            self.assertEqual(rsk.barometer.sourceFile, "")
            rsk.deriveseapressure()
            sp = rsk.dataArrays[0][SeaPressure.longName]
            np.testing.assert_allclose(sp, 0.0, atol=1e-9)

    def test_same_rsk_derived_channel_rejected(self):
        # The MARINE_PRE fixture carries pres001/sea_pressure with isDerived=1
        # straight after readdata — a pres* name match that fails the
        # measured-only eligibility rule.
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            derived = next(ch for ch in rsk.channels if ch.shortName == "pres001")
            self.assertTrue(derived.isDerived, "fixture sanity: pres001 must be derived")
            with self.assertRaises(ValueError) as cm:
                rsk.importbarometer(source="pres001")
            msg = str(cm.exception)
            self.assertIn("derived", msg)
            self.assertIn("pres001", msg)

    def test_unmatched_string_lists_source_shapes(self):
        # A plain string naming no channel lands on the final dispatch error,
        # which must mention all four accepted source shapes.
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with self.assertRaises(ValueError) as cm:
                rsk.importbarometer(source="nonsense")
            msg = str(cm.exception)
            self.assertIn(".csv", msg)
            self.assertIn(".rsk", msg)
            self.assertIn("hannel", msg)  # 'channel'/'Channel'
            self.assertIn("tuple", msg)


class TestTailFilling(unittest.TestCase):
    """Tails are always filled with the nearest source reading held constant
    (Ruskin removed the user-selectable extrapolation policy — RSK-14005/14006)."""

    @classmethod
    def setUpClass(cls):
        import sqlite3

        # Read the source's edge readings and time range straight from the
        # fixture, independent of the import pipeline under test. The source
        # fixture has an empty `setting` table (offset 0), so its native
        # timestamps are already true UTC ms — directly comparable to
        # BarometerData.timestamp.
        conn = sqlite3.connect(f"file:{BAROMETER_RSK.as_posix()}?mode=ro", uri=True)
        try:
            cls.src_first_p = conn.execute(
                "SELECT channel01 FROM data ORDER BY timestamp LIMIT 1"
            ).fetchone()[0]
            cls.src_last_p = conn.execute(
                "SELECT channel01 FROM data ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()[0]
            cls.src_min_utc_ms, cls.src_max_utc_ms = conn.execute(
                "SELECT MIN(timestamp), MAX(timestamp) FROM data"
            ).fetchone()
        finally:
            conn.close()

    def test_pre_tail_holds_first_reading(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            pre = np.array(
                [bd.pressure for bd in rsk.barometerData if bd.timestamp < self.src_min_utc_ms]
            )
            self.assertGreater(pre.size, 0, "expected marine samples before the overlap")
            np.testing.assert_array_equal(pre, self.src_first_p)

    def test_post_tail_holds_last_reading(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            post = np.array(
                [bd.pressure for bd in rsk.barometerData if bd.timestamp > self.src_max_utc_ms]
            )
            self.assertGreater(post.size, 0, "expected marine samples after the overlap")
            np.testing.assert_array_equal(post, self.src_last_p)

    def test_extrapolation_kwarg_removed(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with self.assertRaises(TypeError):
                rsk.importbarometer(source=str(BAROMETER_RSK), extrapolation="default_patm")


class TestRegionRows(unittest.TestCase):
    """Ruskin no longer writes CORRECTED/UNCORRECTED region rows on barometer
    correction (clarified 2026-06-15, Jira RSKTOOLS-465); importbarometer must
    not add any."""

    def test_no_barometer_regions_written(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            before = [r for r in rsk.regions if r.type in ("CORRECTED", "UNCORRECTED")]
            self.assertEqual(before, [])
            rsk.importbarometer(source=str(BAROMETER_RSK))
            after = [r for r in rsk.regions if r.type in ("CORRECTED", "UNCORRECTED")]
            self.assertEqual(after, [], "importbarometer must not write barometer regions")


class TestExclusionRegions(unittest.TestCase):
    """Ruskin RSK-14004: source samples falling inside any
    EXCLUSION region of the source file are dropped before interpolation;
    np.interp bridges interior gaps linearly and the closest-hold covers
    truncated ends."""

    def _tmp_copy(self):
        import shutil
        import tempfile

        tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        # Leading underscore marks a scratch output written to a temp dir,
        # not a committed fixture.
        tmp = Path(tmpdir) / "_barometer-exclusion.rsk"
        shutil.copy(BAROMETER_RSK, tmp)
        return tmp

    @staticmethod
    def _poison_and_exclude(con, t_lo, t_hi):
        """Set the window's pressure to a wild value AND mark it EXCLUSION.

        The source fixture is very smooth (~0.001 dbar variation), so a failed
        filter would otherwise be near-invisible; 99.9 dbar inside the excluded
        window guarantees divergence if the filter does not run."""
        con.execute(
            "UPDATE data SET channel01 = 99.9 WHERE timestamp BETWEEN ? AND ?",
            (t_lo, t_hi),
        )
        con.execute(
            "INSERT INTO region (datasetId, type, tstamp1, tstamp2, label, description, "
            "collapsed) VALUES (1, 'EXCLUSION', ?, ?, 'Exclusion', '', 0)",
            (t_lo, t_hi),
        )
        con.commit()

    def test_excluded_samples_bridged_linearly(self):
        import sqlite3

        tmp = self._tmp_copy()
        con = sqlite3.connect(tmp.as_posix())
        try:
            ts = [row[0] for row in con.execute("SELECT timestamp FROM data ORDER BY timestamp")]
            t_lo, t_hi = ts[100], ts[200]  # mid-series window
            self._poison_and_exclude(con, t_lo, t_hi)
            # Expected basis: the exclusion-filtered source series. The source
            # fixture has offset 0, so native ms are already true UTC ms.
            src_rows = con.execute(
                "SELECT timestamp, channel01 FROM data WHERE timestamp < ? OR timestamp > ? "
                "ORDER BY timestamp",
                (t_lo, t_hi),
            ).fetchall()
        finally:
            con.close()

        src_ts = np.array([r[0] for r in src_rows], dtype="int64")
        src_p = np.array([r[1] for r in src_rows], dtype="float64")

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=tmp.as_posix())
            applied = np.array([bd.pressure for bd in rsk.barometerData], dtype="float64")
            bts = np.array([bd.timestamp for bd in rsk.barometerData], dtype="int64")

        # Guard against a vacuous pass: marine samples actually fall strictly
        # inside the excluded window.
        inside = (bts > t_lo) & (bts < t_hi)
        self.assertGreater(int(inside.sum()), 0)
        # If the filter failed, in-window applied values would be pulled
        # toward the poisoned 99.9 dbar.
        self.assertTrue(np.all(applied < 50.0))
        # Output equals np.interp over the exclusion-filtered series: interior
        # gap bridged linearly between the last sample before t_lo and the
        # first after t_hi (np.interp's left/right defaults give the tails).
        expected = np.interp(bts, src_ts, src_p)
        np.testing.assert_allclose(applied, expected, rtol=0, atol=1e-12)

    def test_exclusion_at_series_end_holds_nearest(self):
        import sqlite3

        tmp = self._tmp_copy()
        con = sqlite3.connect(tmp.as_posix())
        try:
            ts = [row[0] for row in con.execute("SELECT timestamp FROM data ORDER BY timestamp")]
            t_lo, t_hi = ts[-50], ts[-1]  # exclusion covers the LAST 50 rows
            self._poison_and_exclude(con, t_lo, t_hi)
            last_kept_ts, last_kept_p = con.execute(
                "SELECT timestamp, channel01 FROM data WHERE timestamp < ? "
                "ORDER BY timestamp DESC LIMIT 1",
                (t_lo,),
            ).fetchone()
        finally:
            con.close()

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=tmp.as_posix())
            post = np.array(
                [bd.pressure for bd in rsk.barometerData if bd.timestamp > last_kept_ts]
            )
        # Everything after the last NON-excluded source sample holds its
        # reading (closest-hold), not the poisoned excluded values.
        self.assertGreater(post.size, 0, "expected marine samples after the truncated source end")
        np.testing.assert_array_equal(post, last_kept_p)


class TestNoOverlapRaises(unittest.TestCase):
    """Ruskin RSK-14007 (clarified 2026-06-15): when the source and marine time
    ranges do not overlap at all, the correction is rejected outright —
    importbarometer raises and nothing is attached."""

    def test_disjoint_ranges_raise_and_attach_nothing(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            marine_native_ms = rsk.dataArrays[0]["timestamp"].astype("int64")
            offset_ms = +14_400_000  # OFFSET_FROM_UTC=-4.0 on this fixture
            marine_min_utc_ms = int(marine_native_ms.min()) + offset_ms
            # Tuple source entirely BEFORE the marine range, constant 9.9 dbar.
            src_utc_ms = np.array(
                [marine_min_utc_ms - 1_000_000_000, marine_min_utc_ms - 900_000_000],
                dtype="int64",
            )
            ts_utc_ns = src_utc_ms * 10**6
            p = np.full(2, 9.9, dtype="float64")
            with self.assertRaises(ValueError) as ctx:
                rsk.importbarometer(source=(ts_utc_ns, p))
            self.assertIn("does not overlap", str(ctx.exception))
            # Rejected outright: no barometer state, no pres002 channel, no regions.
            self.assertIsNone(rsk.barometer)
            self.assertFalse(rsk.barometerData)
            self.assertNotIn("pres002", [ch.shortName for ch in rsk.channels])
            self.assertEqual([r for r in rsk.regions if r.type in ("CORRECTED", "UNCORRECTED")], [])


class TestPres002Channel(unittest.TestCase):
    """pres002 channel row added to self.channels on importbarometer."""

    def test_pres002_appears_in_channels(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            sn = [ch.shortName for ch in rsk.channels]
            self.assertIn("pres002", sn)
            ch = next(c for c in rsk.channels if c.shortName == "pres002")
            self.assertEqual(ch._dbName, "Atmospheric pressure")

    def test_pres002_not_duplicated_on_second_import(self):
        """After remove + re-import, only one pres002 entry must exist."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            rsk.removebarometer()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            sn = [ch.shortName for ch in rsk.channels]
            self.assertEqual(sn.count("pres002"), 1)


class TestInstrumentChannelRow(unittest.TestCase):
    """instrumentChannel row for pres002 with sentinel values."""

    def test_pres002_instrument_channel_row(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            pres002_ch = next(c for c in rsk.channels if c.shortName == "pres002")
            rows = [ic for ic in rsk.instrumentChannels if ic.channelID == pres002_ch.channelID]
            self.assertEqual(len(rows), 1)
            ic = rows[0]
            self.assertEqual(ic.channelStatus, 0)


class TestSchPatmSchedule(unittest.TestCase):
    """sch_patm schedule + ContinuousInfo appended."""

    def test_sch_patm_appended(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            n_before = len(rsk.schedules)
            rsk.importbarometer(source=str(BAROMETER_RSK))
            labels = [s.label for s in rsk.schedules if s]
            self.assertIn("sch_patm", labels)
            self.assertEqual(len(rsk.schedules), n_before + 1)
            sch = next(s for s in rsk.schedules if s and s.label == "sch_patm")
            self.assertEqual(sch.mode, "continuous")
            # ContinuousInfo for the new schedule, samplingPeriod=250 like the marine pressure schedule
            info = next(
                si for si in rsk.scheduleInfos if si is not None and si.scheduleID == sch.scheduleID
            )
            self.assertEqual(info.samplingPeriod, 250)


class TestSchPatmDataRows(unittest.TestCase):
    """sch_patm data array populated with partial denormalisation."""

    def test_sch_patm_data_rows(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            sch_idx = next(i for i, s in enumerate(rsk.schedules) if s and s.label == "sch_patm")
            sch_data = rsk.dataArrays[sch_idx]
            # Find the primary pressure schedule
            from pyrsktools._rsk._utils import _schedule_has_pressure

            marine_idx = next(
                i
                for i, da in enumerate(rsk.dataArrays)
                if da is not None and i != sch_idx and _schedule_has_pressure(da)
            )
            marine_data = rsk.dataArrays[marine_idx]
            self.assertEqual(len(sch_data), len(marine_data))
            # atmospheric_pressure column must exist
            self.assertIn("atmospheric_pressure", sch_data.dtype.names)
            # atmospheric_pressure values must be finite (closest reading fills tails)
            self.assertTrue(np.all(np.isfinite(sch_data["atmospheric_pressure"])))
            # Pressure (measured) is NaN in sch_patm
            if Pressure.longName in sch_data.dtype.names:
                self.assertTrue(np.all(np.isnan(sch_data[Pressure.longName])))

    def test_atm_pressure_nan_on_existing_schedules(self):
        """After importbarometer, existing schedules get a NaN atmospheric_pressure column."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            # schedule index 0 is the original marine schedule
            da = rsk.dataArrays[0]
            self.assertIn("atmospheric_pressure", da.dtype.names)
            self.assertTrue(np.all(np.isnan(da["atmospheric_pressure"])))


class TestRemoveBarometerFullCleanup(unittest.TestCase):
    """removebarometer drops ALL in-memory artefacts."""

    def test_remove_drops_all_artefacts(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            # Baseline snapshots
            n_schedules_before = len(rsk.schedules)
            n_channels_before = len(rsk.channels)
            n_instrument_channels_before = len(rsk.instrumentChannels)
            n_data_arrays_before = len(rsk.dataArrays)
            n_regions_before = len(rsk.regions)
            rsk.importbarometer(source=str(BAROMETER_RSK))
            # Confirm artefacts added
            self.assertEqual(len(rsk.schedules), n_schedules_before + 1)
            # Now un-apply
            rsk.removebarometer()
            # Everything reverted
            self.assertIsNone(rsk.barometer)
            self.assertEqual(list(rsk.barometerData), [])
            self.assertNotIn("pres002", [c.shortName for c in rsk.channels])
            self.assertNotIn("sch_patm", [s.label for s in rsk.schedules if s])
            self.assertEqual(len(rsk.regions), n_regions_before)
            self.assertEqual(len(rsk.schedules), n_schedules_before)
            self.assertEqual(len(rsk.channels), n_channels_before)
            self.assertEqual(len(rsk.instrumentChannels), n_instrument_channels_before)
            self.assertEqual(len(rsk.dataArrays), n_data_arrays_before)
            # atmospheric_pressure column also removed from remaining arrays
            for da in rsk.dataArrays:
                if da is not None:
                    self.assertNotIn("atmospheric_pressure", da.dtype.names)


class TestImportBarometerCSV(unittest.TestCase):
    def test_csv_source_auto_detect(self):
        if not BAROMETER_CSV.exists():
            self.skipTest("CSV fixture not present in tests/rsks/rsktools/csv/")
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_CSV))
            self.assertIsNotNone(rsk.barometer)
            self.assertEqual(rsk.barometer.serialId, "")
            self.assertEqual(rsk.barometer.name, "barometer-partial.csv")
            applied = np.array([bd.pressure for bd in rsk.barometerData])
            # Same shape as the RSK source: 2454 rows (one per marine pressure sample)
            self.assertEqual(applied.size, 2454)
            # All finite: tails hold the closest source reading (first/last CSV
            # values, 10.0743 / 10.0732); the overlap interpolates between.
            self.assertTrue(np.all(np.isfinite(applied)))
            self.assertEqual(applied[0], 10.0743)
            self.assertEqual(applied[-1], 10.0732)
            self.assertGreater(np.unique(applied).size, 2, "expected varying in-overlap samples")


class TestCSVHintsOverride(unittest.TestCase):
    def test_csv_hints_override(self):
        if not BAROMETER_CSV.exists():
            self.skipTest("CSV fixture not present in tests/rsks/rsktools/csv/")
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(
                source=str(BAROMETER_CSV),
                csv_hints={
                    "has_header": True,
                    "time_format": "%Y-%m-%dT%H:%M:%S.%fZ",
                    "pressure_units": "dbar",
                },
            )
            applied = np.array([bd.pressure for bd in rsk.barometerData])
            self.assertEqual(applied.size, 2454)


class TestCSVParserRuskinParity(unittest.TestCase):
    """CSV parser parity with Ruskin's CsvBarometerReader (RSKTOOLS-465 chunk 5)."""

    def _write_csv(self, text):
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
        tmp.write(text)
        tmp.close()
        self.addCleanup(os.unlink, tmp.name)
        return tmp.name

    @staticmethod
    def _utc_ms(*args):
        return int(datetime(*args, tzinfo=timezone.utc).timestamp() * 1000)

    def test_psi_factor_exact(self):
        # psi-magnitude values (12 <= |p| < 20) convert with Ruskin's exact
        # 0.6894757 factor. The CSV brackets the whole marine range, so every
        # applied value is the constant 14.7 psi -> dbar product.
        path = self._write_csv("2026-03-19T19:00:00Z,14.7\n" "2026-03-19T23:00:00Z,14.7\n")
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=path)
            applied = np.array([bd.pressure for bd in rsk.barometerData])
            self.assertEqual(applied.size, 2454)
            expected = 14.7 * 0.6894757
            self.assertTrue(np.all(applied == expected))

    def test_named_columns_swapped(self):
        # Header names drive column selection: pressure in col 0, time in col 1.
        path = self._write_csv(
            "pressure,timestamp\n" "10.5,2026-03-19T16:02:00Z\n" "10.7,2026-03-19T16:02:01Z\n"
        )
        ts, p, _ = _parse_barometer_csv(path)
        self.assertEqual(list(p), [10.5, 10.7])
        base = self._utc_ms(2026, 3, 19, 16, 2, 0)
        self.assertEqual(list(ts), [base, base + 1000])

    def test_header_token_unit_beats_magnitude(self):
        # Values ~10 would magnitude-detect as dbar, but the 'kpa' header
        # token wins -> x0.1.
        path = self._write_csv(
            "time,pressure_kpa\n" "2026-03-19T16:02:00Z,10.0\n" "2026-03-19T16:02:01Z,10.4\n"
        )
        _, p, _ = _parse_barometer_csv(path)
        self.assertEqual(list(p), [10.0 * 0.1, 10.4 * 0.1])

    def test_token_bounding(self):
        # 'bar' embedded in 'barometric' is NOT a unit token; detection falls
        # through to magnitude (~10 -> dbar, x1).
        path = self._write_csv(
            "time,barometric_pressure\n" "2026-03-19T16:02:00Z,10.5\n" "2026-03-19T16:02:01Z,10.6\n"
        )
        _, p, _ = _parse_barometer_csv(path)
        self.assertEqual(list(p), [10.5, 10.6])

    def test_epoch_seconds_and_ms(self):
        # 10-digit -> epoch seconds x1000; 13-digit (>9_999_999_999) -> epoch
        # ms as-is. Rows are one second apart.
        path = self._write_csv("1742414640,10.1\n" "1742414641000,10.2\n")
        ts, _, _ = _parse_barometer_csv(path)
        self.assertEqual(list(ts), [1742414640000, 1742414641000])

    def test_offset_timestamp(self):
        # +05:00 offset shifts to UTC: 16:02 +05:00 == 11:02 Z.
        path = self._write_csv("2026-03-19T16:02:00+05:00,10.1\n" "2026-03-19T11:02:00Z,10.2\n")
        ts, _, _ = _parse_barometer_csv(path)
        self.assertEqual(ts[0], ts[1])
        self.assertEqual(ts[0], self._utc_ms(2026, 3, 19, 11, 2, 0))

    def test_naive_timestamp_uses_source_tz_offset(self):
        # RSKTOOLS-482: a naive CSV timestamp is interpreted in the source tz when
        # source_tz_offset_hours is given (OFFSET_FROM_UTC convention: -4 => local
        # is UTC-4, so 16:02 local == 20:02 UTC). Without it, naive == UTC.
        path = self._write_csv("2026-03-19T16:02:00,10.1\n")
        ts_utc, _, _ = _parse_barometer_csv(path, None, -4.0)
        self.assertEqual(ts_utc[0], self._utc_ms(2026, 3, 19, 20, 2, 0))
        ts_default, _, _ = _parse_barometer_csv(path)
        self.assertEqual(ts_default[0], self._utc_ms(2026, 3, 19, 16, 2, 0))

    def test_explicit_offset_ignores_source_tz(self):
        # An explicit tz in the string wins over source_tz_offset_hours.
        path = self._write_csv("2026-03-19T16:02:00+05:00,10.1\n")
        ts, _, _ = _parse_barometer_csv(path, None, -4.0)
        self.assertEqual(ts[0], self._utc_ms(2026, 3, 19, 11, 2, 0))

    def test_nine_digit_fraction(self):
        # Ruskin allows up to 9 fractional digits; we truncate to micro-,
        # then milli-seconds.
        path = self._write_csv("2026-03-19T16:02:00.123456789Z,10.1\n")
        ts, _, _ = _parse_barometer_csv(path)
        self.assertEqual(ts[0], self._utc_ms(2026, 3, 19, 16, 2, 0) + 123)

    def test_hpa_hint_rejected(self):
        # hPa is not a Ruskin unit; the error names the four valid units.
        path = self._write_csv("2026-03-19T16:02:00Z,10.1\n")
        with self.assertRaises(ValueError) as ctx:
            _parse_barometer_csv(path, {"pressure_units": "hPa"})
        msg = str(ctx.exception)
        for unit in ("bar", "dbar", "kpa", "psi"):
            self.assertIn(f"'{unit}'", msg)

    def test_slash_dates_rejected(self):
        # Slash dates are not Ruskin-supported; no strptime fallback remains.
        path = self._write_csv("2026/03/19 16:02:00,10.1\n")
        with self.assertRaises(ValueError) as ctx:
            _parse_barometer_csv(path, {"has_header": False})
        self.assertIn("Cannot parse timestamp", str(ctx.exception))


class TestBarometerPersistenceRoundtrip(unittest.TestCase):
    def test_read_golden_fixture_populates_barometer(self):
        # The golden is the 2026-05-22 Ruskin export, which was created from
        # the CSV source (barometer-partial.csv) rather than the RSK source.
        # serialId is therefore empty, and name is the CSV filename.
        with RSK(MARINE_GOLDEN.as_posix()) as rsk:
            rsk.readdata()
            self.assertIsNotNone(rsk.barometer)
            self.assertEqual(rsk.barometer.serialId, "")
            self.assertEqual(rsk.barometer.name, "barometer-partial.csv")
            self.assertEqual(len(rsk.barometerData), 2454)
            # First barometerData timestamp matches the golden directly
            self.assertEqual(rsk.barometerData[0].timestamp, 1773950520750)

    def test_read_golden_fixture_populates_channel_group_family(self):
        # The 2026-05-22 golden exercises the full channelGroup linkage tables
        # added by importbarometer (gr_patm + linkage rows). Loading must
        # populate self.channelGroups / channelGroupChannels /
        # scheduleChannelGroups.
        with RSK(MARINE_GOLDEN.as_posix()) as rsk:
            rsk.readdata()
            cg_labels = sorted(cg.label for cg in rsk.channelGroups)
            self.assertEqual(cg_labels, sorted(["gr_Pressure", "gr_RBRcoda_chl-a", "gr_patm"]))
            self.assertEqual(len(rsk.channelGroupChannels), 5)
            self.assertEqual(len(rsk.scheduleChannelGroups), 3)
            # pres002 instrumentChannel row carries the sentinel fields verbatim.
            pres002_ch = next(c for c in rsk.channels if c.shortName == "pres002")
            ic = next(ic for ic in rsk.instrumentChannels if ic.channelID == pres002_ch.channelID)
            self.assertEqual(ic.activeCalibrationId, 0)
            self.assertEqual(ic.label, "")
            self.assertEqual(ic.moduleId, 0)
            self.assertEqual(ic.moduleAddress, "0")
            self.assertEqual(ic.mode, "None")
            self.assertEqual(ic.gain, 0.0)

    def test_read_older_schema_leaves_barometer_unset(self):
        # MARINE_PRE is schema 3.2.0, no barometer tables
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            self.assertIsNone(rsk.barometer)
            self.assertEqual(list(rsk.barometerData), [])


class TestGoldenFixtureParity(unittest.TestCase):
    """Parity tests against the 2026-05-22 Ruskin CSV-source export.

    The golden predates Ruskin's removal of the user-selectable extrapolation
    policy (RSK-14005/14006): it was exported with default_patm on the
    pre-tail and closest_reading on the post-tail. The post-tail therefore
    already matches the new always-closest-reading behaviour; the pre-tail
    (and the region descriptions) do not. Until a fresh golden is exported
    (tracked on RSKTOOLS-465), policy-dependent values are asserted computationally and
    the policy-independent tables stay byte-equal.
    """

    def _emit(self, out_path: Path) -> None:
        if out_path.exists():
            out_path.unlink()
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_CSV))
            rsk.deriveseapressure()
            _rsk2rskfull_to(rsk, out_path)

    def test_byte_parity_with_golden_for_schedule_tables(self):
        import sqlite3

        out = Path("/tmp/parity_schedule.rsk")
        self._emit(out)
        ours = sqlite3.connect(out.as_posix())
        golden = sqlite3.connect(MARINE_GOLDEN.as_posix())
        # These 8 policy-independent tables must be byte-identical: every row,
        # every column. Excludes `barometer` (sourceFile + importTimestamp are
        # intrinsically per-run), the channel `data` table (timestamp encoding
        # + huge size), and `region` (stale descriptions in the golden — see
        # the class docstring; asserted computationally below).
        for tbl in (
            "dbInfo",
            "channel",
            "instrumentChannel",
            "schedule",
            "scheduleContinuous",
            "channelGroup",
            "channelGroupChannel",
            "scheduleChannelGroup",
        ):
            o = ours.execute(f"SELECT * FROM {tbl} ORDER BY 1").fetchall()
            g = golden.execute(f"SELECT * FROM {tbl} ORDER BY 1").fetchall()
            self.assertEqual(o, g, f"{tbl} diverged from golden")
        ours.close()
        golden.close()

    def test_barometer_data_matches_golden_except_pre_tail(self):
        import sqlite3

        out = Path("/tmp/parity_bdata.rsk")
        self._emit(out)
        ours_conn = sqlite3.connect(out.as_posix())
        golden_conn = sqlite3.connect(MARINE_GOLDEN.as_posix())
        ours = ours_conn.execute(
            "SELECT timestamp, pressure FROM barometerData ORDER BY id"
        ).fetchall()
        golden = golden_conn.execute(
            "SELECT timestamp, pressure FROM barometerData ORDER BY id"
        ).fetchall()
        # The overlap window is policy-independent; take it from the golden.
        tstamp1, tstamp2 = golden_conn.execute(
            "SELECT tstamp1, tstamp2 FROM region WHERE type='CORRECTED'"
        ).fetchone()
        ours_conn.close()
        golden_conn.close()

        # Timestamps are policy-independent: all 2454 must match the golden.
        self.assertEqual(len(ours), 2454)
        self.assertEqual([r[0] for r in ours], [r[0] for r in golden], "timestamps diverged")

        # Pre-tail expectation: the source's FIRST pressure reading, straight
        # from the source fixture (NOT the golden's stale 10.1325 fill).
        src_conn = sqlite3.connect(f"file:{BAROMETER_RSK.as_posix()}?mode=ro", uri=True)
        src_first_p = src_conn.execute(
            "SELECT channel01 FROM data ORDER BY timestamp LIMIT 1"
        ).fetchone()[0]
        src_conn.close()

        # barometerData timestamps are true UTC ms; region tstamps are native
        # (marine local clock). OFFSET_FROM_UTC=-4.0 → +14_400_000 ms.
        offset_ms = 14_400_000
        n_pre = 0
        for (o_ts, o_p), (_, g_p) in zip(ours, golden):
            if o_ts - offset_ms >= tstamp1:
                # In-overlap AND post-tail: the golden's post-tail used
                # closest_reading, identical to the new fixed behaviour.
                self.assertEqual(o_p, g_p, f"pressure diverged from golden at utc ms {o_ts}")
            else:
                # Pre-tail: held at the source's first reading.
                self.assertEqual(
                    o_p, src_first_p, f"pre-tail not held at first source reading at utc ms {o_ts}"
                )
                n_pre += 1
        self.assertGreater(n_pre, 0, "expected pre-tail rows before the overlap")

    def test_no_barometer_region_rows_written(self):
        # Ruskin no longer writes CORRECTED/UNCORRECTED region rows on barometer
        # correction (clarified 2026-06-15); our writer must emit none either.
        import sqlite3

        out = Path("/tmp/parity_region.rsk")
        self._emit(out)
        conn = sqlite3.connect(out.as_posix())
        rows = conn.execute(
            "SELECT type FROM region WHERE type IN ('CORRECTED', 'UNCORRECTED')"
        ).fetchall()
        conn.close()
        self.assertEqual(rows, [], "no barometer region rows should be written")

    # Full byte-parity against a real Ruskin golden now lives in
    # TestSL4RuskinGoldenParity (SL4 fixtures), replacing the placeholder skip.

    def test_barometer_metadata_matches_modulo_runtime_fields(self):
        # barometer.sourceFile + importTimestamp depend on the importing host
        # and clock; the other fields must still match Ruskin's emission.
        import sqlite3

        out = Path("/tmp/parity_barometer.rsk")
        self._emit(out)
        ours = sqlite3.connect(out.as_posix())
        golden = sqlite3.connect(MARINE_GOLDEN.as_posix())
        o = ours.execute("SELECT id, serialId, name FROM barometer").fetchone()
        g = golden.execute("SELECT id, serialId, name FROM barometer").fetchone()
        self.assertEqual(o, g)
        ours.close()
        golden.close()


class TestRSK2RSKFULLFullState(unittest.TestCase):
    def test_full_state_writes_barometer_artefacts(self):
        import sqlite3

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            rsk.deriveseapressure()
            out = Path("/tmp/full_barometer.rsk")
            _rsk2rskfull_to(rsk, out)
        conn = sqlite3.connect(out.as_posix())
        self.assertEqual(conn.execute("SELECT version FROM dbInfo").fetchone()[0], "3.3.0")
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM barometer").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM barometerData").fetchone()[0], 2454)
        # Index exists
        n_idx = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_barometerData_timestamp'"
        ).fetchone()[0]
        self.assertEqual(n_idx, 1)
        # First barometerData timestamp matches what we computed in-memory
        first_ts = conn.execute(
            "SELECT timestamp FROM barometerData ORDER BY id LIMIT 1"
        ).fetchone()[0]
        self.assertEqual(first_ts, 1773950520750)
        conn.close()


class TestRSK2RSKFULLEmptyState(unittest.TestCase):
    def test_no_barometer_no_artefacts(self):
        import sqlite3

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            out = Path("/tmp/no_barometer.rsk")
            _rsk2rskfull_to(rsk, out)
        conn = sqlite3.connect(out.as_posix())
        ver = conn.execute("SELECT version FROM dbInfo").fetchone()[0]
        self.assertEqual(ver, "3.2.0")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        # Input doesn't have barometer tables; they shouldn't be added either
        # (the table map registers them, but the writer only creates them
        # when actually writing rows — verify the current behaviour, adjust if needed)
        if "barometer" in tables:
            n = conn.execute("SELECT COUNT(*) FROM barometer").fetchone()[0]
            self.assertEqual(n, 0)
        # No pres002 channel
        # (note: input column may be 'channels' or 'channel' depending on schema)
        for tn in ("channels", "channel"):
            if tn in tables:
                n = conn.execute(f"SELECT COUNT(*) FROM {tn} WHERE shortName='pres002'").fetchone()[
                    0
                ]
                self.assertEqual(n, 0)
        conn.close()

    def test_remove_then_write_produces_clean_file(self):
        """import → remove → write → no barometer in output, schema stays at input version."""
        import sqlite3

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            rsk.removebarometer()
            out = Path("/tmp/remove_then_write.rsk")
            _rsk2rskfull_to(rsk, out)
        conn = sqlite3.connect(out.as_posix())
        ver = conn.execute("SELECT version FROM dbInfo").fetchone()[0]
        self.assertEqual(ver, "3.2.0")
        # No barometer rows
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "barometer" in tables:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM barometer").fetchone()[0], 0)
        conn.close()


class TestImportBarometerValidation(unittest.TestCase):
    def test_schema_below_3_2_0_rejected(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            # Simulate a 3.1.0 RSK by swapping dbInfo
            rsk.dbInfo = rsk.dbInfo.__class__(version="3.1.0", type="full")
            with self.assertRaisesRegex(ValueError, "schema"):
                rsk.importbarometer(source=str(BAROMETER_RSK))

    def test_marine_with_no_pressure_channel_rejected(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            # Strip all pressure-named channels
            rsk.channels = [
                c
                for c in rsk.channels
                if c.shortName not in ("pres000", "pres001", "pres002", "pres08", "pres24")
            ]
            with self.assertRaisesRegex(ValueError, "pressure channel"):
                rsk.importbarometer(source=str(BAROMETER_RSK))

    # --- Marine acceptance/rejection taxonomy: 2.18.2 FULL is an eligible
    # marine target, everything else below
    # 3.2.0 is rejected) ---

    def _assert_marine_rejected(self, version, fragment, dbtype="full"):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.dbInfo = rsk.dbInfo.__class__(version=version, type=dbtype)
            with self.assertRaisesRegex(ValueError, fragment):
                rsk.importbarometer(source=str(BAROMETER_RSK))

    def test_marine_3_0_0_rejected_rc_only(self):
        self._assert_marine_rejected("3.0.0", "RC-only schemas; no production files")

    def test_marine_3_1_0_rejected_rc_only(self):
        self._assert_marine_rejected("3.1.0", "RC-only schemas; no production files")

    def test_marine_2_18_2_full_accepted(self):
        # 2.18.2 FULL is an eligible marine target. Swapping the
        # 3.2.0 marine fixture's dbInfo to 2.18.2/full must let the import run.
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.dbInfo = rsk.dbInfo.__class__(version="2.18.2", type="full")
            rsk.importbarometer(source=str(BAROMETER_RSK))
            self.assertIsNotNone(rsk.barometer)

    def test_marine_2_18_2_wrong_dbtype_rejected(self):
        # 2.18.2/2.19.0 are eligible with dbType full/live/EPdesktop; the
        # instrument-internal 'EP' dbType is not.
        self._assert_marine_rejected("2.18.2", r"requires dbType full/live/EPdesktop", dbtype="EP")

    def test_marine_2_18_2_epdesktop_accepted(self):
        # Real Gen3 exports are EPdesktop/skinny, which Ruskin corrects; the
        # marine gate must accept them (B2 / RSKTOOLS-465 SL3).
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.dbInfo = rsk.dbInfo.__class__(version="2.18.2", type="EPdesktop")
            rsk.importbarometer(source=str(BAROMETER_RSK))
            self.assertIsNotNone(rsk.barometer)

    def test_marine_2_16_rejected_predates_backport(self):
        self._assert_marine_rejected("2.16.0", "predates the Gen3 backport")


class TestSourceEligibility(unittest.TestCase):
    """Source-RSK eligibility (Ruskin version-support addendum): accept
    schema >=3.2.0 with any dbType, or exactly 2.18.2 with dbType
    full/live/EPdesktop (Ruskin's FULL/LIVE/EasyParse); reject everything
    else."""

    def test_source_v320_accepted(self):
        # The Mensor fixture is 3.2.0 *EPdesktop* — >=3.2.0 must be accepted
        # regardless of dbType (the dbType restriction applies only to 2.18.2).
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            rsk.importbarometer(source=str(BAROMETER_RSK))
            self.assertIsNotNone(rsk.barometer)

    def test_source_2_18_2_full_accepted(self):
        # ful_cont_2.18.2_profiling.rsk is schema 2.18.2 / dbType=full and
        # carries a non-derived pres24 channel, so it passes source eligibility.
        # Its 2021 samples don't overlap the 2026 marine data, so the import
        # then fails the no-overlap check — but reaching that check (rather than
        # an "ineligible source" error) proves the 2.18.2-full source was
        # accepted.
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with self.assertRaisesRegex(ValueError, r"does not overlap"):
                rsk.importbarometer(source=str(V2_FULL_RSK))

    def test_source_v300_rejected(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with RSK(str(BAROMETER_RSK)) as src:
                src.dbInfo = src.dbInfo.__class__(version="3.0.0", type="full")
                with self.assertRaisesRegex(
                    ValueError, r"schema 3\.0\.0 is not an eligible barometer source"
                ):
                    rsk.importbarometer(source=src)

    def test_source_2_16_rejected(self):
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with RSK(str(BAROMETER_RSK)) as src:
                src.dbInfo = src.dbInfo.__class__(version="2.16.0", type="full")
                with self.assertRaisesRegex(
                    ValueError, r"schema 2\.16\.0 is not an eligible barometer source"
                ):
                    rsk.importbarometer(source=src)

    def test_source_2_18_2_wrong_dbtype_rejected(self):
        # 2.18.2 is only eligible with dbType full/live/EPdesktop; the
        # instrument-internal "EP" format is not.
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with RSK(str(BAROMETER_RSK)) as src:
                src.dbInfo = src.dbInfo.__class__(version="2.18.2", type="EP")
                with self.assertRaisesRegex(
                    ValueError, r"2\.18\.2 requires dbType full/live/EPdesktop.*got dbType 'EP'"
                ):
                    rsk.importbarometer(source=src)


class TestSourceChannelSelection(unittest.TestCase):
    """Ruskin rule (BarometerReader.findBarometerChannel): pick the FIRST
    channel in instrument-channel order whose shortName starts with 'pres'
    and which is not derived."""

    def test_first_non_derived_pressure_channel_wins(self):
        # The Mensor fixture's only channel is pres002 (measured) — the new
        # rule must keep selecting it.
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with RSK(str(BAROMETER_RSK)) as src:
                src.readdata()
                rsk.importbarometer(source=src)
            self.assertIsNotNone(rsk.barometer)
            self.assertEqual(rsk.barometer.name, "mensor.612676.Barometer")

    def test_derived_pressure_skipped(self):
        from pyrsktools.datatypes import Channel, InstrumentChannel

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            with RSK(str(BAROMETER_RSK)) as src:
                # Load source data up-front (wide window; the fixture's dataset
                # table has NULL start/end times) so the import path does not
                # re-read with the fake channel present.
                src.readdata(np.datetime64("2000-01-01", "ms"), np.datetime64("2100-01-01", "ms"))
                # Fake DERIVED pressure channel, planted FIRST in instrument-
                # channel order so only the isDerived check can skip it.
                fake = Channel(
                    channelID=0,
                    shortName="pres001",
                    longName="sea_pressure_fake",
                    units="dbar",
                    isDerived=1,
                )
                src.channels = [fake] + list(src.channels)
                src.instrumentChannels = [
                    InstrumentChannel(instrumentID=1, channelID=0, channelOrder=0)
                ] + list(src.instrumentChannels)
                rsk.importbarometer(source=src)
            # pres002 (the real measured channel) must still be selected: the
            # fake channel has no data column, so picking it would crash, and
            # the applied values must be the finite Mensor readings.
            self.assertEqual(rsk.barometer.name, "mensor.612676.Barometer")
            applied = np.array([bd.pressure for bd in rsk.barometerData])
            self.assertGreater(applied.size, 0)
            self.assertTrue(np.isfinite(applied).all())


class TestLifecycle(unittest.TestCase):
    """Barometer artefacts live in post-processing tables.
    A 'rebuild' (re-reading from raw records) discards them; a 'reprocess'
    (coefficient change) preserves them.

    These tests verify the lifecycle contract: artefacts exist only in the
    output RSK (schema 3.3.0 golden), not in the raw input (schema 3.2.0 pre).
    """

    def test_rebuild_via_fresh_read_discards_barometer(self):
        # Load the golden (has barometer) — schema 3.3.0 with barometer tables.
        with RSK(MARINE_GOLDEN.as_posix()) as rsk_g:
            rsk_g.readdata()
            self.assertIsNotNone(rsk_g.barometer)
            self.assertEqual(len(rsk_g.barometerData), 2454)
        # Load the pre-barometer fixture (simulates rebuild from raw) — schema 3.2.0.
        # A fresh read from the raw RSK has no barometer tables, so artefacts are absent.
        with RSK(MARINE_PRE.as_posix()) as rsk_p:
            rsk_p.readdata()
            self.assertIsNone(rsk_p.barometer)
            self.assertEqual(list(rsk_p.barometerData), [])


class TestV2MarineSupport(unittest.TestCase):
    """v2 (schema 2.18.2 FULL) marine support.

    The correction works fully in memory (import, derive, export CSV). On
    export, RSK2RSK writes a skinny EPdesktop file carrying the byproducts
    (the pres002 channel row + its applied-patm data column) AND the
    barometer/barometerData tables, bumping the schema to 2.19.0 — matching
    what Ruskin produces for a corrected v2 file.

    Marine = ful_cont_2.18.2_profiling.rsk (FULL 2.18.2, single schedule,
    non-derived pres24 pressure channel). Source = a covering tuple.
    """

    def _make_tuple_covering(self, rsk, value=10.10):
        """Constant-pressure tuple covering the full marine range (UTC ns)."""
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        offset_ms = _read_offset_from_utc_ms(rsk)
        all_native_ms = np.concatenate(
            [da["timestamp"].astype("int64") for da in rsk.dataArrays if da is not None]
        )
        utc_min = int(all_native_ms.min()) + offset_ms
        utc_max = int(all_native_ms.max()) + offset_ms
        ts_utc_ns = np.array([utc_min * 10**6, utc_max * 10**6], dtype="int64")
        p = np.full(2, value, dtype="float64")
        return ts_utc_ns, p

    def _make_tuple_second_half(self, rsk, value=10.10):
        """Constant-pressure tuple covering only the upper-half of the marine
        time range (UTC ns) — the lower half has no source coverage."""
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        offset_ms = _read_offset_from_utc_ms(rsk)
        native = rsk.dataArrays[0]["timestamp"].astype("int64")
        lo, hi = int(native.min()), int(native.max())
        mid = lo + (hi - lo) // 2
        # Source spans [mid, hi] only; marine [lo, mid) has no source coverage.
        utc_lo = mid + offset_ms
        utc_hi = hi + offset_ms
        ts_utc_ns = np.array([utc_lo * 10**6, utc_hi * 10**6], dtype="int64")
        p = np.full(2, value, dtype="float64")
        return ts_utc_ns, p

    def test_v2_import_and_derive(self):
        with RSK(V2_FULL_RSK.as_posix()) as rsk:
            rsk.readdata()
            self.assertTrue(semver2int(rsk.dbInfo.version) < semver2int("3.0.0"))
            ts, p = self._make_tuple_covering(rsk, value=10.10)
            rsk.importbarometer(source=(ts, p))
            # Single-schedule model is preserved (no sch_patm added).
            self.assertEqual(rsk.scheduleNumber, 1)
            self.assertEqual(len(rsk.dataArrays), 1)
            self.assertEqual(len(rsk.channelGroups), 0)
            # pres002 channel present, applied patm as the atmospheric_pressure
            # column on the lone data array, matching the tuple constant.
            self.assertTrue(any(c.shortName == "pres002" for c in rsk.channels))
            self.assertIn(AtmosphericPressure.longName, rsk.data.dtype.names)
            self.assertIs(rsk.data, rsk.dataArrays[0])
            np.testing.assert_allclose(rsk.data[AtmosphericPressure.longName], 10.10, rtol=1e-6)
            # deriveseapressure() consumes the imported barometer.
            rsk.deriveseapressure()
            sp = rsk.data[SeaPressure.longName]
            raw = rsk.data[Pressure.longName]
            np.testing.assert_allclose(sp, raw - 10.10, rtol=1e-9)
            # Ruskin no longer writes CORRECTED/UNCORRECTED region rows.
            self.assertEqual([r for r in rsk.regions if r.type in ("CORRECTED", "UNCORRECTED")], [])

    def test_v2_partial_overlap_fills_without_regions(self):
        with RSK(V2_FULL_RSK.as_posix()) as rsk:
            rsk.readdata()
            ts, p = self._make_tuple_second_half(rsk, value=10.10)
            rsk.importbarometer(source=(ts, p))
            # Partial overlap still imports; the uncovered pre-window holds the
            # closest reading (every per-sample patm finite). No region rows.
            applied = np.array([bd.pressure for bd in rsk.barometerData])
            self.assertGreater(applied.size, 0)
            self.assertTrue(np.all(np.isfinite(applied)))
            self.assertEqual([r for r in rsk.regions if r.type in ("CORRECTED", "UNCORRECTED")], [])

    def test_v2_rsk2rsk_export(self):
        import sqlite3

        with RSK(V2_FULL_RSK.as_posix()) as rsk:
            rsk.readdata()
            input_version = rsk.dbInfo.version
            ts, p = self._make_tuple_covering(rsk, value=10.10)
            rsk.importbarometer(source=(ts, p))
            rsk.deriveseapressure()
            n_barometer_data = len(rsk.barometerData)
            tmpdir = tempfile.mkdtemp()
            self.addCleanup(__import__("shutil").rmtree, tmpdir, ignore_errors=True)
            outname = rsk.RSK2RSK(outputDir=tmpdir, suffix="v2barom")
            outpath = os.path.join(tmpdir, outname)
            con = sqlite3.connect(outpath)
            try:
                tables = {
                    r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                # v2 export now persists the barometer/barometerData tables and
                # bumps the schema to 2.19.0 (Ruskin's v2 barometer bump).
                self.assertIn("barometer", tables)
                self.assertIn("barometerData", tables)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM barometer").fetchone()[0], 1)
                self.assertEqual(
                    con.execute("SELECT COUNT(*) FROM barometerData").fetchone()[0],
                    n_barometer_data,
                )
                self.assertEqual(
                    {r[0] for r in con.execute("SELECT version FROM dbInfo")}, {"2.19.0"}
                )
                self.assertTrue(semver2int(input_version) < semver2int("2.19.0"))
                # EPdesktop uses the plural `channels` table; pres002 row present.
                self.assertIn("channels", tables)
                short_names = {r[0] for r in con.execute("SELECT shortName FROM channels")}
                self.assertIn("pres002", short_names)
                # No barometer region rows are written (Ruskin no longer emits them).
                n_baro_regions = con.execute(
                    "SELECT COUNT(*) FROM region WHERE type IN ('CORRECTED', 'UNCORRECTED')"
                ).fetchone()[0]
                self.assertEqual(n_baro_regions, 0)
            finally:
                con.close()

    def test_v2_removebarometer_roundtrip(self):
        with RSK(V2_FULL_RSK.as_posix()) as rsk:
            rsk.readdata()
            baseline_channels = {c.shortName for c in rsk.channels}
            baseline_cols = set(rsk.data.dtype.names)
            baseline_ic = len(rsk.instrumentChannels)
            baseline_regions = len(rsk.regions)
            ts, p = self._make_tuple_covering(rsk, value=10.10)
            rsk.importbarometer(source=(ts, p))
            rsk.removebarometer()
            # Back to baseline, modulo the sea_pressure (pres08) channel/column
            # the removal re-derive legitimately adds. The barometer artefacts
            # (pres002, atmospheric_pressure, instrumentChannel, regions) are
            # fully gone.
            self.assertFalse(any(c.shortName == "pres002" for c in rsk.channels))
            self.assertTrue(baseline_channels.issubset({c.shortName for c in rsk.channels}))
            self.assertNotIn(AtmosphericPressure.longName, rsk.data.dtype.names)
            self.assertNotIn("pres002", {c.shortName for c in rsk.channels})
            self.assertTrue(baseline_cols.issubset(set(rsk.data.dtype.names)))
            self.assertEqual(len(rsk.instrumentChannels), baseline_ic)
            self.assertEqual(len(rsk.regions), baseline_regions)
            self.assertIsNone(rsk.barometer)
            self.assertEqual(list(rsk.barometerData), [])
            # Re-derive ran with the legacy constant (no float32 rounding).
            sp = rsk.data[SeaPressure.longName]
            raw = rsk.data[Pressure.longName]
            np.testing.assert_allclose(sp, raw - 10.1325, rtol=1e-9)
            # Re-import works (guard not tripped after removal).
            ts2, p2 = self._make_tuple_covering(rsk, value=10.10)
            rsk.importbarometer(source=(ts2, p2))
            self.assertIsNotNone(rsk.barometer)
            self.assertTrue(any(c.shortName == "pres002" for c in rsk.channels))

    def test_v2_epdesktop_accepted(self):
        # EPdesktop is an eligible v2 marine target (real Gen3 exports are
        # EPdesktop/skinny). Swapping the dbType to EPdesktop must still import.
        with RSK(V2_FULL_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.dbInfo = rsk.dbInfo.__class__(version="2.18.2", type="EPdesktop")
            ts, p = self._make_tuple_covering(rsk, value=10.10)
            rsk.importbarometer(source=(ts, p))
            self.assertIsNotNone(rsk.barometer)


def _read_channel(path, channel):
    """Return {native_ms: value} for ``channel`` on the first pressure schedule."""
    rsk = RSK(Path(path).as_posix())
    rsk.open()
    rsk.readdata()
    try:
        idx = next(
            i
            for i, a in enumerate(rsk.dataArrays)
            if a is not None
            and Pressure.longName in a.dtype.names
            and np.isfinite(a[Pressure.longName]).any()
        )
        da = rsk.dataArrays[idx]
        return dict(zip(da["timestamp"].astype("int64"), da[channel.longName]))
    finally:
        rsk.close()


class TestSL4RuskinGoldenParity(unittest.TestCase):
    """RSKTOOLS-465 (v3): reproduce Ruskin 2.26's barometer correction on a real
    RBRsolo Gen4 deployment (SL4). The barometer source carries EXCLUSION regions
    (RSK-14004). The RSK2RSKFULL output is compared to Ruskin's corrected golden."""

    @classmethod
    def setUpClass(cls):
        import shutil

        for f in (SL4_UNC, SL4_COR, SL4_SRC):
            if not f.exists():
                raise unittest.SkipTest(f"missing fixture {f.name}")
        cls._tmp = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls._tmp, ignore_errors=True)
        rsk = RSK(SL4_UNC.as_posix())
        rsk.open()
        rsk.readdata()
        rsk.importbarometer(source=SL4_SRC.as_posix())
        rsk.deriveseapressure()
        if any(c.longName == Depth.longName for c in rsk.channels):
            rsk.derivedepth()
        # Leading underscore marks a scratch output, not a committed fixture.
        cls.out = cls._tmp / "_sl4_ours.rsk"
        _rsk2rskfull_to(rsk, cls.out)
        rsk.close()

    def test_structural_tables_byte_identical(self):
        import sqlite3

        ours = sqlite3.connect(self.out.as_posix())
        gold = sqlite3.connect(SL4_COR.as_posix())
        try:
            for tbl in (
                "channel",
                "instrumentChannel",
                "schedule",
                "scheduleContinuous",
                "channelGroup",
                "channelGroupChannel",
                "scheduleChannelGroup",
                "barometerData",
            ):
                o = ours.execute(f"SELECT * FROM {tbl}").fetchall()
                g = gold.execute(f"SELECT * FROM {tbl}").fetchall()
                self.assertEqual(
                    sorted(map(str, o)),
                    sorted(map(str, g)),
                    f"{tbl} diverged from the Ruskin golden",
                )
            self.assertEqual(
                ours.execute("SELECT version, type FROM dbInfo").fetchone(),
                gold.execute("SELECT version, type FROM dbInfo").fetchone(),
            )
        finally:
            ours.close()
            gold.close()

    def test_barometer_metadata_matches(self):
        import sqlite3

        # sourceFile + importTimestamp are per-run; id/serialId/name must match.
        ours = sqlite3.connect(self.out.as_posix())
        gold = sqlite3.connect(SL4_COR.as_posix())
        try:
            o = ours.execute("SELECT id, serialId, name FROM barometer").fetchone()
            g = gold.execute("SELECT id, serialId, name FROM barometer").fetchone()
        finally:
            ours.close()
            gold.close()
        self.assertEqual(o, g)

    def test_no_barometer_regions_written(self):
        import sqlite3

        conn = sqlite3.connect(self.out.as_posix())
        try:
            n = conn.execute(
                "SELECT COUNT(*) FROM region WHERE type IN ('CORRECTED', 'UNCORRECTED')"
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(n, 0)

    def test_sea_pressure_matches_golden(self):
        # Sea pressure (the corrected output) is bit-identical to Ruskin's.
        o = _read_channel(self.out, SeaPressure)
        g = _read_channel(SL4_COR, SeaPressure)
        common = set(o) & set(g)
        self.assertGreater(len(common), 0)
        self.assertLess(max(abs(o[t] - g[t]) for t in common), 1e-6)

    def test_depth_matches_golden_within_tolerance(self):
        # Depth differs by <=1 mm: derivedepth uses its default latitude/gravity
        # (depth is the caller's concern per spec), not a correction discrepancy.
        o = _read_channel(self.out, Depth)
        g = _read_channel(SL4_COR, Depth)
        common = set(o) & set(g)
        self.assertGreater(len(common), 0)
        self.assertLess(max(abs(o[t] - g[t]) for t in common), 2e-3)


class TestSL4RemoveBarometerRoundtrip(unittest.TestCase):
    """RSKTOOLS-465: loading Ruskin's corrected v3 file and calling
    removebarometer reverts to the uncorrected state (artefacts gone, sea
    pressure re-derived back to the uncorrected values)."""

    @classmethod
    def setUpClass(cls):
        for f in (SL4_UNC, SL4_COR):
            if not f.exists():
                raise unittest.SkipTest(f"missing fixture {f.name}")

    def test_remove_reverts_to_uncorrected(self):
        rsk = RSK(SL4_COR.as_posix())
        rsk.open()
        rsk.readdata()
        # Ruskin's barometer state round-trips in on load.
        self.assertIsNotNone(rsk.barometer)
        self.assertGreater(len(rsk.barometerData), 0)
        rsk.removebarometer()
        self.assertIsNone(rsk.barometer)
        self.assertEqual(len(rsk.barometerData), 0)
        self.assertNotIn("pres002", [c.shortName for c in rsk.channels])
        self.assertNotIn("sch_patm", [s.label for s in rsk.schedules if s is not None])
        idx = next(
            i
            for i, a in enumerate(rsk.dataArrays)
            if a is not None
            and SeaPressure.longName in a.dtype.names
            and np.isfinite(a[SeaPressure.longName]).any()
        )
        ours = dict(
            zip(
                rsk.dataArrays[idx]["timestamp"].astype("int64"),
                rsk.dataArrays[idx][SeaPressure.longName],
            )
        )
        rsk.close()
        unc = _read_channel(SL4_UNC, SeaPressure)
        common = set(ours) & set(unc)
        self.assertGreater(len(common), 0)
        self.assertLess(max(abs(ours[t] - unc[t]) for t in common), 1e-4)


class TestSL3ForwardV2(unittest.TestCase):
    """RSKTOOLS-465 (v2): the SL3 marine deployment is schema 2.18.2 skinny
    (Gen3; pressure channel 'pres26'). pyRSKtools corrects it and the applied
    patm matches Ruskin's golden. The golden is schema 2.19.0 (Ruskin's v2
    barometer bump); test_applied_patm reads it via raw SQLite as an
    independent check, and test_corrected_golden_opens confirms pyRSKtools now
    opens it directly (B3 / RSKTOOLS-465)."""

    @classmethod
    def setUpClass(cls):
        for f in (SL3_UNC, SL3_COR, SL3_SRC):
            if not f.exists():
                raise unittest.SkipTest(f"missing fixture {f.name}")

    def test_applied_patm_matches_golden(self):
        import sqlite3

        rsk = RSK(SL3_UNC.as_posix())
        rsk.open()
        rsk.readdata()
        rsk.importbarometer(source=SL3_SRC.as_posix())
        rsk.deriveseapressure()
        ours = {bd.timestamp: bd.pressure for bd in rsk.barometerData}
        rsk.close()

        g = sqlite3.connect(f"file:{SL3_COR.as_posix()}?mode=ro", uri=True)
        try:
            gold = dict(g.execute("SELECT timestamp, pressure FROM barometerData").fetchall())
        finally:
            g.close()
        self.assertEqual(len(ours), len(gold))
        common = set(ours) & set(gold)
        self.assertGreater(len(common), 0)
        self.assertEqual(max(abs(ours[t] - gold[t]) for t in common), 0)

    def test_corrected_golden_opens_with_barometer(self):
        # B3: pyRSKtools now reads schema 2.19.0 (Ruskin's v2 barometer bump),
        # loading the barometer/barometerData tables.
        rsk = RSK(SL3_COR.as_posix())
        rsk.open()
        rsk.readdata()
        try:
            self.assertEqual(rsk.dbInfo.version, "2.19.0")
            self.assertIsNotNone(rsk.barometer)
            self.assertGreater(len(rsk.barometerData), 0)
        finally:
            rsk.close()

    def test_rsk2rsk_export_matches_golden(self):
        # Correct the SL3 2.18.2 deployment and export via RSK2RSK; the output
        # must be a 2.19.0 EPdesktop file whose barometer/barometerData tables
        # match Ruskin's 2.19.0 golden exactly on the applied patm.
        import sqlite3

        rsk = RSK(SL3_UNC.as_posix())
        rsk.open()
        rsk.readdata()
        rsk.importbarometer(source=SL3_SRC.as_posix())
        rsk.deriveseapressure()
        tmpdir = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, tmpdir, ignore_errors=True)
        outname = rsk.RSK2RSK(outputDir=tmpdir, suffix="sl3_v2")
        rsk.close()
        outpath = os.path.join(tmpdir, outname)

        con = sqlite3.connect(outpath)
        g = sqlite3.connect(f"file:{SL3_COR.as_posix()}?mode=ro", uri=True)
        try:
            tables = {
                r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            self.assertIn("barometer", tables)
            self.assertIn("barometerData", tables)
            self.assertEqual({r[0] for r in con.execute("SELECT version FROM dbInfo")}, {"2.19.0"})
            ours = dict(con.execute("SELECT timestamp, pressure FROM barometerData").fetchall())
            gold = dict(g.execute("SELECT timestamp, pressure FROM barometerData").fetchall())
            self.assertGreater(len(ours), 0)
            self.assertEqual(set(ours), set(gold))
            self.assertEqual(max(abs(ours[t] - gold[t]) for t in ours), 0)
        finally:
            con.close()
            g.close()


class TestMarineOffsetSingleSourceOfTruth(unittest.TestCase):
    """RSKTOOLS-465: the marine timebase is read solely from the stored
    OFFSET_FROM_UTC — there is no marine offset override.

    importbarometer bakes ``barometerData.timestamp`` using that offset and
    deriveseapressure re-derives the identical offset to join on it, so the keys
    round-trip exactly. A per-call override (removed) that differed from the
    stored value would desync the two and silently yield all-NaN sea pressure;
    these tests lock in the removal and the round-trip.
    """

    def _tuple_at_stored_offset(self, rsk, value=9.5):
        """Constant-pressure source built at native + stored-OFFSET_FROM_UTC offset."""
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        native_ms = rsk.dataArrays[0]["timestamp"].astype("int64")
        offset_ms = _read_offset_from_utc_ms(rsk)
        ts_utc_ns = ((native_ms + offset_ms) * 10**6).astype("int64")
        p = np.full(ts_utc_ns.shape, value, dtype="float64")
        return ts_utc_ns, p

    def test_marine_offset_override_kwarg_removed(self):
        """The marine override is gone: passing it is a TypeError, not a silent
        desync. Correct a wrong/missing offset by setting OFFSET_FROM_UTC."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            with self.assertRaisesRegex(TypeError, "marine_tz_offset_hours"):
                rsk.importbarometer(
                    source=(np.array([0], dtype="int64"), np.array([10.0])),
                    marine_tz_offset_hours=-4.0,
                )

    def test_import_derive_roundtrip_is_finite(self):
        """Import + derive on a file with a non-zero stored offset
        (OFFSET_FROM_UTC=-4) yields fully finite sea pressure — proving import
        and derive used the same stored offset, so every key matched."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            ts, p = self._tuple_at_stored_offset(rsk, value=9.5)
            rsk.importbarometer(source=(ts, p))
            rsk.deriveseapressure()  # patm=None -> applies the imported barometer
            sp = rsk.dataArrays[0][SeaPressure.longName]
            self.assertTrue(
                np.isfinite(sp).all(),
                "all-NaN sea pressure means the derive-time offset did not match "
                "the offset importbarometer baked the keys with",
            )
            raw = rsk.dataArrays[0][Pressure.longName]
            np.testing.assert_allclose(sp, raw - 9.5, rtol=1e-9)


class TestBarometerSourceRobustness(unittest.TestCase):
    """RSKTOOLS-465 bug-sweep fixes: non-finite source samples are dropped,
    unsorted sources are time-sorted before interpolation, and a barometer
    attached with empty barometerData falls back to the constant atmosphere
    instead of producing all-NaN sea pressure.
    """

    def _bracket_utc_ms(self, rsk):
        from pyrsktools._rsk._utils import _read_offset_from_utc_ms

        native = rsk.dataArrays[0]["timestamp"].astype("int64")
        off = _read_offset_from_utc_ms(rsk)
        return int(native.min()) + off, int(native.max()) + off

    def test_non_finite_source_samples_dropped(self):
        """A NaN in the source pressure must be dropped, not interpolated into
        every neighbouring marine sample (which would NaN the sea pressure)."""
        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            lo, hi = self._bracket_utc_ms(rsk)
            mid = (lo + hi) // 2
            ts_utc_ns = np.array([lo, mid, hi], dtype="int64") * 10**6
            p = np.array([10.0, np.nan, 10.0], dtype="float64")  # interior NaN
            rsk.importbarometer(source=(ts_utc_ns, p))
            rsk.deriveseapressure()
            sp = rsk.dataArrays[0][SeaPressure.longName]
            self.assertTrue(
                np.isfinite(sp).all(),
                "a non-finite source sample must be dropped, not interpolated into NaN",
            )
            raw = rsk.dataArrays[0][Pressure.longName]
            # After dropping the NaN the source is constant 10.0 dbar everywhere.
            np.testing.assert_allclose(sp, raw - 10.0, rtol=1e-9)

    def test_unsorted_source_matches_sorted(self):
        """A time-unsorted source must yield the same correction as the same
        samples pre-sorted (the builder sorts before np.interp)."""
        with RSK(MARINE_PRE.as_posix()) as a, RSK(MARINE_PRE.as_posix()) as b:
            a.readdata()
            b.readdata()
            lo, hi = self._bracket_utc_ms(a)
            ts = np.linspace(lo, hi, 5).astype("int64")
            p = np.linspace(9.0, 11.0, 5).astype("float64")  # varying -> order matters
            a.importbarometer(source=(ts * 10**6, p))
            b.importbarometer(source=(ts[::-1] * 10**6, p[::-1]))  # same pairs, reversed
            a.deriveseapressure()
            b.deriveseapressure()
            sp_a = a.dataArrays[0][SeaPressure.longName]
            sp_b = b.dataArrays[0][SeaPressure.longName]
            self.assertTrue(np.isfinite(sp_a).all())
            self.assertGreater(sp_a.max() - sp_a.min(), 0.0)  # genuinely varying
            np.testing.assert_allclose(sp_a, sp_b, rtol=1e-9)

    def test_empty_barometerdata_falls_back_to_constant(self):
        """barometer attached but barometerData empty (partial/hand-edited file):
        derive must not crash or all-NaN; it falls back to the constant atmosphere
        and warns."""
        from unittest.mock import patch

        with RSK(MARINE_PRE.as_posix()) as rsk:
            rsk.readdata()
            lo, hi = self._bracket_utc_ms(rsk)
            ts_utc_ns = np.array([lo, hi], dtype="int64") * 10**6
            rsk.importbarometer(source=(ts_utc_ns, np.array([10.0, 10.0])))
            rsk.barometerData = []  # simulate a partial / hand-edited file
            with patch.object(RSK, "printwarning") as warn:
                rsk.deriveseapressure()  # must not raise
            sp = rsk.dataArrays[0][SeaPressure.longName]
            raw = rsk.dataArrays[0][Pressure.longName]
            self.assertTrue(np.isfinite(sp).all())
            np.testing.assert_allclose(sp, raw - 10.1325, rtol=1e-9)  # constant fallback
            msgs = [c.args[0] for c in warn.call_args_list]
            self.assertTrue(any("barometerData is empty" in m for m in msgs))


if __name__ == "__main__":
    unittest.main()
