#!/usr/bin/env python3
"""Golden-fixture tests for pyrsktools.routines.

Validates that ``correcttempADCcal`` reproduces the golden
despiked outputs **exactly** on real RBR instrument data, and leaves files
with no confirmable once-per-minute self-cal signature unchanged.

Fixtures live under ``tests/rsks/rsktools/magicspike/`` — pulled from the
``rsk-files`` repo by ``make test`` (the inputs and ``*_despiked.rsk`` golden
outputs). They sit in a subdirectory so the generic "iterate every RSK" tests
(which glob ``rsks/rsktools/*.rsk``) do not pick them up.

Also includes a multi-schedule regression test for the Layer-2 post-processor's
schedule resolve+write path (uses the v3.0.0 multi-schedule fixture and mocks the
routine, since no multi-schedule file carries a self-cal signature).

The corrected output is compared byte-exactly (``assert_array_equal``); that
bit-reproducibility holds only on the scipy/numpy the goldens were generated with
(scipy 1.10.1 / numpy 1.22.3), so the byte-exact cases are pinned to those
versions (``GOLDEN_SCIPY`` / ``GOLDEN_NUMPY``) and skip on any other. Regenerate
the ``*_despiked.rsk`` fixtures and bump those constants together if they move.
"""
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import scipy

from common import V300_MULTI_RSK
from pyrsktools import RSK
from pyrsktools import routines

# The golden *_despiked.rsk fixtures were produced by the routine on these exact
# versions; the median_filter / interpolation output is bit-reproducible only on
# the versions it was generated with, so the byte-exact comparisons below are
# pinned to them and skip elsewhere (CI pins the 3.8 unit-test step to match —
# see .github/workflows/ci.yml). Bump these and regenerate the fixtures together.
GOLDEN_SCIPY = "1.10.1"
GOLDEN_NUMPY = "1.22.3"
_VERSIONS_MATCH = scipy.__version__ == GOLDEN_SCIPY and np.__version__ == GOLDEN_NUMPY
_SKIP_REASON = (
    f"golden fixtures are byte-exact for scipy {GOLDEN_SCIPY} / numpy {GOLDEN_NUMPY}; "
    f"installed scipy {scipy.__version__} / numpy {np.__version__}"
)

_FIX = Path(__file__).parent.resolve() / "rsks" / "rsktools" / "magicspike"

# Files that exhibit the self-cal artifact -> each has a golden despiked output.
DESPIKED = [
    "205509_20201117_0943T-cal.rsk",
    "232230_20230927_1303T-cal.rsk",
    "238068_20250424_1655T.rsk",
    "238075_20250424_1645T.rsk",
]
# Files with no confirmable self-cal signature -> the routine leaves them unchanged.
REFUSED = [
    "214840_20230317_0856T-cal.rsk",
    "240116_20250916_1054T-Cal.rsk",
]


def _temperature_and_time(path):
    """Return (time_seconds, temperature) — elapsed seconds, as the routine takes."""
    with RSK(str(path)) as rsk:
        rsk.readdata()
        ts = rsk.data["timestamp"]
        time = (ts - ts[0]) / np.timedelta64(1, "s")
        return time, rsk.data["temperature"].astype(np.float64).copy()


@unittest.skipUnless(_VERSIONS_MATCH, _SKIP_REASON)
class TestRoutineGolden(unittest.TestCase):
    def test_matches_golden(self):
        for infile in DESPIKED:
            with self.subTest(infile=infile):
                src = _FIX / infile
                golden_path = _FIX / (Path(infile).stem + "_despiked.rsk")
                self.assertTrue(src.exists(), f"missing input fixture: {src}")
                self.assertTrue(golden_path.exists(), f"missing golden output: {golden_path}")

                time, temperature = _temperature_and_time(src)
                corrected, mask = routines.correcttempADCcal(temperature, time)

                with RSK(str(golden_path)) as g:
                    g.readdata()
                    golden = g.data["temperature_corrected"].astype(np.float64)

                self.assertEqual(corrected.shape, golden.shape)
                np.testing.assert_array_equal(corrected, golden)
                self.assertGreater(int(mask.sum()), 0)

    def test_no_signature_left_unchanged(self):
        # No confirmable self-cal signature -> no error; the series is returned unchanged.
        for infile in REFUSED:
            with self.subTest(infile=infile):
                src = _FIX / infile
                self.assertTrue(src.exists(), f"missing input fixture: {src}")
                time, temperature = _temperature_and_time(src)
                corrected, mask = routines.correcttempADCcal(temperature, time)
                self.assertFalse(mask.any())
                np.testing.assert_array_equal(corrected, temperature)


@unittest.skipUnless(_VERSIONS_MATCH, _SKIP_REASON)
class TestPostProcessorGolden(unittest.TestCase):
    """RSK.correcttempADCcal (Layer-2 post-processor) against the golden fixtures."""

    def test_adds_channel_matching_golden(self):
        for infile in DESPIKED:
            with self.subTest(infile=infile):
                src = _FIX / infile
                golden_path = _FIX / (Path(infile).stem + "_despiked.rsk")
                with RSK(str(src)) as rsk:
                    rsk.readdata()
                    raw_before = rsk.data["temperature"].astype(np.float64).copy()
                    rsk.correcttempADCcal()
                    self.assertIn("temperature_corrected", rsk.data.dtype.names)
                    corrected = rsk.data["temperature_corrected"].astype(np.float64)
                    # the original temperature channel is left untouched
                    np.testing.assert_array_equal(
                        rsk.data["temperature"].astype(np.float64), raw_before
                    )
                with RSK(str(golden_path)) as g:
                    g.readdata()
                    golden = g.data["temperature_corrected"].astype(np.float64)
                np.testing.assert_array_equal(corrected, golden)

    def test_no_signature_adds_unchanged_channel(self):
        # No signature -> no error; temperature_corrected is added identical to the source.
        for infile in REFUSED:
            with self.subTest(infile=infile):
                src = _FIX / infile
                with RSK(str(src)) as rsk:
                    rsk.readdata()
                    raw = rsk.data["temperature"].astype(np.float64).copy()
                    rsk.correcttempADCcal()
                    self.assertIn("temperature_corrected", rsk.data.dtype.names)
                    np.testing.assert_array_equal(
                        rsk.data["temperature_corrected"].astype(np.float64), raw
                    )


def _fake_adc_routine(temperature, time):
    """Stand-in for the routine: offsets+flags the first sample so the write is
    observable, without needing a real self-cal signature in the fixture."""
    corrected = np.asarray(temperature, dtype=np.float64).copy()
    mask = np.zeros(corrected.shape, dtype=bool)
    if corrected.size:
        corrected[0] += 100.0
        mask[0] = True
    return corrected, mask


class TestPostProcessorMultiSchedule(unittest.TestCase):
    """Regression for the multi-schedule write path of RSK.correcttempADCcal.

    On a multi-schedule file the post-processor must resolve the schedule and write
    the new channel to the *resolved* schedule. It must NOT forward "default" to
    RSK.addchannel, which refuses "default" on a multi-schedule file (see
    test_rsk_v300.TestAddChannel.test_addchannel_default_multi_schedule_raises).

    The routine is mocked here to isolate the RSK resolve+write path; the detection
    algorithm is covered by the golden tests above (the multi-schedule fixture does
    not carry a self-cal signature, so the real routine would refuse it).
    """

    def test_default_resolves_and_writes_to_resolved_schedule(self):
        with mock.patch("pyrsktools._rsk.post_processors._adc_self_cal_routine", _fake_adc_routine):
            with RSK(V300_MULTI_RSK.as_posix()) as rsk:
                rsk.readdata()
                self.assertGreater(rsk.scheduleNumber, 1)
                resolved = rsk._resolve_schedule("default")
                raw_before = rsk.dataArrays[resolved - 1]["temperature"].astype(np.float64).copy()

                # Pre-fix, this raised ValueError: "default" was forwarded to addchannel.
                rsk.correcttempADCcal()

                resolved_arr = rsk.dataArrays[resolved - 1]
                self.assertIn("temperature_corrected", resolved_arr.dtype.names)
                expected = raw_before.copy()
                expected[0] += 100.0
                np.testing.assert_array_equal(
                    resolved_arr["temperature_corrected"].astype(np.float64), expected
                )
                # original temperature channel left untouched
                np.testing.assert_array_equal(
                    resolved_arr["temperature"].astype(np.float64), raw_before
                )
                # every other schedule has the column padded with NaN
                for sid in range(1, rsk.scheduleNumber + 1):
                    if sid == resolved:
                        continue
                    other = rsk.dataArrays[sid - 1]
                    self.assertIn("temperature_corrected", other.dtype.names)
                    self.assertTrue(
                        np.all(np.isnan(other["temperature_corrected"].astype(np.float64)))
                    )

    def test_explicit_label_writes_to_that_schedule(self):
        with mock.patch("pyrsktools._rsk.post_processors._adc_self_cal_routine", _fake_adc_routine):
            with RSK(V300_MULTI_RSK.as_posix()) as rsk:
                rsk.readdata()
                sid = rsk._resolve_schedule("s.CTD")
                rsk.correcttempADCcal(schedule="s.CTD")
                self.assertIn("temperature_corrected", rsk.dataArrays[sid - 1].dtype.names)


if __name__ == "__main__":
    unittest.main()
