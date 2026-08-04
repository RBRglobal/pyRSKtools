#!/usr/bin/env python3
"""
Tests for pyRSKtools RSK view methods.
"""
# Standard/external imports
import unittest
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.pyplot import rcParams

# Module imports
from pyrsktools import RSK, utils
from pyrsktools.channels import *
from pyrsktools.datatypes import *
from common import GOLDEN_RSK, RSK_FILES_PROFILING
from common import MATLAB_RSK, MATLAB_DATA_DIR
from common import MATLAB_RSK_MOOR
from common import ODDCAST_RSK


class TestView(unittest.TestCase):
    def test_plotdata(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()

            fig, axes = rsk.plotdata()
            fig, axes = rsk.plotdata(profile=1)
            fig, axes = rsk.plotdata(channels="pressure", showcast=True)
            # fig, axes = rsk.plotdata(channels=["conductivity", "temperature", "dissolved_o2_saturation", "chlorophyll"])
            # plt.show()
        with RSK(MATLAB_RSK_MOOR.as_posix()) as rsk:
            rsk.readdata()
            fig, axes = rsk.plotdata()

    def test_plotdata_showcast_oddcast(self):
        # A file whose last profile is a lone odd cast (one direction only)
        # leaves a None RegionCast slot. showcast must not raise, and
        # (mirroring mRSKtools) each surviving cast is shaded by its own
        # direction, so the patch count equals the number of casts that
        # actually exist across all profiles.
        #
        # _addCastPatches (pyrsktools/_rsk/view.py) colors a downcast patch
        # fc="white" and an upcast patch fc="gray". Verify those literal
        # values so a future edit to _addCastPatches can't silently swap or
        # drop a color without failing this test.
        DOWNCAST_COLOR = mcolors.to_rgba("white")[:3]
        UPCAST_COLOR = mcolors.to_rgba("gray")[:3]

        def facecolorRGB(patch):
            # Compare only RGB; alpha is a separate patch-level setting
            # (0.2 in the implementation) that this test doesn't pin down.
            return tuple(patch.get_facecolor()[:3])

        with RSK(ODDCAST_RSK.as_posix()) as rsk:
            rsk.readdata()

            profileRegions = rsk.getprofilesorerror()
            # Sanity: this fixture must actually contain a lone odd cast,
            # otherwise the test would not exercise the regression.
            self.assertTrue(
                any(
                    firstcast is None or secondcast is None
                    for firstcast, secondcast, _ in profileRegions
                ),
                "fixture no longer contains a lone odd cast",
            )

            fig, axes = rsk.plotdata(channels="pressure", showcast=True)
            self.assertEqual(len(axes), 1)
            # ful_cont_2.18.2_upcastFirst_oddCast_profiling.rsk has 5
            # profiles: 4 normal (down+up) profiles plus one trailing lone
            # upcast, i.e. 4 downcasts + 5 upcasts = 9 casts/patches total.
            # Hardcoded (not derived from profileRegions) so this assertion
            # can't become tautological with the implementation under test.
            patches = axes[0].patches
            self.assertEqual(len(patches), 9)

            # The first (paired) profile draws its downcast patch then its
            # upcast patch: white followed by gray.
            self.assertEqual(facecolorRGB(patches[0]), DOWNCAST_COLOR)
            self.assertEqual(facecolorRGB(patches[1]), UPCAST_COLOR)

            # The trailing lone cast is an upcast (per the fixture name) and
            # is the last patch added; it must use the upcast (gray) color,
            # not the downcast default.
            self.assertEqual(facecolorRGB(patches[-1]), UPCAST_COLOR)

            plt.close(fig)

    def test_plotdata_showcast_evencast(self):
        # Regression: a normal file where every profile has both casts must
        # still shade two patches (downcast + upcast) per profile.
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()

            profileRegions = rsk.getprofilesorerror()
            self.assertTrue(
                all(
                    firstcast is not None and secondcast is not None
                    for firstcast, secondcast, _ in profileRegions
                ),
                "fixture unexpectedly contains a lone odd cast",
            )

            fig, axes = rsk.plotdata(channels="pressure", showcast=True)
            self.assertEqual(len(axes), 1)
            self.assertEqual(len(axes[0].patches), 2 * len(profileRegions))
            plt.close(fig)

    def test_plotprofiles(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()

            fig, axes = rsk.plotprofiles(
                channels=["conductivity", "temperature", "salinity"],
                profiles=range(0, 8),
                direction="down",
            )
            # fig, axes = rsk.plotprofiles(channels=["chlorophyll", "temperature"])
            # fig, axes = rsk.plotprofiles(channels=["chlorophyll", "temperature"], direction="down")
            # fig, axes = rsk.plotprofiles(profiles=1)
            # plt.show()

        # ----- Generic RSK tests -----
        for f in RSK_FILES_PROFILING:
            print(f)
            with RSK(f.as_posix()) as rsk:
                rsk.readdata()
            rsk.deriveseapressure()
            rsk.derivesalinity()

            fig, axes = rsk.plotprofiles(
                channels=["conductivity", "temperature"],
                direction="both",
            )
            # plt.show()

    def test_plotprocesseddata(self):

        with RSK(GOLDEN_RSK.as_posix()) as rsk:
            t1, t2 = np.datetime64("2020-10-03T11:30:00"), np.datetime64("2020-10-03T19:20:00")
            rsk.readdata(t1=t1, t2=t2)
            rsk.readprocesseddata(t1=t1, t2=t2)

            fig, axes = rsk.mergeplots(
                rsk.plotprocesseddata(channels="pressure"),
                rsk.plotdata(channels="pressure"),
            )
            # plt.show()

            # fig, axes = rsk.plotprocesseddata()
            # fig, axes = rsk.plotprocesseddata(channels="pressure")
            # with plt.style.context({"lines.markersize": 10, "lines.linestyle": "-."}):
            #     plt.show()

    def test_images(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.deriveseapressure()
            rsk.binaverage(binSize=0.5, direction="down")

            fig, axes = rsk.images(channels="temperature", direction="down")
            fig, axes = rsk.images(channels="temperature", direction="down", showgap=True)
            fig, axes = rsk.images([Chlorophyll.longName])
            fig, axes = rsk.images(Chlorophyll.longName, showgap=True)
            fig, axes = rsk.images(Chlorophyll.longName, showgap=True, threshold=400)
            # plt.show()

    def test_plotTS(self):
        with RSK(MATLAB_RSK.as_posix()) as rsk:
            rsk.readdata()
            rsk.derivesalinity()

            # fig, axes = rsk.plotTS(direction="down")
            # fig, axes = rsk.plotTS(isopycnal=10)
            fig, axes = rsk.plotTS(profiles=range(3), direction="down", isopycnal=10)
            # plt.show()


if __name__ == "__main__":
    unittest.main()
