"""Regenerate the documentation plots under ``docs/source/img`` that pyRSKtools
can reproduce from the current canonical sample dataset.

Background
----------
``docs/source/img`` historically shipped a set of MATLAB-rendered plots copied
over from mRSKtools. This script rebuilds them natively in pyRSKtools: the ones
the current canonical sample dataset can demonstrate clearly are rebuilt from
that dataset, and the ones it cannot (spikes, bursts, moored records,
inter-profile gaps, paired optodes) are rebuilt from purpose-built synthetic
series run through the real post-processors, so every figure actually shows the
documented phenomenon.

Canonical dataset
-----------------
The canonical source is the current mRSKtools ``sample.rsk`` (a 2021 deep
profiling cast: RBRconcerto³ serial 66098, 0.125 s sampling, five down/up casts
to ~300-400 dbar, carrying conductivity, temperature, pressure, a second
temperature, dissolved O2 saturation, two backscatter channels and
chlorophyll). Sample for sample, ``sample.rsk`` is the opening segment of the
readable fixture ``tests/rsks/rsktools/ful_cont_2.18.2_profiling.rsk``: all
eight channels are bit-identical over ``sample.rsk``'s 18912 samples (its first
five down and five up profiles), which is why that fixture is used here as the
stand-in for ``sample.rsk``. The same raw conductivity/temperature/pressure is
also bit-identical to ``ful_cont_3.0.0_profiling.rsk``, but that fixture carries
only C/T/P (its optical and derived channels are empty), so it cannot stand in
for the full sample dataset.

Regenerated from the canonical dataset
--------------------------------------
* ``post_processing_RemoveLoops`` -- an upcast profile of conductivity and
  temperature with the near-surface samples flagged by :meth:`.RSK.removeloops`
  (threshold 0.3 m/s), showing that the slow winched near-surface data are
  removed.
* ``RSKcorrecthold`` -- a zoom onto a zero-order hold in temperature and
  pressure with the held sample replaced by an interpolated value.
* ``RSKsmooth2`` -- a noisy near-isothermal temperature segment with the median,
  boxcar and triangle low-pass filters overlaid.

Regenerated from synthetic data
-------------------------------
The canonical CTD profiling dataset cannot demonstrate these phenomena (it has
no isolated spikes, no burst schedule, no time-varying moored record, and no
inter-profile gaps), so each figure is drawn from a purpose-built synthetic
series shaped like the oceanographic situation the caption describes -- the same
approach already used for ``RSKsmooth1``. The synthetic series are run through
the real pyRSKtools post-processors, so the figures show actual algorithm
output, not a hand-drawn mock-up.

* ``RSKsmooth1`` -- a step function, so the native render matches the MATLAB
  figure exactly and differs only in the plotting toolkit.
* ``RSKremoveloops`` -- a slow (~0.32 m/s) downcast to ~19 dbar with a handful of
  discrete ship-heave slowdowns that briefly drag the profiling velocity below
  the 0.1 m/s threshold, over a narrow-band (~0.2 degC) temperature profile with
  fine structure; :meth:`.RSK.removeloops` flags the loops as scattered clusters.
* ``RSKbinaverage1`` -- a synthetic noisy downcast temperature profile with its
  1 dbar bin averages and bin limits drawn in, so the averaging visibly smooths
  the raw scatter (the canonical cast is too clean at 1 dbar resolution to show
  this).
* ``post_processing_binaverage`` -- a shallow 0-6 dbar coastal up/down cast (warm
  fresh surface lens over a cooler saltier layer) with instrument noise, binned
  into the guide's 0.25 dbar bins over the ``[0.5, 5.5]`` dbar boundary.
* ``RSKdespike`` -- a smooth ~24.47 degC series with six isolated spikes
  injected; :meth:`.RSK.despike` (threshold 4, windowLength 11) flags them
  against the median-filter reference band.
* ``RSKbinaverage3`` -- a ~1.8 h moored record (linear warming trend + tidal
  oscillation + noise) averaged by time into 10-minute bins.
* ``RSKcentrebursttimestamp`` -- a synthetic burst schedule (300 x 1 Hz samples
  per burst, wave-like pressure inside each burst, falling-tide burst means);
  :meth:`.RSK.centrebursttimestamp` shifts the sample time from the burst start
  to its mid-point.
* ``RSKimages_2`` / ``RSKimages_3`` -- a nine-cast deployment split into two
  groups by a one-hour gap; ``images(showgap=True)`` leaves the small inter-cast
  gaps visible, while the ``threshold=360`` companion fills gaps shorter than six
  minutes but keeps the one-hour gap.
* ``RSKcorrecttau`` -- a paired-optode descent: a "fast" reference (tau 1 s) and
  a "standard" optode (tau 8 s), both an exponential-lag response to a common
  true dissolved-O2 profile with a mid-depth oxygen minimum; :meth:`.RSK.correcttau`
  (tauResponse 8) recovers the standard optode's lost phase and amplitude.

The synthetic cast figures attach their profile regions directly (via the public
:class:`.RegionCast` / :class:`.RegionProfile` datatypes) from the known
turnaround of each generated cast: :meth:`.RSK.computeprofiles` cannot run on an
:meth:`.RSK.create`-built instance because it dereferences the (absent) sqlite
reader, so the casts are placed exactly where the synthetic pressure turns.

Kept as the original MATLAB render
----------------------------------
* ``RSKbinaverage2`` -- the multi-regime, variable-bin-size schematic (10 m bins
  to 50 m, then 50 m bins) whose whole point is the annotated "discarded
  measurements" note above the regime boundary; it is a labelled diagram rather
  than a data plot, so it is left as the original MATLAB render.

Run from the repository root with pyRSKtools importable::

    PYTHONPATH=$PWD python docs/generate_images.py             # regenerate all
    PYTHONPATH=$PWD python docs/generate_images.py RSKsmooth1   # regenerate one
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from pyrsktools import RSK, utils
from pyrsktools.datatypes import BurstInfo, Epoch, RegionCast, RegionProfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
IMG = HERE / "source" / "img"

# Readable fixture whose opening segment is, sample for sample, the canonical
# mRSKtools sample.rsk (see the module docstring).
FIXTURE = REPO / "tests" / "rsks" / "rsktools" / "ful_cont_2.18.2_profiling.rsk"

# Default matplotlib red so the plot matches the other native pyRSKtools images.
RED = "#d62728"


def _save(fig, name):
    out = IMG / f"{name}.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def _load():
    """Open the canonical fixture and derive the channels the figures need."""
    rsk = RSK(str(FIXTURE))
    rsk.open()
    rsk.readdata()
    rsk.deriveseapressure()
    rsk.derivedepth()
    rsk.derivevelocity()
    return rsk


# --------------------------------------------------------------------------- #
# Synthetic-data helpers (used by the figures the canonical dataset cannot show)
# --------------------------------------------------------------------------- #
def _synth(timestamps, columns, channels, units, model="synthetic"):
    """Build an RSK from synthetic series, working around two RSK.create quirks
    that otherwise trip the post-processors:

    * ``regions`` defaults to ``None``, so any region query raises; set it empty.
    * ``epoch.endTime`` is set to the *second* sample, so whole-series indexing
      (despike, time binaverage) only sees two samples; widen it to the span.
    """
    values = np.column_stack([np.asarray(c, dtype="float64") for c in columns])
    rsk = RSK.create(
        timestamps=timestamps, values=values, channels=channels, units=units, model=model
    )
    rsk.regions = []
    rsk.epoch = Epoch(
        deploymentID=rsk.deployment.deploymentID,
        startTime=rsk.data["timestamp"][0],
        endTime=rsk.data["timestamp"][-1],
    )
    return rsk


def _add_casts(rsk, casts):
    """Attach down+up profile regions for each ``(start, turn, end)`` index triple.

    This mirrors what :meth:`.RSK.computeprofiles` would emit, but that method
    cannot run on an ``RSK.create``-built instance (it dereferences the sqlite
    reader), so we place the casts directly at the known synthetic turnarounds.
    """
    ts = rsk.data["timestamp"]
    regions = []
    for pid, (start, turn, end) in enumerate(casts):
        pr = 1 + 3 * pid
        regions.append(
            RegionProfile(
                datasetID=1,
                regionID=pr,
                type="PROFILE",
                tstamp1=ts[start],
                tstamp2=ts[end],
                label=f"Profile {pid}",
            )
        )
        regions.append(
            RegionCast(
                datasetID=1,
                regionID=pr + 1,
                type="CAST",
                tstamp1=ts[start],
                tstamp2=ts[turn],
                label=f"downcast {pid}",
                regionProfileID=pr,
                regionType="DOWN",
            )
        )
        regions.append(
            RegionCast(
                datasetID=1,
                regionID=pr + 2,
                type="CAST",
                tstamp1=ts[turn],
                tstamp2=ts[end],
                label=f"upcast {pid}",
                regionProfileID=pr,
                regionType="UP",
            )
        )
    rsk.regions = regions


# --------------------------------------------------------------------------- #
# smooth1 (step-function comparison -- synthetic, data-independent)
# --------------------------------------------------------------------------- #
def gen_smooth1():
    """Effect of each low-pass filter on a step function."""
    windowLength = 25
    n = 100
    step = np.zeros(n)
    step[n // 2 :] = 1.0
    index = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(6.6, 5.5))
    ax.plot(index, step, color="black", linewidth=3, label="Step function")
    ax.plot(
        index,
        utils.runmed(step, windowLength),
        color=RED,
        marker=".",
        markersize=4,
        linewidth=0.9,
        label="Median filter",
    )
    ax.plot(
        index,
        utils.runavg(step, windowLength),
        color="#e6a000",
        marker=".",
        markersize=4,
        linewidth=0.9,
        label="Boxcar filter",
    )
    ax.plot(
        index,
        utils.runtriang(step, windowLength),
        color="#7030a0",
        marker=".",
        markersize=4,
        linewidth=0.9,
        label="Triangle filter",
    )
    ax.set_xlabel("Index")
    ax.set_title(f"Compare filter options, windowLength = {windowLength}")
    ax.legend(fontsize=9)
    _save(fig, "RSKsmooth1")


# --------------------------------------------------------------------------- #
# remove loops (near-surface flagging on the upcast)
# --------------------------------------------------------------------------- #
def gen_pp_removeloops():
    """Upcast conductivity/temperature with near-surface loop samples flagged."""
    rsk = _load()
    orig = {c: rsk.data[c].copy() for c in ("conductivity", "temperature", "sea_pressure")}
    flagged = np.asarray(rsk.removeloops(threshold=0.3))
    up = rsk.getprofilesindices([1], "up")[0]
    upset = set(up)
    fl = np.array([i for i in flagged if i in upset], dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
    for ax, ch, lab in zip(
        axes, ("conductivity", "temperature"), ("Conductivity (mS/cm)", "Temperature (°C)")
    ):
        ax.plot(orig[ch][up], orig["sea_pressure"][up], color="c", lw=2, label="Original data")
        ax.plot(rsk.data[ch][up], rsk.data["sea_pressure"][up], "k--", lw=1, label="Processed data")
        ax.plot(
            orig[ch][fl],
            orig["sea_pressure"][fl],
            "o",
            mfc="none",
            mec=RED,
            ms=4,
            label="Flagged data",
        )
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Sea pressure (dbar)")
    # Invert once: the axes share y, so a second invert would cancel the first
    # and leave 0 dbar at the bottom. 0 dbar (surface) must sit at the top.
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="lower left")
    _save(fig, "post_processing_RemoveLoops")
    rsk.close()


# --------------------------------------------------------------------------- #
# bin average (1 dbar bins on a downcast temperature profile)
# --------------------------------------------------------------------------- #
def gen_binaverage1():
    """Noisy synthetic downcast with its 1 dbar bin averages and bin limits.

    The canonical cast is too clean at 1 dbar resolution for the averaging to
    visibly do anything, so this uses a synthetic downcast with realistic
    instrument noise: each 1 dbar bin holds several samples, and the bin average
    clearly smooths through the raw scatter.
    """
    rng = np.random.default_rng(99)
    dt = 0.25
    rate = 0.5  # m/s -> ~8 samples per 1 dbar bin
    nd = int(50.0 / rate / dt)
    pdn = rate * dt * np.arange(nd + 1)
    p = np.concatenate([pdn, pdn[::-1][1:]])
    turn = pdn.size - 1
    tsec = np.arange(p.size) * dt
    ts = np.datetime64("2021-07-02T09:00:00", "ms") + (tsec * 1000).astype("timedelta64[ms]")
    # Smooth thermocline (warm surface, cool deep) plus instrument noise.
    smooth = 12.0 + 2.0 / (1.0 + np.exp((p - 30.0) * 0.18)) + 0.15 * np.exp(-p / 40.0)
    temp = smooth + rng.normal(0, 0.05, p.size)
    cond = np.full(p.size, 35.0)
    rsk = _synth(
        ts,
        [cond, temp, p + 10.1325],
        ["conductivity", "temperature", "pressure"],
        ["mS/cm", "°C", "dbar"],
    )
    rsk.deriveseapressure()
    _add_casts(rsk, [(0, turn, p.size - 1)])

    d = rsk.getprofilesindices([0], "down")[0]
    sp0 = rsk.data["sea_pressure"][d].copy()
    t0 = rsk.data["temperature"][d].copy()
    rsk.binaverage(direction="down", binSize=1.0, boundary=0.5, profiles=[0])
    bsp = rsk.data["sea_pressure"]
    bt = rsk.data["temperature"]

    lo, hi = 20, 45
    fig, ax = plt.subplots(figsize=(6, 7))
    m = (sp0 >= lo) & (sp0 <= hi)
    ax.plot(t0[m], sp0[m], color="#1f77b4", lw=0.8, label="Original Profile")
    mb = (bsp >= lo) & (bsp <= hi)
    ax.plot(bt[mb], bsp[mb], color=RED, marker=".", ms=9, label="Binned Profile")
    for b in np.arange(np.floor(lo), np.ceil(hi) + 1):
        ax.axhline(b, color="k", ls=":", lw=0.4)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Sea pressure (dbar)")
    ax.set_title("Using binaverage for 1 dbar bins")
    ax.set_ylim(hi, lo)
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, "RSKbinaverage1")


# --------------------------------------------------------------------------- #
# correct hold (zoom onto one zero-order hold)
# --------------------------------------------------------------------------- #
def gen_correcthold():
    """Zoom onto a zero-order hold in temperature/pressure and its correction."""
    rsk = _load()
    t = rsk.data["temperature"]
    p = rsk.data["pressure"]
    c = rsk.data["conductivity"]
    ts = rsk.data["timestamp"]

    # A genuine A2D hold repeats every channel of the missed sample.
    holdmask = (np.diff(t) == 0) & (np.diff(p) == 0) & (np.diff(c) == 0)
    holds = np.flatnonzero(holdmask) + 1
    holds = holds[(holds > 5) & (holds < 18912 - 5)]
    # Pick the hold whose neighbours have the steepest temperature trend so the
    # interpolated correction is clearly offset from the held value.
    h = max(holds, key=lambda hh: abs(t[hh + 2] - t[hh - 2]))

    torig, porig = t.copy(), p.copy()
    hp = rsk.correcthold(channels=["temperature", "pressure"], action="interp")

    w = slice(h - 3, h + 4)
    tt = ts[w].astype("datetime64[ms]")
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for ax, ch, orig, lab in zip(
        axes,
        ("temperature", "pressure"),
        (torig, porig),
        ("Temperature (°C)", "Pressure (dbar)"),
    ):
        ax.plot(
            tt, orig[w], "s--", color="k", mfc="#2ca02c", mec="#2ca02c", ms=9, label="Original data"
        )
        held = [i for i in hp.get(ch, []) if w.start <= i < w.stop]
        for j, i in enumerate(held):
            ax.plot(
                ts[i].astype("datetime64[ms]"),
                rsk.data[ch][i],
                "x",
                color=RED,
                ms=12,
                mew=3,
                label="Corrected data" if j == 0 else None,
            )
        ax.set_ylabel(lab)
        ax.legend(fontsize=8, loc="best")
    axes[1].set_xlabel("Time (UTC)")
    locator = mdates.AutoDateLocator()
    axes[1].xaxis.set_major_locator(locator)
    axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    _save(fig, "RSKcorrecthold")
    rsk.close()


# --------------------------------------------------------------------------- #
# smooth2 (low-pass filters on a noisy near-isothermal segment)
# --------------------------------------------------------------------------- #
def gen_smooth2():
    """Median/boxcar/triangle filters on a noisy near-isothermal temperature segment."""
    rsk = _load()
    windowLength, segment = 13, 120

    # Find the noisiest near-isothermal upcast window (most noise per unit trend).
    best = None
    for pi in range(5):
        u = rsk.getprofilesindices([pi], "up")[0]
        t = rsk.data["temperature"][u]
        for s in range(0, len(t) - segment, 30):
            win = np.arange(s, s + segment)
            noise = np.nanstd(t[win] - utils.runmed(t[win], windowLength))
            trend = abs(t[win][-1] - t[win][0])
            if noise > 0 and trend < 0.15:
                score = noise / (trend + 1e-6)
                if best is None or score > best[0]:
                    best = (score, pi, s)
    _, pi, s = best
    u = rsk.getprofilesindices([pi], "up")[0]
    win = np.arange(s, s + segment)
    t = rsk.data["temperature"][u][win]
    sp = rsk.data["sea_pressure"][u][win]

    fig, ax = plt.subplots(figsize=(6, 7))
    ax.plot(t, sp, color="k", lw=1.2, label="Temperature Series")
    ax.plot(utils.runmed(t, windowLength), sp, "-.", color="#1f77b4", lw=1, label="Median Filter")
    ax.plot(utils.runavg(t, windowLength), sp, "-.", color=RED, lw=1, label="Boxcar Filter")
    ax.plot(
        utils.runtriang(t, windowLength), sp, "-.", color="#2ca02c", lw=1, label="Triangle Filter"
    )
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Sea pressure (dbar)")
    ax.set_title(f"Smoothed temperature profile with windowLength={windowLength}")
    ax.invert_yaxis()
    # The overlaid filter traces fill the axes, so keep the legend off the data
    # by placing it just outside the top-right corner.
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    _save(fig, "RSKsmooth2")
    rsk.close()


# --------------------------------------------------------------------------- #
# remove loops (synthetic slow cast with ship-heave loops)
# --------------------------------------------------------------------------- #
def gen_removeloops():
    """Slow profiling downcast with a handful of discrete ship-heave loops."""
    rng = np.random.default_rng(7)
    dt = 0.5
    # Downcast to ~19 dbar: a predominantly steady ~0.32 m/s descent with a
    # handful of discrete ship-heave slowdowns that briefly drag the profiling
    # velocity below the 0.1 m/s threshold (the loops removeloops flags), rather
    # than a continuous spiral. The velocity is built directly so most of the
    # descent stays well above threshold with only occasional dips and surges.
    n = 143
    idx = np.arange(n)
    tsec = idx * dt
    vel = 0.32 + 0.06 * np.sin(2 * np.pi * tsec / 10.0) + rng.normal(0, 0.025, n)
    # Discrete slowdowns: brief dips that just cross below the threshold.
    for c, a in zip((12, 28, 46, 66, 86, 108, 128), (0.30, 0.36, 0.28, 0.40, 0.30, 0.34, 0.38)):
        vel = vel - a * np.exp(-((idx - c) ** 2) / (2 * 1.6**2))
    # A couple of occasional fast surges (the >0.5 m/s excursions).
    for c, a in ((57, 0.32), (98, 0.28)):
        vel = vel + a * np.exp(-((idx - c) ** 2) / (2 * 1.8**2))
    depth_d = np.clip(np.concatenate([[0.0], np.cumsum(0.5 * (vel[1:] + vel[:-1]) * dt)]), 0, None)
    turn = depth_d.size - 1
    # A short clean upcast so the profile is a full down/up pair.
    tu = np.arange(dt, 20, dt)
    depth_u = np.clip(depth_d[-1] - 0.5 * tu, 0, None)
    depth = np.concatenate([depth_d, depth_u])
    tsec_all = np.arange(depth.size) * dt
    ts = np.datetime64("2021-08-15T14:00:00", "ms") + (tsec_all * 1000).astype("timedelta64[ms]")
    # Temperature in a narrow ~0.2 degC band: gently warming with depth, with
    # fine structure and a small step near 15 dbar, like a real shallow cast.
    temp = (
        26.0
        + 0.11 * (depth / 19.0)
        + 0.06 / (1.0 + np.exp(-(depth - 15.5) * 3.0))
        + 0.02 * np.sin(depth * 1.7)
        + rng.normal(0, 0.004, depth.size)
    )
    cond = np.full(depth.size, 35.0)
    rsk = _synth(
        ts,
        [cond, temp, depth + 10.1325],
        ["conductivity", "temperature", "pressure"],
        ["mS/cm", "°C", "dbar"],
    )
    rsk.deriveseapressure()
    rsk.derivedepth()
    rsk.derivevelocity()
    _add_casts(rsk, [(0, turn, depth.size - 1)])

    down = rsk.getprofilesindices([0], "down")[0]
    # Capture the originals before removeloops replaces flagged samples with NaN.
    otemp = rsk.data["temperature"].copy()
    ovel = rsk.data["velocity"].copy()
    sp = rsk.data["sea_pressure"].copy()
    flagged = np.asarray(rsk.removeloops(direction="down", threshold=0.1), dtype=int)
    fl = np.intersect1d(flagged, down)

    fig, axes = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
    axes[0].plot(otemp[down], sp[down], color="#1f77b4", lw=0.8, marker=".", ms=3)
    axes[0].plot(otemp[fl], sp[fl], "o", mfc=RED, mec=RED, ms=4, label="Flagged data")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_title("Temperature")
    axes[1].plot(ovel[down], sp[down], color="#1f77b4", lw=0.8, marker=".", ms=3)
    axes[1].plot(ovel[fl], sp[fl], "o", mfc=RED, mec=RED, ms=4)
    axes[1].axvline(0.1, color=RED, ls="-.", lw=1, label="Threshold (0.1 m/s)")
    axes[1].set_xlabel("Velocity (m/s)")
    axes[1].set_title("Velocity")
    axes[0].set_ylabel("Sea pressure (dbar)")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[0].invert_yaxis()
    _save(fig, "RSKremoveloops")


# --------------------------------------------------------------------------- #
# bin average by sea pressure (synthetic shallow coastal cast, guide figure)
# --------------------------------------------------------------------------- #
def gen_pp_binaverage():
    """Shallow coastal upcast binned into 0.25 dbar bins over [0.5, 5.5]."""
    rng = np.random.default_rng(22)
    dt = 0.5
    # Down then up over 0-6 dbar, slow enough that each 0.25 dbar bin holds
    # several samples so averaging visibly smooths the instrument noise.
    n = 130
    pdn = 6.0 * (1 - np.cos(np.linspace(0, np.pi, n))) / 2.0  # 0 -> 6 smoothly
    p = np.concatenate([pdn, pdn[::-1][1:]])
    turn = pdn.size - 1
    tsec = np.arange(p.size) * dt
    ts = np.datetime64("2015-06-20T09:00:00", "ms") + (tsec * 1000).astype("timedelta64[ms]")
    # Warm, fresh surface lens over a cooler, saltier layer + instrument noise.
    thermo = 1.0 / (1.0 + np.exp((p - 1.3) * 4.0))
    temp = 8.0 + 4.0 * thermo + rng.normal(0, 0.06, p.size)
    cond = 33.0 + 4.0 * thermo + rng.normal(0, 0.05, p.size)
    rsk = _synth(
        ts,
        [cond, temp, p + 10.1325],
        ["conductivity", "temperature", "pressure"],
        ["mS/cm", "°C", "dbar"],
    )
    rsk.deriveseapressure()
    rsk.derivesalinity()
    _add_casts(rsk, [(0, turn, p.size - 1)])

    up = rsk.getprofilesindices([0], "up")[0]
    chans = ("conductivity", "temperature", "salinity")
    raw = {c: rsk.data[c][up].copy() for c in chans}
    rawsp = rsk.data["sea_pressure"][up].copy()
    rsk.binaverage(binBy="sea_pressure", binSize=0.25, boundary=[0.5, 5.5], direction="up")
    bsp = rsk.data["sea_pressure"]

    labels = ("Conductivity (mS/cm)", "Temperature (°C)", "Salinity (PSU)")
    fig, axes = plt.subplots(1, 3, figsize=(9, 5.5), sharey=True)
    for ax, ch, lab in zip(axes, chans, labels):
        ax.plot(raw[ch], rawsp, color="c", lw=2, label="Original data")
        ax.plot(rsk.data[ch], bsp, "o--", color="k", mfc="none", ms=4, lw=1, label="Processed data")
        ax.set_xlabel(lab)
        # Near-surface values sit at the low (left) end at depth, so the raw
        # scatter fills the lower-left; the upper-left corner stays clear.
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("Sea Pressure (dbar)")
    axes[0].set_ylim(5.6, 0.3)
    _save(fig, "post_processing_binaverage")


# --------------------------------------------------------------------------- #
# despike (synthetic smooth series with injected spikes)
# --------------------------------------------------------------------------- #
def gen_despike():
    """Smooth temperature series with six injected isolated spikes."""
    rng = np.random.default_rng(33)
    n = 160
    idx = np.arange(n)
    base = 24.475 + 0.012 * np.sin(2 * np.pi * idx / 130.0) - 0.004 * np.cos(2 * np.pi * idx / 41.0)
    temp = base + rng.normal(0, 0.0015, n)
    spike_idx = np.array([23, 52, 74, 101, 128, 146])
    signs = np.array([1, -1, 1, 1, -1, 1])
    temp[spike_idx] += signs * rng.uniform(0.02, 0.03, spike_idx.size)
    ts = np.datetime64("2019-05-10T00:00:00", "ms") + (idx * 1000).astype("timedelta64[ms]")
    rsk = _synth(ts, [temp], ["temperature"], ["°C"])

    orig = temp.copy()
    threshold, windowLength = 4.0, 11
    ref = utils.runmed(orig, windowLength)
    std = float(np.nanstd(orig - ref))
    spikes = rsk.despike(
        channels="temperature", threshold=threshold, windowLength=windowLength, action="nan"
    )
    sp = spikes.get("temperature", np.array([], dtype=int))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(idx, orig, color="#1f77b4", lw=1, label="Original time series")
    ax.plot(idx, ref, "k.-", lw=0.8, ms=3, label="Reference series")
    ax.plot(idx, ref + threshold * std, "--", color="#2ca02c", lw=1, label="ref + threshold*std")
    ax.plot(idx, ref - threshold * std, "--", color="#2ca02c", lw=1, label="ref - threshold*std")
    ax.plot(sp, orig[sp], "o", mfc="none", mec=RED, ms=9, mew=1.3, label="Spikes")
    ax.set_xlabel("Index")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Despiking a temperature time series")
    # The trace fills the axes, so place the legend just outside (top-right) to
    # keep it off the data and reference band.
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    _save(fig, "RSKdespike")


# --------------------------------------------------------------------------- #
# bin average by time (synthetic moored record, 10 minute bins)
# --------------------------------------------------------------------------- #
def gen_binaverage3():
    """Moored temperature record (warming trend + tide) averaged into 10 min bins."""
    rng = np.random.default_rng(44)
    dt = 5.0
    dur = 6600  # s (1 h 50 m)
    tsec = np.arange(0, dur, dt)
    n = tsec.size
    warm = 21.35 + 1.35 * (tsec / tsec[-1])
    tide = 0.12 * np.sin(2 * np.pi * tsec / 2600.0 + 0.5)
    temp = warm + tide + rng.normal(0, 0.05, n)
    # a couple of brief natural excursions, as in the original figure
    temp[int(0.62 * n) : int(0.62 * n) + 2] += 0.22
    temp[int(0.86 * n) : int(0.86 * n) + 2] += 0.28
    ts0 = np.datetime64("2016-09-12T14:15:00", "ms")
    ts = ts0 + (tsec * 1000).astype("timedelta64[ms]")
    rsk = _synth(ts, [temp], ["temperature"], ["°C"])

    otime, otemp = ts.copy(), temp.copy()
    rsk.binaverage(binBy="time", binSize=600.0)
    btime = rsk.data["timestamp"]
    btemp = rsk.data["temperature"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(otime, otemp, color="#1f77b4", lw=0.6, label="Original data")
    ax.plot(btime, btemp, color=RED, marker=".", ms=8, lw=1, label="Binned data")
    for e in ts0 + (np.arange(0, dur + 600, 600) * 1000).astype("timedelta64[ms]"):
        ax.axvline(e, color="k", ls=":", lw=0.4)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Averaging temperature into 10 minute bins")
    ax.legend(fontsize=9, loc="upper left")
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    _save(fig, "RSKbinaverage3")


# --------------------------------------------------------------------------- #
# centre burst timestamp (synthetic burst schedule)
# --------------------------------------------------------------------------- #
def gen_centrebursttimestamp():
    """Burst-mode pressure record; sample time moved from burst start to mid-point."""
    rng = np.random.default_rng(55)
    nbursts = 4
    samplingCount = 300  # 1 Hz samples per burst -> 5 minute bursts
    samplingPeriod = 1000  # ms
    repetition = 600  # s between burst starts
    base = np.datetime64("2018-03-02T00:00:00", "ms")
    burst_ts, burst_p, avg_ts, avg_p = [], [], [], []
    for b in range(nbursts):
        start = b * repetition
        tb = start + np.arange(samplingCount) * (samplingPeriod / 1000.0)
        mean_p = 21.0 - 0.11 * b  # gently falling tide across bursts
        swell = 0.10 * np.sin(2 * np.pi * (tb - start) / 8.0)
        pb = mean_p + swell + rng.normal(0, 0.02, samplingCount)
        burst_ts.append(base + (tb * 1000).astype("timedelta64[ms]"))
        burst_p.append(pb)
        avg_ts.append(base + int(start * 1000))
        avg_p.append(float(pb.mean()))
    burst_ts_all = np.concatenate(burst_ts)
    burst_p_all = np.concatenate(burst_p)

    rsk = _synth(
        np.array(avg_ts, dtype="datetime64[ms]"), [np.array(avg_p)], ["pressure"], ["dbar"]
    )
    rsk.scheduleInfo = BurstInfo(
        burstID=1,
        scheduleID=1,
        samplingPeriod=samplingPeriod,
        repetitionPeriod=repetition * 1000,
        samplingCount=samplingCount,
    )
    before = rsk.data["timestamp"].copy()
    rsk.centrebursttimestamp()
    after = rsk.data["timestamp"].copy()

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
    for ax, tstamps, title in (
        (axes[0], before, "timestamp at beginning of burst"),
        (axes[1], after, "timestamp at mid-point of burst"),
    ):
        ax.plot(burst_ts_all, burst_p_all, color="#1f77b4", lw=0.7, label="burst data")
        ax.plot(tstamps, avg_p, "o", color="#d95319", ms=9, label="average of burst")
        ax.set_title(title)
        ax.set_ylabel("Pressure (dbar)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].set_xlabel("Time (UTC)")
    locator = mdates.AutoDateLocator()
    axes[1].xaxis.set_major_locator(locator)
    axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    _save(fig, "RSKcentrebursttimestamp")


# --------------------------------------------------------------------------- #
# images 2 & 3 (synthetic multi-cast deployment with a gap)
# --------------------------------------------------------------------------- #
def _build_multicast():
    """Nine-cast deployment split into two groups by a one hour gap."""
    rng = np.random.default_rng(66)
    # Cast start offsets (minutes). The 0->2 min pair fixes the interpolation
    # grid step small enough that the 5 min inter-cast spacing shows as a gap in
    # images_2, while the 60 min group gap dwarfs the 6 min threshold.
    offsets = [0, 2, 7, 12, 17, 22, 82, 87, 92]
    maxdepth, dt, rate = 18.0, 1.0, 0.5
    base = np.datetime64("2017-09-13T15:35:00", "ms")
    all_ts, all_p, all_temp, casts = [], [], [], []
    idx = 0
    for ci, off in enumerate(offsets):
        nd = int(maxdepth / rate / dt)
        pdn = rate * dt * np.arange(nd + 1)
        p = np.concatenate([pdn, pdn[::-1][1:]])
        surf = 18.3 + 0.10 * ci  # slow surface warming through the deployment
        deep = 13.0 + 0.12 * ci
        temp = deep + (surf - deep) / (1.0 + np.exp((p - 6.0) * 0.6)) + rng.normal(0, 0.05, p.size)
        tcast = off * 60 + np.arange(p.size) * dt
        all_ts.append(base + (tcast * 1000).astype("timedelta64[ms]"))
        all_p.append(p)
        all_temp.append(temp)
        turn = pdn.size - 1
        casts.append((idx, idx + turn, idx + p.size - 1))
        idx += p.size
    ts = np.concatenate(all_ts)
    rsk = _synth(
        ts,
        [np.concatenate(all_p) + 10.1325, np.concatenate(all_temp)],
        ["pressure", "temperature"],
        ["dbar", "°C"],
    )
    rsk.deriveseapressure()
    _add_casts(rsk, casts)
    rsk.binaverage(direction="down", binSize=1.0, boundary=0.5)
    return rsk


def _thin_time_axis(axes):
    """Thin the datetime x-axis so its tick labels don't collide.

    ``images`` leaves the default date locator, which packs ~10 labels across
    this short deployment and overruns them into each other; a capped locator
    with the compact ConciseDateFormatter keeps them legible.
    """
    ax = axes[0]
    locator = mdates.AutoDateLocator(maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def gen_images2():
    """images(showgap=True): every inter-cast gap left intact."""
    rsk = _build_multicast()
    fig, axes = rsk.images(channels="temperature", direction="down", showgap=True)
    _thin_time_axis(axes)
    _save(fig, "RSKimages_2")


def gen_images3():
    """images(showgap=True, threshold=360): gaps under six minutes filled."""
    rsk = _build_multicast()
    fig, axes = rsk.images(channels="temperature", direction="down", showgap=True, threshold=360.0)
    _thin_time_axis(axes)
    _save(fig, "RSKimages_3")


# --------------------------------------------------------------------------- #
# correct tau (synthetic paired-optode descent)
# --------------------------------------------------------------------------- #
def _lag(signal, tau, dt):
    """First-order exponential sensor response with time constant ``tau``."""
    a = np.exp(-dt / tau)
    out = np.empty_like(signal)
    out[0] = signal[0]
    for i in range(1, signal.size):
        out[i] = a * out[i - 1] + (1.0 - a) * signal[i]
    return out


def gen_correcttau():
    """Fast vs standard optode on a common true O2 profile, corrected by tau."""
    rng = np.random.default_rng(77)
    dt = 1.0
    rate = 1.0  # m/s descent
    nd = int(70.0 / rate / dt)
    pdn = rate * dt * np.arange(nd + 1)
    depth = np.concatenate([pdn, pdn[::-1][1:]])
    turn = pdn.size - 1
    tsec = np.arange(depth.size) * dt
    ts = np.datetime64("2020-10-05T12:00:00", "ms") + (tsec * 1000).astype("timedelta64[ms]")

    # "True" dissolved O2 saturation vs depth: high near the surface, a broad
    # mid-depth oxygen minimum, then recovering toward the bottom, plus fine
    # structure -- the amplitude and phase a slow optode blurs away. Shaped to
    # mirror the surface-high / mid-minimum / deep-recovery MATLAB original.
    true_o2 = (
        82.0
        + 13.0 * np.cos(2 * np.pi * depth / 70.0)
        - 3.0 * (depth / 70.0)
        + 1.4 * np.sin(depth / 2.3)
    )
    fast = _lag(true_o2, 1.0, dt) + rng.normal(0, 0.05, depth.size)  # tau = 1 s reference
    standard = _lag(true_o2, 8.0, dt) + rng.normal(0, 0.05, depth.size)  # tau = 8 s optode

    temp = 12.0 - 6.0 / (1.0 + np.exp(-(depth - 20.0) * 0.5))
    rsk = _synth(
        ts,
        [standard, temp, depth + 10.1325],
        ["dissolved_o2_saturation", "temperature", "pressure"],
        ["%", "°C", "dbar"],
    )
    rsk.deriveseapressure()
    _add_casts(rsk, [(0, turn, depth.size - 1)])

    down = rsk.getprofilesindices([0], "down")[0]
    rsk.correcttau(channel="dissolved_o2_saturation", tauResponse=8, direction="down", profiles=0)
    corrected = rsk.data["dissolved_o2_saturation"][down]
    sp = rsk.data["sea_pressure"][down]
    fastd, stdd = fast[down], standard[down]
    d_std = stdd - fastd
    d_cor = corrected - fastd

    blue, yellow = "#0072bd", "#edb120"
    fig, axes = plt.subplots(1, 3, figsize=(12, 6))
    axes[0].plot(fastd, sp, "k", lw=1.2, label="fast")
    axes[0].plot(stdd, sp, color=blue, lw=1.2, label="standard")
    axes[0].plot(corrected, sp, color=yellow, lw=1.2, label="standard corrected")
    axes[0].set_title("Dissolved O2 (%)")
    axes[0].set_ylabel("Sea Pressure (dbar)")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="upper left")

    axes[1].plot(d_std, sp, color=blue, lw=1.0, label="standard - fast")
    axes[1].plot(d_cor, sp, color=yellow, lw=1.0, label="corrected - fast")
    axes[1].axvline(0.0, color="k", ls="--", lw=0.8)
    axes[1].set_title("DO difference (%)")
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=8, loc="upper left")

    bins = np.linspace(-10, 10, 21)
    axes[2].hist(d_std, bins=bins, color=blue, alpha=0.6, label="standard - fast")
    axes[2].hist(d_cor, bins=bins, color=yellow, alpha=0.6, label="corrected - fast")
    axes[2].set_title("Histogram of differences")
    axes[2].set_xlabel("DO difference (%)")
    # Stats mirror the MATLAB original: blue (standard) upper-left, yellow
    # (corrected) upper-right, sitting below the upper-right legend.
    axes[2].text(
        0.03,
        0.80,
        f"mean = {d_std.mean():.2f} %\nstd = {d_std.std():.2f} %",
        transform=axes[2].transAxes,
        va="top",
        ha="left",
        color=blue,
        fontsize=9,
    )
    axes[2].text(
        0.97,
        0.80,
        f"mean = {d_cor.mean():.2f} %\nstd = {d_cor.std():.2f} %",
        transform=axes[2].transAxes,
        va="top",
        ha="right",
        color="#b8860b",
        fontsize=9,
    )
    axes[2].legend(fontsize=8, loc="upper right")
    _save(fig, "RSKcorrecttau")


GENERATORS = {
    "RSKsmooth1": gen_smooth1,
    "post_processing_RemoveLoops": gen_pp_removeloops,
    "RSKbinaverage1": gen_binaverage1,
    "RSKcorrecthold": gen_correcthold,
    "RSKsmooth2": gen_smooth2,
    "RSKremoveloops": gen_removeloops,
    "post_processing_binaverage": gen_pp_binaverage,
    "RSKdespike": gen_despike,
    "RSKbinaverage3": gen_binaverage3,
    "RSKcentrebursttimestamp": gen_centrebursttimestamp,
    "RSKimages_2": gen_images2,
    "RSKimages_3": gen_images3,
    "RSKcorrecttau": gen_correcttau,
}


def main(argv):
    targets = argv[1:] or list(GENERATORS)
    for name in targets:
        if name not in GENERATORS:
            print(f"unknown image: {name}", file=sys.stderr)
            continue
        GENERATORS[name]()


if __name__ == "__main__":
    main(sys.argv)
