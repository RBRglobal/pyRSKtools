#!/usr/bin/env python3
# Standard/external imports
from __future__ import annotations
from typing import *
import csv
import inspect
import os
import re
import sqlite3
import time
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Module imports
from pyrsktools.datatypes import *
from pyrsktools import channels as pychannels
from pyrsktools.readers import load_reader, RSKEPDesktopReader
from pyrsktools import __version__ as pyversion
from pyrsktools.utils import formatchannelname, semver2int
from pyrsktools._rsk._utils import (
    _read_offset_from_utc_ms,
    _schedule_has_pressure,
)
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from pyrsktools import RSK


def copy(self: RSK) -> RSK:
    """Create a full `deep <https://docs.python.org/3/library/copy.html#copy.deepcopy>`_
    copy of the current :class:`.RSK` instance. The new copy will contain all the data
    of, and be fully independent from, the original.

    Returns:
        RSK: a deep copy of the current :class:`.RSK` instance.
    """
    # Save references to all stateful objects from the current instance
    db = self._db
    reader = self._reader
    # Set all stateful objects of the current instance to None
    self._reader = None
    self._db = None
    # Take a deep copy of the current instance, i.e., create a new copied instance;
    # without any stateful objects
    rskCopy = deepcopy(self)
    # Restore the current instance's stateful objects
    self._db = db
    self._reader = reader
    # Now create new stateful objects for the copied instance
    rskCopy._db = sqlite3.connect(f"file:{self.filename}?mode=ro", uri=True)
    _, rskCopy._reader = load_reader(rskCopy._db)
    # rskCopy is now fully independent from the current instance, i.e.,
    # a full deep copy (with the exception of new instances of the stateful objects)
    return rskCopy


def create(
    cls: Type[RSK],
    timestamps: Collection[np.datetime64],
    values: Collection[Collection[float]],
    channels: Collection[str],
    units: Collection[str],
    filename: str = "sample.rsk",
    model: str = "unknown",
    serialID: int = 0,
) -> RSK:
    """Create an :class:`RSK` instance from given time series data.

    Args:
        timestamps (Collection[np.datetime64]): a 1D array/list of timestamps (np.datetime64 format) of size n
        values (Collection[Collection[float]]): a 2D array/list of data of size [n,m]
        channels (Collection[str]): a 1D array/list of channel names of size m
        units (Collection[str]): a 1D array/list of channel units of size m
        filename (str, optional): filename to give a general description of the data. Defaults to "sample.rsk".
        model (str, optional): instrument model from which data was collected. Defaults to "unknown".
        serialID (int, optional): serial ID of the instrument from which data was collected. Defaults to 0.

    Returns:
        RSK: created :class:`RSK` class instance with given time series data.

    Creates an instance of this class containing data and channels specified by the user.
    For example, the data could originate from a CTD on a profiling float or a glider.
    The data could even come from CTDs from manufacturers.
    The purpose of this function is to allow users to easily apply pyRSKtools post-processing
    and visualisation functions to any dataset. It is particularly convenient when one needs to
    compare data measured with an RBR CTD to other sources (e.g., other CTDs or bottle samples).

    Example:

    >>> timestamps = [np.datetime64(1651550400000, "ms"),
    ...               np.datetime64(1651550402000, "ms"),
    ...               np.datetime64(1651550404000, "ms")]
    ... values = [[39.9973,   16.2695,   10.1034],
    ...           [39.9873,   16.2648,   10.1266],
    ...           [39.9887,   16.2553,   10.1247]]
    ... channels = ["conductivity","temperature","pressure"]
    ... units = ["mS/cm","°C","dbar"]
    ... rsk = RSK.create(timestamps=timestamps, values=values, channels=channels, units=units)
    """
    if len(timestamps) == 0 or len(values) == 0 or len(channels) == 0 or len(units) == 0:
        raise ValueError("Argument given with length of zero.")

    n, m = len(timestamps), len(channels)

    if len(units) != m:
        raise ValueError("Argument 'units' has length unequal to argument 'channels'")

    if len(values) != n:
        raise ValueError("Argument 'values' has length unequal to argument 'timetamps'")

    # Create an RSK class instance
    rsk = cls(filename)

    # Do data type conversions and create channels
    timestamps = np.array(timestamps, dtype="datetime64[ms]")
    channelInstances = []
    channelMap = {
        c.longName: c
        for _, c in inspect.getmembers(pychannels, predicate=lambda t: isinstance(t, Channel))
    }  # Maps longNames (keys) to channel datatypes (values) so we can get shortNames and _dbName
    dtype = [("timestamp", "datetime64[ms]")]
    for i, channelName in enumerate(channels):
        channelInstances.append(
            Channel(
                channelID=i,
                shortName=(
                    channelMap[channelName].shortName if channelName in channelMap else "cnt_00"
                ),
                longName=channelName,
                units=units[i],  # type: ignore
                unitsPlainText=units[i],  # type: ignore
                _dbName=(
                    channelMap[channelName]._dbName if channelName in channelMap else channelName
                ),
            )
        )
        dtype.append((channelName, "float64"))

    # Populate as much of the RSK class instance as we can
    rsk.dbInfo = DbInfo(
        version=RSKEPDesktopReader.MAX_SUPPORTED_SEMVER,
        type=RSKEPDesktopReader.TYPE,
    )
    rsk.data = np.fromiter(
        ((timestamps[i], *v) for i, v in enumerate(values)),
        dtype=dtype,
        count=n,
    )
    rsk.channels = channelInstances
    rsk.instrument = Instrument(
        instrumentID=1,
        serialID=serialID,
        model=model,
    )
    rsk.deployment = Deployment(
        deploymentID=1,
        instrumentID=rsk.instrument.instrumentID,
        timeOfDownload=np.datetime64("now", "ms"),
        name=filename,
    )
    rsk.appSettings = [
        AppSetting(
            deploymentID=rsk.deployment.deploymentID,
            ruskinVersion=pyversion,
        )
    ]
    rsk.epoch = Epoch(
        deploymentID=rsk.deployment.deploymentID,
        startTime=rsk.data["timestamp"][0],
        endTime=rsk.data["timestamp"][1] if rsk.data.size > 1 else rsk.data["timestamp"][0],
    )
    # Chooses schedule type as "continuous" by default.
    # TODO: double-check whether if the above choice is reasonable
    rsk.schedule = Schedule(
        scheduleID=1,
        instrumentID=rsk.instrument.instrumentID,
        mode="continuous",
    )
    rsk.scheduleInfo = ContinuousInfo(
        continuousID=1,
        scheduleID=rsk.schedule.scheduleID,
        samplingPeriod=np.average(np.diff(rsk.data["timestamp"].astype("uint64"))),
    )

    rsk.appendlog("RSK instance created by the RSK.create() class method.")
    return rsk


def addchannel(
    self: RSK,
    data: Collection[float],
    channel: str = "unknown",
    units: str = "unknown",
    isMeasured: int = 0,
    isDerived: int = 0,
    schedule: Union[str, int] = "default",
    shortName: Optional[str] = None,
) -> None:
    """Add a new channel with a defined channel name and unit. If the new channel already
    exists in the current RSK instance, it will overwrite the old one.

    The channel is added to the specified schedule and padded with NaN in all other schedules
    to maintain structural consistency across dataArrays.

    For multi-schedule RSK files, the schedule must be specified explicitly.

    Args:
        data (Collection[float]): Array containing the data to be added.
        channel (str, optional): name of the added channel. Defaults to "unknown".
        units (str, optional): unit of the added channel. Defaults to "unknown".
        isMeasured (int, optional): whether the added channel is directly measured. Defaults to 0.
        isDerived (int, optional): whether the added channel is derived from other channels. Defaults to 0.
        schedule (Union[str, int], optional): which schedule to add data to. For multi-schedule files,
            an explicit schedule label must be provided (e.g., ``"s.CTD"``); a 1-based integer
            schedule id is also accepted. Defaults to "default", which auto-resolves to the single
            available schedule.
        shortName (str, optional): channel-type short name for the new channel. Defaults to None;
            a known channel keeps its registered type, and an unknown one gets a generic count
            type (``"cnt_00"``) unless a short name is given (e.g. to inherit a source channel's type).

    Example:

    >>> data = gsw.SA_from_SP(rsk.data["salinity"], rsk.data["sea_pressure"], -150, 49)
    ... rsk.addchannel(data, "absolute_salinity", units="g/kg", isMeasured=0, isDerived=1)
    ... # For multi-schedule files, specify the schedule:
    ... rsk.addchannel(data, "absolute_salinity", units="g/kg", schedule="s.CTD")
    """
    self.dataexistsorerror()

    if self.scheduleNumber > 1 and schedule == "default":
        raise ValueError(
            "For multi-schedule RSK files, 'schedule' must be specified explicitly "
            "(e.g., schedule='s.CTD'). Use RSK.schedules to check available schedule labels."
        )

    scheduleId = self._resolve_schedule(schedule)
    schedule_list = [scheduleId]

    data_temp = self.dataArrays[scheduleId - 1]

    if len(data) != len(data_temp):
        raise ValueError(
            f"Expected len of argument 'data' to be {len(data_temp)} but got len of {len(data)}."
        )

    formattedChannel = formatchannelname(channel)
    if channel != formattedChannel:
        self.printwarning(
            f"Argument 'channel' improperly formatted, did you mean {formattedChannel}?"
        )

    channelMap = {
        c.longName: c
        for _, c in inspect.getmembers(pychannels, predicate=lambda t: isinstance(t, Channel))
    }  # Maps longNames (keys) to channel datatypes (values) so we can get shortNames and _dbName

    if channel in channelMap:
        channelInstance = Channel(
            # An explicit shortName still wins, so a derived channel (e.g. the ADC
            # temperature correction) can inherit its source channel's instrument type.
            shortName=shortName or channelMap[channel].shortName,
            longName=channel,
            units=units,
            unitsPlainText=units,
            _dbName=channelMap[channel]._dbName,
        )
    else:
        channelInstance = Channel(
            longName=channel,
            shortName=shortName or "cnt_00",
            units=units,
            unitsPlainText=units,
            _dbName=channel,
        )

    self.appendchannel(channelInstance, data, isMeasured, isDerived, scheduleId)
    unitsSuffix = f" ({units})" if units else ""
    self.appendlog(f"{channel}{unitsSuffix} added to data table by RSK.addchannel().")
    self.appendnanchannel(channelInstance, schedule_list)


def removecasts(self: RSK, direction: str = "up") -> None:
    """Remove the data elements with either an increasing or decreasing pressure.

    Removes casts across all schedules using the stored profile direction metadata.
    Profile elements are kept aligned across schedules.

    Args:
        direction (str, optional): cast direction of either "up" or "down". Defaults to "up".

    **NOTE**: When there are only downcasts in the current :class:`RSK` instance, the request to
    remove downcasts will not take effect. The same for upcasts.

    Example:

    >>> rsk.removecasts(direction="up")
    """
    self.dataexistsorerror()
    self.channelsexistorerror(pychannels.Pressure)

    if direction not in ("up", "down"):
        raise ValueError(f"Invalid direction: {direction}.")

    # Build removal mask from stored profile regions, then apply to all schedules
    for scheduleId in range(1, self.scheduleNumber + 1):
        data_array = self.dataArrays[scheduleId - 1]

        try:
            profileIndices = self.getprofilesindices(direction=direction, schedule=scheduleId)
        except ValueError:
            continue

        if len(profileIndices) == 0:
            continue

        updated_data = np.delete(data_array, np.concatenate(profileIndices))
        self.dataArrays[scheduleId - 1] = updated_data

    # Remove the cast regions for this direction
    self.regions = [
        r
        for r in self.regions
        if not isinstance(r, RegionCast) or r.regionType.lower() != direction
    ]

    self.appendlog(f"{direction}casts removed from all schedules.")


def appendlog(self: RSK, logentry: str) -> None:
    """Append the entry and current time to the log field.

    Args:
        logentry (str): comment that will be added to the log.

    Appends the entry and current time to the log field.
    It is frequently called by other RSK methods for record use so that the users will not
    lose track of what happened to the file or the data. This method can also be called by
    the user to record any customised behaviour.

    Example:

    >>> rsk.appendlog(logentry="New channel practical salinity is added.")
    """
    # Funny cludge below. If this method is invoked twice at the same instant,
    # the second invocation will produce the same timestamp and overwrite
    # the first invocation's log. We want to save datetime in ms to be consistent
    # with the rest of the code, so limit by 1 ms instead
    # of doing the sensible thing of using nanoseconds.
    time.sleep(1.0 / 1000.0)

    self.logs[np.datetime64(time.time_ns() // 1_000_000, "ms")] = logentry


def printchannels(self: RSK) -> None:
    """Display instrument information, channel names, and units in the current RSK instance.

    Example:

    >>> rsk.printchannels()

    Example output::

        Model: RBRconcerto³
        Serial ID: 60662
        Sampling period: 0.125 second
            index               name                  unit
            _____    ____________________________    _______

            0        'conductivity'                  'mS/cm'
            1        'temperature'                   '°C'
            2        'pressure'                      'dbar'
            3        'temperature1'                  '°C'
            4        'temperature2'                  '°C'
            5        'sea_pressure'                  'dbar'
            6        'salinity'                      'PSU'
    """
    print(f"Model:           {self.instrument.model}")
    print(f"Serial ID:       {self.instrument.serialID}")
    print(f"Sampling period: {self.scheduleInfo.samplingperiod()} second")
    print(f"Channels:        index{' '*17}name{' '*18}unit")
    print(f"                 {'_'*5:<{10}}{'_'*28:<{32}}{'_'*8}")

    channelNames, channelUnits = self.getchannelnamesandunits([])
    for i in range(len(channelNames)):
        print(f"                 {i:<{10}}{channelNames[i]:<{32}}{channelUnits[i]}")


def printlog(self: RSK) -> None:
    """Display the processing log of the current RSK instance, one entry per line in chronological order.

    Each line shows the time the entry was recorded followed by the entry text, separated
    by a vertical bar. The log is populated automatically by most RSK methods (see
    :meth:`.RSK.appendlog`) so that users can keep track of what has happened to the file
    or the data. When the log is empty, a short notice is printed instead.

    Example:

    >>> rsk.printlog()

    Example output::

        Log:             timestamp                 entry
                         _______________________   ________________________________________
                         2026-07-20 17:26:17.372 | example.rsk opened using pyRSKtools v1.3.0.
                         2026-07-20 17:26:18.981 | Sea pressure calculated using an atmospheric pressure of 10.1325 dbar.

    Note that the file name in the "opened" entry appears exactly as it was passed to
    :class:`.RSK`, so it may include a directory path.
    """
    if not self.logs:
        print("No log entries.")
        return

    print(f"{'Log:':<17}timestamp{' '*17}entry")
    print(f"{'':<17}{'_'*23:<{26}}{'_'*40}")
    for timestamp in np.sort(np.asarray(list(self.logs))):
        formatted = str(timestamp).replace("T", " ")
        print(f"{'':<17}{formatted} | {self.logs[timestamp]}")


def getregionsbytypes(
    self: RSK, types: Union[Type[Region], Collection[Type[Region]]]
) -> List[Region]:
    """Retrieve all the regions from :obj:`.RSK.regions` that match
    the list of Region types passed in as an argument.

    NOTE: a Region type is any class that inherits from :class:`.Region`.

    Args:
        types (Union[Type[Region], Collection[Type[Region]]]): a single or list of Region type(s)

    Returns:
        List[Region]: the filtered list of Region instances obtained from :obj:`.RSK.regions`.
    """
    types = set(types) if hasattr(types, "__iter__") else {types}  # type: ignore
    return [region for region in self.regions if type(region) in types]


# ---------------------------------------------------------------------------
# RSKTOOLS-465: Barometric correction (importbarometer / removebarometer) and
# the helpers they share with deriveseapressure (offset lookups). All
# barometer-related state mutation lives here alongside other RSK mutators.
# ---------------------------------------------------------------------------


def _resolve_source_tuple(source: tuple) -> Tuple[np.ndarray, np.ndarray]:
    """Accept (ts_utc_ns, pressures_dbar). Both ndarray-like, 1-D, equal length, non-empty."""
    ts, p = source
    ts = np.asarray(ts, dtype="int64")
    p = np.asarray(p, dtype="float64")
    if ts.ndim != 1 or p.ndim != 1 or ts.size != p.size:
        raise ValueError(
            "source tuple: (timestamps_utc_ns, pressures_dbar) must be 1-D, equal length"
        )
    if ts.size == 0:
        raise ValueError("source tuple is empty")
    return ts, p


def _apply_exclusion_mask(
    ts_native_ms: np.ndarray,
    p: np.ndarray,
    regions: Optional[Collection[Region]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop samples falling inside any EXCLUSION region of the source
    (Ruskin RSK-14004).

    Region tstamps are stored in the owning RSK's native timebase, so the
    mask is applied in native ms BEFORE any UTC conversion. No extra math is
    needed beyond the mask: ``np.interp`` bridges interior gaps linearly and
    the closest-hold covers truncated ends.
    """
    exclusions = [r for r in (regions or []) if (r.type or "").upper() == "EXCLUSION"]
    if not exclusions:
        return ts_native_ms, p
    keep = np.ones(ts_native_ms.shape, dtype=bool)
    for r in exclusions:
        lo = int(np.datetime64(r.tstamp1, "ms").astype("int64"))
        hi = int(np.datetime64(r.tstamp2, "ms").astype("int64"))
        keep &= ~((ts_native_ms >= lo) & (ts_native_ms <= hi))
    return ts_native_ms[keep], p[keep]


def _validate_source_rsk(src_rsk: "RSK") -> None:
    """Validate barometer-source eligibility (Ruskin version-support addendum).

    Accept schema >=3.2.0 (any dbType), or the v2 Gen3 backport family
    (>=2.18.2 and <3.0.0) with dbType full/live/EPdesktop (Ruskin's
    FULL/LIVE/EasyParse). Reject everything else: 3.0.0/3.1.0 are RC-only
    schemas; 2.x below 2.18.2 predates the Gen3 backport.
    """
    ver = (src_rsk.dbInfo.version or "").strip() if src_rsk.dbInfo else ""
    try:
        parts: Optional[Tuple[int, ...]] = tuple(int(x) for x in ver.split("."))
    except (ValueError, AttributeError):
        parts = None
    if not ver or parts is None:
        raise ValueError(
            f"Source RSK schema version is missing or malformed (got {ver!r}); "
            "a barometer source must be schema >=3.2.0, or the v2 Gen3 backport "
            "(>=2.18.2 and <3.0.0) with dbType full/live/EPdesktop."
        )
    if parts >= (3, 2, 0):
        return
    if (2, 18, 2) <= parts < (3, 0, 0):
        dbtype = src_rsk.dbInfo.type if src_rsk.dbInfo else None
        if (dbtype or "").lower() in {"full", "live", "epdesktop"}:
            return
        raise ValueError(
            f"Source RSK schema {ver} requires dbType full/live/EPdesktop "
            f"(Ruskin's FULL/LIVE/EasyParse); got dbType {dbtype!r}."
        )
    raise ValueError(
        f"Source RSK schema {ver} is not an eligible barometer source; "
        "supported sources are schema >=3.2.0 (any dbType) or the v2 Gen3 "
        "backport (>=2.18.2 and <3.0.0) with dbType full/live/EPdesktop."
    )


def _resolve_rsk_source(
    self: "RSK",
    source: Any,
    source_schedule: Optional[str],
    source_tz_offset_hours: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, str, str, str]:
    """Return (ts_true_utc_ms, p_dbar, serial_id_str, name_str, source_file_str).

    Returns source timestamps as TRUE UTC milliseconds (no truncation), so
    that the caller can interpolate at any marine sample time with full
    sub-second precision.

    Selects the source channel per Ruskin's
    ``BarometerReader.findBarometerChannel``: the first channel in
    instrument-channel order whose shortName is pressure-natured
    (``pres*``) and which is not derived.
    """
    from .. import RSK as RSKClass

    close_after = False
    if isinstance(source, (str, os.PathLike)):
        src_path = Path(source)
        src_rsk = RSKClass(src_path.as_posix())
        src_rsk.open()
        close_after = True
        source_file = str(source)
    elif isinstance(source, RSKClass):
        src_rsk = source
        source_file = getattr(src_rsk, "filename", "") or ""
    else:
        raise TypeError(f"Unsupported source type for RSK source: {type(source).__name__}")

    try:
        # Source eligibility gate — before any data is read.
        _validate_source_rsk(src_rsk)

        # Load data if not already loaded.  Some RSK files (e.g. the Mensor
        # barometer fixture) have NULL startTime/endTime in the dataset table,
        # so readdata() with the default epoch returns an empty array.
        needs_load = not src_rsk.dataArrays or all(
            da is None or da.size == 0 for da in src_rsk.dataArrays
        )
        if needs_load:
            try:
                t1 = np.datetime64("2000-01-01", "ms")
                t2 = np.datetime64("2100-01-01", "ms")
                src_rsk.readdata(t1, t2)
            except Exception:
                src_rsk.readdata()

        # Pick the source channel per Ruskin's
        # BarometerReader.findBarometerChannel: the FIRST channel in
        # instrument-channel order whose shortName is pressure-natured
        # ('pres*') and which is not derived (isDerived None/0 counts as
        # not-derived). Channels without an instrumentChannel row sort
        # last, in channel-list order.
        order_by_id = {
            ic.channelID: ic.channelOrder
            for ic in (src_rsk.instrumentChannels or [])
            if ic.channelID is not None and ic.channelOrder is not None
        }

        def _instrument_order(item: Tuple[int, Channel]) -> Tuple[int, int, int]:
            idx, ch = item
            order = order_by_id.get(ch.channelID)
            return (1, 0, idx) if order is None else (0, order, idx)

        ordered_channels = [
            ch for _, ch in sorted(enumerate(src_rsk.channels or []), key=_instrument_order)
        ]
        pressure_ch = None
        for ch in ordered_channels:
            if (ch.shortName or "").startswith("pres") and not ch.isDerived:
                pressure_ch = ch
                break
        if pressure_ch is None:
            found = [ch.shortName for ch in (src_rsk.channels or [])]
            raise ValueError(
                "No non-derived pressure channel (shortName 'pres*') found in "
                f"source RSK (channels present: {found})."
            )

        # Select source schedule.
        sched_idx = 0
        if source_schedule is not None:
            matched = False
            for i, sch in enumerate(src_rsk.schedules):
                if sch is not None and sch.label == source_schedule:
                    sched_idx = i
                    matched = True
                    break
            if not matched:
                raise KeyError(f"source_schedule {source_schedule!r} not found in source RSK.")
        elif src_rsk.scheduleNumber > 1:
            raise ValueError(
                "Source RSK has multiple schedules; " "supply source_schedule= explicitly."
            )

        data = src_rsk.dataArrays[sched_idx]
        # datetime64[ms].astype('int64') gives real milliseconds since epoch.
        ts_native_ms = data["timestamp"].astype("int64")
        p = np.asarray(data[pressure_ch.longName], dtype="float64")

        # Drop samples falling inside any EXCLUSION region of the source file
        # (Ruskin RSK-14004).
        ts_native_ms, p = _apply_exclusion_mask(ts_native_ms, p, src_rsk.regions)

        # Compute TRUE UTC ms (real ms, no truncation).
        utc_correction_ms = _read_offset_from_utc_ms(src_rsk, source_tz_offset_hours)
        ts_true_utc_ms = ts_native_ms + utc_correction_ms

        # Drop NaN pressure samples.
        mask = ~np.isnan(p)
        ts_true_utc_ms = ts_true_utc_ms[mask]
        p = p[mask]
        if ts_true_utc_ms.size == 0:
            raise ValueError(
                "Source RSK pressure data is empty after EXCLUSION-region "
                "filtering and NaN removal."
            )

        # Extract metadata from the source instrument.
        instrument = src_rsk.instrument
        # serialID may be an integer (e.g., 0); str() preserves "0" unlike `or ""`.
        serial_id_raw = getattr(instrument, "serialID", None)
        serial_id = "" if serial_id_raw is None else str(serial_id_raw)
        name = str(getattr(instrument, "model", "") or "")

        return ts_true_utc_ms, p, serial_id, name, source_file

    finally:
        if close_after:
            src_rsk.close()


def _resolve_same_rsk_source(
    self: "RSK",
    source: Any,
    source_schedule: Optional[str],
    marine_offset_ms: int,
) -> Tuple[np.ndarray, np.ndarray, str, str, str]:
    """Resolve a same-RSK channel barometer source.

    A pyRSKtools extension — Ruskin's workflow explicitly ignores its case 2a.

    ``source`` is a :class:`~pyrsktools.datatypes.Channel` instance or a str
    matching a channel's ``shortName`` or ``longName`` in ``self.channels``
    (exact, case-sensitive). The channel must be pressure-natured (a
    ``shortName`` starting with ``pres``) and measured (not derived). The
    series is read from the schedule carrying finite samples for that
    channel; ``source_schedule`` (a schedule label) is required when the
    channel carries finite samples in more than one schedule.

    Returns (ts_true_utc_ms, p_dbar, serial_id_str, name_str, source_file_str):
    timestamps in TRUE UTC ms (native + ``marine_offset_ms`` — the source IS
    the marine RSK), ``name`` = the channel's longName, ``serial_id`` = this
    instrument's serial, and ``source_file`` always ``''``.
    """
    # Resolve `source` to one of this RSK's channels.
    if isinstance(source, Channel):
        channel = next(
            (
                ch
                for ch in (self.channels or [])
                if ch.shortName == source.shortName or ch.longName == source.longName
            ),
            None,
        )
        if channel is None:
            raise ValueError(
                f"Channel {source.longName!r} (shortName {source.shortName!r}) "
                "is not present in this RSK's channels."
            )
    else:
        channel = next(
            (ch for ch in (self.channels or []) if ch.shortName == source or ch.longName == source),
            None,
        )
        if channel is None:
            # Callers pre-check the match before dispatching here; defensive.
            raise ValueError(f"No channel named {source!r} in this RSK.")

    # Eligibility: pressure-natured and measured only.
    if not (channel.shortName or "").startswith("pres") or channel.isDerived:
        raise ValueError(
            f"Channel {channel.longName!r} (shortName {channel.shortName!r}) is "
            "not an eligible same-RSK barometer source: the channel must be "
            "pressure-natured (shortName starting with 'pres') and measured, "
            "not derived."
        )

    # Schedules carrying the channel: a schedule carries it when its dataArray
    # has at least one finite sample in the channel's longName column (same
    # spirit as _schedule_has_pressure).
    carrying = [
        i
        for i, da in enumerate(self.dataArrays)
        if da is not None
        and channel.longName in (da.dtype.names or ())
        and bool(np.isfinite(da[channel.longName]).any())
    ]

    if source_schedule is not None:
        sched_idx: Optional[int] = None
        for i, sch in enumerate(self.schedules):
            if sch is not None and sch.label == source_schedule:
                sched_idx = i
                break
        if sched_idx is None:
            raise KeyError(f"source_schedule {source_schedule!r} not found in this RSK.")
    elif len(carrying) > 1:
        labels = [self.schedules[i].label for i in carrying]
        raise ValueError(
            f"Channel {channel.longName!r} carries samples in more than one "
            f"schedule ({labels}); supply source_schedule= explicitly."
        )
    elif carrying:
        sched_idx = carrying[0]
    else:
        raise ValueError(
            f"Channel {channel.longName!r} has no finite samples in any " "schedule of this RSK."
        )

    data = self.dataArrays[sched_idx]
    # datetime64[ms].astype('int64') gives real milliseconds since epoch.
    ts_native_ms = data["timestamp"].astype("int64")
    p = np.asarray(data[channel.longName], dtype="float64")

    # Apply the marine RSK's own EXCLUSION regions (native-ms comparison),
    # exactly as for an external RSK source (Ruskin RSK-14004).
    ts_native_ms, p = _apply_exclusion_mask(ts_native_ms, p, self.regions)

    # Drop non-finite pressure samples.
    mask = np.isfinite(p)
    ts_native_ms = ts_native_ms[mask]
    p = p[mask]
    if ts_native_ms.size == 0:
        raise ValueError(
            f"Channel {channel.longName!r} pressure data is empty after "
            "EXCLUSION-region filtering and non-finite removal."
        )

    # TRUE UTC ms: the source is the marine RSK itself, so the conversion
    # uses the marine offset already computed by importbarometer.
    ts_true_utc_ms = ts_native_ms + marine_offset_ms

    # serialID may be an integer (e.g., 0); str() preserves "0" unlike `or ""`.
    serial_id_raw = getattr(self.instrument, "serialID", None)
    serial_id = "" if serial_id_raw is None else str(serial_id_raw)

    return ts_true_utc_ms, p, serial_id, str(channel.longName), ""


# Conversion factors to dbar — mirrors Ruskin's CsvBarometerReader.PressureUnit.
_CSV_PRESSURE_UNIT_FACTORS = {
    "bar": 10.0,
    "dbar": 1.0,
    "kpa": 0.1,
    "psi": 0.6894757,
}

# Header-token scan order mirrors Ruskin's PressureUnit.fromHeader: "kpa" and
# "dbar" are checked before "bar" so that e.g. "pressure_dbar" resolves to dbar.
_CSV_UNIT_TOKEN_ORDER = ("kpa", "psi", "dbar", "bar")

# Named-column candidates, in priority order (Ruskin's findColumn calls).
_CSV_TIME_COLUMN_NAMES = ("timestamp", "time", "datetime")
_CSV_PRESSURE_COLUMN_NAMES = ("pressure", "value", "pres000")

# Flexible ISO 8601, mirroring Ruskin's FLEXIBLE_DATETIME formatter:
# yyyy-MM-dd + ('T' or ' ') + HH:mm:ss + optional .fraction (1-9 digits) +
# optional offset (±HH:MM or Z).
_CSV_ISO_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})?$"
)

_CSV_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _csv_token_unit(header_text: str) -> Optional[str]:
    """Detect a pressure unit from a column-header string, mirroring Ruskin's
    ``PressureUnit.fromHeader``.

    The unit keyword must appear as a standalone token — the characters on
    both sides (if any) must be non-letters — so ``barometric_pressure`` does
    NOT match ``bar`` while ``pressure_dbar`` matches ``dbar``.

    Returns:
        A key of :data:`_CSV_PRESSURE_UNIT_FACTORS`, or None when no unit
        keyword is found.
    """
    lower = header_text.lower()
    for token in _CSV_UNIT_TOKEN_ORDER:
        idx = lower.find(token)
        while idx != -1:
            left_ok = idx == 0 or not lower[idx - 1].isalpha()
            end = idx + len(token)
            right_ok = end == len(lower) or not lower[end].isalpha()
            if left_ok and right_ok:
                return token
            idx = lower.find(token, idx + 1)
    return None


def _csv_find_column(headers: List[str], candidates: Tuple[str, ...], default_idx: int) -> int:
    """Index of the first header equal (case-insensitive) to any candidate,
    in candidate-priority order; *default_idx* when nothing matches.
    Mirrors Ruskin's ``findColumn``."""
    for candidate in candidates:
        for i, header in enumerate(headers):
            if header.strip().lower() == candidate:
                return i
    return default_idx


def _csv_is_numeric_timestamp(value: str) -> bool:
    """True when *value* is an epoch timestamp per Ruskin's ``isNumeric``:
    at least 10 characters, all digits, with an optional leading ``-``."""
    if len(value) < 10:
        return False
    digits = value[1:] if value[0] == "-" else value
    return len(digits) > 0 and digits.isdigit()


def _csv_parse_timestamp_ms(
    value: str,
    time_format_hint: Optional[str] = None,
    default_tz_offset_hours: Optional[float] = None,
) -> int:
    """Parse one CSV timestamp field into epoch UTC milliseconds, mirroring
    Ruskin's ``CsvBarometerReader.parseTimestamp``.

    Numeric strings (≥10 chars, all digits, optional leading ``-``) are epoch
    values: ``> 9_999_999_999`` → already milliseconds, else seconds × 1000.
    Otherwise *time_format_hint* (a ``strptime`` format) is used when given;
    else the flexible ISO 8601 shape ``yyyy-MM-dd`` + (``T`` or space) +
    ``HH:mm:ss`` + optional fractional seconds (up to 9 digits) + optional
    ``±HH:MM`` offset or ``Z``.  A datetime with no offset in the string is
    interpreted in the source timezone: ``default_tz_offset_hours`` when given
    (OFFSET_FROM_UTC convention — hours east of UTC, negative west), otherwise
    UTC.  Numeric epochs and strings that carry an explicit offset are unaffected.

    Raises:
        ValueError: If *value* fits none of the supported forms.
    """
    trimmed = value.strip()
    if _csv_is_numeric_timestamp(trimmed):
        numeric = int(trimmed)
        return numeric if numeric > 9_999_999_999 else numeric * 1000

    if time_format_hint is not None:
        dt = datetime.strptime(trimmed, time_format_hint)
    else:
        m = _CSV_ISO_RE.match(trimmed)
        if not m:
            raise ValueError(
                f"Timestamp {value!r} is neither an epoch number nor "
                "ISO 8601 (yyyy-MM-dd[T ]HH:mm:ss[.fffffffff][±HH:MM|Z])"
            )
        iso = trimmed
        if m.group(1):
            # Python 3.8 fromisoformat only accepts 3- or 6-digit fractions;
            # pad/truncate to exactly 6 (truncation matches Ruskin, which
            # keeps ns but floors to ms on conversion).
            frac_digits = m.group(1)[1:]
            start = m.start(1) + 1
            iso = trimmed[:start] + (frac_digits + "000000")[:6] + trimmed[m.end(1) :]
        if iso.endswith("Z"):
            # Python 3.8 fromisoformat does not accept a 'Z' suffix.
            iso = iso[:-1] + "+00:00"
        dt = datetime.fromisoformat(iso)

    if dt.tzinfo is None:
        # A timestamp with no explicit tz is interpreted in the source timezone:
        # ``default_tz_offset_hours`` when supplied (OFFSET_FROM_UTC convention —
        # hours east of UTC, negative west), otherwise UTC (Ruskin's assumption).
        tz = (
            timezone(timedelta(hours=default_tz_offset_hours))
            if default_tz_offset_hours is not None
            else timezone.utc
        )
        dt = dt.replace(tzinfo=tz)
    return (dt - _CSV_EPOCH_UTC) // timedelta(milliseconds=1)


def _parse_barometer_csv(
    path: Union[str, os.PathLike],
    hints: Optional[dict] = None,
    source_tz_offset_hours: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Parse a barometer CSV file and return (ts_utc_ms, p_dbar, source_file_str).

    Mirrors Ruskin's ``CsvBarometerReader``:

    - **Header detection** (``detectHeader``): the first field of row 0 is a
      data row if it parses as a number or as a timestamp; otherwise row 0 is
      a header.  Overridable via ``hints["has_header"]``.
    - **Columns** (``findColumn``): with a header, the time column is matched
      case-insensitively against ``timestamp``/``time``/``datetime`` and the
      pressure column against ``pressure``/``value``/``pres000``; unmatched
      names fall back to positional (time → 0, pressure → 1).  Without a
      header, columns are positional.
    - **Units** (``PressureUnit``): precedence is ``hints["pressure_units"]``
      → token-bounded unit keyword in the pressure column's header → magnitude
      of the first pressure value (``<2`` bar, ``<12`` dbar, ``<20`` psi,
      ``≥20`` kPa).  Factors to dbar: bar ×10, dbar ×1, kPa ×0.1,
      psi ×0.6894757.
    - **Timestamps** (``parseTimestamp``): epoch numbers or flexible ISO 8601;
      see :func:`_csv_parse_timestamp_ms`.  Overridable via
      ``hints["time_format"]`` (``strptime`` format, applied to non-numeric
      fields).

    Args:
        path: Path to the CSV file (str or os.PathLike).
        hints: Optional dict with any of:
            - ``"has_header"`` (bool): True = first row is header.
            - ``"time_format"`` (str): ``strptime`` format for the timestamp column.
            - ``"pressure_units"`` (str): One of ``"bar"``, ``"dbar"``, ``"kpa"``,
              ``"psi"`` (case-insensitive).

    Returns:
        Tuple of:
        - ``ts_utc_ms``: int64 array of UTC milliseconds.
        - ``p_dbar``: float64 array of atmospheric pressure in dbar.
        - ``source_file_str``: str representation of *path*.

    Raises:
        ValueError: If the file is empty, has no data rows, contains an
            unparseable timestamp or pressure value, or if
            ``hints["pressure_units"]`` is not one of the four valid units.
    """
    if hints is None:
        hints = {}

    source_file_str = str(path)

    # --- Pressure-units hint, validated up front (Ruskin's unitOverride) ---
    factor: Optional[float] = None
    if "pressure_units" in hints:
        unit_key = str(hints["pressure_units"]).lower()
        if unit_key not in _CSV_PRESSURE_UNIT_FACTORS:
            raise ValueError(
                f"Unknown pressure_units hint {hints['pressure_units']!r}. "
                "Valid units: 'bar', 'dbar', 'kpa', 'psi'."
            )
        factor = _CSV_PRESSURE_UNIT_FACTORS[unit_key]

    time_format_hint: Optional[str] = hints.get("time_format")

    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))

    if not rows:
        raise ValueError(f"CSV file is empty: {source_file_str}")

    # --- Header detection (Ruskin's detectHeader) ---
    has_header: bool
    if "has_header" in hints:
        has_header = bool(hints["has_header"])
    else:
        first_field = rows[0][0].strip() if rows[0] else ""
        if not first_field:
            has_header = False  # blank first line → not a header
        else:
            try:
                float(first_field)
                has_header = False  # numeric → data row
            except ValueError:
                try:
                    _csv_parse_timestamp_ms(first_field, time_format_hint, source_tz_offset_hours)
                    has_header = False  # timestamp → data row
                except ValueError:
                    has_header = True  # plain text → header

    # --- Column resolution: named when a header is present, else positional ---
    time_col, pressure_col = 0, 1
    header_unit: Optional[str] = None
    if has_header:
        headers = [h.strip() for h in rows[0]]
        time_col = _csv_find_column(headers, _CSV_TIME_COLUMN_NAMES, 0)
        pressure_col = _csv_find_column(headers, _CSV_PRESSURE_COLUMN_NAMES, 1)
        if pressure_col < len(headers):
            header_unit = _csv_token_unit(headers[pressure_col])

    body = rows[1:] if has_header else rows

    ts_list: List[int] = []
    p_list: List[float] = []

    for row_num, row in enumerate(body, start=2 if has_header else 1):
        if not row or (len(row) == 1 and not row[0].strip()):
            continue  # empty line (Ruskin's CSV format ignores empty lines)

        if len(row) <= max(time_col, pressure_col):
            raise ValueError(
                f"Row {row_num} of {source_file_str} has {len(row)} field(s); "
                f"expected at least {max(time_col, pressure_col) + 1}"
            )

        raw_p = row[pressure_col].strip()
        try:
            p_val = float(raw_p)
        except ValueError as exc:
            raise ValueError(
                f"Cannot parse pressure value {raw_p!r} (row {row_num}) in {source_file_str}"
            ) from exc

        if factor is None:
            # First data row: resolve the unit once — header token if present,
            # else magnitude of this first pressure value.
            if header_unit is not None:
                factor = _CSV_PRESSURE_UNIT_FACTORS[header_unit]
            else:
                abs_p = abs(p_val)
                if abs_p < 2:
                    factor = _CSV_PRESSURE_UNIT_FACTORS["bar"]
                elif abs_p < 12:
                    factor = _CSV_PRESSURE_UNIT_FACTORS["dbar"]
                elif abs_p < 20:
                    factor = _CSV_PRESSURE_UNIT_FACTORS["psi"]
                else:
                    factor = _CSV_PRESSURE_UNIT_FACTORS["kpa"]

        raw_ts = row[time_col].strip()
        try:
            ts_ms = _csv_parse_timestamp_ms(raw_ts, time_format_hint, source_tz_offset_hours)
        except ValueError as exc:
            raise ValueError(
                f"Cannot parse timestamp {raw_ts!r} (row {row_num}) in {source_file_str}: {exc}"
            ) from exc

        ts_list.append(ts_ms)
        p_list.append(p_val * factor)

    if not ts_list:
        raise ValueError(f"CSV file contains no data rows: {source_file_str}")

    ts_utc_ms = np.array(ts_list, dtype="int64")
    p_dbar = np.array(p_list, dtype="float64")
    return ts_utc_ms, p_dbar, source_file_str


def _first_pressure_schedule_index(rsk: "RSK") -> Optional[int]:
    """Index into ``rsk.dataArrays`` of the first schedule with finite pressure
    samples, or None. Mirrors Ruskin's ``readMarineSamples`` selection."""
    for i, data_array in enumerate(rsk.dataArrays):
        if data_array is not None and _schedule_has_pressure(data_array):
            return i
    return None


def _build_barometer_data(
    rsk: "RSK",
    source_ts_utc_ms: np.ndarray,
    source_p_dbar: np.ndarray,
    marine_offset_ms: int,
    corrected_idx: Optional[int],
) -> List[BarometerData]:
    """Build BarometerData rows for the single corrected marine schedule.

    Mirroring Ruskin's ``readMarineSamples`` single-schedule scope,
    the correction applies to exactly one schedule: ``rsk.dataArrays[corrected_idx]``,
    resolved once by the caller via :func:`_first_pressure_schedule_index`.
    ``source_p_dbar`` is interpolated at each of that schedule's samples'
    TRUE UTC ms. Marine samples outside the source's time range are filled
    with the nearest source reading held constant: the pre-tail takes the
    first source reading and the post-tail takes the last.

    The stored ``BarometerData.timestamp`` is the native UTC ms of the marine
    sample plus ``marine_offset_ms`` (= milliseconds to add to convert from
    the instrument's local clock to true UTC).  ``deriveseapressure`` uses the
    same formula to look up the join key, so both sides stay consistent.

    Args:
        rsk: Marine RSK instance whose corrected dataArray will be read.
        source_ts_utc_ms: Source atmospheric-pressure timestamps in true UTC ms.
        source_p_dbar: Source atmospheric pressure in dbar (same length as
            ``source_ts_utc_ms``).
        marine_offset_ms: Milliseconds to add to the marine instrument's stored
            (local) timestamps to get true UTC ms.  Use
            ``_read_offset_from_utc_ms(rsk)`` to obtain this value — it already
            applies the correct sign convention (negative OFFSET_FROM_UTC →
            positive correction).
        corrected_idx: Index into ``rsk.dataArrays`` of the corrected schedule
            (from :func:`_first_pressure_schedule_index`), or None when no
            schedule carries finite pressure samples (returns no rows).

    Returns:
        List of :class:`~pyrsktools.datatypes.BarometerData` rows, one per
        marine sample on the corrected schedule.
    """
    bdata: List[BarometerData] = []
    if corrected_idx is None:
        return bdata

    source_ts_f = np.asarray(source_ts_utc_ms, dtype="float64")
    source_p_f = np.asarray(source_p_dbar, dtype="float64")

    # Drop non-finite source samples, then sort by time.  np.interp requires a
    # monotonically increasing xp, and the nearest-reading tail hold below
    # assumes the first/last entries are the time-earliest/latest sample.  RSK
    # and same-RSK sources already arrive finite and time-sorted, but tuple and
    # CSV sources are in caller/file order and may carry NaNs — normalise here
    # so every source shape behaves identically.
    finite = np.isfinite(source_ts_f) & np.isfinite(source_p_f)
    source_ts_f = source_ts_f[finite]
    source_p_f = source_p_f[finite]
    if source_ts_f.size == 0:
        raise ValueError("Barometer source has no finite samples to interpolate.")
    order = np.argsort(source_ts_f, kind="stable")
    source_ts_f = source_ts_f[order]
    source_p_f = source_p_f[order]

    data_array = rsk.dataArrays[corrected_idx]

    # datetime64[ms].astype('int64') gives true ms — no truncation needed.
    marine_native_ms = data_array["timestamp"].astype("int64")

    # True UTC ms: used for both interpolation and key storage.
    marine_utc_ms = marine_native_ms + marine_offset_ms

    applied = np.interp(
        marine_utc_ms.astype("float64"),
        source_ts_f,
        source_p_f,
        left=float(source_p_f[0]),
        right=float(source_p_f[-1]),
    )

    next_id = 1
    for utc_ms, pa in zip(marine_utc_ms.tolist(), applied.tolist()):
        bdata.append(
            BarometerData(
                id=next_id,
                barometerId=1,
                timestamp=int(utc_ms),
                pressure=float(pa),
            )
        )
        next_id += 1

    return bdata


def _validate_marine(self: "RSK") -> None:
    """Validate the marine RSK can host an imported barometer.

    Eligible marine targets are schema >=3.2.0 (any dbType), or the v2 Gen3
    backport family (>=2.18.2 and <3.0.0, e.g. 2.18.2 and Ruskin's barometer
    bump 2.19.0) with dbType full/live/EPdesktop. The v2 correction is held in
    memory and exported by RSK2RSK as a skinny EPdesktop that persists the
    barometer/barometerData tables, bumped to 2.19.0 (Ruskin's v2 barometer
    bump). Everything else below 3.2.0 is ineligible: 3.0.0/3.1.0 are
    RC-only schemas, and 2.x older than 2.18.2 predates the Gen3 backport.
    """
    ver = (self.dbInfo.version or "").strip() if self.dbInfo else ""
    if ver:
        try:
            parts = tuple(int(x) for x in ver.split("."))
        except (ValueError, AttributeError):
            # Malformed version string — don't block on parse error.
            parts = None
        if parts is not None and parts < (3, 2, 0):
            if (2, 18, 2) <= parts < (3, 0, 0):
                dbtype = self.dbInfo.type if self.dbInfo else None
                if (dbtype or "").lower() in {"full", "live", "epdesktop"}:
                    pass  # eligible v2 marine target (in-memory; RSK2RSK -> EPdesktop)
                else:
                    raise ValueError(
                        f"Marine RSK schema {ver} requires dbType full/live/EPdesktop "
                        f"(the Gen3 backport); got dbType {dbtype!r}."
                    )
            elif parts >= (3, 0, 0):
                raise ValueError(
                    f"Marine RSK schema {ver} is not supported: 3.0.0/3.1.0 are "
                    "RC-only schemas; no production files are supported."
                )
            elif parts[0] == 2:
                raise ValueError(
                    f"Marine RSK schema {ver} is not supported: the schema "
                    "predates the Gen3 backport (2.18.2)."
                )
            else:
                raise ValueError(f"Marine RSK schema must be >=3.2.0; got {ver}.")
    # Must have at least one pressure channel. Detect by the canonical mapped
    # longName (what the rest of the pipeline keys on) so any instrument-native
    # pressure shortName works -- e.g. the Gen3 'pres26' on RBRsolo loggers,
    # which all map to longName 'pressure'. Keep the known shortNames as a
    # fast path for channels whose longName mapping is absent.
    pressure_shortnames = {"pres000", "pres001", "pres002", "pres08", "pres24", "pres26"}
    if not any(
        getattr(ch, "longName", "") == pychannels.Pressure.longName
        or getattr(ch, "shortName", "") in pressure_shortnames
        for ch in (self.channels or [])
    ):
        raise ValueError(
            "Marine RSK must contain at least one pressure channel "
            "(a channel mapping to longName 'pressure', e.g. shortName "
            "pres000/pres24/pres26)."
        )


def importbarometer(
    self: "RSK",
    source: Any,
    source_schedule: Optional[str] = None,
    label: str = "sch_patm",
    source_tz_offset_hours: Optional[float] = None,
    csv_hints: Optional[dict] = None,
) -> None:
    """Import a barometer source and attach to this RSK.

    The barometer pressure is interpolated onto each marine sample so that
    :meth:`deriveseapressure` (called without ``patm``) subtracts it to give a
    barometer-corrected sea pressure. Marine samples outside the barometer's
    time range are filled with the nearest barometer reading, held constant.
    The correction is attached in memory; persist it later with
    :meth:`RSK2RSKFULL` (or :meth:`RSK2RSK` for a v2 file).

    Only one barometer can be attached at a time — call :meth:`removebarometer`
    before importing a different one. The correction is applied to a single
    schedule: the first one with pressure samples (a warning names it when the
    file has other pressure-bearing schedules).

    Eligible files are schema 3.2.0+, or 2.18.2/2.19.0 with dbType
    full/live/EPdesktop.

    Args:
        source: One of:

            - A ``(timestamps_utc_ns, pressures_dbar)`` tuple — two 1-D,
              equal-length, non-empty arrays.
            - A path to a ``.csv`` file (format auto-detected, overridable via
              ``csv_hints``).
            - A path to a ``.rsk`` file, or an open
              :class:`~pyrsktools.RSK` instance; its first measured pressure
              channel is used as the barometer.
            - The name (``shortName`` or ``longName``) of a measured pressure
              channel of this RSK, or a
              :class:`~pyrsktools.datatypes.Channel` instance.
        source_schedule (str, optional): Schedule label to read from a
            multi-schedule source.  Required when a source RSK has more than
            one schedule, or when a same-RSK source channel carries finite
            samples in more than one schedule; ignored for tuple and CSV
            sources.
        label (str): Schedule label for the barometer output schedule.
        source_tz_offset_hours (float, optional): Source UTC offset
            (OFFSET_FROM_UTC convention — hours east of UTC, negative west).
            For an RSK source, ``None`` auto-detects the source's stored
            OFFSET_FROM_UTC. For a CSV source it sets the timezone of naive
            timestamps (those with no offset in the string); ``None`` treats
            them as UTC. Timestamps that carry an explicit offset are unaffected.
        csv_hints (dict, optional): CSV parsing overrides. Keys:
            ``has_header`` (bool), ``time_format`` (strptime string),
            ``pressure_units`` (``bar``/``dbar``/``psi``/``kPa``).
            Each override replaces the corresponding auto-detected value.

    Raises:
        RuntimeError: If a barometer is already attached.
        ValueError: If the marine RSK or the source RSK is ineligible, the
            source type is unsupported, the CSV cannot be parsed, the tuple
            source fails validation, or the barometer does not overlap the
            marine data at all.
        KeyError: If ``source_schedule`` does not name a schedule of the
            source.
    """
    if self.barometer is not None:
        raise RuntimeError("A barometer is already attached. Call rsk.removebarometer() first.")

    _validate_marine(self)

    # v2 (schema < 3.0.0, i.e. 2.18.2 FULL) is a single-schedule model with no
    # channelGroups. The correction works fully in memory; on export RSK2RSK
    # writes a skinny EPdesktop file carrying the applied patm as the pres002
    # data column + the pres002 channel row, plus the barometer/barometerData
    # tables, and bumps the schema to 2.19.0 (Ruskin's v2 barometer bump).
    is_v2 = semver2int(self.dbInfo.version) < semver2int("3.0.0")

    # Compute the marine UTC offset once — used by the unified builder.  The
    # marine timebase comes solely from the stored OFFSET_FROM_UTC (no per-call
    # override): importbarometer bakes barometerData.timestamp with this offset
    # and deriveseapressure re-derives the identical value to join on it, so the
    # keys always round-trip — in-session and after reload.
    marine_offset_ms = _read_offset_from_utc_ms(self)

    # The correction applies to exactly ONE schedule —
    # the first, in schedule order, with finite pressure samples (mirrors
    # Ruskin's readMarineSamples). Resolve it once here; the row build, the
    # region window, and the sch_patm clone below all use this same index.
    corrected_idx = _first_pressure_schedule_index(self)
    if corrected_idx is not None and any(
        i != corrected_idx and da is not None and _schedule_has_pressure(da)
        for i, da in enumerate(self.dataArrays)
    ):
        corrected_label = self.schedules[corrected_idx].label
        self.printwarning(
            f"Multiple pressure-bearing schedules found; only '{corrected_label}' is "
            "corrected (Ruskin-aligned single-schedule scope). Other pressure "
            "schedules are left uncorrected."
        )

    # Dispatch on source type.
    if isinstance(source, tuple):
        source_ts_utc_ns, source_p_dbar = _resolve_source_tuple(source)
        serial_id, name, source_file = "", "", ""
        # Convert caller-supplied UTC nanoseconds to UTC milliseconds once at
        # the boundary.  After this, source_ts_utc_ms is plain int64 ms.
        source_ts_utc_ms = source_ts_utc_ns // 10**6
        bdata = _build_barometer_data(
            self,
            source_ts_utc_ms,
            source_p_dbar,
            marine_offset_ms,
            corrected_idx,
        )

    elif isinstance(source, (str, os.PathLike)) and str(source).lower().endswith(".csv"):
        source_ts_utc_ms, source_p_dbar, source_file = _parse_barometer_csv(
            source, csv_hints, source_tz_offset_hours
        )
        serial_id = ""
        name = Path(source).name  # e.g. 'barometer-partial.csv'
        bdata = _build_barometer_data(
            self,
            source_ts_utc_ms,
            source_p_dbar,
            marine_offset_ms,
            corrected_idx,
        )

    elif isinstance(source, (str, os.PathLike)) and str(source).lower().endswith(".rsk"):
        source_ts_utc_ms, source_p_dbar, serial_id, name, source_file = _resolve_rsk_source(
            self, source, source_schedule, source_tz_offset_hours
        )
        bdata = _build_barometer_data(
            self,
            source_ts_utc_ms,
            source_p_dbar,
            marine_offset_ms,
            corrected_idx,
        )

    elif isinstance(source, Channel) or (
        isinstance(source, str)
        and any(ch.shortName == source or ch.longName == source for ch in (self.channels or []))
    ):
        # Same-RSK channel source — pyRSKtools extension.
        source_ts_utc_ms, source_p_dbar, serial_id, name, source_file = _resolve_same_rsk_source(
            self, source, source_schedule, marine_offset_ms
        )
        bdata = _build_barometer_data(
            self,
            source_ts_utc_ms,
            source_p_dbar,
            marine_offset_ms,
            corrected_idx,
        )

    else:
        from .. import RSK as RSKClass

        if isinstance(source, RSKClass):
            source_ts_utc_ms, source_p_dbar, serial_id, name, source_file = _resolve_rsk_source(
                self, source, source_schedule, source_tz_offset_hours
            )
            bdata = _build_barometer_data(
                self,
                source_ts_utc_ms,
                source_p_dbar,
                marine_offset_ms,
                corrected_idx,
            )
        else:
            raise ValueError(
                f"Unsupported barometer source {source!r}: expected a "
                "(timestamps_utc_ns, pressures_dbar) tuple, a path ending in "
                "'.csv' or '.rsk', an open RSK instance, or a channel of this "
                "RSK (its shortName or longName, or a Channel instance)."
            )

    # --- Reject a source that does not overlap the marine data at all ---
    # Ruskin (RSK-14007, clarified 2026-06-15): when the barometer's time range
    # does not intersect the marine range, the correction is rejected outright
    # — there is no import. Ruskin no longer writes CORRECTED / UNCORRECTED
    # region rows, so none are emitted here either. The overlap test runs in the
    # corrected schedule's own native-ms range (single-schedule correction — no
    # union across other pressure-bearing schedules).
    if corrected_idx is not None and isinstance(source_ts_utc_ms, np.ndarray):
        corrected_native_ms = self.dataArrays[corrected_idx]["timestamp"].astype("int64")
        marine_min_utc_ms = int(corrected_native_ms.min()) + marine_offset_ms
        marine_max_utc_ms = int(corrected_native_ms.max()) + marine_offset_ms

        overlap_min_utc_ms = max(marine_min_utc_ms, int(source_ts_utc_ms.min()))
        overlap_max_utc_ms = min(marine_max_utc_ms, int(source_ts_utc_ms.max()))

        if overlap_min_utc_ms >= overlap_max_utc_ms:
            raise ValueError(
                "Barometer data does not overlap the marine data; " "no barometer was imported."
            )

    # --- Add pres002 channel row ---
    from ..channels import AtmosphericPressure

    if not any(ch.shortName == "pres002" for ch in self.channels):
        next_channel_id = max((ch.channelID for ch in self.channels), default=0) + 1
        self.channels.append(
            AtmosphericPressure.withnewparams(
                channelID=next_channel_id,
                isMeasured=1,
                isDerived=0,
            )
        )
    else:
        # Already present (e.g. re-import after remove missed pres002 removal)
        next_channel_id = next(ch.channelID for ch in self.channels if ch.shortName == "pres002")

    if is_v2:
        # v2 single-schedule model: the applied patm lives as the
        # atmospheric_pressure (pres002) column on the lone data array — there
        # is no separate sch_patm schedule/dataArray (EPdesktop has nowhere to
        # put one). Build the column from bdata (keyed by true UTC ms) so it
        # aligns sample-for-sample with the corrected schedule.
        import numpy.lib.recfunctions as rfn

        if corrected_idx is not None:
            marine_arr = self.dataArrays[corrected_idx]
            marine_utc_ms = marine_arr["timestamp"].astype("int64") + marine_offset_ms
            patm_lookup = {int(bd.timestamp): bd.pressure for bd in bdata}
            applied_col = np.array(
                [patm_lookup.get(int(ms), np.nan) for ms in marine_utc_ms],
                dtype="float64",
            )
            if AtmosphericPressure.longName in marine_arr.dtype.names:
                marine_arr[AtmosphericPressure.longName] = applied_col
            else:
                self.dataArrays[corrected_idx] = rfn.append_fields(
                    marine_arr,
                    AtmosphericPressure.longName,
                    applied_col,
                    "float64",
                    fill_value=np.nan,
                    usemask=False,
                )
            # self.data aliases dataArrays[0] in the single-schedule model;
            # re-point it so callers see the new column immediately.
            self.data = self.dataArrays[0]

    # --- Add instrumentChannel row for pres002 ---
    from ..datatypes import InstrumentChannel

    if not any(ic.channelID == next_channel_id for ic in self.instrumentChannels):
        existing_orders = [
            ic.channelOrder for ic in self.instrumentChannels if ic.channelOrder is not None
        ]
        next_order = (max(existing_orders) + 1) if existing_orders else 1
        # Sentinel values matching Ruskin's golden v3.3.0 export.
        # pres002 is software-emitted, so calibration / module / hardware fields
        # use placeholder zeros and the literal string "None" for mode.
        self.instrumentChannels.append(
            InstrumentChannel(
                instrumentID=self.instrument.instrumentID,
                channelID=next_channel_id,
                channelOrder=next_order,
                channelStatus=0,
                activeCalibrationId=0,
                label="",
                moduleId=0,
                moduleAddress="0",
                mode="None",
                gain=0.0,
            )
        )

    # --- Add sch_patm Schedule + ContinuousInfo (v3 only) ---
    # v2 (EPdesktop target) skips the entire sch_patm schedule + ContinuousInfo
    # + channelGroup family + separate sch_patm dataArray: the single-schedule
    # model has no channelGroups, and the applied patm already lives as the
    # pres002 column on the lone data array (handled above).
    from ..datatypes import Schedule, ContinuousInfo

    if not is_v2 and not any(s is not None and s.label == "sch_patm" for s in self.schedules):
        existing_schedule_ids = [s.scheduleID for s in self.schedules if s is not None]
        new_schedule_id = (max(existing_schedule_ids) + 1) if existing_schedule_ids else 1

        # samplingPeriod comes from the corrected schedule (single resolved index).
        primary_sampling_period = 250  # default
        if corrected_idx is not None:
            si = self.scheduleInfos[corrected_idx]
            if si is not None and hasattr(si, "samplingPeriod"):
                primary_sampling_period = si.samplingPeriod

        # Get the gate from the first existing schedule (should be 'time')
        existing_gate = "time"
        for s in self.schedules:
            if s is not None:
                existing_gate = s.gate
                break

        new_schedule = Schedule(
            scheduleID=new_schedule_id,
            instrumentID=self.instrument.instrumentID,
            mode="continuous",
            gate=existing_gate,
            label="sch_patm",
        )
        self.schedules.append(new_schedule)

        existing_continuous_ids = [
            si.continuousID
            for si in self.scheduleInfos
            if si is not None and hasattr(si, "continuousID") and si.continuousID is not None
        ]
        new_continuous_id = (max(existing_continuous_ids) + 1) if existing_continuous_ids else 1

        new_schedule_info = ContinuousInfo(
            scheduleID=new_schedule_id,
            continuousID=new_continuous_id,
            samplingPeriod=primary_sampling_period,
        )
        self.scheduleInfos.append(new_schedule_info)
        # Update scheduleNumber to reflect the new schedule
        self.scheduleNumber = len(self.schedules)

        # --- channelGroup family linkage ---
        # gr_patm -> the pres002 instrumentChannel row; sch_patm -> gr_patm.
        # The FK targets are instrumentChannel.id (the row id, not channelID)
        # and channelGroup.id (the group's row id).
        from ..datatypes import (
            ChannelGroup,
            ChannelGroupChannel,
            ScheduleChannelGroup,
        )

        # New channelGroup row id (1-based, append to the existing list).
        next_cg_id = max((cg.id for cg in self.channelGroups if cg.id is not None), default=0) + 1
        self.channelGroups.append(ChannelGroup(id=next_cg_id, label="gr_patm"))

        # The pres002 instrumentChannel row is the one we just appended, so its
        # 1-based id is len(instrumentChannels).
        pres002_ic_row_id = len(self.instrumentChannels)
        next_cgc_id = (
            max(
                (cgc.id for cgc in self.channelGroupChannels if cgc.id is not None),
                default=0,
            )
            + 1
        )
        self.channelGroupChannels.append(
            ChannelGroupChannel(
                id=next_cgc_id,
                channelGroupId=next_cg_id,
                instrumentChannelId=pres002_ic_row_id,
            )
        )

        next_scg_id = (
            max(
                (scg.id for scg in self.scheduleChannelGroups if scg.id is not None),
                default=0,
            )
            + 1
        )
        self.scheduleChannelGroups.append(
            ScheduleChannelGroup(
                id=next_scg_id,
                scheduleId=new_schedule_id,
                channelGroupId=next_cg_id,
            )
        )

        # --- Build sch_patm data array (partial denormalisation) ---
        import numpy.lib.recfunctions as rfn

        # The sch_patm clone mirrors the corrected schedule — the same resolved
        # index used for the row build and the region window above.
        if corrected_idx is not None:
            # Step 1: Add a NaN atmospheric_pressure column to all existing dataArrays
            for i in range(len(self.dataArrays)):
                if self.dataArrays[i] is not None:
                    if "atmospheric_pressure" not in self.dataArrays[i].dtype.names:
                        self.dataArrays[i] = rfn.append_fields(
                            self.dataArrays[i],
                            "atmospheric_pressure",
                            np.full(len(self.dataArrays[i]), np.nan),
                            "float64",
                            fill_value=np.nan,
                            usemask=False,
                        )

            # Step 2: Build the sch_patm array from the corrected marine array.
            marine_arr = self.dataArrays[corrected_idx]
            sch_patm_arr = marine_arr.copy()

            # Update scheduleId to the new sch_patm schedule ID so that when
            # RSK2RSKFULL writes the data table the rows don't collide with
            # the primary pressure schedule's rows (same timestamps, different schedule).
            if "scheduleId" in sch_patm_arr.dtype.names:
                sch_patm_arr["scheduleId"] = new_schedule_id

            # Fill measured channels (isMeasured=1, not atmospheric_pressure) with NaN.
            from ..channels import AtmosphericPressure as _AtmPres

            for ch in self.channels:
                if (
                    ch.isMeasured == 1
                    and ch.longName != _AtmPres.longName
                    and ch.longName in sch_patm_arr.dtype.names
                ):
                    sch_patm_arr[ch.longName] = np.nan

            # Fill atmospheric_pressure with applied patm values from barometerData.
            # Build a lookup: utc_ms (int) → patm pressure  (same OFFSET_FROM_UTC
            # marine offset used everywhere — see note at the top of importbarometer)
            marine_offset_ms = _read_offset_from_utc_ms(self)
            marine_native_ms = marine_arr["timestamp"].astype("int64")
            marine_utc_ms = marine_native_ms + marine_offset_ms
            patm_lookup = {int(bd.timestamp): bd.pressure for bd in bdata}
            applied_patm = np.array(
                [patm_lookup.get(int(ms), np.nan) for ms in marine_utc_ms],
                dtype="float64",
            )
            sch_patm_arr["atmospheric_pressure"] = applied_patm

            # Step 3: Append the new array (for sch_patm schedule)
            self.dataArrays.append(sch_patm_arr)
        else:
            # No pressure schedule found; append an empty placeholder
            self.dataArrays.append(None)

    self.barometer = Barometer(
        id=1,
        serialId=serial_id,
        name=name,
        sourceFile=source_file,
        importTimestamp=int(time.time() * 1000),
    )
    self.barometerData = bdata


def removebarometer(self: "RSK") -> None:
    """Remove the attached barometer and revert to a constant atmosphere.

    Detaches the barometer (and the ``pres002`` atmospheric-pressure channel and
    schedule it added), then re-derives sea pressure using the default constant
    atmospheric pressure (10.1325 dbar). Depth is re-derived too, but only if a
    depth channel already exists, using :meth:`derivedepth` defaults (latitude
    45.0, TEOS-10) — if you derived depth with non-default parameters, re-run
    :meth:`derivedepth` afterwards.

    Acts in memory only; persist the result with :meth:`RSK2RSKFULL` or
    :meth:`RSK2RSK`. If no barometer is attached, this is a no-op. To apply a
    different barometer, call this first, then :meth:`importbarometer` again.
    """
    if self.barometer is None:
        self.appendlog("removebarometer: no barometer attached, nothing to do")
        return

    import numpy.lib.recfunctions as rfn

    # --- Remove sch_patm schedule index first (needed to splice dataArrays) ---
    sch_patm_idx = None
    for i, s in enumerate(self.schedules):
        if s is not None and s.label == "sch_patm":
            sch_patm_idx = i
            break

    if sch_patm_idx is not None:
        # Remove the dataArray for sch_patm
        del self.dataArrays[sch_patm_idx]
        # Remove the schedule and scheduleInfo at the same index
        del self.schedules[sch_patm_idx]
        del self.scheduleInfos[sch_patm_idx]
        # Keep scheduleNumber in sync
        self.scheduleNumber = len(self.schedules)

    # --- Remove atmospheric_pressure column from remaining dataArrays ---
    # In the v2 single-schedule model this also drops the pres002 column that
    # importbarometer wrote onto the lone data array; rfn.drop_fields returns a
    # fresh array, so re-point self.data (the dataArrays[0] alias) afterwards.
    for i in range(len(self.dataArrays)):
        da = self.dataArrays[i]
        if da is not None and "atmospheric_pressure" in da.dtype.names:
            self.dataArrays[i] = rfn.drop_fields(da, "atmospheric_pressure", usemask=False)
    if self.dataArrays and self.dataArrays[0] is not None:
        self.data = self.dataArrays[0]

    # --- Remove pres002 channel, collecting its channelID first ---
    _pres002_ids = {ch.channelID for ch in self.channels if ch.shortName == "pres002"}
    self.channels = [ch for ch in self.channels if ch.shortName != "pres002"]

    # --- Remove instrumentChannel rows for pres002 ---
    self.instrumentChannels = [
        ic for ic in self.instrumentChannels if ic.channelID not in _pres002_ids
    ]

    # --- Remove gr_patm channelGroup and its linkage rows ---
    _gr_patm_ids = {cg.id for cg in self.channelGroups if cg.label == "gr_patm"}
    self.channelGroups = [cg for cg in self.channelGroups if cg.label != "gr_patm"]
    self.channelGroupChannels = [
        cgc for cgc in self.channelGroupChannels if cgc.channelGroupId not in _gr_patm_ids
    ]
    self.scheduleChannelGroups = [
        scg for scg in self.scheduleChannelGroups if scg.channelGroupId not in _gr_patm_ids
    ]

    self.barometer = None
    self.barometerData = []

    # Re-derive sea pressure (and depth, when it already exists) with the
    # legacy constant — matching Ruskin's post-removal end state.
    # had_depth is computed after teardown (pres002 is gone; a pre-existing
    # depth channel is not a barometer artefact, so it survives teardown) and
    # before deriveseapressure, so the re-derive cannot introduce a depth
    # channel that was never there.
    had_depth = any(ch.longName == pychannels.Depth.longName for ch in self.channels)
    if (
        self.data is not None
        and getattr(self.data, "size", 0) > 0
        and self.channelexists(pychannels.Pressure)
    ):
        self.deriveseapressure()
        if had_depth:
            self.derivedepth()
            self.appendlog(
                "Imported barometer removed; sea_pressure and depth re-derived "
                "with constant atmospheric pressure"
            )
        else:
            self.appendlog(
                "Imported barometer removed; sea_pressure re-derived "
                "with constant atmospheric pressure"
            )
    else:
        # Teardown-only: no loaded data (or no pressure channel) to re-derive from.
        self.appendlog("Imported barometer removed")
