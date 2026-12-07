#!/usr/bin/env python3
# Standard/external imports
from __future__ import annotations
from typing import *
import warnings
import numpy as np
import numpy.typing as npt
from numpy.lib import recfunctions as rfn
from scipy.interpolate import interp1d
import gsw

# Module imports
from pyrsktools.datatypes import *
from pyrsktools.channels import *
from pyrsktools import utils
from pyrsktools.utils import semver2int

# Routine (array-in/array-out) backing the correcttempADCcal method.
# Aliased so it does not collide with the post-processor method of the same name below.
from pyrsktools.routines import correcttempADCcal as _adc_self_cal_routine

# Routines + helpers backing the inairO2calibration method.
from pyrsktools import routines
from pyrsktools._rsk import _utils

if TYPE_CHECKING:
    from pyrsktools import RSK


def calculateCTlag(
    self: RSK,
    seapressureRange: Optional[Tuple[float, float]] = None,
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    windowLength: int = 21,
    schedule: str = "default",
) -> List[float]:
    """Calculate a conductivity lag.

    Args:
        seapressureRange (Tuple[float, float], optional): limits of the sea_pressure range used to obtain the lag.
            Specify as a two-element tuple, [seapressureMin, seapressureMax]. Default is None ((0, max(seapressure))).
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles)
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        windowLength (int, optional): length of the filter window used for the reference salinity. Defaults to 21.
        schedule (str, optional): label of the schedule to use.
            Defaults to "default", which selects the schedule containing both
            Conductivity and Temperature with the most non-NaN data points.

    Returns:
        List[float]: optimal lag of conductivity for each profile.  These can serve as inputs into :meth:`.RSK.alignchannel`.

    Estimates the optimal conductivity time shift relative to temperature in order to minimise salinity spiking.
    The algorithm works by computing the salinity for conductivity lags of -20 to 20 samples at 1 sample increments.
    The optimal lag is determined by constructing a high-pass filtered version of the salinity time series for every lag,
    and then computing the standard deviation of each. The optimal lag is the one that yields the smallest standard deviation.

    The seapressureRange argument allows for the possibility of estimating the lag on specific sections of the profile.
    This can be useful when unreliable measurements near the surface are found to impact the optimal lag, or when the
    profiling speed is highly variable.

    The lag output by this method is compatible with the lag input argument for :meth:`.RSK.alignchannel` when lag units is specified
    as samples in :meth:`.RSK.alignchannel`.

    Example:

    >>> rsk.calculateCTlag(seapressureRange=[0, 1.0])
    ... # Optional arguments
    ... rsk.calculateCTlag(seapressureRange=[0, 1.0], profiles=1, direction="up", windowLength=23)
    ... # process schedule 2
    ... rsk.calculateCTlag(seapressureRange=[0, 1.0], schedule="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Conductivity, Temperature, SeaPressure])
    # For calculateCTlag, "default" means schedule with both Conductivity and Temperature
    if schedule == "default":
        scheduleId = self._resolve_default_schedule_ct()
    else:
        scheduleId = self._resolve_schedule(schedule)

    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise AttributeError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    if direction not in {"up", "down", "both"}:
        raise ValueError(f"Invalid direction: {direction}")

    scheduleInfo = self.scheduleInfos[scheduleId - 1]
    scheduleMode = self.schedules[scheduleId - 1].mode if self.schedules[scheduleId - 1] else None

    if not scheduleInfo:
        raise ValueError(
            f"Method not available for RSKs with scheduling mode '{scheduleMode}'{self._schedule_qualifier(scheduleId, 'in')}."
        )

    conductivity = data[Conductivity.longName]
    temperature = data[Temperature.longName]
    seaPressure = data[SeaPressure.longName]

    profileIndices = self.getprofilesindicessortedbycast(
        profiles=profiles, direction=direction, schedule=scheduleId
    )

    lag = []
    for indices in profileIndices:
        c = conductivity[indices]
        t = temperature[indices]
        sp = seaPressure[indices]

        if seapressureRange is not None:
            selectValues = np.flatnonzero(
                np.logical_and(sp >= seapressureRange[0], sp <= seapressureRange[1])
            )
            c = c[selectValues]
            t = t[selectValues]
            sp = sp[selectValues]

        lags = np.arange(-20, 21)
        runningStdDiff = np.array([], "float64")
        for l in lags:
            cShift = utils.shiftarray(c, l, "nan")
            salinity = gsw.SP_from_C(cShift, t, sp)
            salinitySmooth = utils.runavg(salinity, windowLength, "nan")
            salinityDiff = salinity - salinitySmooth
            runningStdDiff = np.append(
                runningStdDiff, np.std(salinityDiff[np.isfinite(salinityDiff)])
            )

        minlag = np.min(np.abs(lags[runningStdDiff == np.min(runningStdDiff)]))
        lag.append(minlag)

    return lag


def _checkLag(lag: npt.NDArray, castNumber: int, lagunits: str) -> npt.NDArray:
    """Checks if the lag values are integers and either:
    one for all profiles or one for each profiles.
    """
    if not np.equal(np.fix(lag), lag).all() and lagunits == "samples":
        raise ValueError("Lag values must be integers.")

    if lagunits == "samples":
        lag = lag.astype("int64")
    if lag.size == 1 and castNumber != 1:
        lags = np.full(castNumber, lag[0])
    elif lag.size > 1 and lag.size != castNumber:
        raise ValueError("Length of lag must equal the number of profiles or be a single value.")
    else:
        lags = lag

    return lags


def _ownedsamples(castIndices: Sequence[Sequence[int]]) -> List[npt.NDArray]:
    """For each cast (in time order), a mask of the samples it writes back.

    Adjacent casts share their turning sample. When both casts are processed
    the later cast owns that sample, so the earlier one leaves it out; when
    the next cast is not processed, the cast keeps all of its samples.
    """
    masks = []
    for k, indices in enumerate(castIndices):
        mask = np.ones(len(indices), dtype=bool)
        nextCast = castIndices[k + 1] if k + 1 < len(castIndices) else []
        if len(indices) > 0 and len(nextCast) > 0 and nextCast[0] == indices[-1]:
            mask[-1] = False
        masks.append(mask)
    return masks


def alignchannel(
    self: RSK,
    channel: str,
    lag: Union[float, Collection[float]],
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    shiftfill: str = "zeroorderhold",
    lagunits: str = "samples",
    schedule: str = "default",
) -> None:
    """Align a channel using a specified lag.

    Args:
        channel (str): longName of the channel to align (e.g. temperature)
        lag (Union[float, Collection[float]]): lag to apply to the channel, negative lag shifts the channel backwards in time (earlier),
            while a positive lag shifts the channel forward in time (later)
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles)
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        shiftfill (str, optional): shift fill treatment of "zeroorderhold", "union", "nan", or "mirror". Defaults to "zeroorderhold".
        lagunits (str, optional): lag units, either "samples" or "seconds". Defaults to "samples".
        schedule (str, optional): label of the schedule this function should align. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Shifts a channel in time by the amount specified by the argument lag, interpreted in the units given by lagunits.
    When lagunits is "samples" the lag must be an integer number of samples; when lagunits is "seconds" the lag may be
    fractional (e.g. -0.045 seconds).
    A negative lag shifts the channel backwards in time (earlier), while a positive lag shifts the channel forward in time (later).
    Shifting a channel is most commonly used to align conductivity to temperature to minimise salinity spiking.
    It could also be used to adjust for the time delay caused by sensors with relatively slow adjustment times (e.g., dissolved oxygen sensors).

    The shiftfill parameter describes what values will replace the shifted values. The default treatment is zeroorderhold,
    in which the first (or last) value is used to fill in the unknown data if the lag is positive (or negative). When shiftfill
    is nan, missing values are filled with NaNs. When shiftfill is mirror the edge values are mirrored to fill in the missing values.
    When shiftfill is union, the mismatched samples are removed: a positive lag drops the first ``lag`` samples of each cast
    and a negative lag drops the last ``lag`` samples, truncating every channel and the timestamps. For a single-direction
    selection (``direction="down"`` or ``"up"``) each cast loses exactly ``lag`` samples, matching mRSKtools RSKalignchannel.m.
    Under the default ``direction="both"`` the total number of samples removed is still exactly ``lag`` times the number of
    aligned casts, but consecutive casts share one turnaround row in the flat data array, so each junction also loses that shared
    boundary sample and a per-cast count can read ``lag + 1`` there. Note that the cast/profile region boundaries are not adjusted
    by a union alignment (this matches mRSKtools), so afterwards a region's stored timestamps may extend slightly beyond the
    samples that remain in :obj:`RSK.data`.
    The diagram below illustrates the shiftfill options:

    .. image:: /img/RSKalignchannel.png
        :scale: 50%
        :alt: shiftfill options diagram

    Consecutive casts share their turning sample. When both casts are processed, that sample takes the value
    computed for the later cast; when only one of them is, that cast processes it.

    Example:

    **Using alignchannel to minimise salinity spiking:**

    Salinity is derived with an empirical formula that requires measurements of conductivity, temperature, and pressure.
    The conductivity, temperature, and pressure sensors all have to be aligned in time and space to achieve salinity with the
    highest possible accuracy. Poorly-aligned conductivity and temperature data will result in salinity spikes in regions where
    the temperature and salinity gradients are strong. RSK.calculateCTlag() can be used to estimate the optimal lag by minimizing
    the spikes in the salinity time series, or the lag can be estimated by calculating the transit time for water to pass from the
    conductivity sensor to the thermistor. RSK.alignchannel() can then be used to shift the conductivity channel by the desired lag,
    and then salinity needs to be recalculated using RSK.derivesalinity().


    >>> with RSK("example.rsk") as rsk:
    ...    rsk.computeprofiles(profile=range(0,9), direction="down")
    ...    # 1. Shift temperature channel of the first four profiles with the same lag value.
    ...    rsk.alignchannel(channel="temperature", lag=2, profiles=range(0,3))
    ...    # 2. Shift oxygen channel of first 4 profiles with profile-specific lags.
    ...    rsk.alignchannel(channel="dissolved_o2_concentration", lag=[2,1,-1,0], profiles=range(0,3))
    ...    # 3. Shift conductivity channel from all downcasts with optimal lag calculated with calculateCTlag().
    ...    lag = rsk.calculateCTlag()
    ...    rsk.alignchannel(channel="conductivity", lag=lag)

    Note that RSK.alignchannel only handles one schedule at a time, while most derive functions defaults to derive for all schedules.
    So extra caution is needed when processing multi-schedule data and the best practice would be to specify the schedule label for every function
    when handling a multi-schedule dataset.
    """
    if shiftfill not in {"zeroorderhold", "union", "nan", "mirror"}:
        raise ValueError(f"Invalid value for argument 'shiftfill': {shiftfill}")

    if direction not in {"up", "down", "both"}:
        raise ValueError(f"Invalid direction: {direction}")

    if lagunits not in {"seconds", "samples"}:
        raise ValueError(f"Invalid value for argument 'lagunits': {lagunits}")

    self.channelsexistorerror(channel)
    self.dataexistsorerror()
    scheduleId = self._resolve_schedule(schedule)

    lag = utils.intoarray(lag)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    profileIndices = self.getprofilesindicessortedbycast(
        profiles=profiles, direction=direction, schedule=scheduleId
    )

    castNumber = len(profileIndices)

    lags = _checkLag(lag, castNumber, lagunits)

    # For shiftfill="union" we accumulate the flat, schedule-wide row indices to
    # remove and delete them once, after the loop (see the union branch below).
    unionDropRows: List[npt.NDArray] = []
    owned = _ownedsamples(profileIndices)

    for i, indices in enumerate(profileIndices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            continue
        channelData = data[channel][indices]

        if lagunits == "seconds":
            timeLag = float(lags[i])

            # Use per-profile timestamps and duration from the schedule-specific data
            timestamps = data["timestamp"].astype("float64") / 1000
            timestamps = timestamps[indices]

            profileTimeLength = float(timestamps[-1] - timestamps[0])
            if abs(timeLag) > profileTimeLength:
                raise ValueError("Time lag must be smaller than profile time length.")

            # Interpolate the shifted signal back onto the original profile timestamps
            shiftTime = timestamps + timeLag
            interp_func = interp1d(shiftTime, channelData, bounds_error=False, fill_value=np.nan)
            shiftChan = interp_func(timestamps)

            # Determine leading/trailing NaNs introduced by the shift (in samples)
            finite_mask = ~np.isnan(shiftChan)
            if not finite_mask.any():
                raise ValueError("Time lag too large; no overlap remains after shifting.")
            first_valid = int(np.argmax(finite_mask))
            last_valid = int(len(finite_mask) - 1 - np.argmax(finite_mask[::-1]))
            leading_nans = first_valid
            trailing_nans = len(finite_mask) - 1 - last_valid

            # Apply shiftfill behaviour to edge NaNs for "seconds" path
            if shiftfill == "zeroorderhold":
                if leading_nans > 0:
                    shiftChan[:leading_nans] = shiftChan[first_valid]
                if trailing_nans > 0:
                    shiftChan[last_valid + 1 :] = shiftChan[last_valid]
            elif shiftfill == "mirror":
                if leading_nans > 0:
                    mirror_seg = shiftChan[first_valid : first_valid + leading_nans][::-1]
                    shiftChan[:leading_nans] = mirror_seg
                if trailing_nans > 0:
                    mirror_seg = shiftChan[last_valid - trailing_nans + 1 : last_valid + 1][::-1]
                    shiftChan[last_valid + 1 :] = mirror_seg
            elif shiftfill == "nan":
                pass
            elif shiftfill == "union":
                pass  # handled below via indices trimming
            else:
                raise ValueError(f"Invalid value for argument 'shiftfill': {shiftfill}")

            channelShifted = shiftChan
            # For union calculations, approximate sample trimming from introduced NaNs
            sampleLag = leading_nans if timeLag > 0 else -trailing_nans
        else:
            sampleLag = int(lags[i])
            if abs(sampleLag) > channelData.size:
                raise ValueError("Sample lag must be smaller than profile sample length.")
            shiftChan = channelData
            channelShifted = utils.shiftarray(shiftChan, sampleLag, shiftfill)

        if shiftfill == "union" and sampleLag != 0:
            # Union truncates every channel + the timestamps by
            # |lag| samples per cast, mirroring mRSKtools RSKalignchannel.m
            # (lines ~172-189): a positive lag drops the FIRST |lag| rows of the
            # cast, a negative lag drops the LAST |lag|. We must NOT delete rows
            # here: removing them mid-loop reindexes the flat, schedule-wide
            # array and invalidates the indices precomputed for the remaining
            # casts. Instead, write the shifted channel at the surviving
            # (original) indices and remember which rows to drop; a single
            # np.delete after the loop removes them all at once.
            idx = indices
            trim = abs(sampleLag)
            if lags[i] > 0:
                keptIndices = idx[trim:]
                keptOwned = owned[i][trim:]
                unionDropRows.append(idx[:trim])
                # In the "samples" path shiftarray already returned the trimmed
                # channel; in the "seconds" path channelShifted is full length.
                keptChan = channelShifted if lagunits == "samples" else channelShifted[trim:]
            else:  # lags[i] < 0
                keep = idx.size - trim
                keptIndices = idx[:keep]
                keptOwned = owned[i][:keep]
                unionDropRows.append(idx[keep:])
                keptChan = channelShifted if lagunits == "samples" else channelShifted[:keep]
            data[channel][keptIndices[keptOwned]] = keptChan[keptOwned]
        else:
            data[channel][indices[owned[i]]] = channelShifted[owned[i]]

    # Union: now that every cast has been written at its original indices, drop
    # the accumulated mismatched rows in a single pass. np.delete returns a new
    # (shorter) array — the original bug discarded this return value, so union
    # never actually truncated anything.
    if shiftfill == "union" and unionDropRows:
        data = np.delete(data, np.unique(np.concatenate(unionDropRows)))

    self.dataArrays[scheduleId - 1] = data

    # Collapse a lag that is identical across all casts to a single value (the
    # common case of a scalar lag broadcast over many casts); otherwise list the
    # per-cast lags. Either way, name the lag units so the log is unambiguous.
    uniqueLags = np.unique(lags)
    if uniqueLags.size == 1:
        lagDescription = f"a lag of {uniqueLags[0]} {lagunits}"
    else:
        lagDescription = f"lags of {', '.join(map(str, lags))} {lagunits}"

    self.appendlog(
        f"Channel {channel} aligned using {lagDescription} and shiftfill {shiftfill}{self._schedule_qualifier(scheduleId, 'in')}"
    )
    self.sortdataid()


def _setupbins(
    Y: npt.NDArray,
    binSize: npt.NDArray,
    boundary: npt.NDArray,
    direction: str,
    binByTime: bool,
    samplingPeriod: float,
) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Set up binArray based on the boundaries any binSize given. Boundaries
    are hard set and binSize fills the space between the boundaries in
    the same direction as the cast.

    Returns:
        Tuple[npt.NDArray, npt.NDArray, npt.NDArray]: binArray, binCenter, boundary
    """
    if binSize.size > boundary.size + 1 or (
        binSize.size < boundary.size - 1 and boundary.size == 0
    ):
        raise ValueError("Boundary must be of length of len(binSize) or len(binSize)+1")

    if binByTime:
        boundaryFloor = np.nanmin(np.nanmin(Y)) - samplingPeriod / (24.0 * 60.0 * 60.0 * 1000) / 2
        boundaryCeil = np.nanmax(np.nanmax(Y)) + samplingPeriod / (24.0 * 60.0 * 60.0 * 1000) / 2
    else:
        boundaryFloor = np.floor(np.nanmin(np.nanmin(Y)))
        boundaryCeil = np.ceil(np.nanmax(np.nanmax(Y)))

    if boundary.size == 0:
        boundary = np.array([boundaryCeil, boundaryFloor])
    elif boundary.size == binSize.size:
        boundary = np.append(boundary, [boundaryFloor if direction == "up" else boundaryCeil])
    elif boundary.size == binSize.size + 1:
        pass

    if direction == "up":
        binSize = -binSize
        boundary = boundary[np.argsort(-boundary)]
    else:
        boundary.sort()

    binArray = np.fromiter(
        (
            e
            for nregime in np.arange(boundary.size - 1)
            for e in np.arange(boundary[nregime], boundary[nregime + 1], binSize[nregime])
        ),
        dtype="float64",
    )
    binArray = np.append(binArray, binArray[-1] + binSize[-1])
    binArray = np.unique(binArray)

    binCenter = utils.lagave(binArray)[1:]

    return binArray, binCenter, boundary


def _findbinindices(
    binByValues: npt.NDArray,
    lowerboundary: npt.NDArray,
    upperboundary: npt.NDArray,
) -> npt.NDArray:
    """
    Selects the indices of the binBy channel that are within the lower
    and upper boundaries of the evaluated bin to establish which values
    from the other channel need to be averaged.
    """
    binidx = np.logical_and(binByValues >= lowerboundary, binByValues < upperboundary)

    ind = np.flatnonzero(np.diff(binidx) < 0)
    if ind.size > 0 and np.any(binByValues[ind + 1] > upperboundary):
        discardedindex = np.flatnonzero(binByValues[ind + 1] > upperboundary)[:1]
        binidx[ind[discardedindex][0] + 1 :] = 0

    return np.flatnonzero(binidx)


def binaverage(
    self: RSK,
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "down",
    binBy: str = "sea_pressure",
    binSize: Union[float, Collection[float]] = 1.0,
    boundary: Union[float, Collection[float]] = [],
    schedule: str = "default",
) -> npt.NDArray:
    """Average the profile data by a quantized reference channel.

    Args:
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles)
        direction (str, optional): cast direction of either "up" or "down". Defaults to "down".
        binBy (str, optional): reference channel that determines the samples in each bin, can be ``timestamp`` or any channel. Defaults to "sea_pressure".
        binSize (Union[float, Collection[float]], optional): size of bins in each regime. Defaults to 1.0,
            denoting 1 unit of binBy channel (e.g., 1 second when binBy is time).
        boundary (Union[float, Collection[float]], optional): first boundary crossed in the direction selected of each regime, in the same units as binBy.
            Must have len(boundary) == len(binSize) or one greater. Defaults to [] (entire range).
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Returns:
        npt.NDArray: amount of samples in each bin.

    Bins samples that fall within an interval and averages them, it is a form of data quantization.
    The bins are specified using two arguments: ``binSize`` and ``boundary``.

    1. ``binSize`` is the width (in units of ``binBy`` channel; i.e., meters if binned by depth) for each averaged bin.
       Typically the ``binSize`` should be a denominator of the space between boundaries, but if this is not the case,
       the new regime will start at the next boundary even if the last bin of the current regime is smaller than the determined binSize.
    2. ``boundary`` determines the transition from one ``binSize`` to the next.

    The cast direction establishes the bin boundaries and sizes. If the ``direction`` is up, the first boundary and binSize are
    closest to the seabed with the next boundaries following in descending order. If the ``direction`` is down, the first boundary
    and bin size are closest to the surface with the next boundaries following in descending order.

    **NOTE:** The boundary takes precedence over the bin size.
    (Ex. boundary=[5.0, 20.0], binSize = [10.0 20.0]. The bin array will be [5.0 15.0 20.0 40.0 60.0...]).
    The default  binSize is 1 dbar and the boundary is between minimum (rounded down) and maximum
    (rounded up) sea_pressure, i.e, [min(sea_pressure) max(sea_pressure)].

    A common bin system is to use 1 dbar bins from 0.5 dbar to the maximum sea_pressure value. Here is the code and a diagram:

    >>> rsk.binaverage(direction="down", binSize=1.0, boundary=0.5)

    .. figure:: /img/RSKbinaverage1.png
        :scale: 50%
        :alt: bin average common plot

        The figure above shows an original Temperature time series plotted against sea_pressure in blue.
        The dotted lines are the bin limits.
        The red dots are the averaged Temperature time series after being binned in 1dbar bins.
        The temperature values are centred in the middle of the bin (between the dotted lines) and are an average
        of all the values in the original time series that fall within the determined interval.

    The diagram and code below describe the bin array for a more complex binning with different regimes throughout the water column:

    >>> samplesinbin = rsk.binaverage(direction="down", binBy="Depth", binSize=[10.0, 50.0], boundary=[10.0, 50.0, 200.0])

    .. figure:: /img/RSKbinaverage2.png
        :scale: 50%
        :alt: bin average complex plot

        Note the discarded measurements in the image above the 50m dashed line. Once the samples have started in the next bin,
        the previous bin closes, and further samples in that bin are discarded.

    The diagram and code below give an example when the average is done against time (i.e. binBy = "timestamp"),
    with the unit in seconds. Here we average for every ten minutes (i.e. 600 seconds).

    >>> samplesinbin = rsk.binaverage(binBy="time", binSize=600.0)

    .. figure:: /img/RSKbinaverage3.png
        :scale: 50%
        :alt: bin average time plot

        The figure above shows an original Temperature time series plotted against Time in blue.
        The dotted lines are the bin limits.
        The red dots are the averaged Temperature time series after being binned in 10 minutes bins.
        The temperature values are centred in the middle of the bin (between the dotted lines) and are
        an average of all the values in the original time series that fall within the determined interval.
    """
    self.dataexistsorerror()
    if binBy.lower().startswith("time"):
        binBy = "timestamp"
    self.channelsexistorerror([binBy])
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    if direction not in ("up", "down"):
        raise ValueError(f"Invalid direction: {direction}")

    scheduleInfo = self.scheduleInfos[scheduleId - 1]
    scheduleMode = self.schedules[scheduleId - 1].mode if self.schedules[scheduleId - 1] else None

    if not scheduleInfo:
        raise ValueError(
            f"Method not available for RSKs with scheduling mode '{scheduleMode}'{self._schedule_qualifier(scheduleId, 'in')}."
        )

    binSize = utils.intoarray(binSize)
    boundary = utils.intoarray(boundary)

    if not self.getregionsbytypes([RegionCast, RegionProfile]):
        profileIndices = self.getdataseriesindices(schedule=scheduleId)
    else:
        profileIndices = self.getprofilesindices(profiles, direction, schedule=scheduleId)

    maxlength = max([len(indices) for indices in profileIndices])
    samplingPeriod = scheduleInfo.samplingperiod()
    numberOfProfiles = len(profileIndices)

    binByTime: bool = binBy == "timestamp"
    Y = np.full((maxlength, numberOfProfiles), np.nan, dtype="float64")

    if binByTime:
        binSize = binSize / 24.0 * 60.0 * 60.0 * 1000 / 150
    else:
        binByCol = [i for i, name in enumerate(self.channelNames) if name == binBy][0]

    for i in range(numberOfProfiles):
        ref = data[binBy][profileIndices[i]]
        Y[0 : ref.size, i] = ref - ref[0] if binByTime else ref

    binArray, binCenter, boundary = _setupbins(
        Y, binSize, boundary, direction, binByTime, samplingPeriod
    )

    timedeltas = data["timestamp"].astype("timedelta64[ms]")
    dtype = data.dtype  # Cache the full dtype to recreate self.data again later
    # List of fields to drop
    fields_to_drop = {"timestamp", "id", "datasetId", "scheduleId", "sampleIndex"}

    # Filter out only the fields that exist in the structured array
    existing_fields_to_drop = [field for field in fields_to_drop if field in data.dtype.names]

    # Drop the existing fields
    if existing_fields_to_drop:
        data = rfn.drop_fields(data, existing_fields_to_drop)
    data = rfn.structured_to_unstructured(data)  # Turn into a 2-D NDArray
    binnedSize = numberOfProfiles * (binArray.size - 1)
    samplesinbin = np.zeros(binnedSize, "uint32")

    def datagenerator(data: npt.NDArray) -> Iterator[Tuple[Any, ...]]:
        k = 0
        id_counter = 1  # Start ID from 1
        nullValues = np.full(data.shape[1], np.nan)

        for i in np.arange(numberOfProfiles):
            pTimedeltas = timedeltas[profileIndices[i]]
            pData = data[profileIndices[i]]

            for j in np.arange(binArray.size - 1):
                binIndices = _findbinindices(Y[:, i], binArray[j], binArray[j + 1])

                if binIndices.size > 0:
                    samplesinbin[k] = binIndices.size
                    timestamp = np.mean(pTimedeltas[binIndices]).astype("datetime64[ms]")
                    binnedValues = np.nanmean(pData[binIndices, :], axis=0)
                else:
                    timestamp = pTimedeltas[0].astype("datetime64[ms]")
                    binnedValues = nullValues.copy()  # Avoid modifying original `nullValues`

                if not binByTime:
                    binnedValues[binByCol] = binCenter[j]

                # Insert metadata fields at the yield step
                if semver2int(self.dbInfo.version) >= semver2int("3.0.0"):
                    binnedValues = np.insert(binnedValues, 0, id_counter)  # Add id
                    binnedValues = np.insert(binnedValues, 1, 1)  # Add datasetId
                    binnedValues = np.insert(binnedValues, 2, scheduleId)  # Add scheduleId
                    binnedValues = np.insert(binnedValues, 3, id_counter)  # Add sampleIndex
                    id_counter += 1  # Increment ID

                yield (timestamp, *binnedValues)
                k += 1

    # Channels not measured by this schedule are entirely NaN columns in the
    # multi-schedule union dataArray. Their per-bin nanmean is a (correct) NaN
    # but numpy emits "Mean of empty slice"; suppress just that warning here.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        data = np.fromiter(datagenerator(data), dtype, binnedSize)
    self.dataArrays[scheduleId - 1] = data

    unit = (
        "timestamp"
        if binBy == "timestamp"
        else [ch.units for ch in self.channels if ch.longName == binBy][0]
    )
    self.appendlog(
        f"Binned with respect to {binBy} using {boundary} boundaries with {binSize} {unit} bin size{self._schedule_qualifier(scheduleId, 'in')}."
    )
    # self.sortdataid()

    return samplesinbin


def _correcthold(
    channelData: npt.NDArray, timestamps: npt.NDArray, action: str
) -> Tuple[npt.NDArray, npt.NDArray]:
    """
    Replaces zero-order hold values with either a NaN or interpolated
    value using the neighbouring points.
    """
    correctedChannelData = channelData
    needCorrectionIndices = np.flatnonzero(np.diff(channelData) == 0) + 1
    # if two elements are the same in an array, np.diff returns the index of the first element, so +1 to get the index of the second element

    if needCorrectionIndices.size > 0 and np.any(channelData):
        if action == "interp":
            good = np.flatnonzero(~np.isin(np.arange(timestamps.size), needCorrectionIndices))
            timestamps = timestamps.astype("float64")
            correctedChannelData[needCorrectionIndices] = interp1d(
                timestamps[good], channelData[good], bounds_error=False
            )(timestamps[needCorrectionIndices])
        elif action == "nan":
            correctedChannelData[needCorrectionIndices] = np.nan

    return correctedChannelData, needCorrectionIndices


def correcthold(
    self: RSK,
    channels: Union[str, Collection[str]] = [],
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    action: str = "nan",
    schedule: str = "default",
) -> dict:
    """Replace zero-order hold points with interpolated values or NaN.

    Args:
        channels (Union[str, Collection[str]], optional): longname of channel to correct the zero-order hold (e.g., temperature, salinity, etc).
            Defaults to [] (all available channels).
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        action (str, optional): action to perform on a hold point. Given "nan", hold points are replaced with NaN.
            Another option is "interp", whereby hold points are replaced with values calculated by linearly
            interpolating from the neighbouring points. Defaults to "nan".
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Returns:
        dict: a reference dict with values giving the index of the corrected hold points; each returned key-value pair
            has the channel name as the key and an array of indices relating to the respective channel as the value.

    The analogue-to-digital (A2D) converter on RBR instruments must recalibrate periodically. In the time it takes for
    the calibration to finish, one or more samples are missed. The onboard firmware fills the missed sample with the same
    data measured during the previous sample, a simple technique called a zero-order hold.

    This method identifies zero-hold points by looking for where consecutive differences for each channel are equal to zero
    and replaces them with an interpolated value or a NaN. Each cast is checked on its own samples. The turning sample
    shared by two consecutive casts can only be found as a hold by the earlier cast (it is the later cast's first
    sample), so the earlier cast's correction of it is kept.

    An example of where zero-order holds are important is when computing the vertical profiling rate from pressure.
    Zero-order hold points produce spikes in the profiling rate at regular intervals, which can cause the points to
    be flagged by :meth:`.RSK.removeloops`.

    Example:

    >>> holdpts = rsk.correcthold()

    .. figure:: /img/RSKcorrecthold.png
        :scale: 50%
        :alt: correct hold plot

        The green squares indicate the original data.
        The red crossings are the interpolated data after correcting zero-order holds.
    """
    if direction not in {"up", "down", "both"}:
        raise ValueError(f"Invalid direction: {direction}")

    if action not in {"nan", "interp"}:
        raise ValueError(f"Unrecognized value for argument 'action': {action}")

    self.dataexistsorerror()
    self.channelsexistorerror(channels)
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    profileIndices = self.getprofilesindicessortedbycast(
        profiles=profiles, direction=direction, schedule=scheduleId
    )

    channelNames, _ = self.getchannelnamesandunits(channels)

    holdpts = {}
    owned = _ownedsamples(profileIndices)

    for channelName in channelNames:
        original = data[channelName].copy()
        pts = np.array([], dtype="int64")
        turningIndices = np.array([], dtype="int64")
        turningValues = np.array([], dtype=original.dtype)
        for indices, mask in zip(profileIndices, owned):
            indices = np.asarray(indices, dtype=np.int64)
            if indices.size == 0:
                continue
            correctedChannelData, correctedIndices = _correcthold(
                original[indices],
                data["timestamp"][indices],
                action,
            )

            if correctedIndices.size > 0:
                data[channelName][indices[mask]] = correctedChannelData[mask]
                pts = np.append(pts, indices[correctedIndices])
                # A hold is found by comparing a sample with the one before
                # it, so the later cast can never flag the turning sample it
                # starts with. When this cast flags the turning sample it
                # hands on, its correction stands.
                handedOn = correctedIndices[~mask[correctedIndices]]
                turningIndices = np.append(turningIndices, indices[handedOn])
                turningValues = np.append(turningValues, correctedChannelData[handedOn])

        data[channelName][turningIndices] = turningValues
        if pts.size > 0:
            holdpts[channelName] = pts

    self.dataArrays[scheduleId - 1] = data
    self.appendlog(
        f"Zero-order hold corrected for channel(s) {', '.join(channelNames)}{self._schedule_qualifier(scheduleId, 'in')}. Hold points were treated with {action}."
    )
    return holdpts


def _despike(
    inArray: npt.NDArray,
    time: npt.NDArray,
    threshold: int = 2,
    windowLength: int = 3,
    action: str = "nan",
) -> Tuple[npt.NDArray, npt.NDArray]:
    """ " Replaces the values that are > threshold*standard deviation away from
    the residual between the original time series and the running median
    with the median, a NaN or interpolated value using the non-spike
    values. The output is the input series with spikes fixed and dict is the
    index of the spikes.
    """

    outArray = inArray.copy()
    refArray = utils.runmed(inArray, windowLength)
    dx = inArray - refArray

    # Use NaN-aware std to avoid sd becoming NaN when data contains gaps
    sd = np.nanstd(dx)
    if not np.isfinite(sd) or sd == 0:
        # No variability or all-NaN residuals -> nothing to despike
        return outArray, np.array([], dtype=np.int64)

    # Identify spikes while ignoring NaNs in dx
    finite_mask = np.isfinite(dx)
    spike_mask = np.zeros(dx.shape, dtype=bool)
    spike_mask[finite_mask] = np.abs(dx[finite_mask]) > (threshold * sd)
    despikedIndices = np.flatnonzero(spike_mask)

    if despikedIndices.size > 0:
        if action == "replace":
            outArray[despikedIndices] = refArray[despikedIndices]
        elif action == "nan":
            outArray[despikedIndices] = np.nan
        elif action == "interp":
            good = np.flatnonzero(~spike_mask & np.isfinite(inArray))
            time = time.astype("float64")
            outArray[despikedIndices] = np.interp(time[despikedIndices], time[good], inArray[good])
        else:
            raise ValueError(f"Invalid action to perform on a spike: {action}")

    return outArray, despikedIndices


def despike(
    self: RSK,
    channels: str,
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    threshold: int = 2,
    windowLength: int = 3,
    action: str = "nan",
    schedule: str = "default",
) -> dict:
    """Despike a time series on a specified channel.

    Args:
        channels (str): longname of channel to despike (e.g., temperature, or salinity, etc).
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        threshold (int, optional): amount of standard deviations to use for the spike criterion. Defaults to 2.
        windowLength (int, optional): total size of the filter window. Must be odd. Defaults to 3.
        action (str, optional):  action to perform on a spike. Given "nan", spikes are replaced with NaN. Other
            options are "replace", whereby spikes are replaced with the corresponding reference value, and "interp"
            whereby spikes are replaced with values calculated by linearly interpolating from the neighbouring points.
            Defaults to "nan".
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Returns:
        dict: dict with values giving the index of the spikes.

    Removes or replaces spikes in the data from the ``channel`` specified.  The algorithm used here is to discard points
    that lie outside of a ``threshold``.  The data are smoothed by a median filter of length ``windowLength`` to produce a "reference"
    time series. Residuals are formed by subtracting the reference time series from the original time series. Residuals that fall
    outside of a ``threshold``, specified as the number of standard deviations, where the standard deviation is computed from the residuals,
    are flagged for removal or replacement.

    The default behaviour is to replace the flagged values with NaNs. Flagged values can also be replaced with reference values, or
    replaced with values linearly interpolated from neighbouring "good" values.

    Consecutive casts share their turning sample. When both casts are processed, that sample takes the value
    computed for the later cast; when only one of them is, that cast processes it.
    A spike on the turning sample is therefore reported only if the cast that writes it flags it.

    Example:

    >>> spikes = rsk.despike(channel="Temperature", profiles=range(0, 4), direction="down",
            threshold=4.0, windowLength=11, action="nan")

    .. figure:: /img/RSKdespike.png
        :scale: 50%
        :alt: despike plot

        The red circles indicate the samples in the blue time series that spike.
        The green lines are the limits determined by the ``threshold`` parameter.
        The black time series is, as referred to above, the reference series. It is the filtered original time series.
    """

    self.dataexistsorerror()
    self.channelsexistorerror(channels)
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    if action not in ("replace", "interp", "nan"):
        raise ValueError(f"Invalid action to perform on a spike: {action}")

    if direction not in ("up", "down", "both"):
        raise ValueError(f"Invalid direction: {direction}")

    channelNames, _ = self.getchannelnamesandunits(channels)

    if not self.getregionsbytypes([RegionCast, RegionProfile]):
        dataIndices = self.getdataseriesindices(schedule=scheduleId)
    else:
        dataIndices = self.getprofilesindicessortedbycast(
            profiles=profiles, direction=direction, schedule=scheduleId
        )

    spikepts = {}
    owned = _ownedsamples(dataIndices)

    for channelName in channelNames:
        pts = np.array([], dtype="int64")
        for indices, mask in zip(dataIndices, owned):
            indices = np.asarray(indices, dtype=np.int64)
            if indices.size == 0:
                continue
            despikedData, despikedIndices = _despike(
                data[channelName][indices],
                data["timestamp"][indices],
                threshold,
                windowLength,
                action,
            )

            if despikedIndices.size > 0:
                data[channelName][indices[mask]] = despikedData[mask]
                despikedIndices = despikedIndices[mask[despikedIndices]]
                pts = np.append(pts, indices[despikedIndices])

        if pts.size > 0:
            spikepts[channelName] = np.unique(pts)

    self.dataArrays[scheduleId - 1] = data
    self.appendlog(
        f"Despiked for channel {channelName}{self._schedule_qualifier(scheduleId, 'in')}. Spike points were treated with {action}."
    )

    return spikepts


def smooth(
    self: RSK,
    channels: Union[str, Collection[str]],
    filter: str = "boxcar",
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    windowLength: int = 3,
    schedule: str = "default",
) -> None:
    """Apply a low pass filter on the specified channel(s).

    Args:
        channels (Union[str, Collection[str]]): longname of channel to filter. Can be a single channel,
            or a list of multiple channels.
        filter (str, optional): the weighting function, "boxcar", "triangle", or "median". Defaults to "boxcar".
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        windowLength (int, optional): the total size of the filter window. Must be odd. Defaults to 3.
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Applies a low-pass filter to a specified channel or multiple channels with a running average or median.
    The sample being evaluated is always in the centre of the filtering window to avoid phase distortion.
    Edge effects are handled by mirroring the original time series.

    The ``windowLength`` argument determines the degree of smoothing. If ``windowLength`` = 5; the filter is composed of
    two samples from either side of the evaluated sample and the sample itself.  ``windowLength`` must be odd to centre
    the average value within the window.

    The median filter is less sensitive to extremes (best for spike removal), whereas the boxcar and triangle filters
    are more effective at noise reduction and smoothing.

    Consecutive casts share their turning sample. When both casts are processed, that sample takes the value
    computed for the later cast; when only one of them is, that cast processes it.

    Example:

    >>> rsk.smooth(channels=["temperature", "salinity"], windowLength=17)

    The figures below demonstrate the effect of the different available filters:

    .. figure:: /img/RSKsmooth1.png
        :scale: 50%
        :alt: first smooth plot

        The effect of the various low-pass filters implemented by :meth:`.RSK.smooth` on a step function.
        Note that in this case, the median filter leaves the original step signal unchanged.

    .. figure:: /img/RSKsmooth2.png
        :scale: 50%
        :alt: second smooth plot

        Example of the effect of various low-pass filters on a time series.
    """
    self.dataexistsorerror()
    self.channelsexistorerror(channels)
    channelNames, _ = self.getchannelnamesandunits(channels)
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    if direction not in ("up", "down", "both"):
        raise ValueError(f"Invalid direction: {direction}")

    if not self.getregionsbytypes([RegionCast, RegionProfile]):
        dataIndices = self.getdataseriesindices(schedule=scheduleId)
    else:
        dataIndices = self.getprofilesindicessortedbycast(
            profiles=profiles, direction=direction, schedule=scheduleId
        )

    if filter == "boxcar":
        runfilter = utils.runavg
    elif filter == "median":
        runfilter = utils.runmed
    elif filter == "triangle":
        runfilter = utils.runtriang
    else:
        raise ValueError(f"Invalid filter method name: {filter}")

    owned = _ownedsamples(dataIndices)
    for i in range(len(channelNames)):
        for indices, mask in zip(dataIndices, owned):
            indices = np.asarray(indices, dtype=np.int64)
            if indices.size == 0:
                continue
            smoothed = runfilter(data[channelNames[i]][indices], windowLength)
            data[channelNames[i]][indices[mask]] = smoothed[mask]

    self.dataArrays[scheduleId - 1] = data
    self.appendlog(
        f"Smooth for channel(s) {', '.join(channelNames)} with the method of {filter}{self._schedule_qualifier(scheduleId, 'in')}."
    )


def removeloops(
    self: RSK,
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    threshold: float = 0.25,
    schedule: str = "default",
) -> List[int]:
    """Remove data with a profiling rate less than a threshold and with reversed pressure (loops).

    Args:
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        threshold (float, optional): minimum speed at which the profile must be taken. Defaults to 0.25 m/s.
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Returns:
        List[int]: list giving the indices of the samples that are flagged

    Flags and replaces pressure reversals or profiling slowdowns with NaNs in the data
    field of this RSK instance and returns the index of these samples. Variations in profiling rate are caused by,
    for example, profiling from a vessel in rough seas with a taut wire, or by lowering a CTD hand over hand.
    If the ship heave is large enough, the CTD can momentarily change direction even though the line is paying out,
    causing a "loop" in the velocity profile.  Under these circumstances the data can be contaminated because
    the CTD samples its own wake; this method is designed to minimise the impact of such situations.

    First, this method low-pass filters the depth channel with a 3-point running average boxcar window to reduce
    the effect of noise. Second, it calculates the velocity using a simple two-point finite difference scheme and
    interpolates the velocity back onto the original timestamps. Lastly, it flags samples associated with a profiling
    velocity below the ``threshold`` value and replaces the corresponding points in all channels with NaN.
    Additionally, any data points with reversed pressure (i.e. decreasing pressure during downcast
    or increasing pressure during upcast) will be flagged as well, to ensure that data with above threshold
    velocity in a reversed loop are removed.

    The convention is for downcasts to have positive profiling velocity. This method automatically accounts for the upcast velocity sign change.

    **NOTE**:

    The input RSK must contain a ``depth`` channel. See :meth:`RSK.derivedepth()`.

    While the ``depth`` channel is filtered by a 3-point moving average in order to calculate the profiling velocity,
    the ``depth`` channel in the :obj:`RSK.data` is not altered.

    Example:

    >>> loops = rsk.removeloops(direction= "down", threshold= 0.1)

    .. figure:: /img/RSKremoveloops.png
        :scale: 50%
        :alt: remove loops plot

        Shown here are profiles of temperature (left panel) and profiling velocity (right panel).
        The red dash-dot line illustrates the ``threshold`` velocity; set in this example to 0.1 m/s.
        The temperature readings for which the profiling velocity was below 0.1 m/s are illustrated by the red dots.
    """
    self.dataexistsorerror()
    self.channelsexistorerror([SeaPressure])
    self.channelsexistorerror([Depth])
    self.channelsexistorerror([Velocity])
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    if direction not in ("up", "down", "both"):
        raise ValueError(f"Invalid direction: {direction}")

    if not self.getregionsbytypes([RegionCast, RegionProfile]):
        raise ValueError("No profiles in .rsk file. removeloops only applies to profile data.")
    else:
        profileIndices = self.getprofilesindicessortedbycast(
            profiles=profiles, direction=direction, schedule=scheduleId
        )

    flagIndices = np.array([], dtype="int64")
    for i, indices in enumerate(profileIndices):
        indices = np.array(indices)
        depth = utils.runavg(data[Depth.longName][indices], 3, "nan")
        velocity = data[Velocity.longName][indices]
        # acc = utils.calculatevelocity(Velocity, time) # a hidden argument

        if utils.getcastdirection(depth, "up"):
            vIndices = velocity > -threshold  # |  (acc > -accelerationThreshold)
            cm = np.minimum.accumulate(depth)
            dIndices = (depth - cm) > 0
            fIndices = indices[np.logical_or(dIndices, vIndices)]
        else:
            vIndices = velocity < threshold  # | (acc < accelerationThreshold)
            cm = np.maximum.accumulate(depth)
            dIndices = (depth - cm) < 0
            fIndices = indices[np.logical_or(dIndices, vIndices)]

        if fIndices.size > 0:
            if flagIndices.size == 0:
                flagIndices = np.append(flagIndices, fIndices)
            else:
                if flagIndices[-1] != fIndices[1]:
                    flagIndices = np.append(flagIndices, fIndices)
                else:
                    flagIndices = np.append(flagIndices[:-1], fIndices)

    flagChannels = [c for c in self.channelNames if c not in {"Depth", "Pressure", "Sea Pressure"}]

    for chan in flagChannels:
        data[chan][flagIndices] = np.nan

    self.dataArrays[scheduleId - 1] = data
    self.appendlog(
        f"Remove loops with the threshold of {threshold} m/s.{self._schedule_qualifier(scheduleId, 'in')}"
    )

    return list(flagIndices)


def trim(
    self: RSK,
    reference: str,
    range: Tuple[Union[np.datetime64, int], Union[np.datetime64, int]],
    channels: Union[str, Collection[str]] = [],
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    action: str = "nan",
    schedule: str = "default",
) -> List[int]:
    """Remove or replace values that fall in a certain range.

    Args:
        reference (str): channel that determines which samples will be in the range and trimmed.
            To trim according to time, use "time", or, to trim by index, choose "index".
        range (Tuple[Union[np.datetime64, int], Union[np.datetime64, int]]):
            A 2-element tuple of minimum and maximum values.
            The samples in "reference" that fall within the range (including the edges)
            will be trimmed. If "reference" is "time", then each range element must be a NumPy datetime64 object.
        channels (Union[str, Collection[str]]): apply the flag to specified channels. When action is set to
            ``remove``, specifying channel will not work. Defaults to [] (all available channels).
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        action (str, optional): action to apply to the flagged values.
            Can be "nan", "remove", or "interp". Defaults to "nan".
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Returns:
        List[int]: a list containing the indices of the trimmed samples.

    The ``reference`` argument could be a channel name (e.g. sea_pressure), ``time``, or ``index``.
    The ``range`` argument is a 2-element vector of minimum and maximum values.
    The samples in ``reference`` that fall within the range (including the edge) will be trimmed.
    When ``reference`` is ``time``, each range element must be a np.datetime64 object.
    When ``reference`` is ``index``, each range element must be an integer number.

    This method provides three options to deal with flagged data, which are:

    1. ``nan`` - replace flagged samples with NaN
    2. ``remove`` - remove flagged samples
    3. ``interp`` - replace flagged samples with interpolated values by neighbouring points.

    Example:

    >>> # Replace data acquired during a shallow surface soak with NaN
    ... rsk.trim(reference="sea_pressure", range=[-1.0, 1.0], action="NaN")
    ...
    ... # Remove data before 2022-01-01
    ... rsk.trim(reference="time", range=[np.datetime64("0"), np.datetime64("2022-01-01")], action="remove")
    """
    if direction not in {"up", "down", "both"}:
        raise ValueError(f"Invalid direction: {direction}")

    if action not in {"nan", "remove", "interp"}:
        raise ValueError(f"Unrecognized value for argument 'action': {action}")

    # If they didn't use time or index as a reference, assume they used
    # a channel name and check for its existence.
    if reference not in {"time", "index"}:
        self.getchannelnamesandunits(reference)

    self.dataexistsorerror()
    self.channelsexistorerror(channels)
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    # If reference is time, ensure times are in ms format to match self.data timestamps
    if reference == "time":
        if not (isinstance(range[0], np.datetime64) and isinstance(range[0], np.datetime64)):
            raise TypeError(
                "Each range tuple element must be a NumPy datetime64 object when reference is time."
            )
        range = (range[0].astype("datetime64[ms]"), range[1].astype("datetime64[ms]"))  # type: ignore

    if action == "remove" and channels != []:
        raise TypeError("Cannot specify channels with action 'remove'.")

    profileIndices = self.getprofilesindices(profiles, direction, schedule=scheduleId)

    channelNames, _ = self.getchannelnamesandunits(channels)

    if action == "interp":
        timestamp = data["timestamp"].astype("float64")

    trimmedIndices = set()
    for indices in profileIndices:
        indices = np.array(indices)
        if reference == "index":
            refData = indices
        elif reference == "time":
            refData = data["timestamp"][indices]
        else:
            refData = data[reference][indices]

        # Find indices
        trimIndices = indices[np.logical_and(refData >= range[0], refData <= range[1])]
        nonTrimIndices = indices[np.logical_or(refData < range[0], refData > range[1])]

        if trimIndices.size > 0:
            if action == "interp":
                if nonTrimIndices.size > 0:
                    for channelName in channelNames:
                        data[channelName][trimIndices] = interp1d(
                            timestamp[nonTrimIndices],
                            data[channelName][nonTrimIndices],
                            bounds_error=False,
                        )(timestamp[trimIndices])
            else:
                for channelName in channelNames:
                    data[channelName][trimIndices] = np.nan

            trimmedIndices.update(trimIndices.tolist())

    if action == "remove":
        data = np.delete(data, np.array(list(trimmedIndices), dtype=int))

    self.dataArrays[scheduleId - 1] = data
    self.sortdataid()
    return list(trimmedIndices)


def _correctTM(
    temperature: npt.NDArray, timestamp: npt.NDArray, a: float, b: float, gamma: float
) -> npt.NDArray:
    indices = np.isfinite(temperature)
    timestamp = timestamp.astype("float64")  # Convert to seconds
    interpTemp = interp1d(
        timestamp[indices],
        temperature[indices],
        kind="linear",
        fill_value="extrapolate",
    )(timestamp)

    conductivityCorrection = np.zeros(temperature.size)
    for i in np.arange(1, temperature.size):
        conductivityCorrection[i] = -b * conductivityCorrection[i - 1] + gamma * a * (
            interpTemp[i] - interpTemp[i - 1]
        )
    conductivityCorrection[~indices] = np.nan

    return conductivityCorrection


def correctTM(
    self: RSK,
    alpha: float,
    beta: float,
    gamma: float = 1.0,
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    schedule: str = "default",
) -> None:
    """Apply a thermal mass correction to conductivity using the model of Lueck and Picklo (1990).

    Args:
        alpha (float):  volume-weighted magnitude of the initial fluid thermal anomaly.
        beta (float): inverse relaxation time of the adjustment.
        gamma (float, optional):  temperature coefficient of conductivity (dC/dT). Defaults to 1.0.
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Applies the algorithm developed by Lueck and Picklo (1990) to minimise the effect of conductivity cell
    thermal mass on measured conductivity. Conductivity cells exchange heat with the water as they travel through
    temperature gradients. The heat transfer changes the water temperature and hence the measured conductivity.
    This effect will impact the derived salinity and density in the form of sharp spikes and even a bias under certain conditions.

    Consecutive casts share their turning sample. When both casts are processed, that sample takes the value
    computed for the later cast; when only one of them is, that cast processes it.

    Example:

    >>> rsk.correctTM(alpha=0.04, beta=0.1)

    References:
        * Lueck, R. G., 1990: Thermal inertia of conductivity cells: Theory. J. Atmos. Oceanic Technol., 7, pp. 741 - 755. `<https://doi.org/10.1175/1520-0426(1990)007\<0741:TIOCCT\>2.0.CO;2>`_
        * Lueck, R. G. and J. J. Picklo, 1990: Thermal inertia of conductivity cells: Observations with a Sea-Bird cell. J. Atmos. Oceanic Technol., 7, pp. 756 - 768. `<https://doi.org/10.1175/1520-0426(1990)007\<0756:TIOCCO\>2.0.CO;2>`_
    """
    if direction not in {"up", "down", "both"}:
        raise ValueError(f"Invalid direction: {direction}")

    self.dataexistsorerror()
    self.channelsexistorerror([Temperature, Conductivity])
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    scheduleInfo = self.scheduleInfos[scheduleId - 1]
    scheduleMode = self.schedules[scheduleId - 1].mode if self.schedules[scheduleId - 1] else None

    fs = np.round(1 / scheduleInfo.samplingperiod())
    a = 4 * fs / 2 * alpha / beta * 1 / (1 + 4 * fs / 2 / beta)
    b = 1 - 2 * a / alpha

    timestamp = data["timestamp"]
    temperature = data[Temperature.longName]
    conductivity = data[Conductivity.longName]

    profileIndices = self.getprofilesindicessortedbycast(
        profiles=profiles, direction=direction, schedule=scheduleId
    )

    for indices, mask in zip(profileIndices, _ownedsamples(profileIndices)):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            continue
        correction = _correctTM(temperature[indices], timestamp[indices], a, b, gamma)
        conductivity[indices[mask]] += correction[mask]

    self.appendlog(
        f"Thermal mass correction applied to conductivity with alpha = {alpha}, beta = {beta} s^-1, and gamma = {gamma}{self._schedule_qualifier(scheduleId, 'in')}."
    )


def _correcttau(
    channelData: npt.NDArray, timestamp: npt.NDArray, r: float, s: float
) -> npt.NDArray:
    indices = np.isfinite(channelData)
    timestamp = timestamp.astype("float64")
    interpData = interp1d(
        timestamp[indices],
        channelData[indices],
        kind="linear",
        fill_value="extrapolate",
    )(timestamp)

    correctedData = np.full(channelData.size, np.nan)
    idd = indices.all()
    correctedData[0] = channelData[0]

    for i in np.arange(1, correctedData.size):
        correctedData[i] = ((1.0 - s) / (1.0 - r)) * (
            interpData[i] - r * interpData[i - 1]
        ) + s * correctedData[i - 1]

    correctedData[~indices] = np.nan
    return correctedData


def correcttau(
    self: RSK,
    channel: str,
    tauResponse: int,
    tauSmooth: int = 0,
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    schedule: str = "default",
) -> None:
    """Apply tau correction and smoothing (optional) algorithm from Fozdar et al. (1985).

    Args:
        channel (str): longName of channel to apply tau correction (e.g., "Temperature", "Dissolved O2").
        tauResponse (int): sensor time constant of the channel in seconds.
        tauSmooth (int, optional): smoothing time scale in seconds. Defaults to 0.
        profiles (Union[int, Collection[int]], optional): profile number(s). Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Sensors require a finite time to reach equilibrium with the ambient environment under variable conditions.
    The adjustment process alters both the magnitude and phase of the true signal.
    The time response of a sensor is often characterized by a time constant, which is defined as the time it takes
    for the measured signal to reach 63.2% of the difference between the initial and final values after a step change.

    This method applies the Fozdar et al. (1985; Eq. 3.15) algorithm to correct the phase and response of a measured
    signal to more accurately represent the true signal. The Fozdar expression is different from others because it
    includes a smoothing time constant to reduce the noise added by sharpening algorithms. When the smoothing time
    constant is set to zero (the default value for :meth:`RSK.correcttau`), the Fozdar algorithm reduces to the discrete form
    of a commonly-used model to correct for the thermal lag of a thermistor:

    .. math:: T = T_m + τ\\frac{ dT_m  }{ dt }

    where :math:`T_m` is the measured temperature, :math:`T` is the true temperature,
    and `τ` is the thermistor time constant (Fofonoff et al., 1974).

    Below is an example showing how the Fozdar algorithm, with no smoothing time constant, enhances the response of a
    RBRcoda T.ODO|standard (`τ` = 8s) data taken during a CTD profile.
    The CTD had an RBRcoda T.ODO|fast (`τ` = 1s) to serve as a reference.
    The graph shows that the Fozdar algorithm, when applied to data from the standard response optode, does a good job
    of reconstructing the true dissolved oxygen profile by recovering both the phase and amplitude lost by its relatively
    long time constant. The standard deviation of the difference between standard and fast optode is greatly reduced.

    .. figure:: /img/RSKcorrecttau.png
        :scale: 25%
        :alt: correct tau plot

        Dissolved O2 from T.ODO fast, T.ODO standard and T.ODO standard after tau correction (left panel)
        Dissolved O2 differences between T.ODO standard with and without correction and T.ODO fast (middle panel)
        Histogram of the differences (right panel).

    The use of the Fozdar algorithm on RBR optode data is currently being studied at RBR, and more tests are needed
    to determine the optimal value for parameter ``tauSmooth`` on sensors with different time constants. RBR is also planning
    to evaluate the use of other algorithms that have been tested on oxygen optode data, such as the "bilinear" filter
    (Bittig et al., 2014).

    Consecutive casts share their turning sample. When both casts are processed, that sample takes the value
    computed for the later cast; when only one of them is, that cast processes it.

    Example:

    >>> rsk.correcttau(channel="dissolved_o2_saturation", tauResponse=8, direction="down", profiles=1)

    References:
        * Bittig, Henry C., Fiedler, Björn, Scholz, Roland, Krahmann, Gerd, Körtzinger, Arne, ( 2014), Time response of oxygen optodes on profiling platforms and its dependence on flow speed and temperature, Limnology and Oceanography: Methods, 12, doi: `<https://doi.org/10.4319/lom.2014.12.617>`_.
        * Fofonoff, N. P., S. P. Hayes, and R. C. Millard, 1974: WHOI/Brown CTD microprofiler: Methods of calibration and data handling. Woods Hole Oceanographic Institution Tech. Rep., 72 pp., `<https://doi.org/10.1575/1912/647>`_.
        * Fozdar, F.M., G.J. Parkar, and J. Imberger, 1985: Matching Temperature and Conductivity Sensor Response Characteristics. J. Phys. Oceanogr., 15, 1557-1569, `<https://doi.org/10.1175/1520-0485(1985)015\<1557:MTACSR\>2.0.CO;2>`_.
    """
    if direction not in {"up", "down", "both"}:
        raise ValueError(f"Invalid direction: {direction}")

    self.dataexistsorerror()
    self.channelsexistorerror([channel])
    scheduleId = self._resolve_schedule(schedule)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    scheduleInfo = self.scheduleInfos[scheduleId - 1]
    scheduleMode = self.schedules[scheduleId - 1].mode if self.schedules[scheduleId - 1] else None

    timestamp = data["timestamp"]
    channelData = data[channel]

    profileIndices = self.getprofilesindicessortedbycast(
        profiles=profiles, direction=direction, schedule=scheduleId
    )

    dt = scheduleInfo.samplingperiod()
    with np.errstate(divide="ignore"):
        r = np.exp(np.true_divide(-dt, tauResponse))
        s = np.exp(np.true_divide(-dt, tauSmooth))

    for indices, mask in zip(profileIndices, _ownedsamples(profileIndices)):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            continue
        corrected = _correcttau(channelData[indices], timestamp[indices], r, s)
        data[channel][indices[mask]] = corrected[mask]

    self.dataArrays[scheduleId - 1] = data
    self.appendlog(
        f"Channel {channel} tau-corrected using tau response time of {tauResponse} sec and tau smooth time of {tauSmooth}."
    )


def generate2D(
    self: RSK,
    channels: Union[str, Collection[str]] = [],
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "down",
    reference: str = "sea_pressure",
    schedule: str = "default",
) -> Image:
    """Generate data for 2D plot by RSK.images().

    Args:
        channels (Union[str, Collection[str]], optional): longName of channel(s) to generate data. Defaults to [] (all available channels).
        profiles (Union[int, Collection[int]] , optional): profile numbers to use. Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up" or "down". Defaults to "down".
        reference (str, optional): channel that will be used as y dimension. Defaults to "sea_pressure".
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Arranges a series of profiles from selected channels into in a 3D matrix.
    The matrix has dimensions MxNxP, where M is the number of depth or pressure levels, N is the number of profiles,
    and P is the number of channels. Arranged in this way, the matrices are useful for analysis and for 2D visualisation
    (:meth:`RSK.images()` uses :meth:`RSK.generate2D()`). It may be particularly useful for users wishing to visualise multidimensional
    data without using :meth:`RSK.images()`. Each profile must be placed on a common reference grid before using this method (see :meth:`RSK.binaverage()`).

    Example:

    >>> rsk.generate2D(channels=["temperature", "conductivity"], direction="down")
    """
    self.dataexistsorerror()
    self.channelsexistorerror(channels)
    self.channelsexistorerror(reference)
    scheduleId = self._resolve_schedule(schedule)

    if direction not in ("up", "down"):
        raise ValueError(f"Invalid direction: {direction}")

    referenceChannels = {reference, SeaPressure.longName, Pressure.longName, Depth.longName}
    channelNames, channelUnits = self.getchannelnamesandunits(channels, exclude=referenceChannels)

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]

    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    if len(channelNames) == 0:
        raise ValueError(
            f"All channels to plot exist within the set of reference channels ({', '.join(referenceChannels)})."
        )

    profileIndices = self.getprofilesindices(profiles, direction, schedule=scheduleId)
    Y = data[reference]

    for i in range(len(profileIndices) - 1):
        if Y[profileIndices[i]].size == Y[profileIndices[i + 1]].size:
            binCenter = Y[profileIndices[i]]
        else:
            raise ValueError(
                "The reference channel data of all the selected profiles must be identical. "
                "Use RSK.binaverage() for the selected cast direction."
            )

    image = Image(
        x=np.fromiter(
            (np.min(data["timestamp"][indices]) for indices in profileIndices),
            "datetime64[ms]",
            len(profileIndices),
        ),
        y=binCenter,
        channelNames=channelNames,
        channelUnits=channelUnits,
        profiles=profiles,
        direction=direction,
        data=np.full((binCenter.size, len(profileIndices), len(channelNames)), np.nan),
        reference=reference,
        referenceUnit=[c.units for c in self.channels if c.longName == reference][0],
    )

    for i, channelName in enumerate(image.channelNames):
        binValues = np.full((binCenter.size, len(profileIndices)), np.nan)
        for j, indices in enumerate(profileIndices):
            binValues[:, j] = data[channelName][indices]
        image.data[:, :, i] = binValues

    return image


def centrebursttimestamp(self: RSK) -> None:
    """Modify wave/BPR file timestamp in the data field from beginning to middle of the burst.

    For wave or BPR loggers, Ruskin stores the raw high-frequency values in the ``burstData`` field.
    The data field is composed of one sample for each burst with a timestamp set to be the first value
    of each burst period; the sample is the average of the values during the corresponding burst.
    For users' convenience, this method modifies the timestamp from the beginning of each burst to the middle of it.

    This method automatically detects the wave/burst schedule and applies the correction to it.

    **NOTE**: This method operates on the wave/burst schedule, which it detects automatically
    (assuming a single such schedule). It raises a TypeError if that schedule's info is not
    wave or burst info.

    .. figure:: /img/RSKcentrebursttimestamp.png
        :scale: 30%
        :alt: centre burst timestamp plot

        In the figure above, the blue line is the values in the ``burstdata`` field and the red dots are the values in
        the ``data`` field (i.e. the average of each burst period). The top panel shows the timestamp at beginning of the burst, while
        the bottom panel shows the timestamp in the middle of the burst after the application of this method.

    Example:

    >>> rsk.centrebursttimestamp()
    """
    self.dataexistsorerror()

    # Burst/wave data lives in a single schedule. Find the schedule whose info is
    # wave or burst info (assuming there is only one such schedule); fall back to
    # schedule 1 for the pre-3.x schema.
    scheduleId = 1
    for i, info in enumerate(self.scheduleInfos):
        if isinstance(info, (WaveInfo, BurstInfo)):
            scheduleId = i + 1
            break

    # Get the target structured array
    data = self.dataArrays[scheduleId - 1]
    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    scheduleInfo = self.scheduleInfos[scheduleId - 1]
    if not isinstance(scheduleInfo, (WaveInfo, BurstInfo)):
        raise TypeError("This method only applies to wave or burst data.")

    dt = (scheduleInfo.samplingCount / 2) * scheduleInfo.samplingperiod()
    data["timestamp"] = (data["timestamp"].astype("float64") + (dt * 1000)).astype("datetime64[ms]")

    self.dataArrays[scheduleId - 1] = data
    self.appendlog(
        f"Timestamp for wave/burst data centred/shifted by {dt} seconds{self._schedule_qualifier(scheduleId, 'in')}."
    )


def correcttempADCcal(
    self: RSK,
    channel: str = "temperature",
    schedule: str = "default",
) -> None:
    """Add a ``temperature_corrected`` channel with the periodic A2D self-calibration outliers removed.

    Reads ``channel`` and the sample timestamps from this RSK, calls the
    :func:`pyrsktools.routines.correcttempADCcal` routine to remove the
    once-per-minute ADC self-calibration outliers, and adds the cleaned series as a new
    ``temperature_corrected`` channel via :obj:`.RSK.addchannel`. The original ``channel`` is
    left unchanged. If the file shows no confirmable self-cal signature the routine makes no
    change, so ``temperature_corrected`` is added identical to the source (no error, no warning).

    The numerical work lives in the standalone routine; this method is the RSK-aware wrapper
    (it pulls the arrays out, calls the routine, and writes the result back).

    Args:
        channel (str, optional): longName of the temperature channel to clean. Defaults to "temperature".
        schedule (str, optional): label of the schedule this function should work on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity data, then
            temperature, and falls back to schedule 1 if neither channel is present.

    Example:

    >>> rsk.readdata()
    ... rsk.correcttempADCcal()       # adds a temperature_corrected channel
    ... cleaned = rsk.data["temperature_corrected"]

    Example (mass-process a directory of .rsk files):

    >>> from pathlib import Path
    >>> from pyrsktools import RSK
    >>> out_dir = Path("corrected"); out_dir.mkdir(parents=True, exist_ok=True)
    >>> written = []
    >>> for path in sorted(Path("deployment").glob("*.rsk")):
    ...     with RSK(str(path)) as rsk:
    ...         rsk.readdata()
    ...         rsk.correcttempADCcal()      # adds temperature_corrected
    ...         name = rsk.RSK2RSK(outputDir=str(out_dir))  # writes the corrected copy
    ...         written.append(out_dir / name)              # RSK2RSK returns the bare filename
    >>> print(f"wrote {len(written)} files")
    """
    self.dataexistsorerror()
    self.channelsexistorerror(channel)

    channelNames, channelUnits = self.getchannelnamesandunits(channel)
    name = channelNames[0]
    # Inherit the source channel's units; fall back to "" (unknown) rather than a
    # misleading "°C" if the channel reports no units.
    units = channelUnits[0] if channelUnits else ""

    scheduleId = self._resolve_schedule(schedule)
    data = self.dataArrays[scheduleId - 1]
    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    # The resolved schedule (especially "default", which ranks schedules by
    # conductivity then temperature coverage) may not be the one holding `channel`.
    # Guard the read so a missing channel gives a clear error instead of numpy's
    # cryptic "no field of name ...".
    if name not in data.dtype.names:
        raise ValueError(
            f"Channel '{name}' is not present in the resolved schedule"
            f"{self._schedule_qualifier(scheduleId)}; "
            "pass a schedule label whose data contains it."
        )

    temperature = data[name].astype(np.float64)
    # The routine takes time in seconds; pass elapsed seconds from the first sample.
    time = (data["timestamp"] - data["timestamp"][0]) / np.timedelta64(1, "s")

    # If no self-cal signature is found, the routine returns the series unchanged (no error).
    corrected, mask = _adc_self_cal_routine(temperature, time)

    # The corrected series is still temperature; pass the source channel's type
    # (shortName) so addchannel doesn't type the new channel as a generic count.
    src = next((c for c in self.channels if c.longName == name), None)
    src_short_name = src.shortName if src is not None else None

    self.addchannel(
        corrected,
        "temperature_corrected",
        units=units,
        shortName=src_short_name,
        isMeasured=0,
        isDerived=1,
        # Pass the already-resolved schedule id so the write targets the same
        # schedule the data was read from — and so "default" never reaches
        # addchannel's multi-schedule guard (which would refuse it).
        schedule=scheduleId,
    )
    self.appendlog(
        f"temperature_corrected: removed periodic A2D self-calibration outliers from "
        f"{name} ({int(mask.sum())} samples) via correcttempADCcal."
    )


def inairO2calibration(
    self: RSK,
    humidity: Any = None,
    patm: Any = None,
    window_start: Any = None,
    schedule: str = "default",
) -> None:
    """Calibrate an ODO sensor from in-air data and add corrected ODO channels.

    Locates in-air window(s), computes the salinity-uncompensated (S = 0) optode
    reading there, derives a calibration gain (constant, or a time-dependent linear
    drift fit when supported by >= 2 windows -- 2 windows define the line exactly,
    while a >= 3-window fit is accepted only when its slope and intercept are both
    significant and R2 >= 0.9, otherwise falling back to the mean gain; windows
    sharing one timestamp also fall back to the mean), applies it across the
    **full** record -- holding the gain constant at its endpoint values outside
    the span of the fitted windows rather than extrapolating the drift line -- and
    adds the corrected ODO channel(s) (``dissolved_o2_saturation_corrected`` and/or
    ``dissolved_o2_concentration_corrected``). The gain is also written to the RSK log.

    The numerical gain calculation lives in the standalone
    :func:`pyrsktools.routines.inairO2calibration` routine; this method is the
    RSK-aware wrapper.

    **In-air reading (S = 0).** When a saturation channel is present it is used: %
    saturation is salinity-independent, so it converts straight to the S = 0
    concentration. Otherwise the concentration channel is un-compensated for the
    firmware salinity/pressure correction (:meth:`.RSK.deriveO2` is used to create a
    concentration channel for the *output* when only saturation exists and salinity is
    available).

    **Window selection.** If ``window_start`` is omitted, the first in-air window is
    auto-detected from salinity (a **salinity channel is required** for this). If
    ``window_start`` is given, 5 samples are taken from each timestamp (no salinity
    needed); with a salinity channel those points are validated to be in air (S = 0)
    and rejected otherwise. With no conductivity/salinity channel the concentration is
    un-compensated assuming the firmware's no-CTD salinity (PSAL = 35), and a warning
    is emitted that the points cannot be confirmed to be in air. In both modes the
    selected samples are spaced at least 2 s apart: closer samples are skipped so that
    loggers sampling faster than 1 Hz do not contribute duplicate ODO readings.

    Args:
        humidity (float | list, optional): relative humidity in %. A scalar broadcasts
            to every window; a list of length > 1 must equal the number of windows.
            Defaults to ``None``, in which case **80 %** is assumed (see Caution).
        patm (float | list, optional): atmospheric pressure in dbar. A scalar broadcasts
            to every window; a list of length > 1 must equal the number of windows.
            Defaults to ``None``, in which case **10.1325 dbar** (1 standard atmosphere)
            is assumed (see Caution).
        window_start (np.datetime64 | list, optional): start timestamp(s) of the in-air
            window(s), in the same time base as the RSK's sample timestamps -- i.e.
            **UTC** ``np.datetime64`` (RBR records timestamps in UTC); a local-time value
            would select the wrong samples. Each given timestamp selects the 5 samples
            after it, spaced at least 2 s apart (closer samples are skipped so that
            fast-sampling loggers do not contribute duplicate ODO readings).
            Defaults to ``None``, in which case a single in-air window is
            auto-detected from salinity (which then requires a salinity channel).
        schedule (str, optional): label of the schedule to operate on. Defaults to
            "default", which selects the schedule with the most non-NaN conductivity
            data, then temperature, and falls back to schedule 1 if neither channel is
            present.

    Caution:
        If ``patm`` and/or ``humidity`` are not provided, the defaults
        ``patm = 10.1325 dbar`` and ``humidity = 80 %`` are used. These are rough
        stand-ins and degrade the calibration: accuracy is dominated by ``patm`` -- a
        ~10 mbar (0.1 dbar) error shifts corrected O2 by ~3 µmol/L -- and humidity has a
        smaller but real effect (~0.25 µmol/L per 5 %). Supply real barometer / reanalysis
        ``patm`` **and** a measured/reanalysis ``humidity`` whenever possible rather than
        relying on the defaults.

    Raises:
        ValueError: if no O2 channel is present; if ``window_start`` is omitted but
            there is no salinity channel; if no valid in-air window is found (or, with
            ``window_start`` + salinity, the points are not in air); if a selected window
            has no usable (finite, non-zero) O2 data, so its gain is non-finite; or if
            ``patm``/``humidity`` list lengths do not match the window count.

    Example (CTD present -- auto-detect the in-air window from salinity):

    >>> rsk.readdata()
    ... rsk.deriveseapressure()
    ... rsk.derivesalinity()                 # salinity must be populated for auto-detection
    ... rsk.inairO2calibration(humidity=80, patm=10.1325)
    ... corrected = rsk.data["dissolved_o2_concentration_corrected"]

    Example (ODO only, no CTD -- no salinity channel): auto-detection is unavailable, so
    pass the in-air window start time(s) explicitly; the O2 is un-compensated assuming
    PSAL = 35.

    >>> import numpy as np
    >>> rsk.readdata()
    ... rsk.inairO2calibration(
    ...     humidity=80,
    ...     patm=10.1325,
    ...     window_start=np.datetime64("2021-10-30T00:59:08"),   # UTC start of an in-air period
    ... )
    ... corrected = rsk.data["dissolved_o2_saturation_corrected"]
    """
    self.dataexistsorerror()
    scheduleId = self._resolve_schedule(schedule)
    data = self.dataArrays[scheduleId - 1]
    if data is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )
    names = data.dtype.names

    # --- O2 channels: saturation (preferred for the gain) and/or concentration ---
    has_sat = DissolvedO2Saturation.longName in names
    has_conc = DissolvedO2Concentration.longName in names
    if not has_sat and not has_conc:
        raise ValueError(
            "inairO2calibration requires a dissolved O2 saturation or concentration channel."
        )

    # Without a saturation channel the gain is computed from the concentration channel,
    # which comp2uncomp leaves in the channel's own units and the routine then treats as
    # µmol/L (Garcia-Gordon solubility). A mg/L or ml/L concentration channel would give a
    # dimensionally wrong gain, so require µmol/L on that path.
    if not has_sat:
        conc_units = next(
            (c.units for c in self.channels if c.longName == DissolvedO2Concentration.longName),
            "",
        )
        if conc_units.strip().lower().replace("µ", "u").replace("μ", "u") != "umol/l":
            raise ValueError(
                f"inairO2calibration from a concentration channel requires µmol/L units "
                f"(got {conc_units!r}); provide a saturation channel, or a concentration "
                f"channel in µmol/L."
            )

    # --- salinity (optional) ---
    # Used to locate in-air windows (auto-detection) and, on the concentration path, to
    # remove the firmware salinity compensation. Absent => no conductivity (ODO without a
    # CTD): window_start is required, the points cannot be verified to be in air, and
    # concentration is un-compensated assuming the firmware's no-CTD salinity (PSAL = 35).
    has_sal = Salinity.longName in names
    salinity = data[Salinity.longName].astype(np.float64) if has_sal else None
    if not has_sal:
        warnings.warn(
            "inairO2calibration: no salinity/conductivity channel - window_start is "
            "required, the selected points cannot be verified to be in air, and (on the "
            f"concentration path) the O2 is un-compensated assuming PSAL = {_utils.NO_CTD_PSAL:g}.",
            UserWarning,
            stacklevel=2,
        )

    # --- optode temperature (shortName-based selection) ---
    optode_long = None
    for c in self.channels:
        if c.shortName in _utils.OPTODE_TEMP_SHORTNAMES and c.longName in names:
            optode_long = c.longName
            break
    if optode_long is None:
        raise ValueError(
            "no optode-temperature channel found (expected a shortName in "
            f"{sorted(_utils.OPTODE_TEMP_SHORTNAMES)})."
        )
    odotemp = data[optode_long].astype(np.float64)
    if not np.isfinite(odotemp).any():
        raise ValueError(f"optode-temperature channel '{optode_long}' is entirely NaN.")

    # --- absolute pressure (Pressure, not sea pressure), optional ---
    # Only used by comp2uncomp's pressure term on the concentration path. If the file
    # has no pressure channel, fall back to P = Patm (in air P ~ Patm anyway), which
    # makes the pressure factor Fcp = 1 (no pressure compensation to remove).
    has_pres = Pressure.longName in names
    abs_pressure = data[Pressure.longName].astype(np.float64) if has_pres else None

    sat = data[DissolvedO2Saturation.longName].astype(np.float64) if has_sat else None
    conc = data[DissolvedO2Concentration.longName].astype(np.float64) if has_conc else None

    # --- time in elapsed seconds ---
    time_s = (data["timestamp"] - data["timestamp"][0]) / np.timedelta64(1, "s")

    # --- window detection ---
    if window_start is None:
        # Auto-detection needs salinity to locate the in-air window and confirm S = 0.
        if salinity is None:
            raise ValueError(
                "inairO2calibration auto-detection requires a salinity channel; "
                "pass window_start to calibrate without one."
            )
        air_mask, water_mask = _utils.salinity_air_water_masks(salinity)
        windows = _utils.find_inair_windows_auto(air_mask, water_mask, time_s)
    else:
        starts = np.atleast_1d(np.asarray(window_start))
        ws_seconds = (starts - data["timestamp"][0]) / np.timedelta64(1, "s")
        # With a salinity channel, validate the user's points are in air (S = 0); without
        # one, trust the timestamps and un-compensate the concentration as PSAL = 35.
        user_air = _utils.salinity_air_water_masks(salinity)[0] if salinity is not None else None
        windows = _utils.find_inair_windows_user(time_s, ws_seconds, air=user_air)
    n_windows = len(windows)
    patm_list = _broadcast_param(patm, 10.1325, n_windows, "patm")
    rh_list = _broadcast_param(humidity, 80.0, n_windows, "humidity")

    # --- per-window gain via the routine ---
    # The salinity-uncompensated (S = 0) concentration the routine needs comes from
    # saturation (salinity-independent) when available, else by un-compensating the
    # concentration channel; see _utils.inair_uncompensated_concentration.
    per_window_gain = []
    per_window_time = []
    for k, idx in enumerate(windows):
        conc_uncomp = _utils.inair_uncompensated_concentration(
            sat[idx] if sat is not None else None,
            conc[idx] if conc is not None else None,
            odotemp[idx],
            abs_pressure[idx] if abs_pressure is not None else patm_list[k],
            salinity[idx] if salinity is not None else None,
            patm_list[k],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # wrapper handles un-compensation
            gain, *_ = routines.inairO2calibration(
                conc_uncomp, odotemp[idx], patm_list[k], rh_list[k]
            )
        per_window_gain.append(gain)
        per_window_time.append(float(np.nanmean(time_s[idx])))

    # A window with no usable (finite, non-zero) O2 yields a non-finite gain; fail loudly
    # rather than silently writing all-NaN/all-inf corrected channels.
    bad = [
        round(per_window_time[i], 1) for i, gv in enumerate(per_window_gain) if not np.isfinite(gv)
    ]
    if bad:
        raise ValueError(
            f"in-air calibration produced a non-finite gain for window(s) near t={bad} s; "
            "those windows have no usable (finite, non-zero) O2 data."
        )

    model = _utils.fit_gain(np.array(per_window_gain), np.array(per_window_time))

    # --- apply the gain to the full series and add the corrected channel(s) ---
    def _add_corrected(values: npt.NDArray, src_long: str, corrected: Channel) -> None:
        # Reuse the source channel's shortName/units; fall back to the corrected
        # channel's own defaults if the source channel is somehow absent.
        src = next((c for c in self.channels if c.longName == src_long), None)
        self.addchannel(
            values,
            corrected.longName,
            units=(src.units if src else corrected.units),
            shortName=(src.shortName if src else corrected.shortName),
            isMeasured=0,
            isDerived=1,
            schedule=scheduleId,
        )

    added = []
    if sat is not None:
        _add_corrected(
            _utils.apply_gain(model, sat, time_s),
            DissolvedO2Saturation.longName,
            DissolvedO2SaturationCorrected,
        )
        added.append(DissolvedO2SaturationCorrected.longName)
    # Correct concentration: use the native channel, or derive one from saturation when
    # a salinity channel is present (deriveO2 needs salinity).
    if conc is None and sat is not None and has_sal:
        self.deriveO2(toDerive="concentration", unit="µmol/l", schedules=schedule)
        data = self.dataArrays[scheduleId - 1]
        if DissolvedO2Concentration.longName in data.dtype.names:
            conc = data[DissolvedO2Concentration.longName].astype(np.float64)
    if conc is not None:
        _add_corrected(
            _utils.apply_gain(model, conc, time_s),
            DissolvedO2Concentration.longName,
            DissolvedO2ConcentrationCorrected,
        )
        added.append(DissolvedO2ConcentrationCorrected.longName)

    if model[0] == "constant":
        gain_msg = f"gain={model[1]:.5f} (constant)"
    else:
        slope, intercept, _, _ = cast(Tuple[float, float, float, float], model[1])
        gain_msg = f"gain(t)={slope:.3e}*t+{intercept:.5f} (linear drift)"
    self.appendlog(
        f"{' / '.join(added)}: in-air ODO calibration over {n_windows} window(s) "
        f"via inairO2calibration; {gain_msg}."
    )


def _broadcast_param(value: Any, default: float, n_windows: int, name: str) -> List[float]:
    """Resolve a patm/humidity argument to a length-n_windows list.

    None -> default broadcast; scalar (len 1) -> broadcast; a list of length > 1
    must equal n_windows, else ValueError.
    """
    if value is None:
        return [default] * n_windows
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        return [float(arr[0])] * n_windows
    if arr.size != n_windows:
        raise ValueError(
            f"{name} has {arr.size} values but {n_windows} in-air window(s) were used; "
            f"pass a scalar (broadcast) or exactly {n_windows} values."
        )
    return [float(v) for v in arr]
