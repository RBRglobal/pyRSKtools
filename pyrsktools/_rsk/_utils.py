#!/usr/bin/env python3
# Standard/external imports
from __future__ import annotations
from typing import *
import sys
import warnings
import numpy as np
import numpy.typing as npt
from numpy.lib import recfunctions as rfn


# Module imports
from pyrsktools.datatypes import *
from pyrsktools.channels import SeaPressure, Salinity
from pyrsktools.utils import semver2int

if TYPE_CHECKING:
    from pyrsktools import RSK


def printwarning(message: str) -> None:
    """Static method to print a warning message to stderr.

    Args:
        message (str): message to rpint
    """
    print(message, file=sys.stderr)


def dataexistsorerror(self: RSK, processedData: bool = False) -> None:
    """Raise a ValueError if the RSK instance has no readable data.

    Args:
        processedData (bool, optional): when True, check ``self.processedData`` instead of
            the per-schedule data arrays. Defaults to False.
    """
    if processedData:
        if self.processedData.size <= 0:
            raise ValueError(
                "RSK instance does not contain any processed data, use RSK.readprocesseddata()."
            )
    else:
        if self.data.size <= 0:
            raise ValueError("RSK instance does not contain any data, use RSK.readdata().")


def getprofilesorerror(
    self: RSK, profiles: Union[int, Collection[int]] = []
) -> List[Tuple[RegionCast, RegionCast, RegionProfile]]:
    """Get profile regions.

    Args:
        profiles (Union[int, Collection[int]], optional): the profile number(s) to select, counted from 0. Defaults to [] (all profiles).

    Returns:
        List[Tuple[RegionCast, RegionCast, RegionProfile]]: tuple of (RegionCast,  RegionCast, RegionProfile)

    Get relevant profile regions (e.g., those from RSK.regions), returning a list of tuples. Each tuple
    contains the regions relating to each profile. Tries to get all profiles if profiles is []. If no
    profiles could be found, returns an error.
    """
    profileRegions: List[Tuple[RegionCast, RegionCast, RegionProfile]] = []
    downRegion: RegionCast = None
    upRegion: RegionCast = None
    profileRegion: RegionProfile = None
    profileIndex = 0

    # Turn profiles into a set (potentially empty) for consistency
    profiles = set(profiles) if hasattr(profiles, "__iter__") else {profiles}  # type: ignore
    # We assume RSK.regions is always a sorted immutable tuple.
    # From `Region`, we know sorting will always result in
    # each RegionProfile coming after both of its related RegionCasts
    # (because they have a larger tstamp2). The order will be:
    # (RegionCast, RegionCast, RegionProfile)
    for region in self.regions:
        if isinstance(region, RegionCast):
            if region.isdowncast():
                downRegion = region
            elif region.isupcast():
                upRegion = region
        elif isinstance(region, RegionProfile):
            # if not downRegion or not upRegion: # here requires both upcast and downcast in one profile
            if not downRegion and not upRegion:  # this allows one cast exist under one profile
                raise ValueError("Failed to get profiles due to missing cast region(s)")
            if profileRegion:
                raise ValueError("Failed to get profiles due to extraneous profile region")

            # If not profiles, the user didn't pass any profile indices, so we default to getting all.
            # If they passed in profile indices and our current index is in there, get it.
            if not profiles or profileIndex in profiles:
                profileRegion = region
                # allow single cast appended
                if downRegion and upRegion:
                    # append the cast in the order of time
                    (
                        profileRegions.append((downRegion, upRegion, profileRegion))
                        if downRegion.tstamp2 < upRegion.tstamp2
                        else profileRegions.append((upRegion, downRegion, profileRegion))
                    )
                else:
                    profileRegions.append(
                        (downRegion, upRegion, profileRegion)
                    )  # either downRegion or upRegion is None

            downRegion, upRegion, profileRegion = None, None, None
            profileIndex += 1

    if not profileRegions:
        raise ValueError("No profile regions found or none that matched the given indices")

    return profileRegions


def channelexists(
    self: RSK, channel: Union[str, Channel], processedData: bool = False, scheduleId: int = 1
) -> bool:
    """Check whether the given channel is present in a schedule's data.

    Args:
        channel (Union[str, Channel]): channel longName or :class:`Channel` instance to look up.
        processedData (bool, optional): when True, search ``self.processedData`` instead of
            the schedule's data array. Defaults to False.
        scheduleId (int, optional): 1-based schedule index whose data to search. Defaults to 1.

    Returns:
        bool: True if the channel exists in the selected dataset, False otherwise.
    """
    # Determine which data to use based on scheduleId
    data_target = self.dataArrays[scheduleId - 1]
    if data_target is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    # Get the column names from the selected data
    channelNames = data_target.dtype.names if not processedData else self.processedData.dtype.names

    if isinstance(channel, Channel):
        return channel.longName in channelNames
    else:
        return channel in channelNames


def channelallnan(
    self: RSK,
    channel: Union[str, Channel],
) -> bool:
    """check if all values in the channel are NaN.

    Args:
        channel (Union[str, Channel]): channel name or Channel instance

    Returns:
        bool: True if all values in the channel are NaN, False otherwise

    """
    # Determine the channel name
    channel_name = channel.longName if isinstance(channel, Channel) else channel

    # Iterate through all schedules
    for i in range(1, self.scheduleNumber + 1):
        # Access the data for the current schedule
        data_array = self.dataArrays[i - 1]

        if data_array is None:
            raise ValueError(
                f"Requested schedule data does not exist{self._schedule_qualifier(i)}."
            )

        # Check if the channel exists in the data
        if channel_name not in data_array.dtype.names:
            continue  # Skip schedules where the channel doesn't exist

        # Check if any value in the channel is non-NaN
        if not np.isnan(data_array[channel_name]).all():
            return False  # Return early if any non-NaN value is found

    # If all schedules have NaN values, return True
    return True


def requireseapressure(self: RSK) -> None:
    """Ensure Sea Pressure is available before a dependent derivation.

    Sea Pressure is trivially derivable from Pressure, so an *absent* channel is
    auto-derived (with a warning, because :meth:`RSK.deriveseapressure` assumes a
    default atmospheric pressure unless ``patm`` is given). A channel that
    *exists but is entirely NaN* is treated as a data problem and raises, so we
    never silently overwrite it.
    """
    if not self.channelexists(SeaPressure):
        warnings.warn(
            "Sea Pressure channel not found; deriving it automatically via "
            "deriveseapressure() using the default atmospheric pressure. Call "
            "rsk.deriveseapressure(patm=...) first to control the atmospheric pressure.",
            stacklevel=2,
        )
        self.deriveseapressure()
    elif self.channelallnan(SeaPressure):
        raise ValueError(
            "Sea Pressure channel exists but is entirely NaN. Run "
            "rsk.deriveseapressure() to populate it (optionally with patm=...), "
            "or verify the file contains valid pressure data."
        )


def requiresalinity(self: RSK) -> None:
    """Ensure Salinity is present and populated before a dependent derivation.

    Salinity is a higher-order quantity (it needs Conductivity, Temperature and
    Sea Pressure), so it is never auto-derived here: an absent *or* entirely-NaN
    Salinity channel raises with an instruction to derive it explicitly.
    """
    if not self.channelexists(Salinity) or self.channelallnan(Salinity):
        raise ValueError(
            "Salinity channel is missing or entirely NaN. Run rsk.derivesalinity() "
            "first (it requires Conductivity and Temperature), or verify the data."
        )


def channelsexistorerror(
    self: RSK,
    channels: Union[Union[str, Channel], Collection[Union[str, Channel]]],
    processedData: bool = False,
) -> None:
    """Raise a ValueError if any of the given channels is missing from the data.

    Args:
        channels (Union[str, Channel, Collection[Union[str, Channel]]]): one channel
            (by longName or :class:`Channel` instance) or a collection of channels to require.
        processedData (bool, optional): when True, check ``self.processedData`` instead of
            the schedule's data array. Defaults to False.
    """
    if isinstance(channels, str) or isinstance(channels, Channel):
        channels = [channels]

    for channel in channels:
        if not self.channelexists(channel, processedData):
            channelName = channel.longName if isinstance(channel, Channel) else channel
            raise ValueError(f'Data does not contain required channel: "{channelName}"')


def appendchannel(
    self: RSK,
    channel: Channel,
    data: npt.NDArray,
    isMeasured: int,
    isDerived: int,
    scheduleId: int = 1,
) -> None:
    """Given an instance of :class:`Channel` and data to be populated as a column in
    :param:`RSK.data`, this method will take the channel instance, assign it
    an appropriate channelID, append the channel to :param:`RSK.channels`,
    then either overwrite or append the data associated with that channel to :param:`RSK.data`.

    Args:
        channel (Channel): channel instance to append, see :param:`pyrsktools.channels`.
        data (npt.NDArray): the data related to the channel to add.
        isMeasured (int): 1 if the channel comes from an instrument measurement, 0 otherwise.
            Stored on the new channel's metadata.
        isDerived (int): 1 if the channel is derived from other channels (e.g. salinity),
            0 otherwise. Stored on the new channel's metadata.
        scheduleId (int, optional): 1-based schedule index whose dataArray receives the new column.
            Defaults to 1.
    """

    # Get the target structured array
    data_array = self.dataArrays[scheduleId - 1]
    if data_array is None:
        raise ValueError(
            f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
        )

    if self.channelexists(
        channel.longName, scheduleId=scheduleId
    ):  # Overwrite values if they exist
        data_array[channel.longName] = data
    else:  # Otherwise, append the new field
        updated_data = rfn.append_fields(
            data_array, channel.longName, data, "float64", fill_value=np.nan, usemask=False
        )
        self.dataArrays[scheduleId - 1] = updated_data
        if not any(ch.longName == channel.longName for ch in self.channels):
            self.channels.append(
                channel.withnewparams(
                    channelID=max(self.channels, key=lambda ch: ch.channelID).channelID + 1,
                    isMeasured=isMeasured,
                    isDerived=isDerived,
                )
            )


def appendnanchannel(self: RSK, channel: Channel, scheduleList: List[int]) -> None:
    """Append a channel to the data attribute of the RSK object, filling it with NaN values.

    Args:
        channel (Channel): the channel to append.
        scheduleList (List[int]): the list of schedules to append the channel to.

    Used when channel data is not calculated in one or more schedules, this method will append the channel with NaN values to align the channel data shape across all schedules.
    """
    for i in range(1, self.scheduleNumber + 1):
        if i not in scheduleList:
            # Access the data for the current schedule
            data_array = self.dataArrays[i - 1]

            if data_array is None:
                raise ValueError(
                    f"Requested schedule data does not exist{self._schedule_qualifier(i)}."
                )

            # Append the channel if it does not already exist
            if channel.longName not in data_array.dtype.names:
                updated_data = rfn.append_fields(
                    data_array,
                    channel.longName,
                    np.full(data_array.size, np.nan),
                    "float64",
                    fill_value=np.nan,
                    usemask=False,
                )
                self.dataArrays[i - 1] = updated_data


def getchannelnamesandunits(
    self: RSK,
    channels: Union[str, Collection[str]],
    exclude: Optional[Set[str]] = None,
    processedData: bool = False,
) -> Tuple[List[str], List[str]]:
    """Get channel names and units based on the given channels and exclude list.

    Args:
        channels (Union[str, Collection[str]]): the channel(s) to get names and units for.
        exclude (Optional[Set[str]], optional): the channel(s) to exclude. Defaults to None.
        processedData (bool, optional): whether to use processed data. Defaults to False.

    Returns:
        Tuple[List[str], List[str]]: a tuple containing the channel names and units.
    """
    if exclude and not isinstance(exclude, set):
        raise ValueError("Argument 'exclude' must be of type set")

    if channels and isinstance(channels, str):  # Channels is not an empty list and is a string
        channelNames = [channels]  # Single element list with channel
    elif channels:  # Channels is not empty (and not a string), assume an list and use it
        channelNames = list(channels)  # One or more element list with channel(s)
    else:  # Else, likely an empty list []
        # Use all channels in the data (minus timestamp), unless the respective data field
        # is empty, then default back to RSK.channels field.
        if processedData:
            if self.processedData.size > 0:
                channelNames = list(self.processedData.dtype.names[1:])
            else:
                channelNames = [c.longName for c in self.channels]
        else:
            if self.data.size > 0:
                channelNames = list(self.data.dtype.names[1:])
            else:
                channelNames = [c.longName for c in self.channels]

    # If channel exclusions specified, filter them out
    v300_exclude = ["id", "datasetId", "scheduleId", "sampleIndex"]
    channelNames = [name for name in channelNames if name not in v300_exclude]
    if exclude:
        channelNames = [name for name in channelNames if name not in exclude]

    # Get channel units relating to names above
    # We could do: [c.units for c in self.channels if c.longName.startswith(channelNames)]
    # but we should iterate over channelNames not self.channels first to ensure we
    # place units in the same order of channelNames (rather than self.channels)
    channelUnits = []
    for name in channelNames:
        channelFound = False
        for c in self.channels:
            if name == c.longName:
                channelUnits.append(c.units)
                channelFound = True
        if not channelFound:
            raise RuntimeError(f"Failed to find channel units for: {name}.")

    return channelNames, channelUnits


def getdbnamesfromlongnames(self: RSK, longNames: Union[str, List[str]]) -> List[str]:
    """Iterates through :obj:`RSK.channels` and tries to find
    channel(s) with matching longName(s). If found, returns
    the database name(s) of the channel(s). If not found, returns
    the given longName(s) back to the caller.

    Args:
        longNames (Union[str, List[str]]): the longName(s) used to determine the channel(s) to
            get the DB name(s) from

    Returns:
        List[str]: a list of channel name(s), where each channel is either the DB name if found,
            or the original longName if not found.
    """
    # Set the default names-to-be-returned as the given longName(s)
    dbNames = [longNames] if isinstance(longNames, str) else list(longNames)

    for i in range(len(dbNames)):
        for channel in self.channels:
            if channel.longName == dbNames[i]:
                dbNames[i] = channel._dbName

    return dbNames


def _resolve_schedules(
    self: RSK,
    schedules: Union[str, Collection[str]] = "all",
) -> List[int]:
    """Resolve schedule labels/keywords to a list of integer schedule IDs.

    Args:
        schedules: "all" (every schedule), "default" (auto-detected),
                   a single label string, or a list of label strings.

    Returns:
        List of integer schedule IDs (1-based).
    """
    if isinstance(schedules, str):
        if schedules == "all":
            return list(range(1, self.scheduleNumber + 1))
        elif schedules == "default":
            return [_resolve_default_schedule(self)]
        else:
            return [_label_to_id(self, schedules)]
    else:
        return [_label_to_id(self, label) for label in schedules]


def _resolve_schedule(
    self: RSK,
    schedule: Union[str, int] = "default",
) -> int:
    """Resolve a single schedule label/keyword to an integer schedule ID.

    Accepts an int (returned as-is), or a string label/keyword.
    """
    if isinstance(schedule, int):
        return schedule
    if schedule == "default":
        return _resolve_default_schedule(self)
    elif schedule == "all":
        raise ValueError(
            "This function operates on one schedule at a time. "
            "Use a specific schedule label or 'default'."
        )
    else:
        return _label_to_id(self, schedule)


def _label_to_id(self: RSK, label: str) -> int:
    """Map a schedule label to its integer schedule ID.

    For backward compat: if label is a digit string, treat as ID directly.
    """
    try:
        schedule_id = int(label)
        if 1 <= schedule_id <= self.scheduleNumber:
            return schedule_id
    except ValueError:
        pass

    for i, sched in enumerate(self.schedules):
        if sched.label == label:
            return i + 1
    raise ValueError(
        f"Schedule label '{label}' not found. "
        f"Use RSK.schedules to check available schedule labels."
    )


def _resolve_default_schedule(self: RSK) -> int:
    """Find the 'default' schedule for post-processing.

    Logic: schedule with most non-NaN data points in Conductivity,
    then Temperature. If neither present, raise error.
    For single-schedule RSK, return 1.
    """
    if self.scheduleNumber == 1:
        return 1

    from pyrsktools.channels import Conductivity, Temperature

    for target_channel in [Conductivity.longName, Temperature.longName]:
        best_schedule = None
        best_count = -1
        for i, data in enumerate(self.dataArrays):
            if target_channel in data.dtype.names:
                count = int(np.count_nonzero(~np.isnan(data[target_channel])))
                if count > best_count:
                    best_count = count
                    best_schedule = i + 1
        if best_schedule is not None:
            return best_schedule

    # No Conductivity or Temperature found in any schedule — fall back to schedule 1
    printwarning(
        "No schedule contains Conductivity or Temperature data. "
        "Falling back to schedule 1. Use RSK.schedules to check available "
        "schedule labels and specify one explicitly."
    )
    return 1


def _resolve_default_schedule_pressure(self: RSK) -> int:
    """Find the default schedule for profile detection.

    Logic: schedule with most non-NaN data points in Pressure,
    then SeaPressure. If neither present, fall back to schedule 1.
    For single-schedule RSK, return 1.
    """
    if self.scheduleNumber == 1:
        return 1

    from pyrsktools.channels import Pressure, SeaPressure

    for target_channel in [Pressure.longName, SeaPressure.longName]:
        best_schedule = None
        best_count = -1
        for i, data in enumerate(self.dataArrays):
            if target_channel in data.dtype.names:
                count = int(np.count_nonzero(~np.isnan(data[target_channel])))
                if count > best_count:
                    best_count = count
                    best_schedule = i + 1
        if best_schedule is not None:
            return best_schedule

    return 1


def _resolve_default_schedule_ct(self: RSK) -> int:
    """Find the default schedule that contains both Conductivity and Temperature.

    Used by calculateCTlag which requires both channels present in the same schedule.
    For single-schedule RSK, return 1.
    """
    if self.scheduleNumber == 1:
        return 1

    from pyrsktools.channels import Conductivity, Temperature

    best_schedule = None
    best_count = -1
    for i, data in enumerate(self.dataArrays):
        has_cond = Conductivity.longName in data.dtype.names
        has_temp = Temperature.longName in data.dtype.names
        if has_cond and has_temp:
            cond_count = int(np.count_nonzero(~np.isnan(data[Conductivity.longName])))
            temp_count = int(np.count_nonzero(~np.isnan(data[Temperature.longName])))
            count = min(cond_count, temp_count)
            if count > best_count:
                best_count = count
                best_schedule = i + 1

    if best_schedule is not None:
        return best_schedule

    raise ValueError(
        "Cannot determine default schedule for CT lag: no schedule contains "
        "both Conductivity and Temperature data. "
        "Use RSK.schedules to check available schedule labels."
    )


def _schedule_label(self: RSK, scheduleId: int) -> str:
    """Return the user-facing label for a schedule, or "" when none applies.

    The numeric ``scheduleId`` is internal-only and must never appear in
    user-facing output. This returns the schedule's ``.label`` only when the
    file is multi-schedule (``self.scheduleNumber > 1``) and that label is
    truthy; otherwise it returns an empty string so callers can omit the
    schedule qualifier entirely. It never falls back to the numeric id.

    Args:
        scheduleId (int): 1-based internal schedule index.

    Returns:
        str: the schedule label, or "" when the qualifier should be omitted.
    """
    if self.scheduleNumber <= 1:
        return ""
    idx = scheduleId - 1
    if not (0 <= idx < len(self.schedules)):
        return ""
    schedule = self.schedules[idx]
    label = getattr(schedule, "label", None) if schedule is not None else None
    return label or ""


def _schedule_qualifier(self: RSK, scheduleId: int, prep: str = "for") -> str:
    """Build a schedule qualifier phrase for embedding in user-facing messages.

    Returns ``f" {prep} schedule {label}"`` (note the leading space) when the
    schedule has a user-facing label and the file is multi-schedule, otherwise
    returns "" so the surrounding message reads naturally without any qualifier.

    Args:
        scheduleId (int): 1-based internal schedule index.
        prep (str, optional): preposition linking the message to the schedule,
            e.g. "for" or "in". Defaults to "for".

    Returns:
        str: " {prep} schedule {label}" or "".
    """
    label = _schedule_label(self, scheduleId)
    return f" {prep} schedule {label}" if label else ""


def getrefdataset(
    self: RSK,
    channels: Union[str, List[str]],
    schedules: Union[int, List[int]] = -1,
    combined: bool = False,
) -> np.ndarray:
    """
    Generate a reference dataset by concatenating specified channels from multiple schedules.

    Parameters:
        self: RSK instance containing dataArrays.
        channels (Union[str, List[str]]): Channels to include, either as a single string or a list of strings.
        schedules (Union[int, List[int]]): List of integer schedule IDs (1-based).
            Default to -1, which includes all available schedules.
        combined (bool, optional): if this function is used to generate a combined dataset. Default to False.

    Returns:
        np.ndarray: Concatenated structured array with 'timestamp', 'scheduleId', and specified channels.
    """
    # Ensure channels is a list
    if isinstance(channels, str):
        channels = [channels]

    # Add mandatory columns
    columns_to_keep = ["timestamp", "scheduleId"] + channels

    concatenated_data = []

    # Default to look across all schedules
    if schedules == -1:
        schedules = list(range(1, self.scheduleNumber + 1))

    if isinstance(schedules, int):
        schedules = [schedules]

    for idx in schedules:
        # Retrieve the dataset from the dataArrays list
        dataset = self.dataArrays[idx - 1]

        # Ensure the dataset has the required columns
        available_columns = [col for col in columns_to_keep if col in dataset.dtype.names]

        # Skip if no relevant columns are present
        if not available_columns:
            continue

        if combined is False:
            # Keep rows where ANY specified channel is non-NaN. The reference is
            # forward-filled per channel in filldataset, so cross-schedule inputs
            # resolve even when no single row has all channels populated (e.g. a
            # CTD schedule with temperature but no O2, plus an ODO schedule with
            # O2 but no temperature). Mirrors MATLAB getrefdataset's
            # ~all(isnan(values), 2). An AND mask here would drop every row when
            # the requested channels are split across schedules.
            mask = np.zeros(len(dataset), dtype=bool)
            for col in channels:
                if col in dataset.dtype.names:
                    mask |= ~np.isnan(dataset[col])

            # Filter the dataset with the mask
            filtered_data = dataset[mask][available_columns]
            concatenated_data.append(filtered_data)
        else:
            filtered_data = dataset[available_columns]
            concatenated_data.append(filtered_data)

    # Concatenate all filtered datasets
    if concatenated_data:
        result = np.concatenate(concatenated_data)
    else:
        result = np.array([], dtype=[(col, dataset.dtype[col]) for col in columns_to_keep])

    # Sort the result by the 'timestamp' column
    if result.size > 0:
        result = result[np.argsort(result["timestamp"])]

    return result  # type: ignore


def filldataset(
    self: RSK, scheduleList: List[int], channels: Union[str, List[str]], dataref: np.ndarray
) -> List[np.ndarray]:
    """
    For each schedule in the scheduleList, create a filtered dataset with input channels and timestamp,
    then fill NaN values by matching the row to the row in dataref with the nearest (<=) timestamp.

    Parameters:
        self: RSK instance containing dataArrays.
        scheduleList (List[int]): List of schedules (e.g., [1, 2, 5]).
        channels (Union[str, List[str]]): List of channels to include (e.g., ['conductivity', 'temperature']).
        dataref (np.ndarray): The reference dataset with the `timestamp` and values to fill NaNs.

    Returns:
        List[np.ndarray]: A list of datasets with NaNs filled.
    """

    if isinstance(channels, str):
        channels = [channels]

    # Forward-fill the (timestamp-sorted) reference per channel so each channel
    # carries its last non-NaN value across rows. Without this, the nearest-row
    # lookup below could return NaN when the requested channels come from
    # different schedules (e.g. temperature from a CTD schedule, O2 from an ODO
    # schedule). Mirrors MATLAB filldataset's fillmissing(dataref, 'previous').
    if dataref.size > 0:
        dataref = dataref.copy()
        for col in channels:
            if col in dataref.dtype.names:
                v = dataref[col]
                valid = ~np.isnan(v)
                if valid.any():
                    idx = np.where(valid, np.arange(v.size), 0)
                    np.maximum.accumulate(idx, out=idx)
                    dataref[col] = v[idx]

    filled_datasets = []

    for schedule in scheduleList:
        dataset = self.dataArrays[schedule - 1]

        available_columns = ["timestamp"] + channels
        available_columns = [col for col in available_columns if col in dataset.dtype.names]

        filtered_data = dataset[available_columns].copy()

        # Vectorized NaN-filling: for each channel, find NaN positions and fill
        # from the reference dataset using nearest-timestamp lookup
        for col in channels:
            if col not in filtered_data.dtype.names:
                continue
            nan_mask = np.isnan(filtered_data[col])
            if not np.any(nan_mask):
                continue
            nan_timestamps = filtered_data["timestamp"][nan_mask]
            ref_indices = np.searchsorted(dataref["timestamp"], nan_timestamps, side="right") - 1
            valid = ref_indices >= 0
            fill_indices = np.where(nan_mask)[0][valid]
            filtered_data[col][fill_indices] = dataref[col][ref_indices[valid]]

        filled_datasets.append(filtered_data)

    return filled_datasets


def getcombineddataset(
    self: RSK, channelList: List[str], scheduleList: List[Union[int, tuple[int, ...]]]
) -> np.ndarray:
    """
    Generate a combined dataset by concatenating specified channels from multiple schedules,
    where channels and schedules are specified as separate lists. If a scheduleId is not in
    the corresponding schedule's list, set that channel's value to NaN. If the schedule_id is -1,
    no masking will be done for that channel.

    Parameters:
        self: RSK instance containing dataArrays.
        channelList (List[str]): Channels to include as a list of strings.
        scheduleList (List[Union[int, tuple[int, ...]]]): Corresponding schedule IDs (1-based).
            Integers specify individual schedules, while tuples specify multiple schedules. -1 means no masking.

    Returns:
        np.ndarray: Concatenated structured array with 'timestamp', 'scheduleId', and specified channels.
    """
    # Add mandatory columns to channelList
    data = self.getrefdataset(channels=channelList, combined=True)
    has_scheduleId = isinstance(data, np.ndarray) and "scheduleId" in data.dtype.names

    # Iterate over each channel in channelList and corresponding schedule in scheduleList
    for idx, channel in enumerate(channelList):
        schedule_ids = scheduleList[idx]

        # Handle case where schedule_ids is -1 (no masking)
        if schedule_ids == -1 or not has_scheduleId:
            continue  # Skip masking for this channel

        # Normalise schedule_ids to a list if it's a tuple or integer
        if isinstance(schedule_ids, int):
            schedule_ids = [schedule_ids]  # type: ignore
        elif isinstance(schedule_ids, tuple):
            schedule_ids = list(schedule_ids)  # type: ignore

        # Validate schedule_ids against self.scheduleNumber
        for schedule_id in schedule_ids:  # type: ignore
            if schedule_id > self.scheduleNumber:
                raise ValueError(
                    "Requested schedule does not exist. "
                    "Use RSK.schedules to check available schedule labels."
                )

        # Mask where scheduleId is not in the corresponding schedule_ids list
        mask = ~np.isin(data["scheduleId"], schedule_ids)

        # Set values of the current channel to NaN where the mask is True
        data[channel][mask] = np.nan

    return data  # type: ignore


def sortdataid(self: RSK) -> None:
    """Sort data points' id and sampleIndex after some operations that could add or remove data points."""
    cumulative_id = 0
    if semver2int(self.dbInfo.version) >= semver2int("3.0.0"):
        for schedule in range(1, self.scheduleNumber + 1):
            data = self.dataArrays[schedule - 1]

            if data is not None:
                num_rows = data.shape[0]

                # Update sampleIndex sequentially from 1 to num_rows
                data["sampleIndex"] = np.arange(1, num_rows + 1)

                # Update id
                data["id"] = np.arange(1, num_rows + 1) + (cumulative_id if schedule > 1 else 0)

                # Update cumulative_id for next schedule
                cumulative_id += num_rows

                self.dataArrays[schedule - 1] = data


# ---------------------------------------------------------------------------
# In-air ODO calibration helpers (RSKTOOLS-475). Pure numpy; consumed by the
# RSK.inairO2calibration post-processor. Not RSK methods — called as
# _utils.<fn>(...). See docs/superpowers/specs/2026-06-15-inairoxygencalibration-routine-design.md
# ---------------------------------------------------------------------------

# Optode-temperature channel shortNames (the foil thermistor, not the CTD).
OPTODE_TEMP_SHORTNAMES = frozenset(
    {
        "temp01",
        "temp15",
        "temp16",
        "temp17",
        "temp24",
        "temp25",
        "temp37",
        "temp50",
        "temp51",
        "temp56",
        "temp57",
        "temp58",
        "temp002",
        "temp003",
        "temp004",
    }
)

# Window-detection thresholds (PSU) and counts.
S_AIR = 1.0  # in-air: salinity < S_AIR (NaN, i.e. ~0 conductivity, also counts as air)
S_WATER = 25.0  # in-water: salinity > S_WATER
EQUILIBRATION_S = 60.0
MIN_POINTS = 5
MAX_AUTO_POINTS = 10
# Minimum spacing between kept in-air points. On a logger sampling faster than
# 1 / MIN_SAMPLE_GAP_S Hz the ODO reading repeats, so points closer than this are
# duplicates that would bias the gain; the window is subsampled to >= this gap
# (spec RSKTOOLS-475 §4.2).
MIN_SAMPLE_GAP_S = 2.0
R2_THRESHOLD = 0.9
# Salinity the RBR ODO firmware assumes when no CTD is present; used to un-compensate
# a concentration file that has no conductivity/salinity channel.
NO_CTD_PSAL = 35.0

# The routine's Garcia-Gordon solubility, used to convert salinity-independent
# saturation to the S = 0 concentration the routine expects.
from pyrsktools.routines.inairO2calibration import _saturation_solubility


def salinity_air_water_masks(salinity: npt.NDArray) -> Tuple[npt.NDArray, npt.NDArray]:
    """In-air / in-water boolean masks from salinity.

    In air the conductivity is ~0, so TEOS-10 salinity is NaN (undefined) rather than
    a small number; NaN counts as in-air (S = 0).
    """
    S = np.asarray(salinity, dtype=float)
    air: npt.NDArray = np.isnan(S) | (S < S_AIR)
    water: npt.NDArray = S > S_WATER
    return air, water


def inair_uncompensated_concentration(
    saturation: Optional[npt.NDArray],
    concentration: Optional[npt.NDArray],
    optode_temperature: npt.NDArray,
    abs_pressure: npt.NDArray,
    salinity: Optional[npt.NDArray],
    patm: float,
) -> npt.NDArray:
    """Salinity-uncompensated (S = 0) O2 concentration for a set of in-air points.

    Prefers the saturation channel: saturation is ~salinity-independent (the
    solubility cancels), so ``(saturation/100) * solubility(Topt, 0)`` is already
    the S = 0 concentration. Otherwise un-compensates the firmware-compensated
    concentration channel via :func:`comp2uncomp`, removing the salinity the firmware
    applied: the measured salinity when a salinity channel exists (NaN -> 0 in air),
    or ``NO_CTD_PSAL`` (35) when there is no conductivity channel (the firmware's
    no-CTD assumption).
    """
    if saturation is not None:
        sat = np.asarray(saturation, dtype=float)
        topt = np.asarray(optode_temperature, dtype=float)
        out: npt.NDArray = sat / 100.0 * _saturation_solubility(topt, 0.0)
        return out
    if concentration is not None:
        if salinity is not None:
            S: Any = np.nan_to_num(np.asarray(salinity, dtype=float), nan=0.0)
        else:
            S = NO_CTD_PSAL
        return comp2uncomp(S, optode_temperature, abs_pressure, concentration, patm)
    raise ValueError("inair calibration requires an O2 saturation or concentration channel.")


def comp2uncomp(
    salinity: npt.NDArray,
    optode_temperature: npt.NDArray,
    abs_pressure: npt.NDArray,
    o2comp: npt.NDArray,
    patm: float,
) -> npt.NDArray:
    """Remove the RBR firmware salinity + pressure compensation from O2 concentration.

    Port of ``O2_comp2uncomp.m``. Returns the uncompensated concentration (S = 0,
    P = Patm). ``abs_pressure`` is absolute pressure (dbar); ``patm`` is atmospheric
    pressure (dbar).
    """
    S = np.asarray(salinity, dtype=float)
    topt = np.asarray(optode_temperature, dtype=float)
    P = np.asarray(abs_pressure, dtype=float)
    o2 = np.asarray(o2comp, dtype=float)

    Fcp = 1.0 + 3.2e-5 * (P - patm)
    Ts = np.log((298.15 - topt) / (273.15 + topt))
    Fcs = np.exp(
        S * (-6.24097e-3 - 6.93498e-3 * Ts - 6.90358e-3 * Ts**2 - 4.29155e-3 * Ts**3)
        - 3.1168e-7 * S**2
    )
    result: npt.NDArray = o2 / Fcp / Fcs
    return result


def _contiguous_air_runs(air: npt.NDArray) -> List[npt.NDArray]:
    """Return index arrays for each maximal contiguous True run in ``air``."""
    runs: List[npt.NDArray] = []
    idx = np.where(air)[0]
    if idx.size == 0:
        return runs
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for chunk in np.split(idx, splits):
        runs.append(chunk)
    return runs


def _decimate_min_gap(idx: npt.NDArray, time_s: npt.NDArray) -> npt.NDArray:
    """Subsample time-sorted ``idx`` so consecutive kept samples are >= MIN_SAMPLE_GAP_S
    apart (greedy from the earliest). Drops the near-duplicate readings a faster-than-
    0.5 Hz logger produces, which would otherwise dominate the in-air gain (RSKTOOLS-475
    §4.2)."""
    idx = np.asarray(idx)
    if idx.size == 0:
        return idx
    t = time_s[idx]
    kept = [0]
    last = float(t[0])
    for j in range(1, idx.size):
        if t[j] - last >= MIN_SAMPLE_GAP_S:
            kept.append(j)
            last = float(t[j])
    result: npt.NDArray = idx[np.asarray(kept, dtype=int)]
    return result


def _select_auto(run: npt.NDArray, time_s: npt.NDArray) -> npt.NDArray:
    """Drop the first EQUILIBRATION_S of a run, subsample to >= MIN_SAMPLE_GAP_S
    spacing, then keep the last MAX_AUTO_POINTS (closest to the water entry).

    The equilibration lead-in is mandatory: a run with less than EQUILIBRATION_S of
    in-air data yields no equilibrated points and is rejected upstream (the caller
    raises when the selection has fewer than MIN_POINTS). The min-gap subsample drops
    the near-duplicate readings a fast logger produces (RSKTOOLS-475 §4.2).
    """
    t = time_s[run]
    equilibrated = run[(t - t[0]) >= EQUILIBRATION_S]
    spaced = _decimate_min_gap(equilibrated, time_s)
    selected: npt.NDArray = spaced[-MAX_AUTO_POINTS:]
    return selected


def find_inair_windows_auto(
    air: npt.NDArray, water: npt.NDArray, time_s: npt.NDArray
) -> List[npt.NDArray]:
    """Auto-detect a single in-air window: the contiguous in-air run immediately
    before the first water entry, 60 s lead-in dropped, the up-to-10 points closest
    to the water entry kept. Falls back to the first valid air run if there is no
    usable run before a water entry. Raises ``ValueError`` if no window yields
    >= MIN_POINTS.

    ``air`` and ``water`` are boolean masks (same length as ``time_s``); build them
    with :func:`salinity_air_water_masks`.
    """
    air = np.asarray(air, dtype=bool)
    water = np.asarray(water, dtype=bool)
    time_s = np.asarray(time_s, dtype=float)

    water_idx = np.where(water)[0]
    if water_idx.size:
        entry = int(water_idx[0])
        if entry - 1 >= 0 and air[entry - 1]:
            run_end = entry - 1
            run_start = run_end
            while run_start - 1 >= 0 and air[run_start - 1]:
                run_start -= 1
            run = np.arange(run_start, run_end + 1)
            sel = _select_auto(run, time_s)
            if sel.size >= MIN_POINTS:
                return [sel]
            raise ValueError(
                f"in-air window before first water entry has only {sel.size} points "
                f"after the {EQUILIBRATION_S:.0f} s equilibration drop; need >= {MIN_POINTS}."
            )

    # Fallback: first contiguous air run anywhere with enough points.
    for run in _contiguous_air_runs(air):
        sel = _select_auto(run, time_s)
        if sel.size >= MIN_POINTS:
            return [sel]
    raise ValueError(
        "no in-air window with >= "
        f"{MIN_POINTS} points (S < {S_AIR}) after the equilibration drop was found; "
        "pass window_start explicitly."
    )


def find_inair_windows_user(
    time_s: npt.NDArray,
    window_starts: npt.NDArray,
    air: Optional[npt.NDArray] = None,
) -> List[npt.NDArray]:
    """Take ``MIN_POINTS`` samples starting at each user-supplied window start time.

    The caller is responsible for pointing ``window_starts`` at already-equilibrated
    in-air periods, so no salinity channel is required to locate the window. When an
    ``air`` mask is supplied (i.e. a salinity channel exists), the selected points are
    validated to be in-air (S = 0); a window whose points are not all in-air is
    rejected. Raises ``ValueError`` if fewer than ``MIN_POINTS`` samples remain after a
    start time, or (with ``air`` given) the points are not all in-air.
    """
    time_s = np.asarray(time_s, dtype=float)
    air_mask = np.asarray(air, dtype=bool) if air is not None else None
    out: List[npt.NDArray] = []
    for ws in np.atleast_1d(np.asarray(window_starts, dtype=float)):
        start = int(np.searchsorted(time_s, ws))
        # Take MIN_POINTS samples from the start time, subsampled to >= MIN_SAMPLE_GAP_S
        # apart so a fast logger's repeated readings don't fill the window (§4.2).
        spaced = _decimate_min_gap(np.arange(start, time_s.size), time_s)
        if spaced.size < MIN_POINTS:
            raise ValueError(
                f"fewer than {MIN_POINTS} samples >= {MIN_SAMPLE_GAP_S:g} s apart after "
                f"window_start {ws}; cannot form an in-air window."
            )
        run = spaced[:MIN_POINTS]
        if air_mask is not None and not np.all(air_mask[run]):
            raise ValueError(
                f"salinity is not zero for all {MIN_POINTS} points after window_start {ws}; "
                "not acceptable for an in-air calibration."
            )
        out.append(run)
    return out


def fit_gain(per_window_gain: npt.NDArray, per_window_time_s: npt.NDArray) -> Tuple[str, object]:
    """Decide between a constant gain and a linear gain(t).

    Returns ``("constant", float)`` or
    ``("linear", (slope, intercept, t_lo, t_hi))``, where ``[t_lo, t_hi]`` is
    the time span of the fitted windows. :func:`apply_gain` holds the gain
    constant at its endpoint values outside that span rather than
    extrapolating the line across the whole record (RSKTOOLS-482).

    A single window -> that window's gain. Two windows -> the line through them
    (the drift model; the significance / R^2 gates below need >= 3 points to be
    meaningful, so they are skipped here). With >= 3 windows, fit a line and
    accept it only if both coefficients are distinguishable from zero by their
    standard error AND R^2 >= R2_THRESHOLD; otherwise fall back to the mean of
    the per-window gains. Windows sharing a single timestamp have no slope and
    fall back to the mean.
    """
    g = np.asarray(per_window_gain, dtype=float)
    t = np.asarray(per_window_time_s, dtype=float)
    if g.size == 1:
        return ("constant", float(g[0]))
    t_lo, t_hi = float(t.min()), float(t.max())
    if g.size == 2:
        # Two windows define a line exactly (R^2 == 1, and the slope standard
        # error is undefined with zero residual degrees of freedom), so accept
        # the drift line directly rather than averaging (RSKTOOLS-482). If the
        # two windows share a timestamp there is no slope -> use the mean.
        if t[1] != t[0]:
            slope = float((g[1] - g[0]) / (t[1] - t[0]))
            intercept = float(g[0] - slope * t[0])
            return ("linear", (slope, intercept, t_lo, t_hi))
        return ("constant", float(g.mean()))
    if g.size >= 3:
        if t_hi == t_lo:
            # All windows at the same time: no slope, and polyfit(..., cov=True)
            # raises on the zero residual degrees of freedom. Use the mean.
            return ("constant", float(g.mean()))
        coeffs, cov = np.polyfit(t, g, 1, cov=True)
        slope, intercept = float(coeffs[0]), float(coeffs[1])
        se = np.sqrt(np.diag(cov))
        pred = np.polyval(coeffs, t)
        ss_res = float(np.sum((g - pred) ** 2))
        ss_tot = float(np.sum((g - g.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        significant = (
            np.isfinite(se[0])
            and np.isfinite(se[1])
            and abs(slope) >= se[0]
            and abs(intercept) >= se[1]
        )
        if significant and r2 >= R2_THRESHOLD:
            return ("linear", (slope, intercept, t_lo, t_hi))
    return ("constant", float(g.mean()))


def apply_gain(model: Tuple[str, object], value: npt.NDArray, time_s: npt.NDArray) -> npt.NDArray:
    """Apply a gain model per sample to ``value`` over the full series."""
    value = np.asarray(value, dtype=float)
    kind, params = model
    if kind == "constant":
        out: npt.NDArray = float(params) * value  # type: ignore[arg-type]
        return out
    slope, intercept, t_lo, t_hi = cast(Tuple[float, float, float, float], params)
    time_s = np.asarray(time_s, dtype=float)
    # Hold the gain constant at its endpoint values outside the fitted window
    # span so the drift line is never extrapolated across the record.
    t_clamped = np.clip(time_s, t_lo, t_hi)
    result: npt.NDArray = (slope * t_clamped + intercept) * value
    return result


# RSKTOOLS-465 helpers — generic enough to live alongside the rest of _utils.
# Used by both other.py (importbarometer / removebarometer) and calculators.py
# (deriveseapressure when a barometer is attached).
# ---------------------------------------------------------------------------


def _lookup_parameter(rsk: "RSK", key: str, default: Any = None) -> Any:
    """Look up a value from rsk.parameterKeys by key name.

    Returns the raw string from ``parameterKeys`` when the key is present,
    otherwise returns *default* (any type — callers commonly pass a numeric
    fallback that they then ``float()`` into a measurement).
    """
    for pk in rsk.parameterKeys or []:
        if pk.key == key:
            return pk.value
    return default


def _read_setting_direct(rsk: "RSK", key: str, default: Any = None) -> Any:
    """Read a value directly from the SQLite ``setting`` table.

    Used when ``parameterKeys`` is empty (v3.x RSK files that store settings
    in the ``setting`` table rather than ``parameterKey``).  Returns *default*
    if the table or key does not exist.
    """
    try:
        db = rsk._reader._db
        row = db.cursor().execute("SELECT value FROM setting WHERE key = ?", (key,)).fetchone()
        if row is not None:
            return row[0]
    except Exception:
        pass
    return default


def _read_offset_from_utc_ms(rsk: "RSK", override_hours: Optional[float] = None) -> int:
    """Return milliseconds to add to stored timestamps to get true UTC ms.

    RBR instruments store timestamps in local time when OFFSET_FROM_UTC != 0.
    If OFFSET_FROM_UTC = -4 (instrument set to EDT = UTC-4), stored timestamps
    are 4 hours behind UTC, so the correction is +4h = +14400000 ms.

    Args:
        rsk: RSK instance to read OFFSET_FROM_UTC from.
        override_hours: Use this value instead of auto-detecting.  Follows
            the OFFSET_FROM_UTC sign convention (negative = west of UTC).

    Returns:
        Milliseconds to add to stored timestamps to get true UTC ms.
    """
    if override_hours is not None:
        raw = float(override_hours)
    else:
        # Try parameterKeys first, then fall back to the setting table.
        raw_str = _lookup_parameter(rsk, "OFFSET_FROM_UTC")
        if raw_str is None:
            raw_str = _read_setting_direct(rsk, "OFFSET_FROM_UTC")
        if raw_str is None:
            return 0
        raw = float(raw_str)
    # UTC = local - OFFSET_FROM_UTC  →  correction_ms = -OFFSET_FROM_UTC * 3600000
    return int(-raw * 3_600_000)


def _schedule_has_pressure(data_array: np.ndarray) -> bool:
    """Return True if *data_array* carries actual pressure samples.

    pyRSKtools' structured-array layout exposes every channel column on every
    schedule's dataArray; columns that the schedule's channelGroup does not
    populate are all NaN. We treat such schedules as not carrying pressure so
    that the barometer is only applied to schedules that actually measure it.
    """
    from ..channels import Pressure

    if Pressure.longName not in (data_array.dtype.names or ()):
        return False
    return bool(np.isfinite(data_array[Pressure.longName]).any())
