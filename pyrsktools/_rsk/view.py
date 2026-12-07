#!/usr/bin/env python3
# Standard/external imports
from __future__ import annotations
from typing import *
import numpy as np
import numpy.typing as npt
from scipy import interpolate
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.markers import MarkerStyle
import gsw
import cmocean
import math
import random

# Module imports
from pyrsktools.datatypes import *
from pyrsktools.channels import *

if TYPE_CHECKING:
    from matplotlib.colors import Colormap
    from pyrsktools import RSK


def _build_schedule_list(
    self: "RSK",
    schedules: Union[str, Collection[Union[str, Collection[str]]]],
    n_channels: int,
) -> List[Union[int, tuple]]:
    """Build a per-channel schedule_list from a schedules parameter.

    Args:
        schedules: Controls which schedules to plot per channel.
            - A single string ("all", "default", or a label): applies to all channels.
            - A list matching the length of channels: each element applies to the
              corresponding channel. Each element can be a string or a list of strings.

    Examples:
        schedules="all"                              → all schedules for every channel
        schedules="s.CTD"                            → s.CTD for every channel
        schedules=["s.CTD", ["s.ODO", "s.Wave"]]    → s.CTD for ch0, s.ODO+s.Wave for ch1

    Returns:
        List of length n_channels where each entry is -1 (all), a single int,
        or a tuple of ints for getcombineddataset.
    """
    if isinstance(schedules, str):
        # Single string applies to all channels
        if schedules == "all":
            return [-1] * n_channels
        resolved_ids = self._resolve_schedules(schedules)
        entry = resolved_ids[0] if len(resolved_ids) == 1 else tuple(resolved_ids)
        return [entry] * n_channels

    # List form: must match channel count for positional mapping
    schedules_list = list(schedules)
    if len(schedules_list) != n_channels:
        raise ValueError(
            f"When 'schedules' is a list, it must match the number of channels "
            f"({n_channels}), got {len(schedules_list)}. "
            f"Use a single string to apply the same schedule(s) to all channels."
        )

    result: List[Union[int, tuple]] = []
    for s in schedules_list:
        if isinstance(s, str):
            if s == "all":
                result.append(-1)
            else:
                ids = self._resolve_schedules(s)
                result.append(ids[0] if len(ids) == 1 else tuple(ids))
        else:
            # Collection of labels for this channel
            ids = self._resolve_schedules(s)
            result.append(ids[0] if len(ids) == 1 else tuple(ids))

    return result


def _channelsubplots(
    self: RSK,
    data: npt.NDArray,
    channelNames: List[str],
    channelUnits: List[str],
    prettyNames: List[str] = None,
    schedule_list: List[Union[int, List[int], tuple[int, ...]]] = None,
    show_legend: bool = False,  # toggle legend on and off
) -> Tuple[plt.Figure, List[plt.Axes]]:
    if not prettyNames:
        prettyNames = channelNames
    else:
        assert len(channelNames) == len(prettyNames)

    if schedule_list is None:
        schedule_list = [-1] * len(channelNames)

    assert len(schedule_list) == len(
        channelNames
    ), "schedule_list must match the length of channelNames"

    # Check if 'scheduleId' is present in the dataset
    has_scheduleId = isinstance(data, np.ndarray) and "scheduleId" in data.dtype.names

    # Define line styles and a more distinguishable colormap (Set2)
    line_styles = ["-", "--", "-.", ":", "-"]  # Up to 5 different line styles

    fig, axes = plt.subplots(len(channelNames), 1, figsize=(8, len(channelNames) * 3))
    axes = axes if hasattr(axes, "__len__") else [axes]

    for i in range(len(channelNames)):
        current_channel = channelNames[i]
        current_schedule = schedule_list[i]

        # Normalise current_schedule to a list for processing
        if isinstance(current_schedule, int):
            if current_schedule == -1:
                current_schedule = (
                    list(range(1, self.scheduleNumber + 1)) if has_scheduleId else [-1]
                )
            else:
                current_schedule = [current_schedule]
        elif isinstance(current_schedule, tuple):
            current_schedule = list(current_schedule)

        # Plot data for each schedule ID
        if has_scheduleId:
            for idx, schedule_id in enumerate(current_schedule):
                mask = data["scheduleId"] == schedule_id
                # Get the colour and line style
                line_style = line_styles[idx % len(line_styles)]
                schedule_label = self._schedule_label(schedule_id)
                legend_label = f"{prettyNames[i]} ({channelUnits[i]})" + (
                    f" - schedule {schedule_label}" if schedule_label else ""
                )
                axes[i].plot(
                    data["timestamp"][mask],
                    data[current_channel][mask],
                    label=legend_label,
                    linestyle=line_style,
                    alpha=1,
                )
        else:
            # If 'scheduleId' is not present, plot all data without filtering
            axes[i].plot(
                data["timestamp"],
                data[current_channel],
                label=f"{prettyNames[i]} ({channelUnits[i]})",
                alpha=1,
            )

        axes[i].set_title(prettyNames[i])
        axes[i].set_ylabel(channelUnits[i])
        if show_legend:
            axes[i].legend(
                loc="upper left", bbox_to_anchor=(1, 1), fontsize="small"
            )  # Place legend outside plot

        # Invert y-axis if the channel contains 'depth'
        if "depth" in current_channel:
            axes[i].invert_yaxis()

    plt.tight_layout()  # Adjust layout to avoid overlap

    return fig, axes


def _channelsubplotslegacy(
    data: npt.NDArray,
    channelNames: List[str],
    channelUnits: List[str],
    prettyNames: List[str] = None,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    if not prettyNames:
        prettyNames = channelNames
    else:
        assert len(channelNames) == len(prettyNames)

    fig, axes = plt.subplots(len(channelNames), 1)
    axes = axes if hasattr(axes, "__len__") else list([axes])
    for i in range(len(channelNames)):
        axes[i].plot(
            data["timestamp"], data[channelNames[i]], label=f"{prettyNames[i]} ({channelUnits[i]})"
        )
        axes[i].set_title(prettyNames[i])
        axes[i].set_ylabel(channelUnits[i])

        if "depth" in channelNames[i]:
            axes[i].invert_yaxis()

    return fig, axes


def _addCastPatches(
    data: npt.NDArray,
    profileRegions: List[Tuple[RegionCast, RegionCast, RegionProfile]],
    channelNames: List[str],
    axes: List[plt.Axes],
) -> None:
    for i in range(len(channelNames)):
        cmax = 1.01 * np.max(data[channelNames[i]])
        cmin = 1.01 * np.min(data[channelNames[i]])
        for firstcast, secondcast, _ in profileRegions:
            # A profile whose last cast is a lone odd cast (one direction only)
            # leaves a None RegionCast slot, so we cannot assume both casts are
            # present. Classify each surviving cast by its own direction and
            # shade only the casts that exist (mirrors mRSKtools RSKplotdata,
            # which builds downcast/upcast patches independently).
            downcast: Optional[RegionCast] = None
            upcast: Optional[RegionCast] = None
            for cast in (firstcast, secondcast):
                if cast is None:
                    continue
                if cast.isdowncast():
                    downcast = cast
                else:
                    upcast = cast

            if downcast is not None:
                start, end = (
                    mdates.date2num(downcast.tstamp1),
                    mdates.date2num(downcast.tstamp2),
                )
                axes[i].add_patch(
                    mpatches.Rectangle(
                        (start, cmin), end - start, cmax, alpha=0.2, fc="white", ec="black"
                    ),
                )
            if upcast is not None:
                start, end = mdates.date2num(upcast.tstamp1), mdates.date2num(upcast.tstamp2)
                axes[i].add_patch(
                    mpatches.Rectangle(
                        (start, cmin), end - start, cmax, alpha=0.2, fc="gray", ec="black"
                    ),
                )


def plotdata(
    self: RSK,
    channels: Union[str, Collection[str]] = [],
    profile: Optional[int] = None,
    direction: str = "down",
    showcast: bool = False,
    schedules: Union[str, Collection[Union[str, Collection[str]]]] = "all",
    showLegend: bool = False,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """Plot a time series of logger data.

    Args:
        channels (str | Collection[str], optional): longName of channel(s) to plot.
            Defaults to [] (plot all available channels).
        profile (int, optional): profile number, counted from 0. Defaults to None (ignores profiles and plot as time series).
        direction (str, optional): cast direction of either "up" or "down". Defaults to "down".
        showcast (bool, optional): show cast direction when set as true. It is recommended to show the cast
            direction patch for time series data only. This argument will not work when pressure and sea
            pressure channels are not available. Defaults to False.
        schedules: schedule(s) to include. ``"all"`` (default) includes all schedules for every channel.
            A single label (e.g., ``"s.CTD"``) applies that schedule to every channel. A list matching the
            number of channels provides per-channel control, where each element is a label or list of labels.
            Use ``rsk.schedules`` to inspect available schedule labels.
        showLegend (bool, optional): toggle the figure legend on and off. Defaults to False.

    Returns:
        Tuple[plt.Figure, List[plt.Axes]]: a two-element tuple containing the related figure and list of axes respectively.

    This method plots the channels specified by ``channels`` as a time series. If a channel is not specified,
    then this method will plot them all. If the current RSK instance has profiles (e.g., via :meth:`RSK.computeprofiles`),
    then users may specify a single profile and direction to plot. In this case, however, this method can only
    plot one cast and direction at a time. If you want to compare many profiles, then use either :meth:`RSK.plotprofiles`
    or :meth:`RSK.mergeplots`.

    Example:

    >>> with RSK("example.rsk") as rsk:
    ...     rsk.readdata()
    ...     # Plot all channels from all schedules
    ...     fig, axes = rsk.plotdata()
    ...     # Plot specific channels from one schedule
    ...     fig, axes = rsk.plotdata(channels=["conductivity", "temperature"], schedules="s.CTD")
    ...     # Mix-and-match: conductivity from s.CTD, temperature from s.CTD + s.ODO
    ...     fig, axes = rsk.plotdata(
    ...         channels=["conductivity", "temperature"],
    ...         schedules=["s.CTD", ["s.CTD", "s.ODO"]],
    ...     )

    This method has an option to overlay cast detection events on top of the pressure time series:

    >>> fig, axes = rsk.plotdata(channels="pressure", showcast=True)
    ... plt.show()

    .. figure:: /img/plotdata_2.png
        :scale: 65%
        :alt: second plot data plot

        The figure above is the output of :meth:`RSK.plotdata` when ``showcast`` option is on
        with the pressure channel.
    """
    self.dataexistsorerror()

    if direction not in ("up", "down"):
        raise ValueError(
            f"Invalid direction: {direction}. If trying to plot multiple casts or directions, see RSK.plotprofiles()."
        )

    if isinstance(channels, str):
        channels = [channels]

    channelNames, channelUnits = self.getchannelnamesandunits(channels)
    self.channelsexistorerror(channelNames)
    prettyNames = []  # type: ignore

    # Resolve schedules to IDs and build per-channel schedule_list
    schedule_list = _build_schedule_list(self, schedules, len(channelNames))

    data_to_plot = self.getcombineddataset(channelNames, schedule_list)

    profileRegions = None
    if not self.getregionsbytypes([RegionCast, RegionProfile]):
        data = data_to_plot
    else:
        # List of tuples: (RegionCast, RegionCast, RegionProfile)
        profileRegions = self.getprofilesorerror()

        if profile is not None:
            if profile > len(profileRegions) - 1:
                ValueError(f"Profile out of range: {profile}")

            # Get the RegionCast matching the direction from the tuple (downcast, upcast, profile)
            try:
                matching_cast = next(
                    cast for cast in profileRegions[profile][:] if direction in cast.label.lower()
                )
            except:
                matching_cast = profileRegions[profile][2]
            data = data_to_plot[
                np.logical_and(
                    data_to_plot["timestamp"] >= matching_cast.tstamp1,
                    data_to_plot["timestamp"] <= matching_cast.tstamp2,
                )
            ]
            # Change profileRegions to contain only the one user-specified profile
            profileRegions = profileRegions[profile : profile + 1]
        else:
            data = data_to_plot

    fig, axes = self._channelsubplots(
        data, channelNames, channelUnits, prettyNames, schedule_list, showLegend
    )
    assert len(axes) == len(channelNames)

    fig.subplots_adjust(left=0.08, bottom=0.08, right=0.95, top=0.93, hspace=1)
    if profile is not None:
        if showLegend:
            fig.legend(
                title=f"Profile number: {profile}\nCast direction: {direction}",
                loc="center right",
                borderaxespad=0.1,
            )
        fig.subplots_adjust(left=0.08, bottom=0.08, right=0.87, top=0.93, hspace=1)

    if showcast:
        if profileRegions:
            _addCastPatches(data, profileRegions, channelNames, axes)
        if showLegend:
            fig.legend(
                handles=[
                    mpatches.Patch(fc="white", ec="black"),
                    mpatches.Patch(fc="gray", ec="black"),
                ],
                labels=["downcast", "upcast"],
                loc="center right",
                borderaxespad=0.1,
            )
        fig.subplots_adjust(left=0.08, bottom=0.08, right=0.87, top=0.93, hspace=1)

    return fig, axes


def plotprofiles(
    self: RSK,
    channels: Union[str, Collection[str]] = [],
    profiles: Union[int, Collection[int]] = [],
    direction: str = "both",
    reference: str = "sea_pressure",
    referenceThreshold: Optional[float] = None,
    schedules: Union[str, Collection[Union[str, Collection[str]]]] = "all",
    showLegend: bool = False,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """Plot summaries of logger data as profiles.

    Args:
        channels (str | Collection[str], optional): longName of channel(s) to plot.
            Defaults to [] (plot all available channels).
        profiles (Union[int, Collection[int]], optional): profile number(s), counted from 0. Defaults to [] (all profiles).
        direction (str, optional): cast direction: "up", "down", or "both". When choosing "both",
            downcasts are plotted with solid lines and upcasts are plotted with dashed lines.
            Defaults to "both".
        reference (str, optional): Channel plotted on the y axis for each subplot.
            Options are "sea_pressure", "depth", or "pressure".
            Defaults to "sea_pressure".
        referenceThreshold (float, optional): if given, only points where the reference channel
            exceeds this value are plotted. Useful for excluding surface noise. Defaults to None (no filtering).
        schedules: schedule(s) to include. ``"all"`` (default) includes all schedules for every channel.
            A single label (e.g., ``"s.CTD"``) applies that schedule to every channel. A list matching the
            number of channels provides per-channel control, where each element is a label or list of labels.
            Use ``rsk.schedules`` to inspect available schedule labels.
        showLegend (bool, optional): toggle the per-subplot legend on and off. Defaults to False.

    Returns:
        Tuple[plt.Figure, List[plt.Axes]]: a two-element tuple containing the related figure and list of axes respectively.

    Generates a subplot for each ``channels`` versus selected reference.
    If no ``channels`` are specified, it will plot them all as individual subplots.

    When ``direction`` is set to 'both', downcasts are plotted with solid lines and upcasts are plotted with dashed lines.

    Example:

    >>> with RSK("example.rsk") as rsk:
    ...    rsk.readdata()
    ...    rsk.deriveseapressure()
    ...    rsk.derivesalinity()
    ...    # Plot profiles for specific channels
    ...    fig, axes = rsk.plotprofiles(
    ...        channels=["conductivity", "temperature", "salinity"],
    ...        profiles=range(0, 3),
    ...        direction="down",
    ...    )
    ...    # Plot from a specific schedule only
    ...    fig, axes = rsk.plotprofiles(
    ...        channels=["conductivity", "temperature"],
    ...        schedules="s.CTD",
    ...    )
    ...    # Mix-and-match: conductivity from s.CTD, temperature from s.CTD + s.ODO
    ...    fig, axes = rsk.plotprofiles(
    ...        channels=["conductivity", "temperature"],
    ...        schedules=["s.CTD", ["s.CTD", "s.ODO"]],
    ...    )
    """
    self.dataexistsorerror()
    self.channelsexistorerror(reference)

    if direction not in ("up", "down", "both"):
        raise ValueError(f"Invalid direction: {direction}")

    referenceChannels = {SeaPressure.longName, Pressure.longName, Depth.longName}
    if reference not in referenceChannels:
        raise ValueError(
            f"Invalid reference channel: {reference}. Must be one of: {', '.join(referenceChannels)}."
        )

    if isinstance(channels, str):
        channels = [channels]
    channels_list = list(channels)

    for channel in channels_list[:]:  # Use a copy of the list to avoid iteration issues
        if channel == reference:
            print(f"Channel '{channel}' is used as reference and will be ignored for plotting.")
            channels_list.remove(channel)

    # Resolve channel names: if empty, get all channels (excluding reference)
    plot_channelNames, _ = self.getchannelnamesandunits(channels_list, exclude={reference})

    # Build the full channel list for data query (plot channels + reference)
    all_channelNames, _ = self.getchannelnamesandunits(plot_channelNames + [reference])
    self.channelsexistorerror(all_channelNames)

    # Build per-channel schedule_list for data channels, plus -1 for reference (always all schedules)
    schedule_list = _build_schedule_list(self, schedules, len(plot_channelNames)) + [-1]

    data_to_plot = self.getcombineddataset(all_channelNames, schedule_list)

    # If user gave "both", we need up and down separately so we can display
    # them differently on our plot. If "both", create a list of tuples
    # containing up and down profile indices, otherwise keep as a normal list.
    if direction == "both":
        up = self._getprofilesindices_from_data(data_to_plot, profiles, "up")
        down = self._getprofilesindices_from_data(data_to_plot, profiles, "down")
        if len(up) == len(down):
            profileIndices = [(up[i], down[i]) for i in range(len(up))]
        else:
            profileIndices = [(up[i], down[i]) for i in range(min(len(up), len(down)))]
            lastprofile: list = up[-1] if len(up) > len(down) else down[-1]
            profileIndices.append([lastprofile, []])  # type:ignore

    else:
        profileIndices = self._getprofilesindices_from_data(data_to_plot, profiles, direction)

    channelNames, channelUnits = self.getchannelnamesandunits(
        plot_channelNames, exclude={reference}
    )
    if len(channelNames) == 0:
        raise ValueError(
            f"All channels to plot exist within the set of reference channels ({', '.join(referenceChannels)}). Try RSK.plotdata() instead."
        )
    # Pretty names for titles/labels
    prettyNames = self.getdbnamesfromlongnames(channelNames)
    formattedReference = self.getdbnamesfromlongnames(reference)[0]

    Y = data_to_plot[reference]
    refUnits = [c.units for c in self.channels if c.longName == reference][0]

    # Set a dynamic figure size to handle multiple subplots
    rows = math.ceil(len(channelNames) / 2)  # Adjust rows based on the number of channels
    cols = 2 if len(channelNames) > 1 else 1  # At least 1 column, but 2 for multiple channels
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))  # Adjust size dynamically
    axes = axes.flatten() if hasattr(axes, "__len__") else np.array([axes])

    # Remove unused axes for cleaner output
    for ax in axes[len(channelNames) :]:
        ax.remove()

    # Plot data and adjust each subplot
    for i, ax in enumerate(axes[: len(channelNames)]):
        ax.set_title(prettyNames[i], fontsize=10, wrap=True)
        ax.set_xlabel(channelUnits[i], fontsize=9)
        ax.set_ylabel(f"{formattedReference} [{refUnits}]", fontsize=9)
        ax.invert_yaxis()

        for idx, indices in enumerate(profileIndices):
            profile_label = f"profile {idx}"

            if direction == "both":
                upIndices = np.array(indices[0], dtype=int)  # Ensure integer type
                downIndices = np.array(indices[1], dtype=int)  # Ensure integer type

                if referenceThreshold is not None:
                    upIndices = upIndices[np.where(Y[upIndices] > referenceThreshold)[0]]
                    downIndices = downIndices[np.where(Y[downIndices] > referenceThreshold)[0]]

                ax.scatter(
                    data_to_plot[channelNames[i]][upIndices],
                    Y[upIndices],
                    marker="^",
                    s=10,
                    label=f"{profile_label} up",
                )
                ax.scatter(
                    data_to_plot[channelNames[i]][downIndices],
                    Y[downIndices],
                    marker="v",
                    s=10,
                    label=f"{profile_label} down",
                )

            else:
                indices = np.array(indices, dtype=int)  # type: ignore
                indices = (
                    indices[np.where(Y[indices] > referenceThreshold)[0]]
                    if referenceThreshold is not None
                    else indices
                )
                ax.scatter(
                    data_to_plot[channelNames[i]][indices], Y[indices], s=10, label=profile_label
                )

        if showLegend:
            ax.legend(fontsize=8, loc="best")
        ax.tick_params(axis="both", labelsize=8)

    # Adjust layout to avoid overlap
    fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1, wspace=0.4, hspace=0.6)
    fig.tight_layout(pad=2.0)  # Add padding around the figure

    return fig, list(axes[: len(channelNames)])


def _getcolormap(channelName: str) -> Colormap:
    if channelName == Temperature.longName:
        return cmocean.cm.thermal
    elif channelName == Chlorophyll.longName:
        return cmocean.cm.algae
    elif channelName == Backscatter.longName:
        return cmocean.cm.matter
    elif channelName == Phycoerythrin.longName:
        return cmocean.cm.turbid
    else:
        return cmocean.cm.haline


def images(
    self: RSK,
    channels: Union[str, Collection[str]] = [],
    profiles: Union[int, Collection[int]] = [],
    direction: str = "down",
    reference: str = "sea_pressure",
    showgap: bool = False,
    threshold: Optional[float] = None,
    image: Optional[Image] = None,
    schedule: str = "default",
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """Plot profiles in a 2D plot.

    Args:
        channels (Union[str, Collection[str]], optional): longName of channel(s) to plot, can be multiple in
            a cell. Defaults to [] (all available channels).
        profiles (Union[int, Collection[int]], optional): profile number(s), counted from 0. Defaults to [] (all profiles).
        direction (str, optional): cast direction of either "up" or "down". Defaults to "down".
        reference (str, optional): Channel that will be plotted as y. Can be any channel. Defaults to "sea_pressure".
        showgap (bool, optional): Plotting with interpolated profiles onto a regular time grid, so that gaps
            between each profile can be shown when set as true. Defaults to False.
        threshold (float, optional): Time threshold in seconds to determine the maximum gap
            length shown on the plot. Any gap smaller than the threshold will not show.
            Defaults to None.
        image: (Image, optional): optional pre-computed/customised image generated by :meth:`RSK.generate2D`. Defaults to None.
        schedule (str, optional): schedule label to plot.
            Defaults to "default", which selects the schedule with the most non-NaN
            conductivity data, then temperature, and falls back to schedule 1 if neither
            channel is present. This function operates on one schedule at a time.

    Returns:
        Tuple[plt.Figure, List[plt.Axes]]: a two-element tuple containing the related figure and list of axes respectively.

    This function produces a heat map of any specified channel. The x-axis is always time, and the y-axis is the ``reference`` channel
    argument, which is commonly depth or sea_pressure, but can be any channel (default is sea_pressure).
    Each profile must be gridded onto the same ``reference`` channel, which is accomplished with :meth:`RSK.binaverage`.

    Example:

    >>> fig, axes = rsk.images(channels="chlorophyll", direction="up")
    ... plt.show()
    ... # Plot a specific schedule
    ... fig, axes = rsk.images(channels="temperature", schedule="s.CTD")

    .. figure:: /img/RSKimages_1.png
        :scale: 80%
        :alt: first images plot

        The cmocean toolbox (`link <https://matplotlib.org/cmocean/>`_)
        provides colormaps like the one used in the plot above. This one is designed to plot cholorophyll.

    Users can customise the length of the time gaps over which the data are interpolated with the threshold input parameter.
    This method calls :meth:`RSK.generate2D` to generate data for visualisation unless the user provides one via the ``image`` argument.
    An :class:`.Image` instance contains x, y and data fields for users' convenience to render the plot as they like.

    Below are two examples of how to use the showgap parameter.

    To plot the data with the gaps intact:

    >>> fig, axes= rsk.images(channels="temperature", direction="down", showgap=True)
    ... plt.show()

    .. image:: /img/RSKimages_2.png
        :scale: 50%
        :align: center
        :alt: second images plot

    To fill all of the gaps longer than 6 minutes with interpolated values:

    >>> fig, axes = rsk.images(channels="temperature", direction="down", showgap=True, threshold=360.0)
    ... plt.show()

    .. image:: /img/RSKimages_3.png
        :scale: 50%
        :align: center
        :alt: third images plot
    """
    self.dataexistsorerror()
    self.channelsexistorerror(channels)
    self.channelsexistorerror(reference)

    if direction not in ("up", "down"):
        raise ValueError(f"Invalid direction: {direction}")

    schedule_list = self._resolve_schedules(schedule)
    if len(schedule_list) != 1:
        raise ValueError(
            "RSK.images() operates on one schedule at a time. "
            "Use a single schedule label or 'default'."
        )

    if image is not None:
        if not isinstance(image, Image):
            raise TypeError(f"Argument 'image' must be of type Image but got: {type(image)}")
        img = image
    else:
        img = self.generate2D(channels, profiles, direction, reference, schedule=schedule_list[0])

    fig, axes = plt.subplots(len(img.channelNames), 1)
    axes = axes if hasattr(axes, "__len__") else [axes]

    assert len(axes) == len(img.channelNames)
    # Pretty names for titles/labels
    prettyNames = self.getdbnamesfromlongnames(img.channelNames)
    referenceName = self.getdbnamesfromlongnames(img.reference)[0]

    for i in range(len(img.channelNames)):
        axes[i].set_title(f"{prettyNames[i]} ({img.channelUnits[i]})  {img.x[0]} - {img.x[-1]}")
        axes[i].set_xlabel(f"Time (UTC)")
        axes[i].set_ylabel(f"{referenceName} ({img.referenceUnit})")
        axes[i].invert_yaxis()

        binValues = img.data[:, :, i]

        colormap = _getcolormap(img.channelNames[i])
        colormap.alpha = np.isfinite(binValues)
        if not showgap:
            plot = axes[i].pcolor(
                img.x,
                img.y,
                binValues,
                shading="auto",
                cmap=colormap,
                edgecolors="none",
            )
        else:
            x = img.x.astype(np.uint64)
            unitTime = min(
                abs((x[:-1] - x[1:]).astype(np.int64))
            )  # select the smallest time space between two profiles as unitTime
            n = np.round((x[-1] - x[0]) / unitTime).astype(np.int64)
            xItp = np.linspace(x[0], x[-1], n)  # rebuild the time
            indItp = np.ones((1, x.size))

            for k in range(x.size):
                indMt = abs(xItp - x[k])
                indItp[0, k] = indMt.argmin(0)

            indNan = np.setxor1d(indItp, np.arange(0, xItp.size)).astype(np.int64)

            binValues_itp = np.empty([binValues.shape[0], xItp.size])
            for ii in range(binValues.shape[0]):
                binValues_itp[ii, :] = np.interp(xItp, x, binValues[ii, :])
            binValues_itp[:, indNan] = np.nan

            if threshold:
                diffIndices = np.diff(indItp)
                gapIndices = np.flatnonzero(diffIndices > 1)
                removeGapIndices = []
                for g in gapIndices:
                    tmpIndex = np.arange(indItp[0, g] + 1, indItp[0, g] + 1 + diffIndices[0, g] - 1)
                    if tmpIndex.size * unitTime / 1000 < threshold:
                        for tmp in tmpIndex:
                            removeGapIndices.append(int(tmp))
                if len(removeGapIndices) > 0:
                    binValues_itp = np.delete(binValues_itp, removeGapIndices, 1)
                    xItp = np.delete(xItp, removeGapIndices, 0)

            xItp = xItp.astype("datetime64[ms]")
            plot = axes[i].pcolor(
                xItp,
                img.y,
                binValues_itp,
                shading="auto",
                cmap=colormap,
                edgecolors="none",
            )

        fig.colorbar(plot)

    # Increase spacing to avoid overlapping labels
    fig.subplots_adjust(left=0.15, right=1.0, wspace=0.85)
    return fig, axes


def plotTS(
    self: RSK,
    profiles: Optional[Union[int, Collection[int]]] = [],
    direction: str = "both",
    isopycnal: Union[int, Collection[int]] = 5,
    schedules: Union[str, Collection[str]] = "all",
    pressureThreshold: Optional[float] = -1000,
    showLegend: bool = False,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot a TS diagram in terms of Practical Salinity and Conservative Temperature.

    Args:
        profiles (Union[int, Collection[int]], optional): profile number(s), counted from 0. Defaults to [] (all available profiles).
        direction (str, optional): cast direction of either "up", "down", or "both". Defaults to "both".
        isopycnal (Union[int, Collection[int]], optional): number of isopycnals to show on the plot, or
            a list containing desired isopycnals. Defaults to 5.
        schedules (Union[str, Collection[str]], optional): schedule label(s) to plot.
            Can be "all", a single label string, or a list of label strings.
            Defaults to "all", which plots every available schedule.
        pressureThreshold (float, optional): only points with sea pressure greater than this
            value are plotted; useful for filtering out surface measurements. Defaults to -1000 (no filtering).
        showLegend (bool, optional): toggle the figure legend on and off. Defaults to False.

    Returns:
        Tuple[plt.Fig, plt.Axes]: a two-element tuple containing the related figure and axes of the plot.

    Plots conservative temperature as a function of Practical Salinity using 0 dbar as a reference.
    Potential density anomaly contours are drawn automatically. :meth:`RSK.plotTS` requiresTEOS-10 GSW toolkit. If the data is stored as a time series,
    then each point will be coloured according to the time and date it was taken. If the data is organised into profiles,
    then each profile is plotted with a different colour.

    NOTE: Absolute Salinity is computed internally because it is required for conservative temperature and potential density.
    Here it is assumed that the Absolute Salinity (SA) anomaly is zero so that SA = SR (Reference Salinity).
    This is probably the best approach in many coastal regions where the Absolute Salinity anomaly is not well known
    (see http://www.teos-10.org/pubs/TEOS-10_Primer.pdf).

    Example:

    >>> fig, axes = rsk.plotTS(profiles=range(3), direction="down", isopycnal=10)
    ... plt.show()

    .. figure:: /img/plotTS_1.png
        :scale: 50%
        :alt: plotTS plot

        The figure above is T-S diagram plotted using :meth:`RSK.plotTS`, where each downcast is plotted with a different colour.
        :meth:`RSK.plotTS` outputs ``handles`` to the line objects so that users can customise the curves.
    """
    schedule_list = self._resolve_schedules(schedules)

    self.dataexistsorerror()
    self.channelsexistorerror([Salinity, Temperature])
    if not self.channelexists(SeaPressure) or self.channelallnan(SeaPressure):
        self.deriveseapressure()

    if direction not in ("up", "down", "both"):
        raise ValueError(f"Invalid direction: {direction}")

    fig, axes = plt.subplots(1, 1)
    markerStyle = MarkerStyle("o", "none")

    aSMin: Optional[float] = None
    for scheduleId in schedule_list:
        # Get the target structured array
        data = self.dataArrays[scheduleId - 1]

        if data is None:
            raise ValueError(
                f"Requested schedule data does not exist{self._schedule_qualifier(scheduleId)}."
            )

        profileIndices = {}
        if direction == "both":
            profileIndices["up"] = self.getprofilesindices(profiles, "up", schedule=scheduleId)
            profileIndices["down"] = self.getprofilesindices(profiles, "down", schedule=scheduleId)
            assert len(profileIndices["up"]) == len(profileIndices["down"])
        else:
            profileIndices[direction] = self.getprofilesindices(
                profiles, direction, schedule=scheduleId
            )

        for dir_key, directionIndices in profileIndices.items():
            for i, indices in enumerate(directionIndices):
                seaPressure = data[SeaPressure.longName][indices]
                salinity = data[Salinity.longName][indices]
                temperature = data[Temperature.longName][indices]

                mask = (
                    seaPressure > pressureThreshold
                )  # Filter points where seaPressure > threshold

                if np.any(mask):  # Only proceed if there are valid points
                    salinity = salinity[mask]
                    seaPressure = seaPressure[mask]
                    temperature = temperature[mask]

                    absoluteSalinity = gsw.SR_from_SP(salinity)  # assume delta SA = 0, SA ~= SR
                    conservativeTemperature = gsw.CT_from_t(
                        absoluteSalinity, temperature, seaPressure
                    )

                    if aSMin is None:
                        aSMin = np.min(absoluteSalinity)
                        aSMax = np.max(absoluteSalinity)
                        cTMin = np.min(conservativeTemperature)
                        cTMax = np.max(conservativeTemperature)
                    else:
                        aSMin = min(aSMin, np.min(absoluteSalinity))
                        aSMax = max(aSMax, np.max(absoluteSalinity))
                        cTMin = min(cTMin, np.min(conservativeTemperature))
                        cTMax = max(cTMax, np.max(conservativeTemperature))

                    schedule_label = self._schedule_label(scheduleId)
                    cast_label = f"{dir_key}cast {i}" + (
                        f" ({schedule_label})" if schedule_label else ""
                    )
                    axes.scatter(
                        salinity,
                        conservativeTemperature,
                        marker=markerStyle,
                        label=cast_label,
                    )

    aSAxis = np.arange(aSMin - 0.2, aSMax + 0.2, (aSMax - aSMin) / 200)
    cTAxis = np.arange(cTMin - 0.2, cTMax + 0.2, (cTMax - cTMin) / 200)
    aSAxis[aSAxis < 0] = np.nan
    [aSGridded, cTGridded] = np.meshgrid(aSAxis, cTAxis)
    isopycsGridded = gsw.sigma0(aSGridded, cTGridded)  # Potential density
    salinityGridded = gsw.SP_from_SR(aSGridded)
    contour = axes.contour(
        salinityGridded,
        cTGridded,
        isopycsGridded,
        isopycnal,
        linestyles="dotted",
        cmap="gray",
        alpha=0.5,
    )
    axes.clabel(contour, fontsize=9, inline=True)
    if showLegend:
        axes.legend(loc="best", borderaxespad=0.1)
    axes.set_title(r"$\theta_0$-S Diagram")
    axes.set_xlabel("Practical Salinity")
    tUnits = [c.units for c in self.channels if c.longName == Temperature.longName][0]
    axes.set_ylabel(f"Conservative Temperature ({tUnits})")

    return fig, axes


def plotprocesseddata(
    self: RSK, channels: Union[str, Collection[str]] = []
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """Plot summaries of logger burst data.

    Args:
        channels (Union[str, Collection[str]], optional): longName of channel(s) to plot, can be multiple in
            a cell, if no value is given it will plot all channels. Defaults to [] (all available channels).

    Returns:
        Tuple[plt.Figure, List[plt.Axes]]: a two-element tuple containing the related figure and list of axes respectively.

    Plots the processedData initially read by :meth:`RSK.readprocesseddata`.

    It creates a subplot for every channel available, unless the channel argument is used to select a subset.

    The code below provides example usage and a resulting plot.

    >>> with RSK("example.rsk") as rsk:
    ...     t1, t2 = np.datetime64("2020-10-03T11:30:00"), np.datetime64("2020-10-03T19:20:00")
    ...     rsk.readdata(t1=t1, t2=t2)
    ...     rsk.readprocesseddata(t1=t1, t2=t2)
    ...
    ...     fig, axes = rsk.mergeplots(
    ...         rsk.plotprocesseddata(channels="pressure"),
    ...         rsk.plotdata(channels="pressure"),
    ...     )
    ...     plt.show()

    .. figure:: /img/RSKplotprocesseddata_1.png
        :scale: 60%
        :alt: plot burst data plot

        In the figure above, the blue line shows the values in the :obj:`RSK.processedData` field
        and the purple line shows those from the :obj:`RSK.data` field.
    """
    self.dataexistsorerror(processedData=True)
    self.channelsexistorerror(channels, processedData=True)

    channelNames, channelUnits = self.getchannelnamesandunits(channels, processedData=True)
    # Pretty names for titles/labels
    prettyNames = self.getdbnamesfromlongnames(channelNames)

    fig, axes = _channelsubplotslegacy(self.processedData, channelNames, channelUnits, prettyNames)

    assert len(axes) == len(channelNames)

    fig.subplots_adjust(left=0.08, bottom=0.08, right=0.95, top=0.93, hspace=1)

    return fig, axes


def mergeplots(
    plottuple1: Tuple[plt.Figure, List[plt.Axes]], plottuple2: Tuple[plt.Figure, List[plt.Axes]]
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """Merge two plots via their associated figure and axes objects.

    Args:
        plottuple1 (Tuple[plt.Figure, List[plt.Axes]]): tuple containing the figure and axes list of the first plot
        plottuple2 (Tuple[plt.Figure, List[plt.Axes]]): tuple containing the figure and axes list of the second plot

    Returns:
        Tuple[plt.Figure, List[plt.Axes]]: an updated figure and axes list relating to the merged plot
    """
    fig1, axes1 = plottuple1
    _, axes2 = plottuple2

    # Ensure we're working with lists of axes
    if not isinstance(axes1, list):
        if isinstance(axes1, np.ndarray):  # type: ignore
            axes1 = axes1.flatten().tolist()
        else:
            axes1 = [axes1]

    if not isinstance(axes2, list):
        if isinstance(axes2, np.ndarray):  # type: ignore
            axes2 = axes2.flatten().tolist()
        else:
            axes2 = [axes2]

    # Process each subplot
    for ax1, ax2 in zip(axes1, axes2):
        # Ensure we're working with matplotlib Axes objects
        if not isinstance(ax1, plt.Axes) or not isinstance(ax2, plt.Axes):
            raise TypeError("Both inputs must contain matplotlib Axes objects")

        # Transfer lines from second plot to first plot
        for line in ax2.get_lines():
            x_data = line.get_xdata()
            y_data = line.get_ydata()

            # Generate a random colour for the new line
            color = np.random.rand(
                3,
            )

            # Check if it's a scatter plot by looking at the line style
            if line.get_linestyle() == "None":  # This indicates a scatter plot
                ax1.scatter(x_data, y_data, color=color, label=line.get_label())
            else:
                ax1.plot(x_data, y_data, "-", color=color, label=line.get_label())

        # Transfer scatter plots if any
        for collection in ax2.collections:
            offsets = collection.get_offsets()
            if len(offsets) > 0:
                x_data = offsets[:, 0]
                y_data = offsets[:, 1]
                color = np.random.rand(
                    3,
                )
                ax1.scatter(x_data, y_data, color=color)

        # Update limits if necessary
        xlim2 = ax2.get_xlim()
        ylim2 = ax2.get_ylim()

        current_xlim = ax1.get_xlim()
        current_ylim = ax1.get_ylim()

        new_xlim = (min(current_xlim[0], xlim2[0]), max(current_xlim[1], xlim2[1]))
        new_ylim = (min(current_ylim[0], ylim2[0]), max(current_ylim[1], ylim2[1]))

        ax1.set_xlim(new_xlim)
        ax1.set_ylim(new_ylim)

        # Preserve/update title and labels
        if ax2.get_title() and not ax1.get_title():
            ax1.set_title(ax2.get_title())
        if ax2.get_xlabel() and not ax1.get_xlabel():
            ax1.set_xlabel(ax2.get_xlabel())
        if ax2.get_ylabel() and not ax1.get_ylabel():
            ax1.set_ylabel(ax2.get_ylabel())

        # Update legend if present
        if ax1.get_legend() or ax2.get_legend():
            ax1.legend()

    return fig1, axes1
