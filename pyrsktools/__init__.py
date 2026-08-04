#!/usr/bin/env python3
"""
pyRSKtools is a simple Python toolbox to open RSK SQLite files generated
by RBR instruments.
"""
# Standard/external imports
from __future__ import annotations
from typing import *
from typing import TYPE_CHECKING
from types import TracebackType
from dataclasses import dataclass, is_dataclass
import sqlite3
import numpy as np
import numpy.typing as npt

# Module imports (also serve as exports in this case)
from . import datatypes
from . import utils
from . import channels
from .utils import semver2int
from .datatypes import (  # noqa: F401
    Barometer,
    BarometerData,
    ChannelGroup,
    ChannelGroupChannel,
    ScheduleChannelGroup,
)

# Module imports needed for type checking only (i.e., not exported)
if TYPE_CHECKING:
    from .readers import Reader
    from .datatypes import *

__copyright__ = "Copyright (c) 2025 RBR Ltd."
__version__ = "1.3.0"
__all__ = ["RSK", "datatypes", "utils", "channels"]


class RSK:
    from ._rsk.read import (  # type: ignore
        open,
        readdata,
        computeprofiles,
        getprofilesindices,
        getprofilesindicessortedbycast,
        getdataseriesindices,
        readprocesseddata,
        csv2rsk,
        close,
    )
    from ._rsk.calculators import (  # type: ignore
        derivesalinity,
        deriveseapressure,
        derivedepth,
        derivevelocity,
        deriveC25,
        deriveBPR,
        deriveO2,
        derivebuoyancy,
        derivesigma,
        deriveSA,
        derivetheta,
        derivesoundspeed,
        deriveA0A,
        deriveAPT,
    )
    from ._rsk.post_processors import (  # type: ignore
        calculateCTlag,
        alignchannel,
        binaverage,
        correcthold,
        despike,
        smooth,
        removeloops,
        trim,
        correctTM,
        correcttau,
        correcttempADCcal,
        inairO2calibration,
        generate2D,
        centrebursttimestamp,
    )
    from ._rsk.view import (  # type: ignore
        plotdata,
        plotprofiles,
        images,
        plotTS,
        plotprocesseddata,
        mergeplots,
        _channelsubplots,
    )
    from ._rsk.export import RSK2CSV, RSK2RSK, RSK2RSKFULL  # type: ignore
    from ._rsk.read import _load_barometer_from_disk  # type: ignore
    from ._rsk.other import (  # type: ignore
        copy,
        create,
        addchannel,
        removecasts,
        appendlog,
        printchannels,
        printlog,
        getregionsbytypes,
        importbarometer,
        removebarometer,
    )

    # Extra/private methods (i.e., not relevant to end-users)
    from ._rsk.read import _getprofilesindices_from_data  # type: ignore
    from ._rsk.calculators import _deriveconcentration, _derivesaturation  # type: ignore
    from ._rsk._utils import (  # type: ignore
        printwarning,
        dataexistsorerror,
        getprofilesorerror,
        channelexists,
        channelallnan,
        channelsexistorerror,
        requireseapressure,
        requiresalinity,
        appendchannel,
        appendnanchannel,
        getchannelnamesandunits,
        getdbnamesfromlongnames,
        getrefdataset,
        filldataset,
        getcombineddataset,
        sortdataid,
        _resolve_schedules,
        _resolve_schedule,
        _label_to_id,
        _resolve_default_schedule,
        _resolve_default_schedule_pressure,
        _resolve_default_schedule_ct,
        _schedule_label,
        _schedule_qualifier,
    )

    # Set class methods
    csv2rsk = classmethod(csv2rsk)
    create = classmethod(create)

    # Set static methods
    printwarning = staticmethod(printwarning)
    mergeplots = staticmethod(mergeplots)

    def __init__(self: RSK, fname: str, readHiddenChannels: bool = False) -> None:
        """The class used to interact with an RSK dataset produced by Ruskin.

        Args:
            fname (str): file name of the RSK dataset.
            readHiddenChannels (bool, optional): read hidden channels when set as True. Defaults to False.

        **Internal state attributes:**

        Attributes:
            filename (str): File name of the RSK dataset.
            version (str): The current pyRSKtools version.
            logs (Dict[np.datetime64, str]): A dictionary for holding logs of the major actions/methods conducted/invoked
                during the lifetime of the current RSK instance. The key of each element is the time the log was generated,
                while the value is the log entry itself. Defaults to {}.

        **Informational attributes:**

        Attributes:
            dbInfo (DbInfo): Information about the opened dataset, e.g., version and type. Defaults to None.
            instrument (Instrument): Instrument of the dataset. Defaults to None.
            deployment (Deployment): Deployment header information. Defaults to None.
            channels (List[Channel]): A list of instrument channels. Defaults to [].
            diagnosticsChannels (List[DiagnosticsChannels]): Diagnostics channel name and unit information. Defaults to [].
            diagnosticsData (List[DiagnosticsData]): Diagnostics information containing battery and time synchronization. Defaults to [].
            epoch (Epoch): The dataset epoch times. Defaults to None.
            schedules (ScheduleList[Schedule]): List-like container of instrument schedule information for all schedules.
                Supports both integer indexing (e.g., ``schedules[0]``) and label lookup
                (e.g., ``schedules["s.CTD"]``). Defaults to [].
            schedule (Schedule): Alias for schedules[0]. The first schedule.
            scheduleInfos (ScheduleInfoList[ScheduleInfo]): List-like container of schedule info for all schedules.
                Supports both integer indexing and label lookup. Defaults to [].
            scheduleInfo (ScheduleInfo): Alias for scheduleInfos[0]. The first schedule info.
            power (List[Power]): Power information of the current deployment. Defaults to [].
            calibrations (List[Calibration]): Instrument calibration information. Defaults to [].
            parameters (List[Parameter]): Parameter header. Defaults to [].
            parameterKeys (List[ParameterKey]): Keys relating to :obj:`.RSK.parameters`. Defaults to [].
            appSettings (List[AppSetting]): Metadata about the current dataset. Defaults to [].
            ranging (List[Range]): Instrument range/gain information. Defaults to [].
            instrumentSensors (List[InstrumentSensor]): Instrument sensor information. Defaults to [].
            instrumentChannels (List[InstrumentChannel]): Instrument channel order and status information. Defaults to [].
            regions (Tuple[Region]): Dataset regions. Note, this field is an immutable tuple,
                please see :meth:`.RSK.removecasts` to remove cast type regions. Defaults to ().

        **Computational attributes:**

        Attributes:
            channelNames (List[str]): The channel names of :obj:`.RSK.data`, excluding "timestamp", used to index into :obj:`.RSK.data`.
            dataArrays (DataArrayList[npt.NDArray]): List-like container of structured NumPy arrays, one per schedule.
                Supports both integer indexing (e.g., ``dataArrays[0]``) and label lookup
                (e.g., ``dataArrays["s.CTD"]``). Populated by :obj:`.RSK.readdata`. Defaults to [].
            data (npt.NDArray): Alias for dataArrays[0]. The data for the first schedule.
            processedChannelNames (List[str]): The channel names of :obj:`.RSK.processedData`, excluding "timestamp",
                used to index into :obj:`.RSK.processedData`.
            processedData (npt.NDArray): A structured NumPy array containing processed sample data of the current dataset.
                Populated by :obj:`.RSK.readprocesseddata`. Defaults to [].

        **Utility methods:**

        Attributes:
            dataFetcher (Callable): A method that returns the data array for the specified schedule number. For example, data from schedule 1 can be retrieved with :obj:`.RSK.dataFetcher(1)`.

        Example:

            >>> with RSK("/path/to/data.rsk") as rsk:
            ...     # Read, process, view, or export data here
            ...     rsk.readdata()
        """
        # ----- Private attributes -----
        self._db: sqlite3.Connection = None
        self._reader: Reader = None
        self._readHiddenChannels = readHiddenChannels
        # See the `regions` property below for the publicly accessible version of this.
        self._regions: Tuple[
            Union[
                RegionCal,
                RegionCast,
                RegionComment,
                RegionExclude,
                RegionGeoData,
                RegionPlateau,
                RegionProfile,
            ]
        ] = None

        # ----- Public internal state attributes -----
        self.filename: str = fname
        self.version = __version__
        self.logs: Dict[np.datetime64, str] = {}

        # ----- Public informational attributes -----
        self.dbInfo: Optional[DbInfo] = None
        self.instrument: Optional[Instrument] = None
        self.deployment: Optional[Deployment] = None
        self.channels: List[Channel] = []
        self.epoch: Optional[Epoch] = None
        self.scheduleNumber: int = 1
        self.schedules: datatypes.ScheduleList[Optional[Schedule]] = datatypes.ScheduleList()
        self.scheduleInfos: datatypes.ScheduleInfoList[
            Optional[ScheduleInfo]
        ] = datatypes.ScheduleInfoList(self.schedules)
        self.power: List[Power] = []
        self.calibrations: List[Calibration] = []
        self.parameters: List[Parameter] = []
        self.parameterKeys: List[ParameterKey] = []
        self.appSettings: List[AppSetting] = []
        self.ranging: List[Range] = []
        self.instrumentSensors: List[InstrumentSensor] = []
        self.instrumentChannels: List[InstrumentChannel] = []
        self.channelGroups: List[ChannelGroup] = []
        self.channelGroupChannels: List[ChannelGroupChannel] = []
        self.scheduleChannelGroups: List[ScheduleChannelGroup] = []
        self.diagnosticsChannels: List[DiagnosticsChannels] = []
        self.diagnosticsData: List[DiagnosticsData] = []
        self.geoData: List[GeoData] = []

        # ----- Public computational attributes -----
        self.dataArrays: datatypes.DataArrayList[npt.NDArray] = datatypes.DataArrayList(
            self.schedules
        )
        self.processedData: npt.NDArray = np.array([])

        # ----- Barometer attributes (RSKTOOLS-465) -----
        self.barometer: Optional[Barometer] = None
        self.barometerData: List[BarometerData] = []

    def __enter__(self: RSK) -> RSK:
        self.open()
        return self

    def __exit__(
        self: RSK,
        exc_type: Optional[BaseException],
        exc_value: Optional[BaseException],
        exc_traceback: Optional[TracebackType],
    ) -> None:
        self.close()

    def __str__(self: RSK) -> str:
        attrs = {attr for attr in self.__dict__.keys() if not attr.startswith("_")}
        internalStateAttrs = {"filename", "version", "logs"}
        computationalAttrs = {"dataArrays", "processedData"}
        dataAttrs = (attrs - internalStateAttrs) - computationalAttrs
        # Regions is a special case because it is hidden under a getter method.
        dataAttrs.add("regions")
        sections = [
            {
                "title": "Internal state attributes",
                "attributes": sorted(internalStateAttrs),
            },
            {"title": "Informational attributes", "attributes": sorted(dataAttrs)},
            {"title": "Computational attributes", "attributes": sorted(computationalAttrs)},
        ]

        s = f"RSK\n"
        for section in sections:
            s += f"  {section['title']}:\n"
            for attr in section["attributes"]:
                attr_value = getattr(self, attr)
                attr_state = "unpopulated"

                if "Computational" in section["title"]:
                    if isinstance(attr_value, list):
                        total = sum(a.size for a in attr_value) if attr_value else 0
                        if total > 0:
                            attr_state = f"populated with {total} elements across {len(attr_value)} schedule(s)"
                    elif attr_value.size > 0:
                        attr_state = f"populated with {attr_value.size} elements"
                elif attr_value:
                    if (
                        isinstance(attr_value, list)
                        or isinstance(attr_value, dict)
                        or attr == "regions"
                    ):
                        attr_state = f"populated with {len(attr_value)} elements"
                    else:
                        attr_state = "populated"

                s += f"    .{attr} is {attr_state}\n"

        return s

    @property
    def channelNames(self: RSK) -> List[str]:
        """The channel names of RSK.data, excluding "timestamp", are used to index into RSK.data."""
        if self.data.size == 0:
            # self.printwarning("RSK.data is empty. Make sure to call RSK.readdata() first!")
            return []
        if semver2int(self.dbInfo.version) >= semver2int("3.0.0"):
            return list(self.data.dtype.names[5:])
        else:
            return list(self.data.dtype.names[1:])

    @property
    def processedChannelNames(self: RSK) -> List[str]:
        """The channel names of RSK.processedData, excluding "timestamp", are used to index into RSK.processedData."""
        if self.processedData.size == 0:
            # self.printwarning(
            #     "RSK.processedData is empty. Make sure to call RSK.readprocesseddata() first!"
            # )
            return []

        return list(self.processedData.dtype.names[1:])

    @property
    def regions(self: RSK):  # type: ignore
        return self._regions

    @regions.setter
    def regions(
        self: RSK,
        regions: List[
            Union[
                RegionCal,
                RegionCast,
                RegionComment,
                RegionExclude,
                RegionGeoData,
                RegionPlateau,
                RegionProfile,
            ]
        ],
    ) -> None:
        """When trying to set the `regions` property, sort the given list then
        cast it into a tuple before setting the internal private instance variable.
        """
        regions.sort(
            key=lambda x: (x.tstamp2, x.type)
        )  # first sorted by tstamp2, then sorted by type to ensure CAST listed in front of PROFILE
        self._regions = tuple(regions)  # type: ignore

    @property
    def schedule(self: RSK) -> Optional[Schedule]:
        """Returns the first schedule (alias for schedules[0])."""
        return self.schedules[0] if self.schedules else None  # type: ignore

    @schedule.setter
    def schedule(self: RSK, value: Optional[Schedule]) -> None:
        if self.schedules:
            self.schedules[0] = value
        else:
            self.schedules.append(value)

    @property
    def scheduleInfo(self: RSK) -> Optional[ScheduleInfo]:
        """Returns the first scheduleInfo (alias for scheduleInfos[0])."""
        return self.scheduleInfos[0] if self.scheduleInfos else None  # type: ignore

    @scheduleInfo.setter
    def scheduleInfo(self: RSK, value: Optional[ScheduleInfo]) -> None:
        if self.scheduleInfos:
            self.scheduleInfos[0] = value
        else:
            self.scheduleInfos.append(value)

    @property
    def data(self: RSK) -> npt.NDArray:
        """Returns the first data array (alias for dataArrays[0])."""
        return self.dataArrays[0] if self.dataArrays else np.array([])  # type: ignore

    @data.setter
    def data(self: RSK, value: npt.NDArray) -> None:
        if self.dataArrays:
            self.dataArrays[0] = value
        else:
            self.dataArrays.append(value)

    def dataFetcher(self: RSK, scheduleId: int) -> npt.NDArray:
        """Returns the data array for the specified schedule number.

        Args:
            scheduleId (int): The schedule number (1-based).

        Returns:
            npt.NDArray: The data array for the specified schedule.

        Example:
            >>> rsk.dataFetcher(1)  # Returns RSK.dataArrays[0]
            >>> rsk.dataFetcher(2)  # Returns RSK.dataArrays[1]
            >>> rsk.dataArrays["s.CTD"]  # Label-based access to a schedule dataset
        """
        idx = scheduleId - 1
        if 0 <= idx < len(self.dataArrays):
            return self.dataArrays[idx]  # type: ignore
        raise AttributeError(
            f"Requested schedule data has not been read or does not exist"
            f"{self._schedule_qualifier(scheduleId)}. Make sure to read the data first."
        )


if __name__ == "__main__":
    with RSK("../test.rsk") as rsk:
        pass
