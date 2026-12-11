#!/usr/bin/env python3
# Standard/external imports
from __future__ import annotations
from typing import *
import numpy as np
import numpy.ma as ma
import numpy.typing as npt
import gsw
from scipy import interpolate
import re
from operator import attrgetter

# Module imports
from pyrsktools.datatypes import *
from pyrsktools.channels import *
from pyrsktools import utils
from pyrsktools.readers import RSKFullReader
from pyrsktools._rsk._utils import (
    _lookup_parameter,
    _read_offset_from_utc_ms,
    _schedule_has_pressure,
)

if TYPE_CHECKING:
    from pyrsktools import RSK


def _resolve_patm(
    self: RSK,
    patm: Optional[Union[float, Collection[float], Collection[Collection[float]]]],
    schedule_list: List[int],
    data_list: List[npt.NDArray],
) -> List[Union[float, npt.NDArray]]:
    """Resolve patm into a list of per-schedule atmospheric pressure values.

    Returns a list of length len(schedule_list), where each element is either
    a float (scalar patm) or an array (variable patm matching that schedule's data length).
    """
    n_schedules = len(schedule_list)

    # Case 1: None — auto-detect from parameters or use default
    if patm is None:
        default_patm = 10.1325
        for param in self.parameterKeys:
            if param.key == "ATMOSPHERE":
                default_patm = float(param.value)
                break
        return [default_patm] * n_schedules

    # Case 2: scalar float
    if isinstance(patm, (int, float)):
        return [float(patm)] * n_schedules

    # patm is some kind of collection — figure out if it's 1-D or 2-D
    patm_list = list(patm)

    if len(patm_list) == 0:
        raise ValueError("patm collection is empty.")

    # Check if first element is itself a collection (2-D case: list of vectors)
    if hasattr(patm_list[0], "__len__"):
        # Case 4: list of collections, one per schedule
        if len(patm_list) != n_schedules:
            raise ValueError(
                f"When patm is a list of collections, its length ({len(patm_list)}) must match "
                f"the number of schedules ({n_schedules})."
            )
        for i, (pv, data) in enumerate(zip(patm_list, data_list)):
            if len(pv) != len(data):  # type: ignore
                raise ValueError(
                    f"patm vector for schedule {schedule_list[i]} has length {len(pv)}, "  # type: ignore
                    f"but schedule data has length {len(data)}."
                )
        return patm_list  # type: ignore

    # Case 3: 1-D collection of floats — variable patm for a single schedule
    if n_schedules != 1:
        raise ValueError(
            f"A single patm vector was provided, but {n_schedules} schedules are selected. "
            f"Either provide one patm vector per schedule (list of lists), or specify a single schedule."
        )
    if len(patm_list) != len(data_list[0]):
        raise ValueError(
            f"patm vector length ({len(patm_list)}) does not match "
            f"schedule data length ({len(data_list[0])})."
        )
    return [patm_list]  # type: ignore


def derivesalinity(
    self: RSK,
    seawaterLibrary: str = "TEOS-10",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate practical salinity.

    Args:
        seawaterLibrary (str, optional): which underlying library this method should utilise. Current support includes: "TEOS-10".
            Defaults to "TEOS-10".
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule. Possible inputs can be "wave", ["wave", "continuous"], etc.

    Calculates salinity from measurements of conductivity, temperature, and sea pressure, using the TEOS-10 GSW function ``gsw_SP_from_C``.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata
    in :obj:`.RSK.channels` is updated.
    It requires the current RSK instance to be populated with conductivity, temperature, and pressure data.

    If there is already a salinity channel present, this method replaces the values with a new calculation of salinity.

    Sea pressure dependency: if the sea pressure channel is absent, this method auto-derives it via
    :meth:`RSK.deriveseapressure` using the default atmospheric pressure (usually 10.1325 dbar) and emits a
    ``UserWarning``. If the sea pressure channel exists but is entirely NaN, a ``ValueError`` is raised instead of
    auto-deriving. To control the atmospheric pressure, call :meth:`RSK.deriveseapressure` (with ``patm=...``) first.
    On v3.x files, where derived columns are pre-created as all-NaN, derive sea pressure before calling this method.

    Example:

    >>> rsk.derivesalinity()
    ... # Optional arguments
    ... rsk.derivesalinity(seawaterLibrary="TEOS-10")
    ... # derive for a specific schedule by label
    ... rsk.derivesalinity(schedules="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Conductivity, Temperature])

    self.requireseapressure()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Conductivity.longName, Temperature.longName, SeaPressure.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        if seawaterLibrary == "TEOS-10":
            salinity = gsw.SP_from_C(
                data[Conductivity.longName],
                data[Temperature.longName],
                data[SeaPressure.longName],
            )
        else:
            raise ValueError(f"Invoked with unsupported seawater library: {seawaterLibrary}")

        self.appendchannel(Salinity, salinity, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Practical Salinity derived using {seawaterLibrary} library{self._schedule_qualifier(scheduleId)}"
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(Salinity, schedule_list)


def deriveseapressure(
    self: RSK,
    patm: Optional[Union[float, Collection[float], Collection[Collection[float]]]] = None,
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate sea pressure.

    Args:
        patm: atmospheric pressure for calculating sea pressure.
            None (default) applies the imported barometer's per-sample pressure when one
            is attached (see :meth:`.RSK.importbarometer`); otherwise auto-detects from
            instrument parameters, or uses 10.1325 dbar.
            A single float is applied to all schedules. A 1-D collection of floats provides
            variable patm for a single schedule (length must match that schedule's data length;
            error if multiple schedules selected). A list of collections provides one patm vector
            per schedule, positionally matched to ``schedules``.
        schedules (Union[str, Collection[str]], optional): which schedule(s) to derive for.
            Defaults to "all", which means every available schedule.

    Calculates sea pressure from pressure and atmospheric pressure.
    If there is already a sea pressure channel present, the function replaces it.
    When ``patm`` is None and no atmospheric pressure is found in the instrument parameters, a default of 10.1325 dbar
    is assumed. Salinity- and sea-pressure-dependent derivations (e.g. derivesalinity, derivedepth, derivesoundspeed)
    will auto-invoke this method with that default (emitting a ``UserWarning``) when the sea pressure channel is absent;
    call this method first with ``patm=...`` to control the value.

    Example:

    >>> rsk.deriveseapressure()
    ... rsk.deriveseapressure(patm=10.1)
    ... rsk.deriveseapressure(patm=10.1, schedules="s.CTD")
    ... # Variable patm per schedule
    ... rsk.deriveseapressure(
    ...     patm=[patm_vector_ctd, patm_vector_odo],
    ...     schedules=["s.CTD", "s.ODO"],
    ... )
    """
    self.dataexistsorerror()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Pressure.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    used_barometer = False
    if patm is None and self.barometer is not None and len(self.barometerData) > 0:
        # Build per-schedule patm vectors from self.barometerData by joining on
        # the same key used when the barometer was imported:
        #   key = data['timestamp'].astype('int64') + marine_offset_ms
        # datetime64[ms].astype('int64') is already in milliseconds — no
        # truncation needed.  _read_offset_from_utc_ms applies the correct sign
        # (OFFSET_FROM_UTC = -4 → correction = +14 400 000 ms).
        used_barometer = True
        marine_offset_ms = _read_offset_from_utc_ms(self)
        bdata_by_ts = {bd.timestamp: bd.pressure for bd in self.barometerData}
        # The constant-atmosphere patm each schedule would use with no barometer
        # (instrument ATMOSPHERE parameter, else 10.1325 dbar). Used as the
        # fallback for pressure-bearing schedules the barometer does not cover.
        default_patm_per_schedule = _resolve_patm(self, None, schedule_list, data_list)
        patm_per_schedule: List[Union[float, npt.NDArray]] = []
        for i, data in enumerate(data_list):
            native_ms = data["timestamp"].astype("int64")
            key_arr = native_ms + marine_offset_ms
            patm_vec = np.array(
                [bdata_by_ts.get(int(k), np.nan) for k in key_arr.tolist()],
                dtype="float64",
            )
            # barometerData only carries rows for the schedule importbarometer
            # corrected (the first pressure-bearing one), so every join misses for
            # any *other* pressure-bearing schedule and its patm_vec comes back
            # all-NaN. Leaving it NaN would wipe out that schedule's sea pressure
            # entirely; instead fall back to the constant default patm for the
            # missed samples, so the schedule is "left uncorrected" (as
            # importbarometer warns) rather than destroyed (RSKTOOLS-482 review).
            # Schedules that genuinely carry no pressure keep NaN patm (their sea
            # pressure is NaN regardless), so the fallback is gated on
            # _schedule_has_pressure.
            nan_mask = np.isnan(patm_vec)
            if nan_mask.any() and _schedule_has_pressure(data):
                patm_vec = patm_vec.copy()
                patm_vec[nan_mask] = default_patm_per_schedule[i]
            patm_per_schedule.append(patm_vec)
    else:
        if patm is None and self.barometer is not None:
            # A barometer is attached but barometerData is empty (e.g. a partial
            # or hand-edited file): fall back to the constant-atmosphere path
            # rather than emitting all-NaN sea pressure.
            self.printwarning(
                "A barometer is attached but barometerData is empty; deriving sea "
                "pressure with constant atmospheric pressure instead."
            )
        # Resolve patm into a per-schedule list (original path)
        patm_per_schedule = _resolve_patm(self, patm, schedule_list, data_list)

    # Compute for each schedule
    for data, scheduleId, schedule_patm in zip(data_list, schedule_list, patm_per_schedule):
        if self.channelexists(Pressure):
            seapressure = data[Pressure.longName] - schedule_patm
        elif self.channelexists(BprPressure):
            seapressure = data[BprPressure.longName] - schedule_patm
        else:
            self.printwarning("No pressure channel available, sea pressure will be set to 0.")
            seapressure = np.zeros(data.size, "float64")

        self.appendchannel(SeaPressure, seapressure, 0, 1, scheduleId=scheduleId)

        if used_barometer:
            schedule_label = self.schedules[scheduleId - 1].label if self.scheduleNumber > 1 else ""
            schedule_tag = f" for schedule {schedule_label}" if schedule_label else ""
            self.appendlog(f"Sea pressure{schedule_tag} derived using imported barometer")
        elif hasattr(schedule_patm, "__len__"):
            self.appendlog(
                f"Sea pressure calculated using variable atmospheric pressure values{self._schedule_qualifier(scheduleId)}."
            )
        else:
            self.appendlog(
                f"Sea pressure calculated using an atmospheric pressure of {schedule_patm} dbar{self._schedule_qualifier(scheduleId)}."
            )

    # assign nan to schedules not calculated for
    self.appendnanchannel(SeaPressure, schedule_list)


def derivedepth(
    self: RSK,
    latitude: float = 45.0,
    seawaterLibrary: str = "TEOS-10",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate depth from pressure.

    Args:
        latitude (float, optional): latitude of the pressure measurement in decimal degrees. Defaults to 45.0.
        seawaterLibrary (str, optional): which underlying library this method should utilise. Current support includes: "TEOS-10".
            Defaults to "TEOS-10".
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule.

    Calculates depth from pressure.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.
    If there is already a depth channel present, this method replaces the values with the new calculation of depth.

    Sea pressure dependency: if the sea pressure channel is absent, it is auto-derived via
    :meth:`.RSK.deriveseapressure` using the default atmospheric pressure (10.1325 dbar) and a ``UserWarning`` is emitted.
    If the sea pressure channel exists but is entirely NaN, a ``ValueError`` is raised instead of auto-deriving.
    To use a different atmospheric pressure, call :meth:`.RSK.deriveseapressure` (with ``patm=...``) first.

    Example:

    >>> rsk.derivedepth()
    ... # Optional arguments
    ... rsk.derivedepth(latitude=45.34, seawaterLibrary="TEOS-10")
    ... # derive for a specific schedule by label
    ... rsk.derivedepth(schedules="wave")
    """
    self.dataexistsorerror()

    self.requireseapressure()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [SeaPressure.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        if seawaterLibrary == "TEOS-10":
            depth = -gsw.z_from_p(data[SeaPressure.longName], latitude)
        else:
            raise ValueError(f"Invoked with unsupported seawater library: {seawaterLibrary}")

        self.appendchannel(Depth, depth, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Depth calculated using the {seawaterLibrary} library and a latitude of {latitude} degrees{self._schedule_qualifier(scheduleId)}"
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(Depth, schedule_list)


def derivevelocity(
    self: RSK, windowLength: int = 3, schedules: Union[str, Collection[str]] = "all"
) -> None:
    """Calculate velocity from depth and time.

    Args:
        windowLength (int, optional): length of the running average filter window applied to depth. Defaults to 3.
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule.

    Calculates profiling velocity from depth and time.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.
    It requires the current RSK instance to be populated with depth (see :meth:`.RSK.derivedepth`).
    The depth channel is smoothed with a running average of length windowLength to reduce noise,
    and then the smoothed depth is differentiated with respect to time to obtain a profiling speed.

    If there is already a velocity channel present, this method replaces the velocity values with the new calculation.

    If there is not a velocity channel but depth is present, this method adds the velocity channel metadata
    to :obj:`.RSK.channels` and calculates velocity based on the values in the depth column.

    Example:

    >>> rsk.derivevelocity()
    ... # Optional arguments
    ... rsk.derivevelocity(windowLength=5)
    ... # derive for a specific schedule by label
    ... rsk.derivevelocity(schedules="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Depth])

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Depth.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        depth = utils.runavg(data[Depth.longName], windowLength, "nan")
        velocity = utils.calculatevelocity(depth, data["timestamp"])

        self.appendchannel(Velocity, velocity, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Profiling velocity calculated from depth, filtered with a windowLength of {windowLength} samples{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(Velocity, schedule_list)


def deriveC25(
    self: RSK,
    alpha: float = 0.0191,
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate specific conductivity at 25 degrees Celsius in units of µS/cm.

    Args:
        alpha (float, optional):  temperature sensitivity coefficient. Defaults to 0.0191 deg C⁻¹.
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule.

    Computes the specific conductivity in µS/cm at 25 degrees Celsius given the conductivity in mS/cm and temperature in degrees Celsius.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.

    The calculation uses the Standard Methods for the Examination of Water and Waste Water (eds. Clesceri et. al.), 20th edition, 1998.
    The default temperature sensitivity coefficient, alpha, is 0.0191 deg C-1. Considering that the coefficient can range depending on
    the ionic composition of the water. The coefficient is made customisable.

    Example:

    >>> rsk.deriveC25()
    ... # Optional arguments
    ... rsk.deriveC25(alpha=0.0191)
    ... # derive for a specific schedule by label
    ... rsk.deriveC25(schedules="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Conductivity, Temperature])

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Conductivity.longName, Temperature.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        conductivity = data[Conductivity.longName]
        temperature = data[Temperature.longName]
        # Derive specific conductivity
        specificConductivity = conductivity / (1 + alpha * (temperature - 25))
        specificConductivity *= 1000  # Convert unit from mS/cm to µS/cm

        self.appendchannel(SpecificConductivity, specificConductivity, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Specific conductivity at 25 degrees Celsius derived using a temperature sensitivity coefficient of {alpha} deg C⁻¹{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(SpecificConductivity, schedule_list)


def deriveBPR(self: RSK, schedules: Union[str, Collection[str]] = "all") -> None:
    """Convert bottom pressure recorder frequencies to temperature and pressure using calibration coefficients.

    Args:
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule. Possible inputs can be "wave", ["wave", "continuous"], etc.

    Loggers with bottom pressure recorder (BPR) channels are equipped with a Paroscientific, Inc. pressure transducer.
    The logger records the temperature and pressure output frequencies from the transducer. RSK files of type ``full`` contain only
    the frequencies, whereas RSK files of type ``EPdesktop`` contain the transducer frequencies for pressure and temperature, as well
    as the derived pressure and temperature.

    This method derives temperature and pressure from the transducer frequency channels for ``full`` files. It implements the
    calibration equations developed by Paroscientific, Inc. to derive pressure and temperature.
    Both results are added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.

    Example:

    >>> rsk.deriveBPR()
    ... # derive for a specific schedule by label
    ... rsk.deriveBPR(schedules="wave")
    """
    self.dataexistsorerror()

    if self.dbInfo.type != RSKFullReader.TYPE:
        raise ValueError(
            f"Only files of type '{RSKFullReader.TYPE}' need derivation for BPR pressure and temperature"
        )

    parosPCal = [c for c in self.calibrations if c.equation == "deri_bprpres"]
    parosTCal = [c for c in self.calibrations if c.equation == "deri_bprtemp"]

    assert len(parosPCal) == len(parosTCal)

    # Total number of Paros sensors (BPR and barometer)
    nParos = len(parosPCal)
    # Per-call BPR sensor index. Start at 0 (not the count of existing
    # bpr_pressure* channels) so that calling deriveBPR() repeatedly on the same
    # RSK regenerates the same bpr_pressure0/bpr_pressure1/... names and overwrites
    # the previous derivation in place. Counting existing channels here made the
    # suffix climb every call (bpr_pressure0/1, then 2/3, 4/5, ...), accumulating
    # stale channels on multi-Digiquartz BPRs instead of re-deriving idempotently.
    nBPR = 0  # updated further in the loop, one step per BPR sensor

    # Loop over sensors that require application of calibration coefficients.
    # Each Paros has two channels, P and T.

    for i in range(nParos):
        pCal, tCal = parosPCal[i], parosTCal[i]

        u0 = tCal.x[0]
        y1, y2, y3 = tCal.x[1], tCal.x[2], tCal.x[3]

        c1, c2, c3 = pCal.x[1], pCal.x[2], pCal.x[3]
        d1, d2 = pCal.x[4], pCal.x[5]
        t1, t2, t3, t4, t5 = pCal.x[6], pCal.x[7], pCal.x[8], pCal.x[9], pCal.x[10]

        # Get channel names relating to calibration data, then use them to index into self.data,
        # which are the measure periods for T and P
        pChannel = [c for c in self.channels if c.channelID == pCal.n[0]][0]
        tChannel = [c for c in self.channels if c.channelID == pCal.n[1]][0]
        schedule_list = self._resolve_schedules(schedules)
        # getrefdataset/filldataset match columns by longName string; passing the
        # Channel objects matched nothing (dropping the period columns) and crashed
        # the multischedule path with "no field of name ...".
        channel_list = [pChannel.longName, tChannel.longName]

        # Fetch the required data for each schedule
        if self.scheduleNumber > 1:
            dataref = self.getrefdataset(channel_list)
            data_list = self.filldataset(schedule_list, channel_list, dataref)
        else:
            data_list = [self.data]

        # Determine derived channel types based on calibration channel shortNames
        if pChannel.shortName == "peri00":
            derivedPChannel = BprPressure
        elif pChannel.shortName == "baro00":
            derivedPChannel = BarometerPressure
        elif pChannel.shortName == "peri02":
            derivedPChannel = BprPressure
        else:
            raise ValueError(f"Unknown pressure channel shortName: {pChannel.shortName}")

        if tChannel.shortName == "peri01":
            derivedTChannel = BprTemperature
        elif tChannel.shortName == "baro01":
            derivedTChannel = BarometerTemperature
        elif tChannel.shortName == "peri03":
            derivedTChannel = BprTemperature
        else:
            raise ValueError(f"Unknown temperature channel shortName: {tChannel.shortName}")

        if nParos > 1 and derivedPChannel == BprPressure:
            derivedPChannel = derivedPChannel.withnewname(f"{derivedPChannel.longName}{nBPR}")
            derivedTChannel = derivedTChannel.withnewname(f"{derivedTChannel.longName}{nBPR}")
            nBPR += 1

        # Compute for each schedule
        for data, scheduleId in zip(data_list, schedule_list):
            presPeriod = data[pChannel.longName]
            tPeriod = data[tChannel.longName]

            # BPR temp and pres derivation calculations
            U = (tPeriod / (1e6)) - u0
            temp = y1 * U + y2 * U * U + y3 * U * U * U

            C = c1 + c2 * U + c3 * U * U
            D = d1 + d2 * U
            T0 = t1 + t2 * U + t3 * U * U + t4 * U * U * U + t5 * U * U * U * U
            Tsquare = (presPeriod / (1e6)) * (presPeriod / (1e6))
            Pres = C * (1 - ((T0 * T0) / (Tsquare))) * (1 - D * (1 - ((T0 * T0) / (Tsquare))))
            pres = Pres * 0.689476  # convert from PSI to dbar

            self.appendchannel(derivedPChannel, pres, 0, 1, scheduleId=scheduleId)
            self.appendchannel(derivedTChannel, temp, 0, 1, scheduleId=scheduleId)
            # assign nan to schedules not calculated for
            self.appendnanchannel(derivedPChannel, schedule_list)
            self.appendnanchannel(derivedTChannel, schedule_list)

            self.appendlog(
                f"BPR temperature and pressure derived from period data{self._schedule_qualifier(scheduleId)}."
            )


def _deriveconcentration(
    self: RSK,
    unit: str,
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    validUnits = {"µmol/l", "ml/l", "mg/l"}

    # Normalise the input: replace 'u' with 'µ' and convert to lowercase
    unit = unit.lower().replace("u", "µ")

    if unit not in validUnits:
        raise ValueError(
            f"Invalid unit specified for O2 concentration calculation: {unit}. Expected one of: {', '.join(validUnits)}."
        )

    self.channelsexistorerror([Temperature, DissolvedO2Saturation])
    self.requiresalinity()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Temperature.longName, Salinity.longName, DissolvedO2Saturation.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        temperature = data[Temperature.longName]
        salinity = data[Salinity.longName]
        saturation = data[DissolvedO2Saturation.longName]

        # Derive concentration using the Weiss equation.
        a1, a2, a3, a4 = -173.42920, 249.63390, 143.34830, -21.84920
        b1, b2, b3 = -0.0330960, 0.0142590, -0.00170

        temperature = (temperature * 1.00024 + 273.15) / 100.0
        concentration = (
            saturation
            * np.exp(
                a1
                + a2 / temperature
                + a3 * np.log(temperature)
                + a4 * temperature
                + salinity * (b1 + b2 * temperature + b3 * temperature * temperature)
            )
            / 100.0
        )
        # Weiss equation gives us concentration in ml/l, convert if necessary depending on unit
        if unit == "µmol/l":
            concentration *= 44.659
        elif unit == "mg/l":
            concentration *= 1.4276
        else:  # ml/l
            pass

        # Create custom channel instead of the hardcoded one from channels.py
        # that specifies the correct unit.
        channel = Channel(
            shortName="doxy27",
            longName="dissolved_o2_concentration",
            units=unit,
            _dbName="Dissolved O₂ concentration",
        )
        self.appendchannel(channel, concentration, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"O2 concentration in units of {unit} derived from measured O2 saturation{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(channel, schedule_list)


def _derivesaturation(
    self: RSK,
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    self.channelsexistorerror([Temperature, DissolvedO2Concentration])
    self.requiresalinity()

    # This should never fail if the DissolvedO2Concentration channel exists
    # in self.data (checked by channelsexistorerror() above)
    try:
        unit = [c.units for c in self.channels if c.longName == DissolvedO2Concentration.longName][
            0
        ]
    except Exception:
        raise ValueError(
            f'Channel required for calculation missing in RSK.channels: "{DissolvedO2Concentration.longName}"'
        )
    # Normalise the unit case (e.g. the SI-standard "µmol/L" -> "µmol/l") so the
    # unit match below is case-insensitive, matching _deriveconcentration.
    unit = unit.lower()
    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Temperature.longName, Salinity.longName, DissolvedO2Concentration.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        temperature = data[Temperature.longName]
        salinity = data[Salinity.longName]
        concentration = data[DissolvedO2Concentration.longName]

        # Derive saturation using the Gorcia and Gordon equation
        ga0, ga1, ga2, ga3, ga4, ga5 = 2.00856, 3.22400, 3.99063, 4.80299, 9.78188e-1, 1.71069
        gb0, gb1, gb2, gb3 = -6.24097e-3, -6.93498e-3, -6.90358e-3, -4.29155e-3
        gc0 = -3.11680e-7

        temperature = np.log((298.15 - temperature) / (273.15 + temperature))
        coef = np.exp(
            ga0
            + temperature
            * (
                ga1
                + temperature
                * (ga2 + temperature * (ga3 + temperature * (ga4 + ga5 * temperature)))
            )
            + salinity * (gb0 + temperature * (gb1 + temperature * (gb2 + temperature * gb3)))
            + salinity * salinity * gc0
        )

        if unit == "µmol/l":
            saturation = (2.2414) * concentration / coef
        elif unit == "ml/l":
            saturation = (2.2414 / 44.659) * concentration / coef
        elif unit == "mg/l":
            saturation = (1.4276 * 2.2414 / 44.659) * concentration / coef
        else:
            raise ValueError(f"Invalid/unsupported unit for O2 concentration: {unit}")

        self.appendchannel(DissolvedO2Saturation, saturation, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"O2 saturation in units of {DissolvedO2Saturation.units} derived from measured O2 concentration{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(DissolvedO2Saturation, schedule_list)


def deriveO2(
    self: RSK,
    toDerive: str = "concentration",
    unit: str = "µmol/l",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Derives dissolved oxygen concentration or saturation.

    Args:
        toDerive (str, optional):  O2 variable to derive, should only be "saturation" or "concentration". Defaults to "concentration".
        unit (str, optional): unit of derived O2 concentration, valid inputs include "µmol/l", "ml/l", or "mg/l". Defaults to "µmol/l".
            Only effective when toDerive is concentration.
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule. Possible inputs can be "wave", ["wave", "continuous"], etc.

    Derives dissolved O2 concentration from measured dissolved O2 saturation using R.F. Weiss (1970), or conversely,
    derives dissolved O2 saturation from measured dissolved O2 concentration using Garcia and Gordon (1992).
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.

    Salinity dependency: this method requires a populated salinity channel. Salinity is never auto-derived, so if the
    salinity channel is absent or entirely NaN, a ``ValueError`` is raised. Derive it first with
    :meth:`.RSK.derivesalinity` (which itself needs conductivity and temperature). On v3.x files, where derived columns
    are pre-created as all-NaN, derive in order: deriveseapressure -> derivesalinity -> deriveO2.

    References:
        * R.F. Weiss, The solubility of nitrogen, oxygen and argon in water and seawater, Deep-Sea Res., 17 (1970), pp. 721-735
        * H.E. Garc, L.I. Gordon, Oxygen solubility in seawater: Better fitting equations, Limnol. Oceanogr., 37 (6) (1992), pp. 1307-1312

    Example:

    >>> rsk.deriveO2()
    ... # Optional arguments
    ... rsk.deriveO2(toDerive="saturation", unit="ml/l")
    ... # derive for a specific schedule by label
    ... rsk.deriveO2(schedules="wave")
    """
    self.dataexistsorerror()

    validDerives = {"concentration", "saturation"}
    if toDerive not in validDerives:
        raise ValueError(
            f"Invalid value for argument 'toDerive': {toDerive}. Expected one of: {', '.join(validDerives)}."
        )

    if toDerive == "concentration":
        self._deriveconcentration(unit, schedules)
    else:
        self._derivesaturation(schedules)


def _castsegments(self: RSK, timestamp: npt.NDArray) -> List[npt.NDArray]:
    """Split a series into independently processed segments.

    Each cast is one segment (holding all of its samples, including the
    turning sample it shares with the neighbouring cast), and each run of
    samples outside any cast is another. Without casts, the whole series is
    a single segment. Casts come first, in order of their start time, so
    writing the segments in order lets the later cast own a shared sample;
    the runs outside casts share no samples with them.
    """
    inCast = np.zeros(timestamp.size, dtype=bool)
    segments = []
    casts = sorted(self.getregionsbytypes(RegionCast), key=attrgetter("tstamp1"))
    for cast in casts:
        indices = np.flatnonzero((timestamp >= cast.tstamp1) & (timestamp <= cast.tstamp2))
        inCast[indices] = True
        segments.append(indices)

    outside = np.flatnonzero(~inCast)
    if outside.size > 0:
        runs = np.split(outside, np.flatnonzero(np.diff(outside) > 1) + 1)
        segments.extend(runs)

    return [s for s in segments if s.size > 0]


def _buoyancyfrequencysquared(
    salinity: npt.NDArray, temperature: npt.NDArray, seaPressure: npt.NDArray, latitude: float
) -> npt.NDArray:
    """N^2 (TEOS-10) at each sample of one contiguous segment."""
    if seaPressure.size < 3:
        # Fewer than two midpoints: nothing to interpolate from.
        return np.full(seaPressure.size, np.nan)

    absoluteSalinity = gsw.SR_from_SP(salinity)  # Assume SA ~= SR
    conservativeTemperature = gsw.CT_from_t(absoluteSalinity, temperature, seaPressure)
    buoyancyMid, pressureMid = gsw.Nsquared(
        absoluteSalinity, conservativeTemperature, seaPressure, latitude
    )
    buoyancy: npt.NDArray = interpolate.interp1d(
        ma.getdata(pressureMid),
        ma.getdata(buoyancyMid),
        kind="linear",
        fill_value="extrapolate",
    )(ma.getdata(seaPressure))
    return buoyancy


def derivebuoyancy(
    self: RSK,
    latitude: float = 45.0,
    seawaterLibrary: str = "TEOS-10",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate buoyancy frequency N^2 and stability E.

    Args:
        latitude (float, optional):  latitude in decimal degrees north [-90 ... +90]. Defaults to 45.0.
        seawaterLibrary (str, optional): which underlying library this method should utilise. Current support includes: "TEOS-10". Defaults to "TEOS-10".
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule. Possible inputs can be "wave", ["wave", "continuous"], etc.

    Derives buoyancy frequency and stability using the TEOS-10 GSW toolbox library.
    When the data contains casts (see :meth:`.RSK.computeprofiles`), each cast is computed on its own samples only,
    as is each stretch of data between casts; without casts, the whole time series is computed at once.
    The turning sample shared by two consecutive casts takes the value computed for the later cast.
    A cast or stretch with fewer than 3 samples, or without valid salinity, gives NaN rather than values borrowed
    from other casts.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.
    Dependencies: this method needs populated salinity and sea pressure channels. Salinity is never auto-derived, so an
    absent or entirely-NaN salinity channel raises a ``ValueError`` (derive it first with :meth:`.RSK.derivesalinity`).
    Sea pressure, if absent, is auto-derived via :meth:`.RSK.deriveseapressure` with the default atmospheric pressure and
    a ``UserWarning`` is emitted; if it exists but is entirely NaN, a ``ValueError`` is raised instead. On v3.x files,
    where derived columns are pre-created as all-NaN, derive in order: deriveseapressure -> derivesalinity -> derivebuoyancy.

    .. note::

        The Absolute Salinity anomaly is taken to be zero to simplify the calculation.

    Example:

    >>> rsk.derivebuoyancy()
    ... # Optional arguments
    ... rsk.derivebuoyancy(latitude=45.34)
    ... # derive for a specific schedule by label
    ... rsk.derivebuoyancy(schedules="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Temperature])
    self.requiresalinity()
    self.requireseapressure()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Temperature.longName, Salinity.longName, SeaPressure.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    if seawaterLibrary != "TEOS-10":
        raise ValueError(f"Invoked with unsupported seawater library: {seawaterLibrary}")

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        temperature = data[Temperature.longName]
        salinity = data[Salinity.longName]
        seaPressure = data[SeaPressure.longName]

        # N^2 comes from differences between neighbouring samples, so it is
        # computed within each cast (and each stretch between casts) on its
        # own; otherwise a sample would pick up values from other casts that
        # passed the same pressure. Casts are written in order of start time,
        # so the turning sample shared by two casts takes the later cast's
        # value.
        buoyancy = np.full(seaPressure.size, np.nan)
        for segment in _castsegments(self, data["timestamp"]):
            buoyancy[segment] = _buoyancyfrequencysquared(
                salinity[segment], temperature[segment], seaPressure[segment], latitude
            )
        stability = buoyancy / gsw.grav(latitude, seaPressure)

        self.appendchannel(BuoyancyFrequencySquared, buoyancy, 0, 1, scheduleId=scheduleId)
        self.appendchannel(Stability, stability, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Buoyancy frequency squared and stability derived using the {seawaterLibrary} library{self._schedule_qualifier(scheduleId)}."
        )
    # assign nan to schedules not calculated for
    self.appendnanchannel(BuoyancyFrequencySquared, schedule_list)
    self.appendnanchannel(Stability, schedule_list)


def _deriveSA(
    salinity: npt.NDArray,
    seaPressure: npt.NDArray,
    latitude: Optional[Union[float, Collection[float]]] = None,
    longitude: Optional[Union[float, Collection[float]]] = None,
) -> npt.NDArray:
    # Assume _checkLatLong() has been called before this,
    # that method ensures that if we have latitude we also have longitude
    hasCoord = latitude is not None

    if hasCoord:
        return gsw.SA_from_SP(salinity, seaPressure, longitude, latitude)  # type: ignore
    else:
        # Assume SA ~= SR
        return gsw.SR_from_SP(salinity)  # type: ignore


def _checkLatLong(
    data: npt.NDArray,
    latitude: Optional[Union[float, Collection[float]]],
    longitude: Optional[Union[float, Collection[float]]],
) -> None:
    """Validate latitude/longitude inputs.

    Rules:
    - If either latitude or longitude is a sequence, both must be sequences of equal length and match len(data).
    - If both are scalars, accept any numeric values including 0.
    - If one is provided and the other is None, raise a clear error.
    - If both are None, that's acceptable (coordinates absent).
    """

    def _is_sequence(x: Any) -> bool:
        return hasattr(x, "__len__") and not isinstance(x, (str, bytes))

    lat_is_seq = _is_sequence(latitude)
    lon_is_seq = _is_sequence(longitude)

    # Sequence handling
    if lat_is_seq or lon_is_seq:
        if not (lat_is_seq and lon_is_seq):
            raise ValueError("Type of latitude and longitude do not match")
        from typing import Sized, cast

        lat_len = len(cast(Sized, latitude))
        lon_len = len(cast(Sized, longitude))
        if lat_len != len(data):
            raise ValueError(
                f"Expected input latitude length ({lat_len}) to be the same as RSK.data length ({len(data)})"
            )
        if lon_len != len(data):
            raise ValueError(
                f"Expected input longitude length ({lon_len}) to be the same as RSK.data length ({len(data)})"
            )
        return

    # Scalar / None handling
    lat_missing = latitude is None
    lon_missing = longitude is None
    if lat_missing ^ lon_missing:
        if lat_missing:
            raise ValueError("Missing latitude values")
        else:
            raise ValueError("Missing longitude values")
    # Both None or both scalar: accept
    return


def derivesigma(
    self: RSK,
    latitude: Optional[Union[float, Collection[float]]] = None,
    longitude: Optional[Union[float, Collection[float]]] = None,
    seawaterLibrary: str = "TEOS-10",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate potential density anomaly.

    Args:
        latitude (Union[float, Collection[float]], optional):  latitude(s) in decimal degrees north. Defaults to None.
        longitude (Union[float, Collection[float]], optional): longitude(s) in decimal degrees east. Defaults to None.
        seawaterLibrary (str, optional): which underlying library this method should utilise. Current support includes: "TEOS-10". Defaults to "TEOS-10".
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Note in this case it takes lat and lon and applies them to all schedules only if lat/lon is a single float number or its
            length matches every schedule's length. Otherwise you should specify a schedule to work with by specifying a schedule label
            and then provide a matching lat/lon. Defaults to "all", which means every available schedule.

    Derives potential density anomaly using the TEOS-10 GSW toolbox library.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.

    Note that this method also supports a variable latitude and longitude input as a list, when that happens,
    the input list should have the same length of :obj:`RSK.data`.

    The workflow of the function is as below:

    1. Calculate absolute salinity (SA)
        * When latitude and longitude data are available (from the optional input),
          this method will call ``SA = gsw_SA_from_SP(salinity,seapressure,lon,lat)``
        * When latitude and longitude data are absent, this method will call ``SA = gsw_SR_from_SP(salinity)`` assuming that reference
          salinity equals absolute salinity approximately.
    2. Calculate conservative temperature ``pt0 = gsw.CT_from_t(absoluteSalinity, temperature, seaPressure)``
    3. Calculate conservative density anomaly ``sigma0 = gsw.sigma0(absoluteSalinity, conservativeTemperature)``

    Dependencies: this method needs populated salinity and sea pressure channels. Salinity is never auto-derived, so an
    absent or entirely-NaN salinity channel raises a ``ValueError`` (derive it first with :meth:`.RSK.derivesalinity`).
    Sea pressure, if absent, is auto-derived via :meth:`.RSK.deriveseapressure` with the default atmospheric pressure and
    a ``UserWarning`` is emitted; if it exists but is entirely NaN, a ``ValueError`` is raised instead. On v3.x files,
    where derived columns are pre-created as all-NaN, derive in order: deriveseapressure -> derivesalinity -> derivesigma.

    .. image:: /img/RSKderivedensityanomaly.png
        :scale: 100%
        :alt: derive sigma diagram

    Example:

    >>> rsk.derivesigma()
    ... # Optional arguments
    ... rsk.derivesigma(latitude=45.34, longitude=-75.91)
    ... # derive for a specific schedule by label
    ... rsk.derivesigma(schedules="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Temperature])
    # _checkLatLong(self.data, latitude, longitude)

    self.requiresalinity()
    self.requireseapressure()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Temperature.longName, Salinity.longName, SeaPressure.longName]
    # Reuse an existing Absolute Salinity channel only if it is present AND
    # populated; if so, include it in the fetched columns so the per-schedule
    # data actually carries it (otherwise reading data[AbsoluteSalinity] raises).
    useExistingSA = self.channelexists(AbsoluteSalinity) and not self.channelallnan(
        AbsoluteSalinity
    )
    if useExistingSA:
        channel_list.append(AbsoluteSalinity.longName)

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        _checkLatLong(data, latitude, longitude)
        temperature = data[Temperature.longName]
        salinity = data[Salinity.longName]
        seaPressure = data[SeaPressure.longName]

        if seawaterLibrary == "TEOS-10":
            if useExistingSA:
                absoluteSalinity = data[AbsoluteSalinity.longName]
            else:
                absoluteSalinity = _deriveSA(salinity, seaPressure, latitude, longitude)

            conservativeTemperature = gsw.CT_from_t(absoluteSalinity, temperature, seaPressure)
            densityAnomaly = gsw.sigma0(absoluteSalinity, conservativeTemperature)
        else:
            raise ValueError(f"Invoked with unsupported seawater library: {seawaterLibrary}")

        self.appendchannel(DensityAnomaly, densityAnomaly, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Potential density anomal derived using the {seawaterLibrary} library{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(DensityAnomaly, schedule_list)


def deriveSA(
    self: RSK,
    latitude: Optional[Union[float, Collection[float]]] = None,
    longitude: Optional[Union[float, Collection[float]]] = None,
    seawaterLibrary: str = "TEOS-10",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate absolute salinity.

    Args:
        latitude (Union[float, Collection[float]]): latitude(s) in decimal degrees north.  Defaults to None.
        longitude (Union[float, Collection[float]]): longitude(s) in decimal degrees east.  Defaults to None.
        seawaterLibrary (str, optional): which underlying library this method should utilise. Current support includes: "TEOS-10". Defaults to "TEOS-10".
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Note in this case it takes lat and lon and applies them to all schedules only if lat/lon is a single float number or its
            length matches every schedule's length. Otherwise you should specify a schedule to work with by specifying a schedule label
            and then provide a matching lat/lon. Defaults to "all", which means every available schedule.

    Derives absolute salinity using the TEOS-10 GSW toolbox.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.
    The workflow of the function depends on if GPS information is available:

    1. When latitude and longitude data are available (from the optional input),
       this method will call ``SA = gsw_SA_from_SP(salinity,seapressure,lon,lat)``
    2. When latitude and longitude data are absent, this method will call ``SA = gsw_SR_from_SP(salinity)`` assuming that reference
       salinity equals absolute salinity approximately.

    Dependencies: this method needs populated salinity and sea pressure channels. Salinity is never auto-derived, so an
    absent or entirely-NaN salinity channel raises a ``ValueError`` (derive it first with :meth:`.RSK.derivesalinity`).
    Sea pressure, if absent, is auto-derived via :meth:`.RSK.deriveseapressure` with the default atmospheric pressure and
    a ``UserWarning`` is emitted; if it exists but is entirely NaN, a ``ValueError`` is raised instead. On v3.x files,
    where derived columns are pre-created as all-NaN, derive in order: deriveseapressure -> derivesalinity -> deriveSA.

    .. note::

        The latitude/longitude input must be either a single value or a list with the same length of corresponding :obj:`.RSK.dataArrays`.

    Example:

    >>> rsk.deriveSA()
    ... # Optional arguments
    ... rsk.deriveSA(latitude=45.34, longitude=-75.91)
    ... # derive for a specific schedule by label
    ... rsk.deriveSA(schedules="wave")
    """
    self.dataexistsorerror()
    # _checkLatLong(self.data, latitude, longitude)

    self.requiresalinity()
    self.requireseapressure()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Salinity.longName, SeaPressure.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        _checkLatLong(data, latitude, longitude)
        salinity = data[Salinity.longName]
        seaPressure = data[SeaPressure.longName]

        if seawaterLibrary == "TEOS-10":
            absoluteSalinity = _deriveSA(salinity, seaPressure, latitude, longitude)
        else:
            raise ValueError(f"Invoked with unsupported seawater library: {seawaterLibrary}")

        self.appendchannel(AbsoluteSalinity, absoluteSalinity, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Absolute salinity derived using the {seawaterLibrary} library{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(AbsoluteSalinity, schedule_list)


def derivetheta(
    self: RSK,
    latitude: Optional[Union[float, Collection[float]]] = None,
    longitude: Optional[Union[float, Collection[float]]] = None,
    seawaterLibrary: str = "TEOS-10",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate potential temperature with a reference sea pressure of zero.

    Args:
        latitude (Union[float, Collection[float]]): latitude(s) in decimal degrees north.  Defaults to None.
        longitude (Union[float, Collection[float]]): longitude(s) in decimal degrees east.  Defaults to None.
        seawaterLibrary (str, optional): which underlying library this method should utilise. Current support includes: "TEOS-10". Defaults to "TEOS-10".
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Note in this case it takes lat and lon and applies them to all schedules only if lat/lon is a single float number or its
            length matches every schedule's length. Otherwise you should specify a schedule to work with by specifying a schedule label
            and then provide a matching lat/lon. Defaults to "all", which means every available schedule.

    Derives potential temperature using the TEOS-10 GSW toolbox library.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.
    The workflow of this method is as below:

    1. Calculate absolute salinity (SA)
        * When latitude and longitude data are available (from the optional input),
          this method will call ``SA = gsw_SA_from_SP(salinity,seapressure,lon,lat)``
        * When latitude and longitude data are absent, this method will call ``SA = gsw_SR_from_SP(salinity)`` assuming
          that reference salinity equals absolute salinity approximately.
    2. Calculate potential temperature ``pt0 = gsw_pt0_from_t(absolute salinity,temperature,seapressure)``

    Dependencies: this method needs populated salinity and sea pressure channels. Salinity is never auto-derived, so an
    absent or entirely-NaN salinity channel raises a ``ValueError`` (derive it first with :meth:`.RSK.derivesalinity`).
    Sea pressure, if absent, is auto-derived via :meth:`.RSK.deriveseapressure` with the default atmospheric pressure and
    a ``UserWarning`` is emitted; if it exists but is entirely NaN, a ``ValueError`` is raised instead. On v3.x files,
    where derived columns are pre-created as all-NaN, derive in order: deriveseapressure -> derivesalinity -> derivetheta.

    .. note::

        The latitude/longitude input must be either a single value or a list with the same length of corresponding :obj:`.RSK.dataArrays`.


    Example:

    >>> rsk.derivetheta()
    ... # Optional arguments
    ... rsk.derivetheta(latitude=45.34, longitude=-75.91)
    ... # derive for a specific schedule by label
    ... rsk.derivetheta(schedules="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Temperature])
    # _checkLatLong(self.data, latitude, longitude)

    self.requiresalinity()
    self.requireseapressure()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Temperature.longName, Salinity.longName, SeaPressure.longName]
    # Reuse an existing Absolute Salinity channel only if it is present AND
    # populated; if so, include it in the fetched columns so the per-schedule
    # data actually carries it (otherwise reading data[AbsoluteSalinity] raises).
    useExistingSA = self.channelexists(AbsoluteSalinity) and not self.channelallnan(
        AbsoluteSalinity
    )
    if useExistingSA:
        channel_list.append(AbsoluteSalinity.longName)

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        _checkLatLong(data, latitude, longitude)
        temperature = data[Temperature.longName]
        salinity = data[Salinity.longName]
        seaPressure = data[SeaPressure.longName]

        if seawaterLibrary == "TEOS-10":
            if useExistingSA:
                absoluteSalinity = data[AbsoluteSalinity.longName]
            else:
                absoluteSalinity = _deriveSA(salinity, seaPressure, latitude, longitude)

            potentialTemperature = gsw.pt0_from_t(absoluteSalinity, temperature, seaPressure)
        else:
            raise ValueError(f"Invoked with unsupported seawater library: {seawaterLibrary}")

        self.appendchannel(PotentialTemperature, potentialTemperature, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Potential temperature derived using the {seawaterLibrary} library{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(PotentialTemperature, schedule_list)


def _deriveUnesco(S: npt.NDArray, T: npt.NDArray, SP: npt.NDArray) -> npt.NDArray:
    a = np.array(
        [
            [1.389, -1.262e-2, 7.166e-5, 2.008e-6, -3.21e-8],
            [9.4742e-5, -1.2583e-5, -6.4928e-8, 1.0515e-8, -2.0142e-10],
            [-3.9064e-7, 9.1061e-9, -1.6009e-10, 7.994e-12, 0.0],
            [1.100e-10, 6.651e-12, -3.391e-13, 0.0, 0.0],
        ]
    )

    b = np.array(
        [
            [-1.922e-2, -4.42e-5],
            [7.3637e-5, 1.7950e-7],
        ]
    )

    c = np.array(
        [
            [1402.388, 5.03830, -5.81090e-2, 3.3432e-4, -1.47797e-6, 3.1419e-9],
            [0.153563, 6.8999e-4, -8.1829e-6, 1.3632e-7, -6.1260e-10, 0.0],
            [3.1260e-5, -1.7111e-6, 2.5986e-8, -2.5353e-10, 1.0415e-12, 0.0],
            [-9.7729e-9, 3.8513e-10, -2.3654e-12, 0.0, 0.0, 0.0],
        ]
    )

    d00, d10 = 1.727e-3, -7.9836e-6
    x0 = x1 = x2 = x3 = np.zeros(T.size)

    for i in np.arange(5, -1, -1):
        x0 = x0 * T + c[0, i]

    for i in np.arange(4, -1, -1):
        x1 = x1 * T + c[1, i]

    for i in np.arange(4, -1, -1):
        x2 = x2 * T + c[2, i]

    for i in np.arange(2, -1, -1):
        x3 = x3 * T + c[3, i]

    SP /= 10.0
    cw = x0 + (x1 + (x2 + x3 * SP) * SP) * SP
    x0 = x1 = x2 = x3 = np.zeros(T.size)

    for i in np.arange(4, -1, -1):
        x0 = x0 * T + a[0, i]

    for i in np.arange(4, -1, -1):
        x1 = x1 * T + a[1, i]

    for i in np.arange(3, -1, -1):
        x2 = x2 * T + a[2, i]

    for i in np.arange(2, -1, -1):
        x3 = x3 * T + a[3, i]

    atp = x0 + (x1 + (x2 + x3 * SP) * SP) * SP
    btp = b[0, 0] + b[0, 1] * T + (b[1, 0] + b[1, 1] * T) * SP
    dtp = d00 + d10 * SP
    SS: npt.NDArray = cw + atp * S + btp * np.power(S, 3 / 2) + dtp * np.power(S, 2)

    return SS


def _deriveDelGrosso(S: npt.NDArray, T: npt.NDArray, SP: npt.NDArray) -> npt.NDArray:
    SP = SP * 1.019716 / 10.0  # convert dbar to 1000kg/cm^2
    ct = 5.012285 * T - 5.51184e-2 * np.power(T, 2) + 2.21649e-4 * np.power(T, 3)
    cs = 1.329530 * S + 1.288598e-4 * np.power(S, 2)
    cp = 0.1560592 * SP + 2.449993e-5 * np.power(SP, 2) - 8.833959e-9 * np.power(SP, 3)

    cstp = (
        6.353509e-3 * T * SP
        - 4.383615e-7 * np.power(T, 3) * SP
        - 1.593895e-6 * T * np.power(SP, 2)
        + 2.656174e-8 * np.power(T, 2) * np.power(SP, 2)
        + 5.222483e-10 * T * np.power(SP, 3)
        - 1.275936e-2 * S * T
        + 9.688441e-5 * S * np.power(T, 2)
        - 3.406824e-4 * S * T * SP
        + 4.857614e-6 * np.power(S, 2) * T * SP
        - 1.616745e-9 * np.power(S, 2) * np.power(SP, 2)
    )
    SS: npt.NDArray = 1402.392 + ct + cs + cp + cstp

    return SS


def _deriveWilson(S: npt.NDArray, T: npt.NDArray, SP: npt.NDArray) -> npt.NDArray:
    T = T * 1.00024  # convert t90 to t68
    SP = SP / 100.0  # convert dbar to MPa

    ct = (
        4.5721 * T
        - 4.4532e-2 * np.power(T, 2)
        - 2.6045e-4 * np.power(T, 3)
        + 7.9851e-6 * np.power(T, 4)
    )
    cs = (1.39799 - 1.69202e-3 * (S - 35.0)) * (S - 35.0)
    cp = (
        1.63432 * SP
        - 1.06768e-3 * np.power(SP, 2)
        + 3.73403e-6 * np.power(SP, 3)
        - 3.6332e-8 * np.power(SP, 4)
    )

    cstp = (
        -1.1244e-10 * T
        + 7.7711e-7 * np.power(T, 2)
        + 7.85344e-4 * SP
        - 1.3458e-5 * np.power(SP, 2)
        + 3.2203e-7 * SP * T
        + 1.6101e-8 * np.power(T, 2) * SP
    )
    cstp = cstp * (S - 35.0)
    cstp = (
        cstp
        + SP
        * (
            -1.8974e-3 * T
            + 7.6287e-5 * np.power(T, 2)
            + 4.6176e-7 * np.power(T, 3)
            + np.power(SP, 2) * (-2.6301e-5 * T + 1.9302e-7 * np.power(T, 2))
            - 2.0831e-7 * np.power(SP, 3)
        )
        * T
    )
    SS: npt.NDArray = 1449.14 + ct + cs + cp + cstp

    return SS


def derivesoundspeed(
    self: RSK,
    soundSpeedAlgorithm: str = "UNESCO",
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Calculate the speed of sound.

    Args:
        soundSpeedAlgorithm (str, optional): algorithm to use, with the option of "UNESCO", "DelGrosso", or "Wilson".
            Defaults to "UNESCO".
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule. Possible inputs can be "wave", ["wave", "continuous"], etc.

    Computes the speed of sound using temperature, salinity and pressure data.
    It provides three methods: UNESCO (Chen and Millero), Del Grosso, and Wilson, among which UNESCO is the default.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.

    Dependencies: this method needs populated salinity and sea pressure channels. Salinity is never auto-derived, so an
    absent or entirely-NaN salinity channel raises a ``ValueError`` (derive it first with :meth:`.RSK.derivesalinity`).
    Sea pressure, if absent, is auto-derived via :meth:`.RSK.deriveseapressure` with the default atmospheric pressure and
    a ``UserWarning`` is emitted; if it exists but is entirely NaN, a ``ValueError`` is raised instead. On v3.x files,
    where derived columns are pre-created as all-NaN, derive in order: deriveseapressure -> derivesalinity -> derivesoundspeed.

    References:
        * C-T. Chen and F.J. Millero, Speed of sound in seawater at high pressures (1977) J. Acoust. Soc. Am. 62(5) pp 1129-1135
        * V.A. Del Grosso, New equation for the speed of sound in natural waters (with comparisons to other equations) (1974) J. Acoust. Soc. Am 56(4) pp 1084-1091
        * W. D. Wilson, Equations for the computation of the speed of sound in sea water, Naval Ordnance Report 6906, US Naval Ordnance Laboratory, White Oak, Maryland, 1962.

    Example:

    >>> rsk.derivesoundspeed()
    ... # Optional arguments
    ... rsk.derivesoundspeed(soundSpeedAlgorithm="DelGrosso")
    ... # derive for a specific schedule by label
    ... rsk.derivesoundspeed(schedules="wave")
    """
    self.dataexistsorerror()
    self.channelsexistorerror([Temperature])

    self.requiresalinity()
    self.requireseapressure()

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [Temperature.longName, Salinity.longName, SeaPressure.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        salinity = data[Salinity.longName]
        temperature = data[Temperature.longName]
        seaPressure = data[SeaPressure.longName]

        if soundSpeedAlgorithm == "UNESCO":
            speedOfSound = _deriveUnesco(salinity, temperature, seaPressure)
        elif soundSpeedAlgorithm == "DelGrosso":
            speedOfSound = _deriveDelGrosso(salinity, temperature, seaPressure)
        elif soundSpeedAlgorithm == "Wilson":
            speedOfSound = _deriveWilson(salinity, temperature, seaPressure)
        else:
            raise ValueError(f"Invoked with an unsupported algorithm: {soundSpeedAlgorithm}")

        self.appendchannel(SpeedOfSound, speedOfSound, 0, 1, scheduleId=scheduleId)
        self.appendlog(
            f"Speed of sound derived using the {soundSpeedAlgorithm} algorithm{self._schedule_qualifier(scheduleId)}."
        )

    # assign nan to schedules not calculated for
    self.appendnanchannel(SpeedOfSound, schedule_list)


def deriveA0A(self: RSK, schedules: Union[str, Collection[str]] = "all") -> None:
    """Apply the RBRquartz³ BPR|zero internal barometer readings to correct for drift in the marine Digiquartz pressure
    readings using the A-zero-A method.

    Args:
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule. Possible inputs can be "wave", ["wave", "continuous"], etc.

    Uses the A-zero-A technique to correct drift in the Digiquartz® pressure gauge(s). This is done by periodically switching
    the applied pressure that the gauge measures from seawater to the atmospheric conditions inside the housing.
    The drift in quartz sensors is proportional to the full-scale rating, so a reference barometer - with hundreds of times less drift
    than the marine gauge - is used to determine the behaviour of the marine pressure measurements.
    The result is added to the corresponding :obj:`.RSK.dataArrays` field of the current RSK instance, and metadata in :obj:`.RSK.channels` is updated.

    The A-zero-A technique, as implemented in this method, works as follows. The barometer pressure and the Digiquartz® pressure(s)
    are averaged over the last 30 s of each internal pressure calibration cycle. Using the final 30 s ensures that the transient
    portion observed after the valve switches is not included in the drift calculation. The averaged Digiquartz® pressure(s) are
    subtracted from the averaged barometer pressure, and these values are linearly interpolated onto the original timestamps to
    form the pressure correction. The drift-corrected pressure is the sum of the measured Digiquartz® pressure plus the drift correction.

    .. image:: /img/RSKderiveAOA.png
        :scale: 80%
        :alt: derive AOA diagram

    Example:

    >>> rsk.deriveA0A()
    ... # derive for a specific schedule by label
    ... rsk.deriveA0A(schedules="wave")
    """
    self.dataexistsorerror()

    bprChannels = [
        c.longName
        for c in self.channels
        if c.shortName == BprPressure.shortName and c.longName in self.data.dtype.names
    ]

    if len(bprChannels) == 0 or not self.channelexists(BarometerPressure):
        raise ValueError("No derived Digiquartz pressure channel found. See RSK.deriveBPR().")

    # Regex to determine whether the current BPR channel has a postfixed number
    hasNumRe = re.compile(r"[\s_]*(\d+)")

    # Extract the valve event timestamps (the start and end of Patm phase)
    # Divide by 1000 to convert from milliseconds to seconds
    tStart = [
        r.tstamp1.astype("float64") / 1000 for r in self.regions if isinstance(r, RegionAtmosphere)
    ]
    tEnd = [
        r.tstamp2.astype("float64") / 1000 for r in self.regions if isinstance(r, RegionAtmosphere)
    ]
    regionCount = len(tStart)

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [BarometerPressure.longName]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        timestamp = data["timestamp"].astype("float64") / 1000
        barPressure = data[BarometerPressure.longName]

        for i, bprChannel in enumerate(bprChannels):
            bprPressure = data[bprChannel]
            p0 = np.full(regionCount, np.nan)
            p1 = np.full(regionCount, np.nan)
            t30 = np.full(regionCount, np.nan)

            # Get the mean pressure values from the 30 second window
            for j in range(regionCount):
                window = np.flatnonzero(
                    np.logical_and(
                        timestamp >= tEnd[j] - 31,
                        timestamp <= tEnd[j] - 1,
                    )
                )
                t30[j] = np.min(timestamp[window]) + 15
                p0[j] = np.nanmean(barPressure[window])
                p1[j] = np.nanmean(bprPressure[window])

            # Pressure correction term to be added to measured pressure
            pressureCorrection = interpolate.interp1d(t30, p0 - p1, bounds_error=False)(timestamp)

            for j in range(regionCount):
                window = np.flatnonzero(
                    np.logical_and(
                        timestamp >= tStart[j],
                        timestamp <= tEnd[j],
                    )
                )
                pressureCorrection[window] = np.nan

            bprCorrection = bprPressure + pressureCorrection

            # Make postfix numbers match if we find one
            if m := hasNumRe.search(bprChannel):
                n = m.group(1)

                self.appendchannel(
                    BprCorrectedPressure.withnewname(f"{BprCorrectedPressure.longName}{n}"),
                    bprCorrection,
                    0,
                    1,
                    scheduleId=scheduleId,
                )
                self.appendchannel(
                    PressureDrift.withnewname(f"{PressureDrift.longName}{n}"),
                    pressureCorrection,
                    0,
                    1,
                    scheduleId=scheduleId,
                )
                self.appendnanchannel(
                    BprCorrectedPressure.withnewname(f"{BprCorrectedPressure.longName}{n}"),
                    schedule_list,
                )
                self.appendnanchannel(
                    PressureDrift.withnewname(f"{PressureDrift.longName}{n}"), schedule_list
                )
            else:
                self.appendchannel(BprCorrectedPressure, bprCorrection, 0, 1, scheduleId=scheduleId)
                self.appendchannel(PressureDrift, pressureCorrection, 0, 1, scheduleId=scheduleId)
                # assign nan to schedules not calculated for
                self.appendnanchannel(BprCorrectedPressure, schedule_list)
                self.appendnanchannel(PressureDrift, schedule_list)

            self.appendlog(
                f"BPR pressure(s) corrected for drift using barometer readings{self._schedule_qualifier(scheduleId)}."
            )


def _deriveParos(
    accPeriods: npt.NDArray,
    tempPeriods: npt.NDArray,
    tempCoefficients: npt.NDArray,
    accCoefficients: npt.NDArray,
) -> Tuple[npt.NDArray, npt.NDArray]:
    u0 = tempCoefficients[0]

    y1, y2, y3 = tempCoefficients[1], tempCoefficients[2], tempCoefficients[3]

    c1, c2, c3 = accCoefficients[0], accCoefficients[1], accCoefficients[2]
    d1, d2 = accCoefficients[3], accCoefficients[4]
    t1, t2, t3, t4, t5 = (
        accCoefficients[5],
        accCoefficients[6],
        accCoefficients[7],
        accCoefficients[8],
        accCoefficients[9],
    )

    U = np.array((tempPeriods / (1e-6)) - u0)
    temperature = np.array(y1 * U + y2 * U**2 + y3 * U**3)
    Tsquare = (accPeriods / (1e-6)) * (accPeriods / (1e-6))

    C = np.array(c1 + c2 * U + c3 * U**2)
    D = np.array(d1 + d2 * U)
    T0 = np.array(t1 + t2 * U + t3 * U**2 + t4 * U**3 + t5 * U**4)

    acceleration = C * (1 - ((T0 * T0) / Tsquare)) * (1 - D * (1 - ((T0 * T0) / Tsquare)))

    return acceleration, temperature


def _alignParos(
    accX: npt.NDArray, accY: npt.NDArray, accZ: npt.NDArray, alignmentmatrix: Collection[float]
) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    # input and output acceleration in m/s^-2
    alignmentmatrix = np.array(alignmentmatrix)
    gx = alignmentmatrix[0, 0] * accX + alignmentmatrix[0, 1] * accY + alignmentmatrix[0, 2] * accZ
    gy = alignmentmatrix[1, 0] * accX + alignmentmatrix[1, 1] * accY + alignmentmatrix[1, 2] * accZ
    gz = alignmentmatrix[2, 0] * accX + alignmentmatrix[2, 1] * accY + alignmentmatrix[2, 2] * accZ

    return gx, gy, gz


def deriveAPT(
    self: RSK,
    Alignment_coefficients: Collection[float] = None,
    Temperature_coefficients: Collection[float] = None,
    Acceleration_coefficients: Collection[float] = None,
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Convert APT accelerations period and temperature period into accelerations and temperature.

    Args:
        Alignment_coefficients (Collection[float], optional): 3x3 matrix of alignment coefficients
            from the Paroscientific accelerometer configuration sheet. Required to derive accelerations.
            Defaults to None.
        Temperature_coefficients (Collection[float], optional): 4x3 matrix of temperature
            coefficients from the configuration sheet. Required to derive accelerations and temperature.
            Defaults to None.
        Acceleration_coefficients (Collection[float], optional): 10x3 matrix of acceleration
            coefficients from the configuration sheet. Required to derive accelerations.
            Defaults to None.
        schedules (Union[str, Collection[str]], optional): which schedule(s) this function should work on, specified by label.
            "all" means it will process each schedule at each timestamp using the last available data across all schedules available.
            Defaults to "all", which means every available schedule. Possible inputs can be "wave", ["wave", "continuous"], etc.

    The RBRquartz³ APT is a combined triaxial quartz accelerometer and a bottom pressure recorder. It is equipped with a Paroscientific, Inc. triaxial accelerometer
    and records the acceleration output frequencies from the accelerometer. Both 'full' and 'EPdesktop' RSK files contain only frequencies for acceleration and temperature.

    This method derives 3-axis accelerations from the accelerometer frequency channels. It implements
    the calibration equations developed by Paroscientific, Inc. to derive accelerations. It requires users
    to input the alignment, temperature and acceleration coefficients. The coefficients are available
    on the Paroscientific, Inc. triax accelerometer instrument configuration sheet, which is shipped along
    with the logger. Derived accelerations and temperature are added to the corresponding :obj:`.RSK.dataArrays` field of the
    current RSK instance, and the metadata in :obj:`.RSK.channels` is updated.

    .. image:: /img/RSKderiveAPT.png
        :scale: 80%
        :align: center
        :alt: an example of Paroscientific, Inc. triax accelerometer instrument configuration sheet

    Example:

    >>> Alignment_coefficients = [
    ...         [1.00024800955343, -0.00361697821901, -0.01234855907175],
    ...         [-0.00361697821901, 1.0000227853442, -0.00151293870726],
    ...         [-0.01234855907175, 0.00151293870726, 1.00023181988111],
    ...     ]
    ... Temperature_coefficients = [
    ...         [5.795742, 5.795742, 5.795742],
    ...         [-3938.81, -3938.684, -3938.464],
    ...         [-9953.514, -9947.209, -9962.304],
    ...         [0, 0, 0]
    ...     ]
    ... Acceleration_coefficients = [
    ...         [166.34824076, 156.24548496, -163.35657396],
    ...         [-5.328037,    -17.1992,     12.40078],
    ...         [-261.0626,    -342.8823,    215.658],
    ...         [0.03088299,   0.03029925,   0.03331123],
    ...         [0,            0,            0],
    ...         [29.04551984,  29.65519865,  29.19887879],
    ...         [-0.291685,    1.094704,     0.276486],
    ...         [24.50986,     31.78739,     30.48166],
    ...         [0,            0,            0],
    ...         [0,            0,            0],
    ...     ]
    ... rsk.deriveAPT(Alignment_coefficients, Temperature_coefficients, Acceleration_coefficients)
    ... # derive for a specific schedule by label
    ... rsk.deriveAPT(Alignment_coefficients, Temperature_coefficients, Acceleration_coefficients, schedules="wave")
    """
    self.dataexistsorerror()

    if (
        (not (Alignment_coefficients))
        | (not (Temperature_coefficients))
        | (not (Acceleration_coefficients))
    ):
        raise ValueError(
            f"Invalid coefficients. Please insert the correct coefficients from your Paroscientific, Inc. triax accelerometer instrument configuration sheet"
        )

    # Find APT by looking for "SACC" in the partNumber or 7-digit partNumber list for APT
    if self.instrument.partNumber:
        isAPT = "SACC" in self.instrument.partNumber
        isAPT1 = self.instrument.partNumber in ["0004274", "0006501", "0010311"]
        isAPT = isAPT | isAPT1
    else:
        raise ValueError(
            f"No part number is included in the file. Please upgrade your RSK file version to at least v2.10.0."
        )

    # Find the 4 APT channels (3 * peri00 + 1 * peri01)
    if isAPT:
        if len(self.channels) < 4:
            raise ValueError(
                f"RBRquartzAPT should contain at least 4 channels. Please apply RSK.deriveAPT to RSK files with triax accelerometer measurements."
            )
        else:
            for i, channel in enumerate(self.channels):
                if i > len(self.channels) - 4:
                    raise ValueError(f"No 3-axis acceleration period measurements detected.")
                if (
                    channel.shortName == "peri00"
                    and self.channels[i + 1].shortName == "peri00"
                    and self.channels[i + 2].shortName == "peri00"
                    and self.channels[i + 3].shortName == "peri01"
                ):
                    APTchannelx = channel.longName
                    APTchannely = self.channels[i + 1].longName
                    APTchannelz = self.channels[i + 2].longName
                    APTchanneltemp = self.channels[i + 3].longName
                    break
    else:
        raise ValueError(
            f"No RBRquartzAPT detected. Please apply RSK.deriveAPT to RSK files with triax accelerometer measurements."
        )

    schedule_list = self._resolve_schedules(schedules)
    channel_list = [APTchannelx, APTchannely, APTchannelz, APTchanneltemp]

    # Fetch the required data for each schedule
    if self.scheduleNumber > 1:
        dataref = self.getrefdataset(channel_list)
        data_list = self.filldataset(schedule_list, channel_list, dataref)
    else:
        data_list = [self.data]

    # Compute for each schedule
    for data, scheduleId in zip(data_list, schedule_list):
        accX, tempX = _deriveParos(
            accPeriods=data[APTchannelx] * 1e-12,
            tempPeriods=data[APTchanneltemp] * 1e-12,
            tempCoefficients=np.array(Temperature_coefficients)[:, 0],
            accCoefficients=np.array(Acceleration_coefficients)[:, 0],
        )
        accY, tempY = _deriveParos(
            accPeriods=data[APTchannely] * 1e-12,
            tempPeriods=data[APTchanneltemp] * 1e-12,
            tempCoefficients=np.array(Temperature_coefficients)[:, 1],
            accCoefficients=np.array(Acceleration_coefficients)[:, 1],
        )
        accZ, tempZ = _deriveParos(
            accPeriods=data[APTchannelz] * 1e-12,
            tempPeriods=data[APTchanneltemp] * 1e-12,
            tempCoefficients=np.array(Temperature_coefficients)[:, 2],
            accCoefficients=np.array(Acceleration_coefficients)[:, 2],
        )

        accX, accY, accZ = _alignParos(accX, accY, accZ, Alignment_coefficients)
        temp = (tempX + tempY + tempZ) / 3

        self.appendchannel(AccelerationX, accX, 0, 1, scheduleId=scheduleId)
        self.appendchannel(AccelerationY, accY, 0, 1, scheduleId=scheduleId)
        self.appendchannel(AccelerationZ, accZ, 0, 1, scheduleId=scheduleId)
        self.appendchannel(AccelerometerTemperature, temp, 0, 1, scheduleId=scheduleId)

        self.appendlog("APT accelerations and temperature derived from period data.")

    # assign nan to schedules not calculated for
    self.appendnanchannel(AccelerationX, schedule_list)
    self.appendnanchannel(AccelerationY, schedule_list)
    self.appendnanchannel(AccelerationZ, schedule_list)
    self.appendnanchannel(AccelerometerTemperature, schedule_list)
