#!/usr/bin/env python3
# Standard/external imports
from __future__ import annotations
from typing import *
import numpy as np
from pathlib import Path
import os
from datetime import datetime
from dataclasses import replace
import sqlite3
import shutil
import unicodedata
import re

# Module imports
from pyrsktools.channels import *
from pyrsktools.datatypes import *
from pyrsktools.utils import datetime2rsktime, semver2int

if TYPE_CHECKING:
    from typing import TextIO
    from pyrsktools import RSK


class SchemaError(Exception):
    pass


def to_plain_text(text):  # type: ignore
    # Normalize text to decompose characters into base + accents
    normalized = unicodedata.normalize("NFKD", text)
    # Remove non-ASCII characters
    plain_text = normalized.encode("ASCII", "ignore").decode("ASCII")
    # Remove any additional formatting (optional, e.g., symbols)
    plain_text = re.sub(r"[^\w\s]", "", plain_text)
    return plain_text


def _sanitize_schedule_label(label: str) -> str:
    """Make a schedule label safe to embed in a filename.

    Replaces every character that is not in ``[A-Za-z0-9_-]`` with an
    underscore, so e.g. ``"s.CTD"`` becomes ``"s_CTD"``.
    """
    return re.sub(r"[^A-Za-z0-9_-]", "_", label)


def _schedule_filename_suffix(self: RSK, scheduleId: int) -> str:
    """Return the per-schedule filename suffix for CSV export, or "".

    For single-schedule files (``scheduleNumber <= 1``) or schedules without a
    label, returns "" so no schedule qualifier is added (and, for single-schedule
    files, the legacy un-suffixed filename is preserved). For multi-schedule
    files with a labelled schedule, returns ``"_schedule_<sanitized_label>"``.
    The numeric scheduleId is never used in the filename.
    """
    label = self._schedule_label(scheduleId)
    return f"_schedule_{_sanitize_schedule_label(label)}" if label else ""


def _measured_derived_to_nature(is_measured: int, is_derived: int) -> Optional[str]:
    """Convert isMeasured/isDerived flags back to a nature string for v3.2.0 schema.

    Reverse of RSKv320Reader._derive_measured_derived_from_nature().
    """
    if is_derived:
        return "derived"
    if is_measured:
        return "measured"
    return None


def _build_channel_insert(cursor: sqlite3.Cursor) -> Tuple[str, Callable]:
    """Introspect the channel table and return (insert_sql, value_extractor).

    The value_extractor is a callable that takes a Channel and returns
    a tuple of values matching the INSERT column order.
    """
    cursor.execute("PRAGMA table_info(channel)")
    actual_columns = [row[1] for row in cursor.fetchall()]

    # Map DB column name -> function that extracts the value from a Channel
    column_to_value = {
        "id": lambda ch: ch.channelID,
        "shortName": lambda ch: ch.shortName,
        "longName": lambda ch: ch._dbName,
        "unit": lambda ch: ch.units,
        "longNamePlainText": lambda ch: ch.longNamePlainText,
        "unitPlainText": lambda ch: (
            ch.unitsPlainText if ch.unitsPlainText is not None else to_plain_text(ch.units or "")
        ),
        "isMeasured": lambda ch: ch.isMeasured,
        "isDerived": lambda ch: ch.isDerived,
        "nature": lambda ch: _measured_derived_to_nature(ch.isMeasured, ch.isDerived),
        "availableGains": lambda ch: ch.availableGains if ch.availableGains is not None else "",
    }

    # Only include columns we know how to populate
    matched = [(col, column_to_value[col]) for col in actual_columns if col in column_to_value]

    col_names = ", ".join(col for col, _ in matched)
    placeholders = ", ".join("?" for _ in matched)
    insert_sql = f"INSERT INTO channel ({col_names}) VALUES ({placeholders})"

    def value_extractor(channel: Channel) -> Tuple:
        return tuple(fn(channel) for _, fn in matched)

    return insert_sql, value_extractor


def RSK2CSV(
    self: RSK,
    channels: Union[str, Collection[str]] = [],
    profiles: Optional[Union[int, Collection[int]]] = None,
    direction: str = "both",
    outputDir: str = ".",
    comment: Optional[str] = None,
    schedules: Union[str, Collection[str]] = "all",
) -> None:
    """Write one or more CSV files of logger data and metadata.

    Args:
        channels (Union[str, Collection[str]], optional): longName of channel(s) for output files,
            if no value is given it will output all channels. Defaults to [] (all available channels).
        profiles (Union[int, Collection[int]], optional): profile number(s) for output files. If not specified, data will
            not be exported in profiles. Specify [] for all profiles. Defaults to None.
        direction (str, optional): cast direction of either "up", "down", or "both" for output files. Defaults to "both".
        outputDir (str, optional): directory for output files. Defaults to "." (current working directory).
        comment (str, optional): extra comments to attach to the end of the header. Defaults to None.
        schedules (Union[str, Collection[str]], optional): schedule label(s) to export.
            Can be "all", a single label string, or a list of label strings.
            Defaults to "all", which exports every available schedule.

    Outputs channel data and metadata from the :class:`RSK` into one or more CSV files.
    The CSV file header contains logger metadata. The data table starts with a row of variable names and units above each column of channel data.
    If the ``profiles`` number is specified as an argument, then one file will be written for each profile. Furthermore, an extra column called "cast_direction" will be included.
    The column will contain 'd' or 'u' to indicate whether the sample is part of the downcast or upcast, respectively.

    Users can customise which channel, profile for outputs, output directory and comments are attached to the end of the header.

    Example:

    >>> with RSK("example.rsk") as rsk:
    ...     rsk.computeprofiles()
    ...     rsk.RSK2CSV(channels=["conductivity","pressure","dissolved_o2_concentration"], profiles = range(0,3), outputDir="/users/decide/where", comment="My data")

    Example of a CSV file created by this method::

        // Creator: RBR Ltd.
        // Create time: 2022-05-20T19:54:26
        // Instrument model firmware and serialID: RBRmaestro 12.03 80217
        // Sample period: 0.167 second
        // Processing history:
        //     /rsk_files/080217_20220919_1417.rsk opened using RSKtools v1.0.0.
        //     Sea pressure calculated using an atmospheric pressure of 10.1325 dbar.
        // Comment: My data

        // timestamp(yyyy-mm-ddTHH:MM:ss.FFF),  conductivity(mS/cm),   pressure(dbar),   dissolved_o2_concentration(%)
        2015-09-19T08:32:16.000,                 34.6058,           12.6400,          694.7396
        2015-09-19T08:32:16.167,                 34.6085,           12.4154,          682.4502
        2015-09-19T08:32:16.333,                 34.6130,           12.4157,          666.1949
    """
    # Check if the output dir exists
    if not os.path.isdir(outputDir):
        raise OSError(f"Output directory '{outputDir}' does not exist.")

    self.dataexistsorerror()
    self.channelsexistorerror(channels)

    channelNames, channelUnits = self.getchannelnamesandunits(channels)
    currentDate = str(np.datetime64("now"))
    spacing = " " * 4  # Spacing between data columns

    schedule_list = self._resolve_schedules(schedules)

    for scheduleId in schedule_list:

        # Get the target structured arrays
        data = self.dataArrays[scheduleId - 1]
        scheduleInfo = self.scheduleInfos[scheduleId - 1]

        def _createCSVWithMetadata(filename: str, scheduleId: int = 1) -> TextIO:
            fd = open(filename, "w")

            fd.write("// Creator: RBR Ltd.\n")
            fd.write(f"// Create time: {currentDate}\n")
            fd.write(
                "// Instrument model firmware and serialID: {} {} {}\n".format(
                    self.instrument.model,
                    self.instrument.firmwareVersion,
                    self.instrument.serialID,
                )
            )
            schedule_label = self._schedule_label(scheduleId)
            if schedule_label:
                fd.write(f"// Schedule: {schedule_label}\n")
            if scheduleInfo is not None:
                fd.write(f"// Sample period: {scheduleInfo.samplingperiod()} second\n")
            fd.write(f"// Processing history:\n")
            for info in self.logs.values():
                fd.write(f"//\t{info}\n")
            if comment is not None:
                fd.write(f"// Comment: {comment}\n")

            columnNames = f"\n// timestamp(yyyy-mm-ddTHH:MM:ss.FFF),{spacing}"
            columnNames += f",{spacing}".join(
                f"{channelNames[i]}({channelUnits[i]})" for i in range(len(channelNames))
            )

            if profiles is not None:
                columnNames += f",{spacing}cast_direction"
            columnNames += "\n"

            fd.write(columnNames)

            return fd

        if profiles is not None:
            # A list of dicts, where each dict has keys for "d", "u", both "d" and "u",
            # with values being the profiles associated with each direction.
            # The length of this array is the number of profiles.
            profileIndicesDictList = []
            if direction not in {"up", "down", "both"}:
                raise ValueError(f"Invalid cast direction: {direction}")

            if direction == "both":
                upIndices = self.getprofilesindices(profiles, "up", schedule=scheduleId)
                downIndices = self.getprofilesindices(profiles, "down", schedule=scheduleId)
                assert len(upIndices) == len(downIndices)

                profileIndicesDictList = [
                    {"d": downIndices[i], "u": upIndices[i]} for i in range(len(upIndices))
                ]
            else:
                castDirection = "u" if direction == "up" else "d"
                profileIndicesDictList = [
                    {castDirection: indices}
                    for indices in self.getprofilesindices(profiles, direction, schedule=scheduleId)
                ]

            # Too complicated!
            scheduleSuffix = _schedule_filename_suffix(self, scheduleId)
            for i, profilesDict in enumerate(profileIndicesDictList):
                outputFilename = Path(self.filename).stem + f"{scheduleSuffix}_profile{i}" ".csv"
                fd = _createCSVWithMetadata(f"{outputDir}/{outputFilename}", scheduleId)

                for castDir, indices in profilesDict.items():
                    for row in data[["timestamp"] + channelNames][indices]:
                        fd.write(
                            f",{spacing}".join(str(c) for c in row) + f",{spacing}{castDir}" + "\n"
                        )

                fd.close()
                print(f"Wrote: {outputDir}/{outputFilename}")
        else:
            scheduleSuffix = _schedule_filename_suffix(self, scheduleId)
            outputFilename = Path(self.filename).stem + f"{scheduleSuffix}" ".csv"
            fd = _createCSVWithMetadata(f"{outputDir}/{outputFilename}", scheduleId)

            for row in data[["timestamp"] + channelNames]:
                fd.write(f",{spacing}".join(str(c) for c in row) + "\n")

            fd.close()
            print(f"Wrote: {outputDir}/{outputFilename}")


def _createschema(db: sqlite3.Connection, tableMap: dict) -> None:
    cur = db.cursor()
    for tableName, tableInfo in tableMap.items():
        columns = ", ".join([f"{n} {t}" for n, t in tableInfo["columns"].items()])
        separator = "," if len(tableInfo["constraints"]) > 0 else ""
        constraints = " ".join([c for c in tableInfo["constraints"]])
        query = f"CREATE TABLE {tableName} ({columns} {separator} {constraints})"
        cur.execute(query)

    cur.close()


def _writedata(db: sqlite3.Connection, tableMap: dict, rsk: RSK) -> None:
    cur = db.cursor()
    columnValues: List[Any] = []

    # Check if v300 schema
    v300_schema = False
    if semver2int(rsk.dbInfo.version) >= semver2int("3.0.0"):
        v300_schema = True

    if rsk.dbInfo:
        tableName = "dbInfo"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        columnValues = [
            rsk.dbInfo.version,
            # RSK2RSK writes the EPdesktop data layout, so force the EPdesktop type;
            # the source's own type (e.g. "full") would otherwise mislabel the
            # output. 3.0.0+ sources are rejected up front, so this is always v2.
            "EPdesktop",
        ]
        if v300_schema:
            # force the created RSK to be EPdesktop to avoid later read conflicts
            cur.execute(f"INSERT INTO {tableName} ({columnNames}) VALUES ('2.16.0','EPdesktop')")
        else:
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.instrument:
        tableName = "instruments"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        columnValues = [
            rsk.instrument.instrumentID,
            rsk.instrument.serialID,
            rsk.instrument.model,
            rsk.instrument.firmwareVersion,
            rsk.instrument.firmwareType,
            rsk.instrument.partNumber,
        ]
        cur.execute(f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues)

    if rsk.deployment:
        tableName = "deployments"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        columnValues = [
            rsk.deployment.deploymentID,
            rsk.deployment.instrumentID,
            rsk.deployment.comment,
            rsk.deployment.loggerStatus,
            rsk.deployment.loggerTimeDrift,
            datetime2rsktime(rsk.deployment.timeOfDownload),
            rsk.deployment.name,
            rsk.deployment.sampleSize,
            rsk.deployment.dataStorage,
            rsk.deployment.loggerInitialStatus,
        ]
        cur.execute(f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues)

    if rsk.channels:
        updated_channels = [
            replace(
                channel,
                longNamePlainText=(
                    to_plain_text(channel._dbName)
                    if channel.longNamePlainText is None
                    else channel.longNamePlainText
                ),
            )
            for channel in rsk.channels
        ]
        tableName = "channels"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for channel in updated_channels:
            columnValues = [
                channel.channelID,
                channel.shortName,
                channel._dbName,
                channel.units,
                channel.longNamePlainText,
                channel.unitsPlainText,
                channel.isMeasured,
                channel.isDerived,
                channel.label,
                channel.feModuleType,
                channel.feModuleVersion,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})",
                columnValues,
            )

    if rsk.epoch:
        tableName = "epochs"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        columnValues = [
            rsk.epoch.deploymentID,
            datetime2rsktime(rsk.epoch.startTime),
            datetime2rsktime(rsk.epoch.endTime),
        ]
        cur.execute(f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues)

    if rsk.schedule:
        tableName = "schedules"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        columnValues = [
            rsk.schedule.scheduleID,
            rsk.schedule.instrumentID,
            rsk.schedule.mode,
            rsk.schedule.gate,
        ]
        cur.execute(f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues)

    if rsk.scheduleInfo:
        if isinstance(rsk.scheduleInfo, WaveInfo):
            tableName = "wave"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                rsk.scheduleInfo.waveID,
                rsk.scheduleInfo.scheduleID,
                rsk.scheduleInfo.samplingperiod(),
                rsk.scheduleInfo.repetitionPeriod,
                rsk.scheduleInfo.samplingCount,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )
        elif isinstance(rsk.scheduleInfo, ContinuousInfo):
            tableName = "continuous"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                rsk.scheduleInfo.continuousID,
                rsk.scheduleInfo.scheduleID,
                rsk.scheduleInfo.samplingPeriod,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )
        elif isinstance(rsk.scheduleInfo, BurstInfo):
            tableName = "burst"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                rsk.scheduleInfo.burstID,
                rsk.scheduleInfo.scheduleID,
                rsk.scheduleInfo.samplingPeriod,
                rsk.scheduleInfo.repetitionPeriod,
                rsk.scheduleInfo.samplingCount,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )
        elif isinstance(rsk.scheduleInfo, TideInfo):
            tableName = "tide"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                rsk.scheduleInfo.tideID,
                rsk.scheduleInfo.scheduleID,
                rsk.scheduleInfo.samplingPeriod,
                rsk.scheduleInfo.repetitionPeriod,
                rsk.scheduleInfo.samplingCount,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )
        elif isinstance(rsk.scheduleInfo, AverageInfo):
            tableName = "average"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                rsk.scheduleInfo.averageID,
                rsk.scheduleInfo.scheduleID,
                rsk.scheduleInfo.samplingPeriod,
                rsk.scheduleInfo.repetitionPeriod,
                rsk.scheduleInfo.samplingCount,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )
        elif isinstance(rsk.scheduleInfo, DirectionalInfo):
            tableName = "directional"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                rsk.scheduleInfo.directionalID,
                rsk.scheduleInfo.scheduleID,
                rsk.scheduleInfo.direction,
                rsk.scheduleInfo.fastPeriod,
                rsk.scheduleInfo.slowPeriod,
                rsk.scheduleInfo.fastThreshold,
                rsk.scheduleInfo.slowThreshold,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.regions:
        for region in rsk.regions:
            tableName = "region"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                region.datasetID,
                region.regionID,
                region.type,
                datetime2rsktime(region.tstamp1),
                datetime2rsktime(region.tstamp2),
                region.label,
                region.description,
                region.collapsed,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

            if isinstance(region, RegionCal):
                tableName = "regionCal"
                columnValues = [
                    region.regionID,
                    region.plateauSize,
                    region.channelID,
                    region.sourceID,
                ]
            elif isinstance(region, RegionCast):
                tableName = "regionCast"
                columnValues = [
                    region.regionID,
                    region.regionProfileID,
                    region.regionType,
                ]
            elif isinstance(region, RegionComment):
                tableName = "regionComment"
                columnValues = [
                    region.regionID,
                    region.content,
                ]
            elif isinstance(region, RegionExclude):
                tableName = "regionExclude"
                columnValues = [
                    region.regionID,
                    region.enable,
                    region.regionType,
                ]
            elif isinstance(region, RegionGeoData):
                tableName = "regionGeoData"
                columnValues = [
                    region.regionID,
                    region.latitude,
                    region.longitude,
                ]
            elif isinstance(region, RegionPlateau):
                tableName = "regionPlateau"
                columnValues = [
                    region.regionID,
                    region.regionCalID,
                    region.refValue,
                    region.refUnit,
                ]
            elif isinstance(region, RegionProfile):
                tableName = "regionProfile"
                columnValues = [
                    region.regionID,
                ]
            elif isinstance(region, RegionAtmosphere):
                tableName = "regionAtmosphere"
                columnValues = [
                    region.regionID,
                    region.pressure,
                    region.unit,
                ]
            else:
                continue

            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.schedule:
        tableName = "power"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for power in rsk.power:
            columnValues = [
                power.deploymentID,
                power.internalBatteryType,
                power.externalBatteryType,
                power.internalBatteryCapacity,
                power.externalBatteryCapacity,
                power.internalEnergyUsed,
                power.externalEnergyUsed,
                power.e1,
                power.p1,
                power.p2,
                power.p3,
                power.powerSupplyPartNumber,
                power.cellCount,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.calibrations:
        calTableName = "calibrations"
        calColumnNames = ", ".join(tableMap[calTableName]["columns"].keys())
        calColumnBinds = ("?, " * (len(tableMap[calTableName]["columns"]))).rstrip(", ")

        coefTableName = "coefficients"
        coefColumnNames = ", ".join(tableMap[coefTableName]["columns"].keys())
        coefColumnBinds = ("?, " * (len(tableMap[coefTableName]["columns"]))).rstrip(", ")

        prevCalID = -1
        for calibration in rsk.calibrations:
            if prevCalID != calibration.calibrationID:
                columnValues = [
                    calibration.calibrationID,
                    calibration.channelOrder,
                    calibration.instrumentID,
                    calibration.type,
                    datetime2rsktime(calibration.tstamp),
                    calibration.equation,
                ]
                cur.execute(
                    f"INSERT INTO {calTableName} ({calColumnNames}) VALUES ({calColumnBinds})",
                    columnValues,
                )

            if calibration.c:
                for i, c in calibration.c.items():
                    columnValues = [
                        calibration.calibrationID,
                        f"c{i}",
                        c,
                    ]
                    cur.execute(
                        f"INSERT INTO {coefTableName} ({coefColumnNames}) VALUES ({coefColumnBinds})",
                        columnValues,
                    )

            if calibration.x:
                for i, x in calibration.x.items():
                    columnValues = [
                        calibration.calibrationID,
                        f"x{i}",
                        x,
                    ]
                    cur.execute(
                        f"INSERT INTO {coefTableName} ({coefColumnNames}) VALUES ({coefColumnBinds})",
                        columnValues,
                    )

            if calibration.n:
                for i, n in calibration.n.items():
                    columnValues = [
                        calibration.calibrationID,
                        f"n{i}",
                        n,
                    ]
                    cur.execute(
                        f"INSERT INTO {coefTableName} ({coefColumnNames}) VALUES ({coefColumnBinds})",
                        columnValues,
                    )
            prevCalID = calibration.calibrationID

    if rsk.parameters:
        tableName = "parameters"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for parameter in rsk.parameters:
            columnValues = [
                parameter.parameterID,
                datetime2rsktime(parameter.tstamp),
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.parameterKeys:
        tableName = "parameterKeys"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for pKey in rsk.parameterKeys:
            columnValues = [
                pKey.parameterID,
                pKey.key,
                pKey.value,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.appSettings:
        tableName = "appSettings"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for a in rsk.appSettings:
            columnValues = [
                a.deploymentID,
                a.ruskinVersion,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.ranging:
        tableName = "ranging"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for r in rsk.ranging:
            columnValues = [
                r.instrumentID,
                r.channelID,
                r.channelOrder,
                r.mode,
                r.gain,
                r.availableGains,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.instrumentSensors:
        tableName = "instrumentSensors"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for s in rsk.instrumentSensors:
            columnValues = [
                s.instrumentID,
                s.sensorID,
                s.channelOrder,
                s.serialID,
                s.details,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    if rsk.instrumentChannels:
        tableName = "instrumentChannels"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        for iC in rsk.instrumentChannels:
            columnValues = [
                iC.instrumentID,
                iC.channelID,
                iC.channelOrder,
                iC.channelStatus,
            ]
            cur.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    # Channels added to this RSK in memory (e.g. via addchannel) are written to
    # the `channels` and `data` tables, but they have no `instrumentChannels` /
    # `ranging` row and an empty `label`. Ruskin builds its channel list from
    # `instrumentChannels`, requires a matching `ranging` row for the display
    # range, and shows the `label` (which it derives from shortName, clobbering
    # longName) -- so without these a derived channel is silently hidden. Mirror
    # an existing channel's metadata here so RSK2RSK output stays Ruskin-visible
    # without touching addchannel. (RSK2RSKFULL does the equivalent for 3.0.0+.)
    if rsk.instrumentChannels:
        covered = {iC.channelID for iC in rsk.instrumentChannels}
        newChannels = [ch for ch in rsk.channels if ch.channelID not in covered]
        if newChannels:
            icInstrumentID = rsk.instrumentChannels[0].instrumentID
            channelOrder = max(iC.channelOrder for iC in rsk.instrumentChannels)
            rangingTemplate = rsk.ranging[0] if rsk.ranging else None
            ranged = {r.channelID for r in rsk.ranging} if rsk.ranging else set()
            for ch in newChannels:
                channelOrder += 1
                # channelStatus = 0 -> visible (not hidden) in Ruskin.
                cur.execute(
                    "INSERT OR REPLACE INTO instrumentChannels "
                    "(instrumentID, channelID, channelOrder, channelStatus) VALUES (?, ?, ?, 0)",
                    (icInstrumentID, ch.channelID, channelOrder),
                )
                # Matching ranging row (joined on channelOrder); mirror an existing
                # row's instrumentID / mode / gain / availableGains.
                if rangingTemplate is not None and ch.channelID not in ranged:
                    cur.execute(
                        "INSERT OR REPLACE INTO ranging "
                        "(instrumentID, channelID, channelOrder, mode, gain, availableGains) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            rangingTemplate.instrumentID,
                            ch.channelID,
                            channelOrder,
                            rangingTemplate.mode,
                            rangingTemplate.gain,
                            rangingTemplate.availableGains,
                        ),
                    )
                # Show the Ruskin display name (_dbName) rather than the
                # shortName-derived label.
                if not ch.label:
                    cur.execute(
                        "UPDATE channels SET label = ? WHERE channelID = ?",
                        (ch._dbName, ch.channelID),
                    )

    if rsk.data.size > 0:
        tableName = "data"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        query = f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})"
        channelNames = rsk.channelNames
        if semver2int(rsk.dbInfo.version) >= semver2int(
            "3.0.0"
        ):  # trim unwanted columns in the new 3.0.0 schema
            channelNames = [
                name for name in channelNames if name not in {"id", "datasetId", "sampleIndex"}
            ]
        cur.executemany(
            query,
            ((datetime2rsktime(data["timestamp"]), *data[channelNames]) for data in rsk.data),
        )

    if rsk.processedData.size > 0:
        tableName = "burstData"
        columnNames = ", ".join(tableMap[tableName]["columns"].keys())
        columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
        query = f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})"

        cur.executemany(
            query,
            (
                (datetime2rsktime(data["timestamp"]), *data[rsk.processedChannelNames])
                for data in rsk.processedData
            ),
        )

    cur.close()


def RSK2RSK(self: RSK, outputDir: str = ".", suffix: Optional[str] = None) -> str:
    """Write the current :class:`RSK` instance into a new RSK file.

    Args:
        outputDir (str, optional): directory for output RSK file. Defaults to "." (current working directory).
        suffix (str, optional): string to append to output rsk file name. Defaults to None (current time in the format of YYYYMMDDTHHMM).

    Returns:
        str: file name of output RSK file.

    Writes a new RSK file containing the data and various metadata from the current :class:`RSK` instance.
    It is designed to store post-processed data in a SQLite file that is readable by Ruskin.
    The new rsk file is in "EPdesktop" format, which is the simplest Ruskin table schema.
    This method effectively provides a convenient method for Python users to easily share post-processed RBR logger
    data with others without recourse to CSV, MAT, or ODV files.

    The tables created by this method include (among others):

    * dbInfo, instruments, deployments, epochs
    * channels, data, burstData
    * schedules (continuous, burst, wave, tide, average, directional)
    * calibrations, coefficients
    * region, regionCal, regionCast, regionComment, regionExclude, regionGeoData, regionPlateau, regionProfile, regionAtmosphere
    * instrumentChannels, instrumentSensors, ranging
    * parameters, parameterKeys, appSettings, power

    Only supports the v2 schema and always writes the EPdesktop format. A 3.0.0+ RSK
    (which includes every multi-schedule file) raises ``SchemaError``; use
    :meth:`.RSK.RSK2RSKFULL` to export those, preserving their original schema.

    Example:

    >>> with RSK("example.rsk") as rsk:
    ...     rsk.readdata()
    ...     rsk.computeprofiles()
    ...     outputfilename = rsk.RSK2RSK(outputDir="/users/decide/where", suffix="processed")
    """
    from pyrsktools._rsk._table_map import create_rsk_table_map

    outputDir: Path = Path(outputDir)
    # Get the name of the currently opened RSK (without the .rsk suffix)
    name = Path(self.filename).stem
    # If user did not give us a suffix, make it the current date
    if not suffix:
        suffix = datetime.now().strftime("%Y%m%dT%H%M")
    # Output file name is the current file name plus the suffixes
    outputFileName: Path = Path(f"{name}_{suffix}.rsk")
    outputFilePath: Path = outputDir / outputFileName

    if outputFilePath.is_file():
        raise FileExistsError(
            f"{outputFilePath} already exists, please revise suffix for a different name."
        )

    if semver2int(self.dbInfo.version) >= semver2int("3.0.0"):
        raise SchemaError(
            f"RSK2RSK only supports the v2 schema; this RSK uses schema {self.dbInfo.version}. "
            f"Use RSK2RSKFULL to export 3.0.0+ files (including all multi-schedule files)."
        )

    tableMap = create_rsk_table_map(self)
    with sqlite3.connect(outputFilePath) as db:
        _createschema(db, tableMap)
        _writedata(db, tableMap, self)
        # v2 barometer persistence: an attached barometer is written as the
        # barometer/barometerData tables and the schema is bumped to 2.19.0
        # (Ruskin's v2 barometer bump) when below it — matching what Ruskin
        # produces for a corrected v2 file. The pres002 channel and its applied-
        # patm data column are already written via the table map above.
        if self.barometer is not None:
            cursor = db.cursor()
            _write_barometer_tables(cursor, self)
            if semver2int(self.dbInfo.version) < semver2int("2.19.0"):
                cursor.execute("UPDATE dbInfo SET version = ?", ("2.19.0",))

    return outputFilePath.name


def _build_create_table_sql(name: str, schema: dict) -> str:
    """Build a CREATE TABLE IF NOT EXISTS statement from a table schema dict."""
    cols = ", ".join(f"{col} {typ}" for col, typ in schema["columns"].items())
    constraints = schema.get("constraints", [])
    if constraints:
        cols += ", " + ", ".join(constraints)
    return f"CREATE TABLE IF NOT EXISTS {name} ({cols})"


def _write_barometer_tables(cursor: "sqlite3.Cursor", rsk: "RSK") -> None:
    """Create + populate the ``barometer`` / ``barometerData`` tables (and the
    timestamp index) from the in-memory barometer state.

    Shared by ``RSK2RSKFULL`` (v3 → 3.3.0) and ``RSK2RSK`` (v2 → 2.19.0). The
    caller is responsible for the schema-version bump and for only calling this
    when ``rsk.barometer is not None``.
    """
    from pyrsktools._rsk._table_map import _STATIC_TABLE_MAP_v300

    barometer_schema = _STATIC_TABLE_MAP_v300["barometer"]
    barometer_data_schema = _STATIC_TABLE_MAP_v300["barometerData"]
    cursor.execute(_build_create_table_sql("barometer", barometer_schema))
    cursor.execute(_build_create_table_sql("barometerData", barometer_data_schema))
    for idx_sql in barometer_data_schema.get("indexes", {}).values():
        # idx_sql is a complete CREATE INDEX; wrap with IF NOT EXISTS.
        if " IF NOT EXISTS " not in idx_sql.upper():
            idx_sql = idx_sql.replace("CREATE INDEX", "CREATE INDEX IF NOT EXISTS", 1)
        cursor.execute(idx_sql)
    b = rsk.barometer
    cursor.execute(
        "INSERT INTO barometer (id, serialId, name, sourceFile, importTimestamp) "
        "VALUES (?, ?, ?, ?, ?)",
        (b.id, b.serialId, b.name, b.sourceFile, b.importTimestamp),
    )
    cursor.executemany(
        "INSERT INTO barometerData (id, barometerId, timestamp, pressure) " "VALUES (?, ?, ?, ?)",
        [(bd.id, bd.barometerId, bd.timestamp, bd.pressure) for bd in rsk.barometerData],
    )


def RSK2RSKFULL(
    self: RSK,
    outputFilePath: Optional[str] = None,
    outputDir: str = ".",
    suffix: Optional[str] = None,
    inputPath: Optional[str] = None,
) -> str:
    """Write the current changes in :class:`RSK` instance into a new RSK file, preserving the original schema and all metadata.

    Supports RSK schema version 3.0.0 and 3.2.0. The output file preserves the original schema version
    (including the data table structure: v3.0.0 uses rowid with id/datasetId/sampleIndex columns,
    v3.2.0 uses WITHOUT ROWID with a (scheduleId, timestamp) primary key).

    Args:
        outputFilePath (str, optional): full path for the output RSK file. When provided, the
            source file for copying is taken from ``self.filename`` and the output is written
            to this exact path. Mutually exclusive with ``outputDir`` / ``suffix``.
        outputDir (str, optional): directory for output RSK file. Defaults to "." (current working directory).
            Ignored when ``outputFilePath`` is provided.
        suffix (str, optional): string to append to output rsk file name. Defaults to None (current time in the format of YYYYMMDDTHHMM).
            Ignored when ``outputFilePath`` is provided.
        inputPath (str, optional): path to the original RSK file the current instance was read from.
            Deprecated — use ``outputFilePath`` instead (the source is taken from ``self.filename``).
            Kept for backward compatibility.

    Returns:
        str: file name of output RSK file.

    It is designed to store post-processed data in a SQLite file that is readable by Ruskin.
    The difference between this and RSK2RSK is that this function will retain all the information contained in the original RSK file, while
    adding changes such as post-processing made during the current session.
    This function requires the original RSK file to exist when the function is called, and only supports RSK schema version 3.0.0 or higher.
    As multi-schedule datasets only exist in 3.0.0 and higher RSK files, to export those RSKs RSK2RSKFULL is required.

    This function retains all tables in the original RSK file, but updates the following tables that RSKtools usually changes
    during post-processing:

    * channel (schema-aware: introspects actual columns, handles both v3.0.0 and v3.2.0)
    * instrumentChannel (updates labels, inserts rows for new derived channels)
    * data (all entries in dataArrays for multi-schedule RSK)
    * region
    * regionCal
    * regionCast
    * regionComment
    * regionExclude
    * regionGeoData
    * regionPlateau
    * regionProfile
    * regionAtmosphere

    The dataDownsample* cache tables are dropped during export, while the rows in
    downsample_caches are deleted (the table itself is retained), as their column
    structure may no longer match after post-processing. Ruskin regenerates these on open.


    Example:

    >>> with RSK("example.rsk") as rsk:
    ...     rsk.readdata()
    ...     rsk.derivesalinity()
    ...     outputfilename = rsk.RSK2RSKFULL("/path/to/output.rsk")

    >>> with RSK("example.rsk") as rsk:
    ...     rsk.readdata()
    ...     rsk.derivesalinity()
    ...     outputfilename = rsk.RSK2RSKFULL(inputPath="example.rsk", outputDir="./users/decide/where", suffix="processed")
    """
    from pyrsktools._rsk._table_map import create_rsk_table_map_v300

    # Resolve the copy source: use self.filename unless the old-style inputPath is provided.
    copySourcePath: Path
    if inputPath is not None:
        copySourcePath = Path(inputPath)
    else:
        copySourcePath = Path(self.filename)

    # Resolve the output file path.
    if outputFilePath is not None:
        # New-style API: caller provides the full output path directly.
        resolvedOutputFilePath: Path = Path(outputFilePath)
        if resolvedOutputFilePath.is_file():
            raise FileExistsError(f"{resolvedOutputFilePath} already exists.")
    else:
        # Old-style API: construct output from outputDir + name + suffix.
        outputDir_path: Path = Path(outputDir)
        name = Path(self.filename).stem
        if not suffix:
            suffix = datetime.now().strftime("%Y%m%dT%H%M")
        outputFileName: Path = Path(f"{name}_{suffix}.rsk")
        resolvedOutputFilePath = outputDir_path / outputFileName
        if resolvedOutputFilePath.is_file():
            raise FileExistsError(
                f"{resolvedOutputFilePath} already exists, please revise suffix for a different name."
            )

    if not copySourcePath.is_file():
        raise FileNotFoundError(
            f"Original RSK file {copySourcePath} does not exist, please ensure to specify the original RSK file you opened for this session."
        )

    if semver2int(self.dbInfo.version) < semver2int("3.0.0"):
        raise SchemaError(
            f"Original RSK file schema version {self.dbInfo.version} is below 3.0.0 and not supported."
        )

    # Copy the original RSK and connect to the database
    shutil.copy(copySourcePath, resolvedOutputFilePath)
    conn = sqlite3.connect(resolvedOutputFilePath)
    cursor = conn.cursor()

    cursor.execute("PRAGMA foreign_keys = OFF")

    tableMap = create_rsk_table_map_v300(self)

    # Clean the channel table
    cursor.execute("DELETE FROM channel")

    # Create a new list with updated longNamePlainText values
    updated_channels = [
        replace(
            channel,
            longNamePlainText=(
                to_plain_text(channel._dbName)
                if channel.longNamePlainText is None
                else channel.longNamePlainText
            ),
        )
        for channel in self.channels
    ]

    # Assign channelOrder to channels that don't have one (new derived channels).
    # Must happen before _col_index is used for data column naming.
    max_order = max(
        (c.channelOrder for c in updated_channels if c.channelOrder is not None),
        default=0,
    )
    final_channels = []
    for channel in updated_channels:
        if channel.channelOrder is None:
            max_order += 1
            channel = replace(channel, channelOrder=max_order)
        final_channels.append(channel)
    updated_channels = final_channels

    # Build schema-aware INSERT from the actual channel table columns
    insert_sql, value_extractor = _build_channel_insert(cursor)

    channel_col_indices = []
    for channel in updated_channels:
        channel_col_indices.append(channel._col_index)
        cursor.execute(insert_sql, value_extractor(channel))

    # Replace instrumentChannel rows with the current in-memory state.
    # Scrub-and-reinsert lets us preserve exact sentinel values that the
    # dataclass carries (e.g. pres002's activeCalibrationId=0, mode='None',
    # gain=0.0). Tag-along channel.label updates flow through the dataclass
    # because addchannel() mirrors the label there too.
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='instrumentChannel'")
    if cursor.fetchone():
        # Introspect actual columns so we only INSERT what the schema accepts
        # (older schemas may not carry every field we model).
        cursor.execute("PRAGMA table_info(instrumentChannel)")
        ic_cols = [row[1] for row in cursor.fetchall()]
        ic_col_to_attr = {
            "instrumentId": "instrumentID",
            "channelId": "channelID",
            "channelOrder": "channelOrder",
            "channelStatus": "channelStatus",
            "activeCalibrationId": "activeCalibrationId",
            "label": "label",
            "moduleId": "moduleId",
            "moduleAddress": "moduleAddress",
            "mode": "mode",
            "gain": "gain",
        }
        ic_insert_cols = [c for c in ic_cols if c in ic_col_to_attr]
        # Default per column for fields the dataclass left as None.
        ic_default = {
            "label": "",
            "moduleAddress": "",
            "channelStatus": 0,
        }

        def _ic_value(ic: InstrumentChannel, col: str) -> Any:
            v = getattr(ic, ic_col_to_attr[col], None)
            return ic_default[col] if v is None and col in ic_default else v

        cursor.execute("DELETE FROM instrumentChannel")
        ic_placeholders = ", ".join("?" for _ in ic_insert_cols)
        ic_col_list = ", ".join(ic_insert_cols)
        ic_insert_sql = f"INSERT INTO instrumentChannel ({ic_col_list}) VALUES ({ic_placeholders})"
        for ic in self.instrumentChannels:
            cursor.execute(ic_insert_sql, tuple(_ic_value(ic, c) for c in ic_insert_cols))

        # Ensure every channel in self.channels has a corresponding instrumentChannel row.
        # Derived channels (e.g. salinity, temperature_corrected) are added to
        # self.channels via appendchannel() but never to self.instrumentChannels, so the
        # scrub-and-reinsert above would otherwise drop them. Insert a minimal row so
        # Ruskin can find and display the channel.
        cursor.execute(
            "SELECT DISTINCT instrumentId FROM instrumentChannel WHERE instrumentId IS NOT NULL LIMIT 1"
        )
        _instr_row = cursor.fetchone()
        _instrument_id = _instr_row[0] if _instr_row else 1
        cursor.execute("SELECT channelId FROM instrumentChannel")
        _existing_ids = {row[0] for row in cursor.fetchall()}
        for channel in updated_channels:
            if channel.channelID in _existing_ids:
                continue
            # Build a row from whatever columns the schema accepts.
            _new_ic_values = {
                "instrumentId": _instrument_id,
                "channelId": channel.channelID,
                "channelOrder": channel.channelOrder,
                "channelStatus": 0,
                "label": getattr(channel, "label", "") or channel._dbName or "",
                "moduleId": 0,
                "moduleAddress": "",
                "mode": "",
                "activeCalibrationId": 0,
                "gain": 0.0,
            }
            _emit_cols = [c for c in ic_insert_cols if c in _new_ic_values]
            _emit_placeholders = ", ".join("?" for _ in _emit_cols)
            _emit_col_list = ", ".join(_emit_cols)
            cursor.execute(
                f"INSERT INTO instrumentChannel ({_emit_col_list}) VALUES ({_emit_placeholders})",
                tuple(_new_ic_values[c] for c in _emit_cols),
            )

    # Rewrite schedule + scheduleContinuous from the in-memory state. The
    # input file's rows are kept by the file-copy at the top of this method,
    # but any new schedule added in-session (e.g. sch_patm from importbarometer)
    # needs to land in the output too. Scrub-and-reinsert is the simplest
    # uniform fix.
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='schedule'")
    if cursor.fetchone():
        # Discover the actual schedule table column layout (varies across v3.x).
        cursor.execute("PRAGMA table_info(schedule)")
        sch_cols = [row[1] for row in cursor.fetchall()]
        # Probe an existing row (if any) to inherit datasetId for new entries.
        cursor.execute("SELECT * FROM schedule LIMIT 1")
        sch_row = cursor.fetchone()
        default_dataset_id = (
            sch_row[sch_cols.index("datasetId")] if (sch_row and "datasetId" in sch_cols) else 1
        )
        # Map DB column -> value extractor on a Schedule instance.
        sch_col_to_value = {
            "id": lambda s: s.scheduleID,
            "datasetId": lambda s: default_dataset_id,
            "instrumentId": lambda s: s.instrumentID,
            "label": lambda s: s.label,
            "mode": lambda s: s.mode,
            "stream": lambda s: "OFF",
            "storage": lambda s: 0 if s.label == "sch_patm" else 1,
            "gate": lambda s: s.gate,
        }
        sch_insert_cols = [c for c in sch_cols if c in sch_col_to_value]
        cursor.execute("DELETE FROM schedule")
        sch_col_list = ", ".join(sch_insert_cols)
        sch_placeholders = ", ".join("?" for _ in sch_insert_cols)
        sch_insert_sql = f"INSERT INTO schedule ({sch_col_list}) VALUES ({sch_placeholders})"
        for schedule in self.schedules:
            if schedule is None:
                continue
            cursor.execute(
                sch_insert_sql,
                tuple(sch_col_to_value[c](schedule) for c in sch_insert_cols),
            )

    # scheduleContinuous mirrors the continuous schedules from self.scheduleInfos.
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='scheduleContinuous'"
    )
    if cursor.fetchone():
        cursor.execute("PRAGMA table_info(scheduleContinuous)")
        sc_cols = [row[1] for row in cursor.fetchall()]
        sc_col_to_value = {
            "id": lambda si: si.continuousID,
            "scheduleId": lambda si: si.scheduleID,
            "samplingPeriod": lambda si: si.samplingPeriod,
            "castDetection": lambda si: "off",
        }
        sc_insert_cols = [c for c in sc_cols if c in sc_col_to_value]
        cursor.execute("DELETE FROM scheduleContinuous")
        sc_col_list = ", ".join(sc_insert_cols)
        sc_placeholders = ", ".join("?" for _ in sc_insert_cols)
        sc_insert_sql = f"INSERT INTO scheduleContinuous ({sc_col_list}) VALUES ({sc_placeholders})"
        for si in self.scheduleInfos:
            if si is None:
                continue
            # Only emit rows for continuous schedules — others (burst/wave/etc.)
            # have separate tables that this writer doesn't currently rebuild.
            if getattr(si, "continuousID", None) is None:
                continue
            cursor.execute(
                sc_insert_sql,
                tuple(sc_col_to_value[c](si) for c in sc_insert_cols),
            )

    # Rewrite the channelGroup family (v3.2.0+ schedule/channel linkage tables)
    # from in-memory state. importbarometer adds a gr_patm group + linkage row;
    # without this block those rows never make it to disk.
    for tbl_name, attr, value_map in (
        (
            "channelGroup",
            "channelGroups",
            {"id": "id", "label": "label"},
        ),
        (
            "channelGroupChannel",
            "channelGroupChannels",
            {
                "id": "id",
                "channelGroupId": "channelGroupId",
                "instrumentChannelId": "instrumentChannelId",
            },
        ),
        (
            "scheduleChannelGroup",
            "scheduleChannelGroups",
            {
                "id": "id",
                "scheduleId": "scheduleId",
                "channelGroupId": "channelGroupId",
            },
        ),
    ):
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl_name,))
        if not cursor.fetchone():
            continue
        rows = getattr(self, attr, None) or []
        cursor.execute(f"PRAGMA table_info({tbl_name})")
        tbl_cols = [r[1] for r in cursor.fetchall()]
        emit_cols = [c for c in tbl_cols if c in value_map]
        cursor.execute(f"DELETE FROM {tbl_name}")
        if not rows:
            continue
        col_list = ", ".join(emit_cols)
        placeholders = ", ".join("?" for _ in emit_cols)
        sql = f"INSERT INTO {tbl_name} ({col_list}) VALUES ({placeholders})"
        for row in rows:
            cursor.execute(sql, tuple(getattr(row, value_map[c]) for c in emit_cols))

    # Drop stale downsample cache tables — their channel columns no longer match.
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'dataDownsample%'"
    )
    for (tbl,) in cursor.fetchall():
        cursor.execute(f'DROP TABLE IF EXISTS "{tbl}"')
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='downsample_caches'")
    if cursor.fetchone():
        cursor.execute("DELETE FROM downsample_caches")

    # Empty-state policy: if no barometer is attached, scrub any barometer rows
    # that the input file may have carried.
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='barometer'")
    if cursor.fetchone():
        cursor.execute("DELETE FROM barometerData")
        cursor.execute("DELETE FROM barometer")

    # Bump schema to 3.3.0 only when a barometer is attached (it's the new
    # feature) and the input is below 3.3.0 — only ever bump the version up,
    # never downgrade a higher-versioned input down to 3.3.0.
    if self.barometer is not None and semver2int(self.dbInfo.version) < semver2int("3.3.0"):
        cursor.execute("UPDATE dbInfo SET version = ?", ("3.3.0",))
    # Otherwise: leave dbInfo.version unchanged (input's version).

    # Full-state barometer write: create tables/index and insert rows.
    if self.barometer is not None:
        _write_barometer_tables(cursor, self)

    # Introspect the original data table schema before dropping it.
    # v3.0.0 uses: id, datasetId, scheduleId, timestamp, sampleIndex, channel01..N
    # v3.2.0 uses: timestamp, scheduleId, channel01..N  (WITHOUT ROWID, PK on scheduleId+timestamp)
    cursor.execute("SELECT sql FROM sqlite_master WHERE name='data'")
    orig_data_sql = cursor.fetchone()[0]
    is_without_rowid = "WITHOUT ROWID" in orig_data_sql.upper()

    # Detect column type used for channels (DOUBLE for v3.2.0, REAL for v3.0.0)
    channel_type = "DOUBLE" if "DOUBLE" in orig_data_sql else "REAL NULL"

    # Build channel columns for the new data table
    channel_columns = [f"channel{str(idx).zfill(2)}" for idx in sorted(channel_col_indices)]
    channel_sql = ", ".join([f"{col} {channel_type}" for col in channel_columns])

    # Build channel names ordered by sorted channel col indices to match SQL column order
    idx_to_name = {c._col_index: c.longName for c in updated_channels}
    sorted_channel_names = [idx_to_name[idx] for idx in sorted(channel_col_indices)]

    cursor.execute("DROP TABLE IF EXISTS data")

    if is_without_rowid:
        # v3.2.0 schema: (timestamp, scheduleId, channels...) WITHOUT ROWID
        create_table_sql = f"""CREATE TABLE data (
    timestamp INTEGER NOT NULL,
    scheduleId INTEGER NOT NULL, {channel_sql},
    PRIMARY KEY (scheduleId, timestamp)
    ) WITHOUT ROWID"""
        cursor.execute(create_table_sql)

        insert_cols = ["timestamp", "scheduleId"] + channel_columns
        columnNames = ", ".join(insert_cols)
        columnBinds = ", ".join("?" for _ in insert_cols)
        query = f"INSERT INTO data ({columnNames}) VALUES ({columnBinds})"

        for i in range(1, self.scheduleNumber + 1):
            schedule_data = self.dataArrays[i - 1]
            if schedule_data is None:
                print(
                    f"Warning: requested schedule data does not exist{self._schedule_qualifier(i)}."
                )
                continue

            cursor.executemany(
                query,
                (
                    (
                        datetime2rsktime(data["timestamp"]),
                        int(data["scheduleId"]),
                        *[data[channel] for channel in sorted_channel_names],
                    )
                    for data in schedule_data
                ),
            )
    else:
        # v3.0.0 schema: (id, datasetId, scheduleId, timestamp, sampleIndex, channels...)
        create_table_sql = f"""CREATE TABLE IF NOT EXISTS data (
        id INTEGER NOT NULL,
        datasetId INTEGER NOT NULL,
        scheduleId INTEGER NOT NULL,
        timestamp BIGINT NOT NULL,
        sampleIndex INTEGER NULL,
        {channel_sql},
    CONSTRAINT FK_SCHEDULE
        FOREIGN KEY (scheduleId)
        REFERENCES schedule (id)
        ON DELETE NO ACTION
        ON UPDATE NO ACTION,
    CONSTRAINT FK_DATASET
        FOREIGN KEY (datasetId)
        REFERENCES dataset (id)
        ON DELETE NO ACTION
        ON UPDATE NO ACTION
    )"""
        cursor.execute(create_table_sql)
        cursor.execute("CREATE INDEX IF NOT EXISTS FK_SCHEDULE_idx ON data (scheduleId ASC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS FK_DATASET_idx ON data (datasetId ASC)")

        insert_cols = [
            "id",
            "datasetId",
            "scheduleId",
            "timestamp",
            "sampleIndex",
        ] + channel_columns
        columnNames = ", ".join(insert_cols)
        columnBinds = ", ".join("?" for _ in insert_cols)
        query = f"INSERT INTO data ({columnNames}) VALUES ({columnBinds})"

        # Use a running row_id offset so ids are globally unique across schedules.
        row_id_offset = 0
        for i in range(1, self.scheduleNumber + 1):
            schedule_data = self.dataArrays[i - 1]
            if schedule_data is None:
                print(
                    f"Warning: requested schedule data does not exist{self._schedule_qualifier(i)}."
                )
                continue

            cursor.executemany(
                query,
                (
                    (
                        row_id_offset + row_idx,
                        int(data["datasetId"]),
                        int(data["scheduleId"]),
                        datetime2rsktime(data["timestamp"]),
                        int(data["sampleIndex"]),
                        *[data[channel] for channel in sorted_channel_names],
                    )
                    for row_idx, data in enumerate(schedule_data, start=1)
                ),
            )
            row_id_offset += len(schedule_data)

    if self.regions:
        cursor.execute("DELETE FROM region")
        cursor.execute("DELETE FROM regionCal")
        cursor.execute("DELETE FROM regionCast")
        cursor.execute("DELETE FROM regionComment")
        cursor.execute("DELETE FROM regionExclude")
        cursor.execute("DELETE FROM regionGeoData")
        cursor.execute("DELETE FROM regionPlateau")
        cursor.execute("DELETE FROM regionProfile")
        cursor.execute("DELETE FROM regionAtmosphere")
        Cal_id = 0
        Cast_id = 0
        Comment_id = 0
        Exclude_id = 0
        Geodata_id = 0
        Plateau_id = 0
        Profile_id = 0
        Atmosphere_id = 0
        for region in self.regions:
            tableName = "region"
            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            columnValues = [
                region.regionID,
                region.datasetID,
                region.type,
                datetime2rsktime(region.tstamp1),
                datetime2rsktime(region.tstamp2),
                region.label,
                region.description,
                region.collapsed,
            ]
            cursor.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

            if isinstance(region, RegionCal):
                tableName = "regionCal"
                Cal_id += 1
                columnValues = [
                    Cal_id,
                    region.regionID,
                    region.plateauSize,
                    region.channelID,
                    region.sourceID,
                ]
            elif isinstance(region, RegionCast):
                tableName = "regionCast"
                Cast_id += 1
                columnValues = [
                    Cast_id,
                    region.regionID,
                    region.regionProfileID,
                    region.regionType,
                ]
            elif isinstance(region, RegionComment):
                tableName = "regionComment"
                Comment_id += 1
                columnValues = [
                    Comment_id,
                    region.regionID,
                    region.content,
                ]
            elif isinstance(region, RegionExclude):
                tableName = "regionExclude"
                Exclude_id += 1
                columnValues = [
                    Exclude_id,
                    region.regionID,
                    region.enable,
                    region.regionType,
                ]
            elif isinstance(region, RegionGeoData):
                tableName = "regionGeoData"
                Geodata_id += 1
                columnValues = [
                    Geodata_id,
                    region.regionID,
                    region.latitude,
                    region.longitude,
                    getattr(region, "source", None),
                ]
            elif isinstance(region, RegionPlateau):
                tableName = "regionPlateau"
                Plateau_id += 1
                columnValues = [
                    Plateau_id,
                    region.regionID,
                    region.regionCalID,
                    region.refValue,
                    region.refUnit,
                ]
            elif isinstance(region, RegionProfile):
                tableName = "regionProfile"
                Profile_id += 1
                columnValues = [
                    Profile_id,
                    region.regionID,
                ]
            elif isinstance(region, RegionAtmosphere):
                tableName = "regionAtmosphere"
                Atmosphere_id += 1
                columnValues = [
                    Atmosphere_id,
                    region.regionID,
                    region.pressure,
                    region.unit,
                ]
            else:
                continue

            columnNames = ", ".join(tableMap[tableName]["columns"].keys())
            columnBinds = ("?, " * (len(tableMap[tableName]["columns"]))).rstrip(", ")
            cursor.execute(
                f"INSERT INTO {tableName} ({columnNames}) VALUES ({columnBinds})", columnValues
            )

    # Commit the changes and close the connection
    conn.commit()
    conn.close()

    return resolvedOutputFilePath.name
