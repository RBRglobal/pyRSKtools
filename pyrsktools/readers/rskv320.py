#!/usr/bin/env python3
"""
RSK v3.2.0 Reader

This module extends RSKv300Reader to handle schema changes introduced in RSK v3.2.0.
It maintains full backward compatibility by inheriting from RSKv300Reader and only
overriding the mappings and methods that differ between versions.

Key schema changes from 3.0.0 to 3.2.0:
- channel: 'isMeasured'/'isDerived' replaced with 'nature', removed 'label'/'feModuleType'/'feModuleVersion'
- schedule: removed 'channelScheduleGroupId', added 'label'/'stream'/'storage'
- Schedule info tables: removed 'repetitionPeriod' from burst-type schedules
- scheduleContinuous/scheduleDirectional: added 'castDetection'
- instrumentChannel: added new fields for calibration and module info
- New tables: module, channelGroup, channelGroupChannel, calibrationProperty, etc.
- data table: now includes scheduleId in primary key
"""

# Standard/external imports
from typing import *
import sqlite3
import re
import numpy as np
import numpy.typing as npt

# Module imports
from pyrsktools.readers.rskv300 import RSKv300Reader
from pyrsktools.datatypes import *
from pyrsktools.utils import rsktime2datetime, datetime2rsktime, formatchannelname, renamelongname


class RSKv320Reader(RSKv300Reader):
    """Reader for RSK files with schema version 3.2.0.

    Inherits from RSKv300Reader and overrides only the mappings and methods
    that differ between v3.0.0 and v3.2.0 schemas.
    """

    # Note: MIN_SUPPORTED_SEMVER is set to 3.0.0 because some RSK files report v3.0.0
    # in dbInfo but actually have v3.2.0 schema structure. The load_reader() function
    # detects the actual schema and selects this reader appropriately.
    MIN_SUPPORTED_SEMVER: str = "3.0.0"
    MAX_SUPPORTED_SEMVER: str = "3.99.99"  # Supports 3.x versions with v3.2.0 schema

    # =========================================================================
    # Updated Mappings for v3.2.0
    # =========================================================================

    # Channel mapping: 'isMeasured'/'isDerived' replaced with 'nature' in v3.2.0
    # 'label', 'feModuleType', 'feModuleVersion' are no longer in 'channel' table
    CHANNEL_v320_MAPPING: dict = {
        "channelID": ["id", "channel"],
        "shortName": ["shortName", "channel"],
        "longName": ["longName", "channel"],
        "unitsPlainText": ["unitPlainText", "channel"],
        "longNamePlainText": ["longNamePlainText", "channel"],
        "isMeasured": ["nature", "channel"],  # Will be derived from 'nature'
        "isDerived": ["nature", "channel"],  # Will be derived from 'nature'
        "units": ["unit", "channel"],
        "availableGains": ["availableGains", "channel"],
        # These fields now come from instrumentChannel/module tables in v3.2.0
        "label": ["label", "instrumentChannel"],
        "feModuleType": ["firmwareType", "module"],
        "feModuleVersion": ["firmwareVersion", "module"],
    }

    # Schedule mapping: gate moved from schedule to dataset in v3.2.0
    # Added 'label', 'stream', 'storage' fields
    SCHEDULE_v320_MAPPING: dict = {
        "scheduleID": ["id", "schedule"],
        "instrumentID": ["instrumentId", "schedule"],
        "mode": ["mode", "schedule"],
        "gate": ["gate", "dataset"],  # Now fetched from dataset table
    }

    # Schedule info mappings: 'repetitionPeriod' removed in v3.2.0
    # Burst-type schedules no longer have repetitionPeriod

    AverageInfo_v320_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleAverage"],
        "averageID": ["id", "scheduleAverage"],
        "samplingPeriod": ["samplingPeriod", "scheduleAverage"],
        "repetitionPeriod": [
            "burstInterval",
            "scheduleAverage",
        ],  # burstInterval serves as repetitionPeriod
        "samplingCount": ["samplingCount", "scheduleAverage"],
    }

    BurstInfo_v320_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleBurst"],
        "burstID": ["id", "scheduleBurst"],
        "samplingPeriod": ["samplingPeriod", "scheduleBurst"],
        "repetitionPeriod": [
            "burstInterval",
            "scheduleBurst",
        ],  # burstInterval serves as repetitionPeriod
        "samplingCount": ["samplingCount", "scheduleBurst"],
    }

    # ContinuousInfo: added 'castDetection' in v3.2.0
    ContinuousInfo_v320_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleContinuous"],
        "continuousID": ["id", "scheduleContinuous"],
        "samplingPeriod": ["samplingPeriod", "scheduleContinuous"],
        # "castDetection": ["castDetection", "scheduleContinuous"],  # New in v3.2.0
    }

    # DirectionalInfo: added 'castDetection' in v3.2.0
    DirectionalInfo_v320_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleDirectional"],
        "directionalID": ["id", "scheduleDirectional"],
        "direction": ["direction", "scheduleDirectional"],
        "fastPeriod": ["fastPeriod", "scheduleDirectional"],
        "slowPeriod": ["slowPeriod", "scheduleDirectional"],
        "fastThreshold": ["fastThreshold", "scheduleDirectional"],
        "slowThreshold": ["slowThreshold", "scheduleDirectional"],
        # "castDetection": ["castDetection", "scheduleDirectional"],  # New in v3.2.0
    }

    TideInfo_v320_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleTide"],
        "tideID": ["id", "scheduleTide"],
        "samplingPeriod": ["samplingPeriod", "scheduleTide"],
        "repetitionPeriod": [
            "burstInterval",
            "scheduleTide",
        ],  # burstInterval serves as repetitionPeriod
        "samplingCount": ["samplingCount", "scheduleTide"],
    }

    WaveInfo_v320_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleWave"],
        "waveID": ["id", "scheduleWave"],
        "samplingPeriod": ["samplingPeriod", "scheduleWave"],
        "repetitionPeriod": [
            "burstInterval",
            "scheduleWave",
        ],  # burstInterval serves as repetitionPeriod
        "samplingCount": ["samplingCount", "scheduleWave"],
    }

    # InstrumentChannel mapping: added new fields in v3.2.0
    InstrumentChannel_v320_MAPPING: dict = {
        "instrumentID": ["instrumentId", "instrumentChannel"],
        "channelID": ["channelId", "instrumentChannel"],
        "channelOrder": ["channelOrder", "instrumentChannel"],
        "channelStatus": ["channelStatus", "instrumentChannel"],
        "activeCalibrationId": ["activeCalibrationId", "instrumentChannel"],
        "label": ["label", "instrumentChannel"],
        "moduleId": ["moduleId", "instrumentChannel"],
        "moduleAddress": ["moduleAddress", "instrumentChannel"],
        "mode": ["mode", "instrumentChannel"],
        "gain": ["gain", "instrumentChannel"],
    }

    # ChannelGroup family mapping (v3.2.0+).
    ChannelGroup_v320_MAPPING: dict = {
        "id": ["id", "channelGroup"],
        "label": ["label", "channelGroup"],
    }
    ChannelGroupChannel_v320_MAPPING: dict = {
        "id": ["id", "channelGroupChannel"],
        "channelGroupId": ["channelGroupId", "channelGroupChannel"],
        "instrumentChannelId": ["instrumentChannelId", "channelGroupChannel"],
    }
    ScheduleChannelGroup_v320_MAPPING: dict = {
        "id": ["id", "scheduleChannelGroup"],
        "scheduleId": ["scheduleId", "scheduleChannelGroup"],
        "channelGroupId": ["channelGroupId", "scheduleChannelGroup"],
    }

    def __init__(self, db: sqlite3.Connection, semver: str) -> None:
        """Initialise the v3.2.0 reader."""
        super().__init__(db, semver)

    def _derive_measured_derived_from_nature(self, nature: Optional[str]) -> Tuple[int, int]:
        """Derive isMeasured and isDerived values from the 'nature' field.

        In v3.2.0, the 'nature' field replaces 'isMeasured' and 'isDerived'.

        Args:
            nature: The nature value from the channel table

        Returns:
            Tuple of (isMeasured, isDerived) as integers (0 or 1)
        """
        if nature is None:
            return (0, 0)

        nature_lower = nature.lower() if nature else ""

        # Determine isMeasured/isDerived based on nature value
        if nature_lower == "measured":
            return (1, 0)
        elif nature_lower == "derived":
            return (0, 1)
        else:
            # Default: treat as measured if nature is set but unrecognized
            return (1, 0) if nature else (0, 0)

    def channels(self) -> List[Channel]:
        """Get all channels from the 'channel' table.

        Overrides the v3.0.0 implementation to handle the schema changes:
        - 'isMeasured'/'isDerived' derived from 'nature' field
        - 'label', 'feModuleType', 'feModuleVersion' fetched separately if needed
        """
        table = "channel"

        # Check if we have the old schema (isMeasured/isDerived) or new schema (nature)
        table_columns = self._getTableColumns(table)
        has_nature = "nature" in table_columns
        has_is_measured = "isMeasured" in table_columns

        if has_is_measured and not has_nature:
            # Old v3.0.0 schema - delegate to parent
            return super().channels()

        # v3.2.0 schema with 'nature' field
        results = []
        longNamesCount = {}

        cur = self._db.cursor()

        # Build query for v3.2.0 schema
        # Select core channel fields
        cur.execute(
            """
            SELECT 
                c.id,
                c.shortName,
                c.longName,
                c.unitPlainText,
                c.longNamePlainText,
                c.unit,
                c.nature,
                c.availableGains,
                ic.channelOrder,
                ic.label,
                m.firmwareType,
                m.firmwareVersion
            FROM channel c
            LEFT JOIN instrumentChannel ic ON c.id = ic.channelId
            LEFT JOIN module m ON ic.moduleId = m.id
            GROUP BY c.id
        """
        )

        for row in cur.fetchall():
            (
                channel_id,
                short_name,
                long_name,
                unit_plain_text,
                long_name_plain_text,
                unit,
                nature,
                available_gains,
                channel_order,
                label,
                firmware_type,
                firmware_version,
            ) = row

            # Derive isMeasured/isDerived from nature
            is_measured, is_derived = self._derive_measured_derived_from_nature(nature)

            # Handle duplicate channel names
            db_name = long_name
            display_name = renamelongname(short_name, db_name)
            formatted_name = formatchannelname(display_name)
            if formatted_name not in longNamesCount:
                longNamesCount[formatted_name] = 0
            else:
                longNamesCount[formatted_name] += 1
                formatted_name = f"{formatted_name}{longNamesCount[formatted_name]+1}"

            channel = Channel(
                channelID=channel_id,
                shortName=short_name,
                longName=formatted_name,
                unitsPlainText=unit_plain_text,
                longNamePlainText=long_name_plain_text,
                isMeasured=is_measured,
                isDerived=is_derived,
                units=unit,
                label=label or "",
                feModuleType=firmware_type or "",
                feModuleVersion=firmware_version or 0,
                availableGains=available_gains,
                channelOrder=channel_order,
                _dbName=db_name,
            )
            results.append(channel)

        return results

    def schedule(self, scheduleId: int = 1) -> Optional[Schedule]:
        """Get a single schedule from the 'schedule' table.

        In v3.2.0, 'gate' moved from schedule to dataset table.
        """
        cur = self._db.cursor()

        # Check if gate is in schedule table (v3.0.0) or dataset table (v3.2.0)
        schedule_columns = self._getTableColumns("schedule")
        gate_in_schedule = "gate" in schedule_columns

        if gate_in_schedule:
            # v3.0.0 schema - delegate to parent
            return super().schedule(scheduleId)

        # v3.2.0 schema - gate is in dataset table
        cur.execute(
            """
            SELECT
                s.id,
                s.instrumentId,
                s.mode,
                d.gate,
                s.label
            FROM schedule s
            LEFT JOIN dataset d ON s.datasetId = d.id
            WHERE s.id = ?
            ORDER BY s.id DESC
        """,
            (scheduleId,),
        )

        row = cur.fetchone()
        if not row:
            return None

        return Schedule(
            scheduleID=row[0],
            instrumentID=row[1],
            mode=row[2],
            gate=row[3],
            label=row[4],
        )

    def scheduleInfo(
        self, schedule: Optional[Schedule]
    ) -> Optional[
        Union[WaveInfo, ContinuousInfo, DirectionalInfo, BurstInfo, TideInfo, AverageInfo]
    ]:
        """Get the appropriate information relating to the given schedule.

        Overrides parent to use v3.2.0 mappings which handle the removed repetitionPeriod.
        """
        if not schedule:
            return None

        mode = schedule.mode.upper() if schedule.mode else ""

        datatype: Type[
            Union[WaveInfo, ContinuousInfo, DirectionalInfo, BurstInfo, TideInfo, AverageInfo]
        ]
        table: str
        mapping: dict

        if mode == "WAVE":
            datatype, table = WaveInfo, "scheduleWave"
            mapping = self.WaveInfo_v320_MAPPING
        elif mode == "CONTINUOUS":
            datatype, table = ContinuousInfo, "scheduleContinuous"
            mapping = self.ContinuousInfo_v320_MAPPING
        elif mode == "BURST":
            datatype, table = BurstInfo, "scheduleBurst"
            mapping = self.BurstInfo_v320_MAPPING
        elif mode == "TIDE":
            datatype, table = TideInfo, "scheduleTide"
            mapping = self.TideInfo_v320_MAPPING
        elif mode == "AVERAGE":
            datatype, table = AverageInfo, "scheduleAverage"
            mapping = self.AverageInfo_v320_MAPPING
        elif mode == "DDSAMPLING":
            datatype, table = DirectionalInfo, "scheduleDirectional"
            mapping = self.DirectionalInfo_v320_MAPPING
        else:
            return None

        columns = [columnname[0] for columnname in mapping.values()]
        results: List[
            Union[WaveInfo, ContinuousInfo, DirectionalInfo, BurstInfo, TideInfo, AverageInfo]
        ] = self._createDatatypesFromQueryv300(
            datatype,
            table,
            mapping=mapping,
            columns=columns,
            where=f"scheduleId={schedule.scheduleID}",
            limit=1,
        )
        return results[0] if results else None

    def instrumentChannels(self) -> List[InstrumentChannel]:
        """Get everything from the 'instrumentChannel' table.

        Uses v3.2.0 mapping which is compatible with new schema fields.
        """
        datatype, table = InstrumentChannel, "instrumentChannel"
        columns = [col[0] for col in self.InstrumentChannel_v320_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.InstrumentChannel_v320_MAPPING, columns=columns
        )

    def channelGroups(self) -> List[ChannelGroup]:
        """Get everything from the 'channelGroup' table (v3.2.0+)."""
        datatype, table = ChannelGroup, "channelGroup"
        columns = [col[0] for col in self.ChannelGroup_v320_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.ChannelGroup_v320_MAPPING, columns=columns
        )

    def channelGroupChannels(self) -> List[ChannelGroupChannel]:
        """Get everything from the 'channelGroupChannel' table (v3.2.0+)."""
        datatype, table = ChannelGroupChannel, "channelGroupChannel"
        columns = [col[0] for col in self.ChannelGroupChannel_v320_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.ChannelGroupChannel_v320_MAPPING, columns=columns
        )

    def scheduleChannelGroups(self) -> List[ScheduleChannelGroup]:
        """Get everything from the 'scheduleChannelGroup' table (v3.2.0+)."""
        datatype, table = ScheduleChannelGroup, "scheduleChannelGroup"
        columns = [col[0] for col in self.ScheduleChannelGroup_v320_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.ScheduleChannelGroup_v320_MAPPING, columns=columns
        )

    def _data(
        self,
        table: str,
        channels: List[Channel],
        startTime: np.datetime64,
        endTime: np.datetime64,
        schedule: int = 1,
    ) -> npt.NDArray:
        """Read data from the data table.

        Overrides the parent implementation to handle v3.2.0 schema differences:
        - v3.2.0 data table only has: timestamp, scheduleId, channel01, channel02, ...
        - v3.0.0 transitional schema has: id, datasetId, scheduleId, timestamp, sampleIndex, channel01, ...

        This method auto-detects the schema and synthesizes missing columns for v3.2.0
        to provide a consistent output format with: id, datasetId, scheduleId, timestamp, sampleIndex.
        """
        tstampColumn = "timestamp"
        t1, t2 = datetime2rsktime(startTime), datetime2rsktime(endTime)
        channelRe = re.compile(r"channel(\d+)")

        # Get actual columns in the table to detect schema version
        columns = self._getTableColumns(table)

        # Detect if this is true v3.2.0 schema (no 'id' column) or transitional schema
        has_id_column = "id" in columns
        has_sampleIndex = "sampleIndex" in columns
        is_v320_schema = not has_id_column or not has_sampleIndex

        # Always use consistent output format with all metadata columns
        types = [
            ("timestamp", "datetime64[ms]"),
            ("id", "int64"),
            ("datasetId", "int64"),
            ("scheduleId", "int64"),
            ("sampleIndex", "int64"),
        ]

        if is_v320_schema:
            # True v3.2.0 schema - only query available columns
            queryColumns = [tstampColumn, "scheduleId"]
        else:
            # Transitional schema - query all metadata columns
            queryColumns = [tstampColumn, "id", "datasetId", "scheduleId", "sampleIndex"]

        # Add channel columns using channelOrder (fallback to channelID)
        suffix_to_channel = {c._col_index: c for c in channels}
        for key in columns:
            if match := channelRe.match(key):
                suffix = int(match.group(1))
                if suffix in suffix_to_channel:
                    types.append((suffix_to_channel[suffix].longName, "float64"))
                    queryColumns.append(key)

        # Execute query
        rows = self._query(
            table,
            columns=queryColumns,
            where=f"{tstampColumn} BETWEEN {t1} AND {t2} AND scheduleId = {schedule}",
            orderByAsc=tstampColumn,
        )

        if not rows:
            return np.array([], dtype=types)

        if is_v320_schema:
            # Get datasetId from dataset table (use first dataset)
            cur = self._db.cursor()
            cur.execute("SELECT id FROM dataset LIMIT 1")
            dataset_row = cur.fetchone()
            datasetId = dataset_row[0] if dataset_row else 1

            # Synthesize missing columns for v3.2.0 schema:
            # - id: Sequential row number (1, 2, 3, ...) - will be globally sequential for this query
            # - sampleIndex: Sequential row number within this schedule (1, 2, 3, ...)
            #
            # Note: These synthesized values are relative to the queried data, not absolute
            # positions in the full dataset. After reading, RSK.sortdataid() can be called
            # to re-index the data if needed (e.g., after combining multiple reads or
            # after operations that add/remove data points).
            #
            # Row format from query: (timestamp, scheduleId, channel01, channel02, ...)
            # Output format: (timestamp, id, datasetId, scheduleId, sampleIndex, channel01, ...)
            def transform_row(idx: int, r: Any) -> Tuple[Any, ...]:
                timestamp = rsktime2datetime(r[0])
                row_id = idx + 1  # Synthesize id as sequential row number
                sched_id = r[1]  # scheduleId from query
                sample_idx = idx + 1  # Synthesize sampleIndex as sequential row number
                channel_values = r[2:]  # Remaining are channel values
                return (timestamp, row_id, datasetId, sched_id, sample_idx, *channel_values)

            return np.fromiter(
                (transform_row(idx, r) for idx, r in enumerate(rows)), dtype=types, count=len(rows)
            )
        else:
            # Transitional schema - data already has all columns
            return np.fromiter(
                ((rsktime2datetime(r[0]), *r[1:]) for r in rows), dtype=types, count=len(rows)
            )
