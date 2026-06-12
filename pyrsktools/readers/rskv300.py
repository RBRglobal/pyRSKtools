#!/usr/bin/env python3
# Standard/external imports
from typing import *
import dataclasses

# Module imports
from pyrsktools.readers import Reader
from pyrsktools.utils import rsktime2datetime, formatchannelname, renamelongname
from pyrsktools.datatypes import *


class RSKv300Reader(Reader):
    # NOTE: RSK version number decoupled with Ruskin version since v3.0.0. The data schema will be uniform for different types
    TYPE: Optional[str] = None
    MIN_SUPPORTED_SEMVER: str = "3.0.0"
    MAX_SUPPORTED_SEMVER: str = "3.1.99"  # Supports up to but not including 3.2.0

    INSTRUMENT_v300_MAPPING: dict = {
        "instrumentID": ["id", "instrument"],
        "serialID": ["serialId", "instrument"],
        "model": ["model", "instrument"],
        "firmwareVersion": ["firmwareVersion", "instrument"],
        "firmwareType": ["firmwareType", "instrument"],
        "partNumber": ["partNumber", "instrument"],
    }

    DEPLOYMENT_v300_MAPPING: dict = {
        "deploymentID": ["id", "dataset"],
        "instrumentID": ["instrumentId", "dataset"],
        "comment": ["comment", "dataset"],
        "loggerStatus": ["instrumentStatus", "dataset"],
        "loggerTimeDrift": ["instrumentTimeDrift", "dataset"],
        "timeOfDownload": ["timeOfDownload", "dataset"],
        "name": ["label", "dataset"],
        # "sampleSize":[], # SELECT COUNT(*) FROM data, fixed in _createDatatypesFromQueryv300
        "dataStorage": ["dataStorage", "dataset"],
        # "loggerInitialStatus":[], # removed
    }

    CHANNEL_v300_MAPPING: dict = {
        "channelID": ["id", "channel"],
        "shortName": ["shortName", "channel"],
        "longName": ["longName", "channel"],
        "unitsPlainText": ["unitPlainText", "channel"],
        "longNamePlainText": ["longNamePlainText", "channel"],
        "isMeasured": ["isMeasured", "channel"],
        "isDerived": ["isDerived", "channel"],
        "units": ["unit", "channel"],
        "availableGains": ["availableGains", "channel"],
        "channelOrder": ["channelOrder", "instrumentChannel"],
        "label": ["label", "instrumentChannel"],
        "feModuleType": ["firmwareType", "module"],
        "feModuleVersion": ["firmwareVersion", "module"],
    }
    SCHEDULE_v300_MAPPING: dict = {
        "scheduleID": ["id", "schedule"],
        "instrumentID": ["instrumentId", "schedule"],
        "mode": ["mode", "schedule"],
        "gate": ["gate", "dataset"],
        "label": ["label", "schedule"],
    }
    AverageInfo_v300_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleAverage"],
        "averageID": ["id", "scheduleAverage"],
        "samplingPeriod": ["samplingPeriod", "scheduleAverage"],
        "repetitionPeriod": ["burstInterval", "scheduleAverage"],  # ? TBC
        "samplingCount": ["samplingCount", "scheduleAverage"],
    }
    BurstInfo_v300_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleBurst"],
        "burstID": ["id", "scheduleBurst"],
        "samplingPeriod": ["samplingPeriod", "scheduleBurst"],
        "repetitionPeriod": ["burstInterval", "scheduleBurst"],
        "samplingCount": ["samplingCount", "scheduleBurst"],
    }
    ContinuousInfo_v300_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleContinuous"],
        "continuousID": ["id", "scheduleContinuous"],
        "samplingPeriod": ["samplingPeriod", "scheduleContinuous"],
    }
    DirectionalInfo_v300_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleDirectional"],
        "directionalID": ["id", "scheduleDirectional"],
        "direction": ["direction", "scheduleDirectional"],
        "fastPeriod": ["fastPeriod", "scheduleDirectional"],
        "slowPeriod": ["slowPeriod", "scheduleDirectional"],
        "fastThreshold": ["fastThreshold", "scheduleDirectional"],
        "slowThreshold": ["slowThreshold", "scheduleDirectional"],
    }
    TideInfo_v300_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleTide"],
        "tideID": ["id", "scheduleTide"],
        "samplingPeriod": ["samplingPeriod", "scheduleTide"],
        "repetitionPeriod": ["burstInterval", "scheduleTide"],
        "samplingCount": ["samplingCount", "scheduleTide"],
    }
    WaveInfo_v300_MAPPING: dict = {
        "scheduleID": ["scheduleId", "scheduleWave"],
        "waveID": ["id", "scheduleWave"],
        "samplingPeriod": ["samplingPeriod", "scheduleWave"],
        "repetitionPeriod": ["burstInterval", "scheduleWave"],
        "samplingCount": ["samplingCount", "scheduleWave"],
    }

    CALIBRATION_v300_MAPPING: dict = {
        "calibrationID": ["id", "calibration"],
        "channelOrder": ["instrumentChannelId", "calibration"],  # need confirmation
        "instrumentID": ["instrumentChannelId", "calibration"],  # need confirmation
        "tstamp": ["timestamp", "calibration"],
        "equation": ["equation", "calibration"],
    }

    COEFFICIENT_v300_MAPPING: dict = {
        "id": ["id", "coefficient"],
        "calibrationId": ["calibrationId", "coefficient"],
        "key": ["key", "coefficient"],
        "value": ["value", "coefficient"],
    }
    PARAMETER_v300_MAPPING: dict = {
        "parameterID": ["id", "setting"],
        "tstamp": ["timestamp", "calibrationPropertyTimestamp"],
    }
    # dict values = [new field name, new table name]
    PARAMETERKEY_v300_MAPPING: dict = {
        "parameterID": ["settingLogId", "setting"],
        "key": ["key", "setting"],
        "value": ["value", "setting"],
    }
    RANG_v300_MAPPING: dict = {
        "instrumentID": ["instrumentId", "instrumentChannel"],
        "channelID": ["channelId", "instrumentChannel"],
        "channelOrder": ["channelOrder", "instrumentChannel"],
        "mode": ["mode", "instrumentChannel"],
        "gain": ["gain", "instrumentChannel"],
        "availableGains": ["availableGains", "channel"],
    }
    InstrumentSensor_v300_MAPPING: dict = {
        "instrumentID": ["instrumentId", "instrumentSensor"],
        "sensorID": ["sensorId", "instrumentSensor"],
        "channelOrder": ["channelOrder", "instrumentSensor"],
        "serialID": ["serialId", "instrumentSensor"],
        "details": ["detail", "instrumentSensor"],
    }
    InstrumentChannel_v300_MAPPING: dict = {
        "instrumentID": ["instrumentId", "instrumentChannel"],
        "channelID": ["channelId", "instrumentChannel"],
        "channelOrder": ["channelOrder", "instrumentChannel"],
        "channelStatus": ["channelStatus", "instrumentChannel"],
    }
    POWER_v300_MAPPING: dict = {
        "deploymentID": ["datasetId", "power"],
        "internalBatteryType": ["internalBatteryType", "power"],
        "externalBatteryType": ["externalBatteryType", "power"],
        "internalBatteryCapacity": ["internalBatteryCapacity", "power"],
        "externalBatteryCapacity": ["externalBatteryCapacity", "power"],
        "internalEnergyUsed": ["internalEnergyUsed", "power"],
        "externalEnergyUsed": ["externalEnergyUsed", "power"],
        "e1": ["e1", "power"],
        "p1": ["p1", "power"],
        "p2": ["p2", "power"],
        "p3": ["p3", "power"],
        # "powerSupplyPartNumber":[], #??
        "cellCount": ["cellCount", "power"],
    }

    def _queryv300(
        self,
        table: str,
        mapDict: dict,
        columns: Optional[Collection[str]] = None,
        where: Optional[str] = None,
        orderByAsc: Optional[str] = None,
        orderByDesc: Optional[str] = None,
        limit: Optional[int] = None,
        innerJoin: Optional[Tuple[str, str]] = None,
        outerJoin: Optional[Tuple[str, str]] = None,
    ) -> List[Any]:
        """Execute a query for the given table.

        Args:
            table (str): the primary table for the query
            mapDict (dict): dict for the mapping
            columns: (List[str], optional): list of columns to select. Defaults to None (meaning all columns: *).
            where (str, optional): condition(s) to filter with WHERE. Defaults to None.
            orderByAsc (str, optional): column name to ascendingly order by. Defaults to None.
            orderByDesc (str, optional): column name to descendingly order by. Defaults to None.
            limit (int, optional): limit number results. Defaults to None.
            innerJoin (Tuple[str, str], optional): tuple where first element is table
                to join and second element is the column to INNER join on. Defaults to (None, None).
            outerJoin (Tuple[str, str], optional): tuple where first element is table
                to join and second element is the column to OUTER join on. Only supports LEFT OUTER JOIN.
                Defaults to (None, None).

        Raises:
            TypeError: if caller specifies multiple parameters that are not compatible with one another.

        Returns:
            List[Any]: List of rows returned by the query
        """
        if table not in self._tables:
            return []
        if innerJoin and innerJoin[0] not in self._tables:
            return []
        if outerJoin and outerJoin[0] not in self._tables:
            return []

        if innerJoin and outerJoin:
            raise TypeError("Query specified both innerJoin and outerJoin.")

        if orderByAsc and orderByDesc:
            raise TypeError("Query specified both orderByAsc and orderByDesc.")

        cur = self._db.cursor()

        # Create a list of columns where its table is the primary table
        primaryCol = [value[0] for value in mapDict.values() if value[1] == table]
        matching_columns = [col for col in columns if col in primaryCol]
        non_matching_columns = [col for col in columns if col not in primaryCol]

        table_columns = [f"{table}.{col}" for col in matching_columns]
        joined_columns = ", ".join(table_columns)
        columnsStr = joined_columns if columns else "*"
        where = f"WHERE {where}" if where else ""
        orderByAsc = f"ORDER BY {table}.{orderByAsc} ASC" if orderByAsc else ""
        orderByDesc = f"ORDER BY {table}.{orderByDesc} DESC" if orderByDesc else ""
        limitStr = f"LIMIT {limit}" if limit else ""

        # Find keys where the column mapped is not in the primary table
        colLeft = {key: values for key, values in mapDict.items() if values[1] != table}
        joinStr = ""
        additonalSelectStr = ""
        if colLeft:
            for key, values in colLeft.items():
                joinStrTemp = ""
                if values[0] in non_matching_columns:
                    if values[1] not in joinStr:
                        joinStrTemp = f"LEFT JOIN {values[1]} ON {table}.id = {values[1]}.id "
                    SelectStr = f"{values[1]}.{values[0]}"
                    joinStr = joinStr + joinStrTemp
                    if additonalSelectStr:  # If additonalSelectStr is not empty
                        additonalSelectStr = f"{additonalSelectStr}, {SelectStr}"
                    else:  # If additonalSelectStr is empty
                        additonalSelectStr = SelectStr

        innerJoinStr = (
            (
                f"INNER JOIN {innerJoin[0]} ON {table}.{innerJoin[1][-2:].lower()}={innerJoin[0]}.{innerJoin[1]}"
            )  # field name changed from regionID to id, so innerJoin[1][-2:] instead of innerJoin[1]
            if innerJoin
            else ""
        )
        outerJoinStr = (
            (
                f"LEFT OUTER JOIN {outerJoin[0]} ON {table}.{outerJoin[1][-2:].lower()}={outerJoin[0]}.{outerJoin[1]}"
            )
            if outerJoin
            else ""
        )

        if additonalSelectStr:
            cur.execute(
                f"SELECT {columnsStr}, {additonalSelectStr} FROM {table} {joinStr} {innerJoinStr} {outerJoinStr} {where} {orderByAsc} {orderByDesc} {limitStr}"
            )
        else:
            cur.execute(
                f"SELECT {columnsStr} FROM {table} {joinStr} {innerJoinStr} {outerJoinStr} {where} {orderByAsc} {orderByDesc} {limitStr}"
            )

        return cur.fetchall()

    def _createDatatypesFromQueryv300(
        self, datatype: Type[Any], table: str, mapping: dict = {}, **kwargs: Any
    ) -> List[Any]:
        results = []
        # Key-value pair where the class instance variable name are the keys, and types are the values
        dataFields: dict = {}
        # Set of key/column names common between datatype and DB table
        # commonFields: Set[str] = set()

        # Count sample size for 3.0.0 deployment mapping
        if mapping == RSKv300Reader.DEPLOYMENT_v300_MAPPING:
            cur = self._db.cursor()
            cur.execute("SELECT COUNT(*) FROM data")
            sampleSize = cur.fetchone()[0]

        for row in self._queryv300(table, mapping, **kwargs):
            if mapping:
                dataFields = {attr: value for attr, value in zip(mapping.keys(), row)}
                if mapping == RSKv300Reader.DEPLOYMENT_v300_MAPPING:
                    dataFields["sampleSize"] = sampleSize
                instance = datatype(
                    **{
                        field: (
                            dataFields[field]
                            if "tstamp" not in field
                            else rsktime2datetime(dataFields[field])
                        )
                        for field in mapping.keys()
                    }
                )

            results.append(instance)

        return results

    def _queryV300Region(
        self: Reader,
        table: str,
        columns: Optional[Collection[str]] = None,
        where: Optional[str] = None,
        orderByAsc: Optional[str] = None,
        orderByDesc: Optional[str] = None,
        limit: Optional[int] = None,
        innerJoin: Optional[Tuple[str, str]] = None,
        outerJoin: Optional[Tuple[str, str]] = None,
    ) -> List[Any]:
        """Execute a query for the given table. Used specifically for Region queries

        Args:
            table (str): table to query
            columns: (List[str], optional): list of columns to select. Defaults to None (meaning all columns: *).
            where (str, optional): condition(s) to filter with WHERE. Defaults to None.
            orderByAsc (str, optional): column name to ascendingly order by. Defaults to None.
            orderByDesc (str, optional): column name to descendingly order by. Defaults to None.
            limit (int, optional): limit number results. Defaults to None.
            innerJoin (Tuple[str, str], optional): tuple where first element is table
                to join and second element is the column to INNER join on. Defaults to (None, None).
            outerJoin (Tuple[str, str], optional): tuple where first element is table
                to join and second element is the column to OUTER join on. Only supports LEFT OUTER JOIN.
                Defaults to (None, None).

        Raises:
            TypeError: if caller specifies multiple parameters that are not compatible with one another.

        Returns:
            List[Any]: List of rows returned by the query
        """
        if table not in self._tables:
            return []
        if innerJoin and innerJoin[0] not in self._tables:
            return []
        if outerJoin and outerJoin[0] not in self._tables:
            return []

        if innerJoin and outerJoin:
            raise TypeError("Query specified both innerJoin and outerJoin.")

        if orderByAsc and orderByDesc:
            raise TypeError("Query specified both orderByAsc and orderByDesc.")

        cur = self._db.cursor()

        columnsStr = ", ".join(columns) if columns else "*"
        where = f"WHERE {where}" if where else ""
        orderByAsc = f"ORDER BY {orderByAsc} ASC" if orderByAsc else ""
        orderByDesc = f"ORDER BY {orderByDesc} DESC" if orderByDesc else ""
        limitStr = f"LIMIT {limit}" if limit else ""
        innerJoinStr = (
            (f"INNER JOIN {innerJoin[0]} ON {table}.id={innerJoin[0]}.{innerJoin[1]}")
            if innerJoin
            else ""
        )
        outerJoinStr = (
            (f"LEFT OUTER JOIN {outerJoin[0]} ON {table}.id={outerJoin[0]}.{outerJoin[1]}")
            if outerJoin
            else ""
        )
        cur.execute(
            f"SELECT {columnsStr} FROM {table} {innerJoinStr} {outerJoinStr} {where} {orderByAsc} {orderByDesc} {limitStr}"
        )

        return cur.fetchall()

    def _createDatatypesFromQueryV300Region(
        self: Reader, datatype: Type[Any], table: str, **kwargs: Any
    ) -> List[Any]:
        results = []
        # Key-value pair where the class instance variable name are the keys, and types are the values
        datatypeFields: dict = {}
        # Set of key/column names common between datatype and DB table
        commonFields: Set[str] = set()

        for row in self._queryV300Region(table, **kwargs):  # type: ignore[attr-defined]
            if not datatypeFields:
                datatypeFields = {field.name: field.type for field in dataclasses.fields(datatype)}
                commonFields = set(row.keys()).intersection(datatypeFields.keys())

            instance = datatype(
                **{
                    field: (
                        row[field]
                        if datatypeFields[field] != "datetime64"
                        else rsktime2datetime(row[field])
                    )
                    for field in commonFields
                }
            )
            results.append(instance)

        return results

    def _queryv300_crosstable(self, table: str, columns: Union[str, List]) -> List[Any]:
        """Execute a query for the given column from the given table.

        Args:
            table (str): table to query
            columns: (Union[str,List], optional): list of columns to select. Defaults to None (meaning all columns: *).

        Raises:
            TypeError: if caller specifies multiple parameters that are not compatible with one another.

        Returns:
            List[Any]: List of content returned by the query
        """
        if table not in self._tables:
            return []
        cur = self._db.cursor()
        columnsStr = ", ".join(columns) if columns else "*"

        cur.execute(f"SELECT {columnsStr} FROM {table}")

        return cur.fetchall()

    def instrument(self) -> Optional[Instrument]:
        """Get a single instrument from the 'instrument' table.
        Filters for the instrument with the smallest id(instrumentID).
        """
        datatype, table = Instrument, "instrument"
        columns = [columnname[0] for columnname in self.INSTRUMENT_v300_MAPPING.values()]
        # columns: Set[str] = {field.name for field in dataclasses.fields(childClass)}

        results = self._createDatatypesFromQueryv300(
            datatype,
            table,
            mapping=self.INSTRUMENT_v300_MAPPING,
            columns=columns,
            orderByAsc="id",
            limit=1,
        )
        return results[0] if results else None  # type: ignore

    def deployment(self: Reader) -> Optional[Deployment]:
        """Get a single deployment from the 'deployments' table.
        Filters for the deployment with the smallest instrumentID (foreign key).
        """
        datatype, table = Deployment, "dataset"
        columns = [columnname[0] for columnname in self.DEPLOYMENT_v300_MAPPING.values()]  # type: ignore[attr-defined]

        results = self._createDatatypesFromQueryv300(  # type: ignore[attr-defined]
            datatype,
            table,
            mapping=self.DEPLOYMENT_v300_MAPPING,  # type: ignore[attr-defined]
            columns=columns,
            orderByAsc="instrumentID",
            limit=1,
        )
        return results[0] if results else None  # type: ignore

    def deployments(self: Reader) -> List[Deployment]:
        """Get all deployments from the 'deployments' table."""
        results = []
        datatype, table = Deployment, "dataset"
        columns = [columnname[0] for columnname in self.DEPLOYMENT_v300_MAPPING.values()]  # type: ignore[attr-defined]

        results = self._createDatatypesFromQueryv300(  # type: ignore[attr-defined]
            datatype,
            table,
            mapping=self.DEPLOYMENT_v300_MAPPING,  # type: ignore[attr-defined]
            columns=columns,
            orderByAsc="instrumentID",
        )
        return results

    def channels(self) -> List[Channel]:
        """Get all channels from the 'channel' table."""
        datatype, table = (
            Channel,
            "channel",
        )  # table name changes from "channels" to "channel" since v3.0.0
        mapping = self.CHANNEL_v300_MAPPING
        columns = [columnname[0] for columnname in self.CHANNEL_v300_MAPPING.values()]

        # NOTE: Below is a slightly modified version of _createDatatypesFromQuery()

        results = []
        # Key-value pair where the class instance variable name are the keys, and types are the values
        dataFields: dict = {}
        # Keep track of how many times we have hit a specific channel name
        longNamesCount = {}

        for row in self._queryv300(table, mapping, columns=columns):
            if mapping:
                dataFields = {attr: value for attr, value in zip(mapping.keys(), row)}
                fields: Dict[str, Any] = {
                    field: (
                        dataFields[field]
                        if "tstamp" not in field
                        else rsktime2datetime(dataFields[field])
                    )
                    for field in mapping.keys()
                }
                fields["_dbName"] = fields["longName"]
                displayName = renamelongname(fields.get("shortName", ""), fields["_dbName"])
                longName = formatchannelname(displayName)
                if longName not in longNamesCount:
                    longNamesCount[longName] = 0
                else:
                    longNamesCount[longName] += 1
                    longName = f"{longName}{longNamesCount[longName]+1}"
                fields["longName"] = longName
                instance = datatype(**fields)

                results.append(instance)
            else:
                raise ValueError(
                    "The mapping between channel datatype attributes and column names in v3.0.0 is not specified."
                )

        return results

    def schedule(self, scheduleId: int = 1) -> Optional[Schedule]:
        """Get a single schedule from the 'schedule' table.
        Filters for the schedule with the largest scheduleId."""
        datatype, table = Schedule, "schedule"
        columns = [columnname[0] for columnname in self.SCHEDULE_v300_MAPPING.values()]

        results = self._createDatatypesFromQueryv300(
            datatype,
            table,
            mapping=self.SCHEDULE_v300_MAPPING,
            columns=columns,
            where=f"schedule.id = {scheduleId}",
            orderByDesc="id",
            # limit=1,
        )
        return results[0] if results else None  # type: ignore

    def scheduleInfo(
        self, schedule: Optional[Schedule]
    ) -> Optional[
        Union[WaveInfo, ContinuousInfo, DirectionalInfo, BurstInfo, TideInfo, AverageInfo]
    ]:
        """Get the appropriate information relating to the given schedule."""
        # The text for schedule mode in 3.0.0 seem to have become all uppercase
        if not schedule:
            return None

        if schedule.mode == "wave".upper() or schedule.mode == "wave":
            datatype, table = WaveInfo, "scheduleWave"
            mapping = self.WaveInfo_v300_MAPPING
            columns = [columnname[0] for columnname in mapping.values()]

        elif schedule.mode == "continuous".upper() or schedule.mode == "continuous":
            datatype, table = ContinuousInfo, "scheduleContinuous"  # type: ignore
            mapping = self.ContinuousInfo_v300_MAPPING
            columns = [columnname[0] for columnname in mapping.values()]

        elif schedule.mode == "burst".upper() or schedule.mode == "burst":
            datatype, table = BurstInfo, "scheduleBurst"  # type: ignore
            mapping = self.BurstInfo_v300_MAPPING
            columns = [columnname[0] for columnname in mapping.values()]

        elif schedule.mode == "tide".upper() or schedule.mode == "tide":
            datatype, table = TideInfo, "scheduleTide"  # type: ignore
            mapping = self.TideInfo_v300_MAPPING
            columns = [columnname[0] for columnname in mapping.values()]

        elif schedule.mode == "average".upper() or schedule.mode == "average":
            datatype, table = AverageInfo, "scheduleAverage"  # type: ignore
            mapping = self.AverageInfo_v300_MAPPING
            columns = [columnname[0] for columnname in mapping.values()]

        elif schedule.mode == "ddsampling".upper() or schedule.mode == "ddsampling":
            datatype, table = DirectionalInfo, "scheduleDirectional"  # type: ignore
            mapping = self.DirectionalInfo_v300_MAPPING
            columns = [columnname[0] for columnname in mapping.values()]

        else:
            return None

        results = self._createDatatypesFromQueryv300(
            datatype,
            table,
            mapping=mapping,
            columns=columns,
            where=f"scheduleId={schedule.scheduleID}",
            limit=1,
        )
        return results[0] if results else None  # type: ignore

    def power(self: Reader) -> List[Power]:
        """Get all power values from the 'power' table."""
        results = []
        datatype, table = Power, "power"
        columns = [col[0] for col in self.POWER_v300_MAPPING.values()]  # type: ignore[attr-defined]
        results = self._createDatatypesFromQueryv300(  # type: ignore[attr-defined]
            datatype, table, self.POWER_v300_MAPPING, columns=columns  # type: ignore[attr-defined]
        )
        return results

    def calibrations(self) -> List[Calibration]:
        datatype, table = Calibration, "calibration"
        coefTable = "coefficient"
        mapping = self.CALIBRATION_v300_MAPPING
        columns = [columnname[0] for columnname in self.CALIBRATION_v300_MAPPING.values()]

        # NOTE: below is a modified version of self._createDatatypesFromQuery()
        results = []
        dataFields: dict = {}

        for row in self._queryv300(table, mapping, columns=columns):
            if mapping:
                dataFields = {attr: value for attr, value in zip(mapping.keys(), row)}
                fieldsDict: Dict[str, Any] = {
                    field: (
                        dataFields[field]
                        if "tstamp" not in field
                        else rsktime2datetime(dataFields[field])
                    )
                    for field in mapping.keys()
                }

                # In full RSKs, there are a variable number of coefficients related
                # to each calibration row, however they are in a separate "coefficients" table.
                # The below grabs all the coefficients from that separate table and merges them
                # into our datatype instance.
                calibrationID = fieldsDict["calibrationID"]

                # For dictionaries below, key is coefficient number and value are...coef value.
                fieldsDict["c"], fieldsDict["x"], fieldsDict["n"] = {}, {}, {}
                # Set up offset and slope
                fieldsDict["offset"], fieldsDict["slope"] = None, None
                for cRow in self._queryv300(
                    coefTable,
                    mapDict=self.COEFFICIENT_v300_MAPPING,
                    columns=[],
                    where=f"calibrationId = {calibrationID}",
                    orderByAsc="key",
                ):
                    coefValue = np.nan if cRow["value"] is None else cRow["value"]
                    if cRow["key"].startswith("o"):
                        fieldsDict["offset"] = float(coefValue)
                    elif cRow["key"].startswith("s"):
                        fieldsDict["slope"] = float(coefValue)
                    else:
                        coefKey = int(cRow["key"][1:])
                        if cRow["key"].startswith("c"):
                            fieldsDict["c"][coefKey] = float(coefValue)
                        elif cRow["key"].startswith("x"):
                            fieldsDict["x"][coefKey] = float(coefValue)
                        elif cRow["key"].startswith("n"):
                            fieldsDict["n"][coefKey] = int(coefValue)
                        else:
                            raise ValueError(
                                f"Unsupported coefficient type found in '{coefTable}' table: {coefKey}"
                            )

                results.append(datatype(**fieldsDict))
            else:
                raise ValueError(
                    "The mapping between channel datatype attributes and column names in v3.0.0 is not specified."
                )

        return results

    def dataset(self) -> List:
        results: list = []
        return results

    def regions(
        self,
    ) -> List[
        Union[
            RegionCal,
            RegionCast,
            RegionComment,
            RegionExclude,
            RegionGeoData,
            RegionPlateau,
            RegionProfile,
            RegionAtmosphere,
        ]
    ]:
        results = []
        parentTable = "region"

        for childClass, mapping in self.REGION_TYPE_MAPPING.items():
            childTable = mapping["table"]
            regionType = mapping["type"]

            # the order of elements in columns matters as it will be mapped to the datatype variable names, so here use list instead of set

            columns_childClass: list = [field.name for field in dataclasses.fields(childClass)]
            # print(columns_childClass)
            # adjust the column names to match the new schema
            columns = [
                (
                    f"{parentTable}.type"
                    if col == "type"
                    else (
                        f"{parentTable}.id"
                        if col == "regionID"
                        else col.replace("ID", "Id")
                        if "ID" in col
                        else col
                    )
                )
                for col in columns_childClass
                # NOTE: the column names of tstamp1 and tstamp2 may also change
            ]

            if regionType == "CAST" or regionType == "EXCLUSION":
                columns = [
                    f"{childTable}.type as regionType" if col == "regionType" else col
                    for col in columns
                ]

            # Use the V300 query method specifically for region
            for row in self._queryV300Region(
                parentTable,
                columns=columns,
                outerJoin=(childTable, "regionId"),
                where=f'{parentTable}.type="{regionType}"',
            ):
                childClassFields = {attr: value for attr, value in zip(columns_childClass, row)}
                fieldsDict: Dict[str, Any] = {
                    field: (
                        childClassFields[field]
                        if field != "tstamp1" and field != "tstamp2"
                        else rsktime2datetime(childClassFields[field])
                    )
                    for field in columns_childClass
                }
                instance = childClass(**fieldsDict)
                results.append(instance)

        return results

    def epoch(self: Reader) -> Optional[Epoch]:
        """In v3.0.0, there is no 'epoch' table. The startTime and endTime
        from previous epoch table now exist in the 'dataset' table.
        Get a single pair of startTime and endTime from the 'dataset' table.
        Filters for the epoch with the smallest datasetId (foreign key)."""
        datatype, table = Epoch, "dataset"
        # Here use the default Reader which read the common fields between datatype variable names and the table column names
        results = self._createDatatypesFromQuery(datatype, table, orderByAsc="id", limit=1)
        return results[0] if results else None  # type: ignore

    def parameters(self) -> List[Parameter]:
        """Get all parameters from the 'parameter' table."""
        datatype, table = Parameter, "parameter"
        columns = [col[0] for col in self.PARAMETER_v300_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.PARAMETER_v300_MAPPING, columns=columns
        )

    def parameterKeys(self) -> List[ParameterKey]:
        """Get everything from the 'parameterKey' table."""
        datatype, table = ParameterKey, "parameterKey"
        columns = [col[0] for col in self.PARAMETERKEY_v300_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.PARAMETERKEY_v300_MAPPING, columns=columns
        )

    def appSettings(self: Reader) -> List[AppSetting]:
        """Get everything from the 'appSetting' table."""
        datatype, table = AppSetting, "appSetting"
        return self._createDatatypesFromQuery(datatype, table)

    def ranging(self) -> List[Range]:
        """Get everything from the 'ranging' table."""
        datatype, table = Range, "ranging"
        columns = [col[0] for col in self.RANG_v300_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.RANG_v300_MAPPING, columns=columns
        )

    def instrumentSensors(self) -> List[InstrumentSensor]:
        """Get everything from the 'instrumentSensor' table."""
        datatype, table = InstrumentSensor, "instrumentSensor"
        columns = [col[0] for col in self.InstrumentSensor_v300_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.InstrumentSensor_v300_MAPPING, columns=columns
        )

    def instrumentChannels(self) -> List[InstrumentChannel]:
        """Get everything from the 'instrumentChannel' table."""
        datatype, table = InstrumentChannel, "instrumentChannel"
        columns = [col[0] for col in self.InstrumentChannel_v300_MAPPING.values()]
        return self._createDatatypesFromQueryv300(
            datatype, table, self.InstrumentChannel_v300_MAPPING, columns=columns
        )
