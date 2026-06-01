#!/usr/bin/env python3
# Standard/external imports
import sqlite3
from typing import Tuple, Union

# Module imports (exports)
from .reader import Reader
from .rskfull import RSKFullReader
from .rskepdesktop import RSKEPDesktopReader
from .rskv300 import RSKv300Reader
from .rskv320 import RSKv320Reader
from pyrsktools.datatypes import DbInfo
from pyrsktools.utils import semver2int


def load_reader(db: sqlite3.Connection) -> Tuple[DbInfo, Reader]:
    cur = db.cursor()
    # Get version information
    cur.execute("SELECT version, type FROM dbInfo ORDER BY _rowid_ DESC LIMIT 1")
    r = cur.fetchone()

    dbInfo = DbInfo(version=r[0], type=r[1])

    reader: Union[RSKFullReader, RSKEPDesktopReader, RSKv300Reader, RSKv320Reader] = None
    # Create schema depending on type or version
    if semver2int(dbInfo.version) >= semver2int("3.0.0"):
        if dbInfo.type in ["cervello", "skinny"]:
            raise TypeError(
                f"Unsupported RSK type: {dbInfo.type}. Please open the file with Ruskin first."
            )
        else:
            # Select appropriate reader based on schema version and actual schema structure
            # Some RSK files may have v3.2.0 schema features but report v3.0.0 in dbInfo
            version_int = semver2int(dbInfo.version)

            # Detect actual schema by checking for v3.2.0-specific features
            cur = db.cursor()
            cur.execute("PRAGMA table_info(schedule)")
            schedule_cols = {row[1] for row in cur.fetchall()}
            has_v320_schedule = "label" in schedule_cols and "gate" not in schedule_cols

            if version_int >= semver2int("3.2.0") or has_v320_schedule:
                reader = RSKv320Reader(db, dbInfo.version)
            else:
                reader = RSKv300Reader(db, dbInfo.version)
    else:
        if dbInfo.type == RSKFullReader.TYPE:
            reader = RSKFullReader(db, dbInfo.version)
        elif dbInfo.type == RSKEPDesktopReader.TYPE:
            reader = RSKEPDesktopReader(db, dbInfo.version)
        elif dbInfo.type == "cervello":
            raise TypeError(
                f"Unsupported RSK type: {dbInfo.type}. Please open the file with Ruskin first."
            )
        else:
            raise TypeError(f"Unsupported RSK type: {dbInfo.type}")

    return dbInfo, reader
