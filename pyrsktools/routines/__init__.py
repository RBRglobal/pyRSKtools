"""pyrsktools.routines - standalone, array-in / array-out RBR processing routines.

Each routine is a pure numerical function (no RSK object, no file I/O, no CLI)
living in its own file with its own ``__version__``, so it can be lifted into
another repository as a standalone package. Routines depend only on standard
scientific libraries (numpy / scipy); any exotic dependency is pulled in only
when a core function actually calls the routine.
"""
from .correcttempADCcal import correcttempADCcal
from .vehicledynamiccorrection import vehicledynamiccorrection

__all__ = ["correcttempADCcal", "vehicledynamiccorrection"]
