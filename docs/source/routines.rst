########
Routines
########

Routines are standalone, array-in / array-out processing functions: each takes
plain NumPy arrays (plus scalar parameters) and returns one or more arrays. Each
routine lives in its own versioned file, so it can be lifted into another project
as a standalone module. A routine relies on the standard scientific stack (NumPy,
SciPy, TEOS-10/GSW) where possible. If a routine needs a more specialised
package, that package does not ship with pyRSKtools, so you can install it
separately.

.. note::

   **Calling a routine.** Import it from ``pyrsktools.routines``:

   .. code-block:: python

      from pyrsktools.routines import correcttempADCcal

      temperature_corrected, mask = correcttempADCcal(temperature, time)

correcttempADCcal
================================

.. autofunction:: pyrsktools.routines.correcttempADCcal
