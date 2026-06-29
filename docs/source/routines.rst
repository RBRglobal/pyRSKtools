########
Routines
########

Routines are standalone, array-in / array-out processing functions. Each accepts
array-like inputs -- a scalar, a 1-D sequence (list or tuple), or a NumPy array,
depending on what the routine needs -- plus optional scalar parameters, and returns
NumPy arrays; inputs are converted with ``numpy.asarray`` internally, so you need
not build NumPy arrays yourself. **Each routine documents (and validates) the exact
input shape it expects.** Each routine lives in its own versioned file, so it can
be lifted into another project as a standalone module. A routine relies on the standard scientific stack (NumPy,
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

vehicledynamiccorrection
================================

.. autofunction:: pyrsktools.routines.vehicledynamiccorrection
