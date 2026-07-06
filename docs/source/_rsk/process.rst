################
Process methods
################

Calculators
===============

.. note::

   **Dependency order.** Derive methods require their input channels to be
   present and populated. Sea pressure is auto-derived (with a warning) when it
   is *missing*, but a channel that *exists yet is entirely NaN* raises an error
   rather than being silently overwritten. On v3.0.0+ files the derived columns
   (``sea_pressure``, ``salinity``, ...) are pre-created as all-NaN until you
   derive them, so derive in order:
   :meth:`~pyrsktools.RSK.deriveseapressure` →
   :meth:`~pyrsktools.RSK.derivesalinity` → salinity-dependent methods
   (:meth:`~pyrsktools.RSK.derivesoundspeed`, :meth:`~pyrsktools.RSK.derivesigma`,
   :meth:`~pyrsktools.RSK.deriveSA`, :meth:`~pyrsktools.RSK.derivetheta`,
   :meth:`~pyrsktools.RSK.derivebuoyancy`, :meth:`~pyrsktools.RSK.deriveO2`).
   Salinity is never auto-derived; derive it explicitly first. A dependency channel
   that exists but is entirely NaN raises ``ValueError`` rather than being auto-filled.

derivesalinity
-------------------

.. automethod:: pyrsktools.RSK.derivesalinity


deriveseapressure
-------------------

.. automethod:: pyrsktools.RSK.deriveseapressure


derivedepth
-------------------

.. automethod:: pyrsktools.RSK.derivedepth


derivevelocity
-------------------

.. automethod:: pyrsktools.RSK.derivevelocity


deriveC25
-------------------

.. automethod:: pyrsktools.RSK.deriveC25


deriveBPR
-------------------

.. automethod:: pyrsktools.RSK.deriveBPR


deriveO2
-------------------

.. automethod:: pyrsktools.RSK.deriveO2


derivebuoyancy
-------------------

.. automethod:: pyrsktools.RSK.derivebuoyancy


derivesigma
-------------------

.. automethod:: pyrsktools.RSK.derivesigma


deriveSA
-------------------

.. automethod:: pyrsktools.RSK.deriveSA


derivetheta
-------------------

.. automethod:: pyrsktools.RSK.derivetheta


derivesoundspeed
-------------------

.. automethod:: pyrsktools.RSK.derivesoundspeed


deriveA0A
-------------------

.. automethod:: pyrsktools.RSK.deriveA0A


deriveAPT
-------------------

.. automethod:: pyrsktools.RSK.deriveAPT


Post-processors
===================

calculateCTlag
-------------------

.. automethod:: pyrsktools.RSK.calculateCTlag


alignchannel
-------------------

.. automethod:: pyrsktools.RSK.alignchannel


binaverage
-------------------

.. automethod:: pyrsktools.RSK.binaverage


correcthold
-------------------

.. automethod:: pyrsktools.RSK.correcthold


despike
-------------------

.. automethod:: pyrsktools.RSK.despike


smooth
-------------------

.. automethod:: pyrsktools.RSK.smooth


removeloops
-------------------

.. automethod:: pyrsktools.RSK.removeloops


trim
-------------------

.. automethod:: pyrsktools.RSK.trim


correctTM
-------------------

.. automethod:: pyrsktools.RSK.correctTM


correcttau
-------------------

.. automethod:: pyrsktools.RSK.correcttau


generate2D
-------------------

.. automethod:: pyrsktools.RSK.generate2D


centrebursttimestamp
----------------------

.. automethod:: pyrsktools.RSK.centrebursttimestamp


correcttempADCcal
----------------------------------

.. automethod:: pyrsktools.RSK.correcttempADCcal


inairO2calibration
----------------------------------

.. automethod:: pyrsktools.RSK.inairO2calibration


