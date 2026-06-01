##########
Changelog
##########

Release 1.2.0
==============================

2026-06-01

**Multi-schedule support and 3.0.0+ schema:**

* Support for 3.0.0 and 3.2.0 schema RSK files with new table structure and multi-schedule
* Stricter derive-dependency policy: derive methods no longer silently auto-derive an all-NaN dependency. A required channel that exists but is entirely NaN (e.g. sea pressure or salinity) now raises ``ValueError`` instead of being overwritten. An *absent* sea pressure channel is still auto-derived (via ``deriveseapressure`` with default atmospheric pressure) but now emits a ``UserWarning``. Salinity is never auto-derived; an absent or all-NaN salinity channel raises. On 3.0.0+ files (where derived columns are pre-created as all-NaN), derive in order: ``deriveseapressure`` then ``derivesalinity`` then salinity-dependent derives (``derivesoundspeed``, ``derivesigma``, ``deriveSA``, ``derivetheta``, ``derivebuoyancy``, ``deriveO2``).
* Fixed multi-schedule cross-fill (``getrefdataset``/``filldataset``): the reference dataset is now built from rows where *any* requested channel is non-NaN and is forward-filled per channel, so derivations whose inputs live on different schedules (e.g. ``deriveO2`` saturation, where O2 is on one schedule and temperature on another) are populated instead of all-NaN
* Fixed ``derivetheta`` and ``derivesigma`` raising ``no field of name absolute_salinity`` when reusing an existing Absolute Salinity channel on multi-schedule files
* A demo Jupyter Notebook is added for basic usage demonstration
* Added ``RSK2RSKFULL`` for exporting full 3.0.0+ schema RSK files (supports both v3.0.0 and v3.2.0 schemas)
* Fixed ``RSK2RSKFULL`` to produce Ruskin-readable RSK files (schema-aware channel/data table writes, globally unique data row IDs, downsample cache cleanup)
* Use ``instrumentChannel.channelOrder`` as the canonical mapping between channels and data columns, falling back to ``channelID`` when absent
* Temperature channels are now renamed to descriptive names based on their sensor type (e.g., ``conductivity_cell_temperature``, ``pressure_gauge_temperature``) instead of generic ``temperature2``, ``temperature3``
* Updated ``RSK2RSK`` behaviour to handle different RSK schemas
* ``RSK.deriveO2`` unit parameter now accepts either upper or lower case
* Updated ``RSK.deriveBPR`` to include updated channel lists
* ``alignchannel`` now supports ``lagunits="seconds"``
* ``plotprofiles`` uses scatter plots instead of line plots for better multi-schedule visualisation
* Added ``showLegend`` and ``referenceThreshold`` options for plot functions
* Removed internal ``hybridmode`` / ``hybriddata`` parameters from the public ``RSK.getprofilesindices`` signature; the cross-schedule indexing path used by ``plotprofiles`` now lives in a private helper
* Improved the stability of ``RSK.computeprofiles`` and profile detection
* ``_despike`` made NaN-safe using ``np.nanstd`` and finite masks
* Fixed ``plotdata`` cast direction display
* Fixed ``alignchannel`` error when ``lagunits="seconds"``
* Fixed ``RSK.trim`` removing incorrect profile indices
* Fixed ``deriveSA`` not recognising latitude and longitude at 0
* Fixed channels' derived status being processed improperly
* Fixed region profile order being read/calculated incorrectly
* Corrected several docstrings to match actual behaviour (e.g. ``deriveAPT`` acceleration-coefficient matrix shape, ``plotTS`` y-axis temperature type, ``deriveC25`` output units, ``removeloops`` return type, and ``alignchannel`` ``shiftfill`` options)

Release 1.1.2
==============================

2025-10-06

* DeriveSA now recognizes latitude and longitude at 0 correctly
* Fixed a bug where channels' derived status were processed improperly
* Fixed a bug where the region profile order was calculated incorrectly
* Fixed a bug where the region profile order was read incorrectly from the RSK file
* Fixed a bug where the alignchannels encountered an error when lagunit == 'seconds'
* Fixed a bug where RSK.trim removed incorrect profile indices

Release 1.1.1
==============================

2022-11-09

* Support "EPdesktop" RSK files up to the latest version (from v1.13.4 to v2.18.2)

Release 1.1.0
==============================

2022-09-09

* New method `RSK.deriveAPT()`_ to derive triaxial accelerations and temperature from the accelerometer period data
* pyRSKtools now supports reading data from RBR *cervello* and RBR *cervata*

Release 1.0.0
==============================

2022-08-22

* Initial release 🎉


.. _RSK.deriveAPT(): https://docs.rbr-global.com/pyrsktools/_rsk/process.html#deriveapt