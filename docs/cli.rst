Command Line
============

Installed ``synbo`` Command
---------------------------

Installing the package exposes a Typer-based CLI:

.. code-block:: bash

    synbo --version
    synbo create-config -o synbo_config.json
    synbo validate synbo_config.json
    synbo init synbo_config.json -b 8 -m lhs -o results/
    synbo optimize synbo_config.json results/batch-0.csv -b 5 -o results/

The installed command uses a compact JSON configuration with ``opt_metrics``
and ``condition_dict`` keys. Run ``synbo create-config`` to write a complete,
runnable configuration, or ``synbo schema`` to inspect the machine-readable
JSON Schema. Unknown fields are rejected rather than silently ignored.

Configuration sections
~~~~~~~~~~~~~~~~~~~~~~

The configuration contains the settings needed for a standard BO workflow:

* Root: ``opt_metrics``, ``opt_metric_settings``, ``condition_dict``,
  ``random_seed``, and ``progress_level``.
* ``descriptor_files``: one entry per condition type. Each entry is either a
  relative path or ``{"path": "...", "index_col": "...", "fillna": false}``.
* ``initialization``: ``batch_size``, ``desc_normalize``,
  ``sampling_method`` (``lhs``, ``sobol``, ``kmeans``, ``hypersphere``, or
  ``random``), and ``refine_desc``.
* ``optimization``: ``batch_size``, ``desc_normalize``, ``refine_desc``,
  ``device``, ``drop_rxn``, and nested ``bo`` settings.
* ``optimization.bo``: ``sg_model`` (default ``HCGP``), ``acq_func``
  (``EHVI``, ``EI``, or ``UCB``), ``accuracy``, and ``inter_order`` (default ``2``).
* ``output``: ``path``, ``filetype``, ``figure_output``, ``figure_path``,
  ``suffix``, and ``transpose``.

All paths in the JSON file are resolved relative to that configuration file.
Both workflow commands expose overrides for batch size, output path, and file
type. ``init`` also exposes its sampling method. ``optimize`` always runs
standard BO and additionally exposes device and invalid-row handling. The
``hypervolume`` command provides the public HV and
per-batch-HV diagnostics. ``resave`` exposes all result-conversion options,
including repeated ``--condition-column``, ``--metric-column``, and
``--figure-output`` parameters.

The old flat keys ``opt_direct_info``, ``desc_normalize``, ``refine_desc``,
``optimization_kwargs``, and ``output_filetype`` remain readable for backward
compatibility; newly generated configurations use the nested schema.

Progress Levels
---------------

Set ``progress_level`` in configuration or ``ReactionOptimizer``:

* ``0``: quiet mode
* ``1``: one overall progress bar
* ``2``: detailed progress and status output
