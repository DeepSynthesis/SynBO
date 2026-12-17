Quick Start Guide
=================

This guide shows the smallest useful SynBO workflow: define a discrete
reaction space, generate an initial batch, add experimental measurements, and
ask for the next batch.

Basic Example
-------------

When no descriptor tables are supplied, SynBO automatically falls back to
OneHot descriptors.

.. code-block:: python

    from synbo import ReactionOptimizer
    import pandas as pd

    optimizer = ReactionOptimizer(
        opt_metrics=["yield", "ee"],
        opt_metric_settings=[
            {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0},
            {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0},
        ],
        opt_type="auto",
        random_seed=42,
        save_dir="results",
    )

    optimizer.load_rxn_space({
        "catalyst": ["Cat-A", "Cat-B", "Cat-C"],
        "solvent": ["THF", "MeCN", "Toluene"],
        "base": ["K2CO3", "Cs2CO3", "DBU"],
        "temperature": [25, 50, 80],
    })
    optimizer.load_desc()

    # Generate the first experimental batch.
    optimizer.initialize(batch_size=6, sampling_method="lhs")
    optimizer.save_results(filetype="csv")

After running those experiments, replace ``[exp_data]`` in the output CSV with
measured values. Then continue optimization:

.. code-block:: python

    previous = pd.read_csv("results/batch-0_YYYYMMDD.csv")

    optimizer.load_prev_rxn(previous)
    optimizer.optimize(batch_size=4, acq_func="EHVI", accuracy="medium")
    optimizer.save_results(filetype="excel")

CLI Workflow
------------

Use the installed ``synbo`` CLI to generate a validated config, sample Batch 0, and run closed-loop optimization:

.. code-block:: bash

    synbo create-config -o synbo_config.json
    synbo validate synbo_config.json
    synbo init synbo_config.json --batch-size 8 --method lhs --output results/

Fill the generated ``results/batch-0_*.csv`` with measurements, then:

.. code-block:: bash

    synbo optimize synbo_config.json results/batch-0_*.csv --batch-size 5 --output results/

Multi-Objective Settings
------------------------

Use ``opt_metric_settings`` to define direction, valid range, and weighting for
each objective:

.. code-block:: python

    optimizer = ReactionOptimizer(
        opt_metrics=["yield", "cost"],
        opt_metric_settings=[
            {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0},
            {"opt_direct": "min", "opt_range": [0, 50], "metric_weight": 0.5},
        ],
    )

Advanced Configuration
----------------------

Common optimization controls are passed to ``optimize``:

.. code-block:: python

    optimizer.optimize(
        batch_size=8,
        desc_normalize="zscore",
        optimize_method="BO",
        device="auto",
        acq_func="EHVI",
        accuracy="low",
    )

Next Steps
----------

* Read :doc:`workflow` for the complete laboratory loop
* Read :doc:`data-format` before preparing a new project
* Read :doc:`descriptors` to generate RDKit descriptors
* Read :doc:`api/index` for the Python API surface
