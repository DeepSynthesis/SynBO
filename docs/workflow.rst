Workflow
========

SynBO is built around an iterative experiment loop.

1. Define the reaction space
----------------------------

Create one CSV file per condition type in ``rxn_space/``. Molecular condition
files usually contain at least ``SMILES`` and ``name`` columns. Non-molecular
or continuous variables can be represented by descriptor tables directly.

2. Prepare descriptors
----------------------

For molecular reagents, generate RDKit descriptors from SMILES using ``synbo.descriptor.calc_spoc_desc``:

.. code-block:: python

    import pandas as pd
    from synbo.descriptor import calc_spoc_desc

    df = pd.read_csv("examples/rxn_space/solvent.csv")
    calc_spoc_desc(
        smiles_list=df["SMILES"].tolist(),
        name_list=df["name"].tolist(),
        save_path="examples/descriptors/solvent.csv",
        fp_type="RDKit",
        index_name="name",
    )

For custom descriptors, provide a CSV or Excel file whose index identifies the
condition names and whose remaining columns are numeric descriptors.

3. Configure objectives
-----------------------

Create a validated ``synbo_config.json`` with ``synbo create-config -o synbo_config.json`` or configure ``ReactionOptimizer`` directly in Python.

4. Generate the first batch
---------------------------

.. code-block:: bash

    synbo init synbo_config.json --batch-size 8 --method lhs --output results/

The output is saved under ``results/`` as CSV, Excel, or JSON. Initial batches are
marked as exploration recommendations.

5. Run experiments and fill results
-----------------------------------

Replace every ``[exp_data]`` placeholder in the generated batch file with a
numeric measurement. Previous-result files must contain:

* ``batch``: batch id
* condition columns matching ``condition_dict``
* objective columns matching ``opt_metrics``

6. Recommend the next batch
---------------------------

.. code-block:: bash

    synbo optimize synbo_config.json results/batch-0.csv --batch-size 5 --output results/

For very large spaces, lower ``optimization.bo.accuracy`` from ``medium`` to ``low`` or ``tiny``, or switch ``acq_func`` to ``UCB``.

7. Track progress
-----------------

Use the hypervolume helpers for multi-objective campaigns:

.. code-block:: python

    hv = optimizer.calculate_current_hv()
    hv_history = optimizer.calculate_hv_by_batch()

