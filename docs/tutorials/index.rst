Tutorials
=========

End-to-End Example Project
--------------------------

The ``examples/`` directory contains a complete cobalt-catalyzed asymmetric
reaction optimization project with five condition types and two objectives.

Python API Pattern
------------------

.. code-block:: python

    from synbo import ReactionOptimizer
    from synbo.utils import load_desc_dict, get_prev_rxn

    reagent_types = ["alkali", "cobalt_catalyst", "organo_catalyst", "oxidant", "solvent"]
    desc_dict, condition_dict = load_desc_dict(
        reagent_types=reagent_types,
        desc_dir="examples/descriptors",
        name_suffix="_RDKit",
        index_col="name",
        return_condition_dict=True,
    )

    optimizer = ReactionOptimizer(
        opt_metrics=["yield", "ee"],
        opt_type="auto",
        save_dir="examples/results",
    )
    optimizer.load_rxn_space(condition_dict)
    optimizer.load_desc(desc_dict)

    previous = get_prev_rxn("examples/results", "batch-*.csv")
    optimizer.load_prev_rxn(previous)
    optimizer.optimize(batch_size=5, accuracy="low")
    optimizer.save_results(filetype="excel")

Notebook
--------

See ``examples/demo_optimization.ipynb`` for an interactive walkthrough with
visualization and hypervolume tracking.

