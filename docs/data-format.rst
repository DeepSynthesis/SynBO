Data Format
===========

Project Layout
--------------

A typical project directory looks like this:

.. code-block:: text

    my_project/
    ├── optimization_settings.json
    ├── rxn_space/
    │   ├── catalyst.csv
    │   ├── base.csv
    │   └── solvent.csv
    ├── descriptors/
    │   ├── catalyst_RDKit.csv
    │   ├── base_RDKit.csv
    │   └── solvent_RDKit.csv
    └── results/
        ├── batch-0_YYYYMMDD.csv
        └── batch-1_YYYYMMDD.csv

Reaction-Space Files
--------------------

Molecular reagent files should include a ``SMILES`` column and a unique
``name`` column:

.. code-block:: text

    SMILES,name
    ClCCl,DCM
    CC#N,MeCN
    C1CCOC1,THF

Descriptor Files
----------------

Descriptor files are loaded by reagent type and suffix. For example,
``load_desc_dict(reagent_types=["solvent"], name_suffix="_RDKit",
index_col="name")`` expects ``descriptors/solvent_RDKit.csv``:

.. code-block:: text

    name,solvent_MolWt,solvent_TPSA,solvent_NumHAcceptors
    DCM,84.93,0.0,0
    MeCN,41.05,23.79,1
    THF,72.11,9.23,1

All descriptor columns after the index should be numeric. Non-numeric columns
are removed by ``ReactionOptimizer.load_desc``.

Optimization Settings
---------------------

``optimization_settings.json`` defines the condition order and objectives:

.. code-block:: json

    {
      "reagent_types": ["catalyst", "base", "solvent"],
      "opt_metrics": ["yield", "ee"],
      "opt_direct_info": [
        {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0},
        {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0}
      ]
    }

Batch Files
-----------

SynBO output files contain recommended conditions and empty objective columns:

.. code-block:: text

    batch,index,type,catalyst,base,solvent,pred yield,pred ee,yield,ee
    0,1,EXPLORE,Cat-A,K2CO3,THF,-,-,[exp_data],[exp_data]

Before optimization, replace all ``[exp_data]`` placeholders with numbers.
``load_prev_rxn`` raises an error if objective columns contain missing values
or placeholders.

Continuous Variables
--------------------

Continuous variables can be treated as discrete candidates when each possible
value is listed in the reaction space. A simple descriptor table can use the
value itself:

.. code-block:: text

    name,value
    25,25
    50,50
    80,80
