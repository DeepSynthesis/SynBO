Examples
========

Repository Example
------------------

``examples/`` is a runnable SynBO project:

.. code-block:: text

    examples/
    ├── optimization_settings.json
    ├── rxn_space/
    ├── descriptors/
    ├── results/
    └── demo_optimization.ipynb

The example reaction space contains:

* ``alkali``: 9 options
* ``cobalt_catalyst``: 8 options
* ``organo_catalyst``: 9 options
* ``oxidant``: 9 options
* ``solvent``: 10 options

That gives 58,320 possible condition combinations.

Useful Commands
---------------

.. code-block:: bash

    jupyter notebook examples/demo_optimization.ipynb

Benchmark Code
--------------

The ``benchmark/`` directory contains the reproducible retrospective and
prospective benchmark suite. New users should
start with ``examples/``.

