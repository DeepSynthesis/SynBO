Installation
============

SynBO requires Python 3.10 or later.

From PyPI (Recommended)
-----------------------

The easiest way to install SynBO is using pip:

.. code-block:: bash

    pip install synbo

Using uv
--------

For local development, the repository can be installed into a virtual
environment managed by ``uv``:

.. code-block:: bash

    git clone <repository-url>
    cd synbo
    uv venv
    source .venv/bin/activate
    uv pip install -e ".[dev,docs]"

Development Installation
------------------------

If you want to contribute to SynBO or use the latest development version with
plain pip:

.. code-block:: bash

    git clone <repository-url>
    cd synbo
    pip install -e .

With Development Dependencies
-----------------------------

To install with all development dependencies (testing, linting, documentation):

.. code-block:: bash

    pip install -e ".[dev,docs]"

Dependencies
------------

SynBO depends on the following package families:

* PyTorch >= 2.8.0
* Botorch >= 0.15.0
* Ax-platform >= 0.2.0
* NumPy >= 1.20.0
* Pandas >= 1.3.0
* Scikit-learn >= 1.0.0
* RDKit >= 2024.9.1
* Matplotlib >= 3.3.0
* Seaborn >= 0.11.0
* Typer and Rich for command-line interfaces

GPU Support
-----------

SynBO supports GPU acceleration through PyTorch. To use GPU features:

1. Install PyTorch with CUDA support
2. Ensure your system has a compatible NVIDIA GPU
3. Pass ``device="cuda"`` or ``device="cuda:0"`` to
   :meth:`synbo.ReactionOptimizer.optimize`

Verification
------------

To verify your installation, run:

.. code-block:: python

    import synbo
    print(synbo.__version__)

    from synbo import ReactionOptimizer
    optimizer = ReactionOptimizer(opt_metrics=['yield'])
    print("Installation successful!")

Build the Documentation
-----------------------

From the repository root:

.. code-block:: bash

    source .venv/bin/activate  # if .venv exists
    sphinx-build -b html docs docs/_build/html
