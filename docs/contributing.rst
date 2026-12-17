Contributing
============

Development Setup
-----------------

.. code-block:: bash

    git clone <repository-url>
    cd synbo
    uv venv
    source .venv/bin/activate
    uv pip install -e ".[dev,docs,test]"

Run Tests
---------

.. code-block:: bash

    python -m pytest

Build Docs
----------

.. code-block:: bash

    sphinx-build -b html docs docs/_build/html

Documentation Guidelines
------------------------

* Keep examples aligned with the current ``synbo`` API.
* Prefer project-script examples for users running laboratory workflows.
* Include required input columns and output placeholders whenever documenting
  data files.
* Document slow optimization settings with the recommended fallback sequence:
  ``--accuracy low``, then ``--accuracy tiny``, then ``--acq-func UCB``.
