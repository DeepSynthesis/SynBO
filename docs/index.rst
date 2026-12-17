SynBO Documentation
===================

SynBO (Synthetic Bayesian Optimization) is a reaction condition screening
framework for discrete chemical spaces. It helps design the first experimental
batch, learn from measured results, and recommend the next batch with
multi-objective Bayesian optimization.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   quickstart
   workflow
   data-format
   descriptors
   cli
   tutorials/index
   api/index
   examples/index
   contributing
   changelog

Overview
--------

SynBO is designed for high-throughput reaction campaigns where every
condition is chosen from a finite set: catalysts, bases, solvents, additives,
temperatures, concentrations, or other categorical or tabularly described
variables. The package combines descriptor processing, initial design
generation, Bayesian optimization, prediction uncertainty, and export utilities
for CSV and Excel workflows.

Key Features
------------

* Multi-objective optimization, including yield/selectivity and cost-aware tasks
* Initial sampling with LHS, Sobol, K-Means, and random strategies
* Bayesian optimization over discrete reaction spaces
* Acquisition functions such as EHVI, UCB, noisy EHVI, and HVKG variants
* Descriptor loading from CSV/Excel plus automatic OneHot fallback
* RDKit descriptor generation from SMILES-containing reaction-space files
* CSV, JSON, and Excel output with optional molecular-structure figures
* Hypervolume utilities for tracking multi-objective progress

Quick Links
-----------

* :doc:`installation` - Install SynBO and verify the environment
* :doc:`quickstart` - Run a minimal optimization workflow
* :doc:`workflow` - Understand the full experiment loop
* :doc:`data-format` - Prepare project folders, settings, and batch files
* :doc:`api/index` - Main Python API reference
* :doc:`examples/index` - Example project and notebook pointers

Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
