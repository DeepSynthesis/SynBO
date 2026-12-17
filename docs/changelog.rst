Changelog
=========

1.0.2
-----

* Trimmed unused runtime dependencies from ``pyproject.toml``.
* Fixed RDKit ``ExplicitBitVect`` conversion to NumPy arrays in
  ``synbo.descriptor.spoc_desc`` for NumPy 2.x compatibility.
* Enabled the full ``pytest`` unit test suite in CI.

1.0.1
-----

* Introduced the order-R Hierarchical Combination Gaussian Process (``HCGP``)
  surrogate with uniform within-order subset weights, O(dR) Newton-Girard
  kernel evaluation, pairwise RMS lengthscale priors, and Yeo-Johnson
  response standardization.
* Added discrete-pool ``qLogEI``, ``qLogEHVI``, and ``UCB`` acquisition
  support, feasible-subset optimization (``load_feasible_rxn_space``),
  hypervolume diagnostics, and post-hoc factor/combination importance analysis.
* Expanded the Typer CLI (``synbo create-config``, ``validate``, ``init``,
  ``optimize``, ``hypervolume``, ``resave``, ``schema``) and Sphinx
  documentation.
