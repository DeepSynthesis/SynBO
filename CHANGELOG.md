# Changelog

All notable changes to **SynBO** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.2] - 2026-12-16

### Changed
- Trimmed unused packages from core runtime dependencies in `pyproject.toml`.
- Added full unit test execution (`pytest`) to the GitHub Actions CI workflow.

### Fixed
- Converted RDKit `ExplicitBitVect` fingerprints via `list(...)` before NumPy array creation in `synbo.descriptor.spoc_desc` to prevent segmentation faults on NumPy 2.x.

## [1.0.1] - 2026-12-16

### Added
- Order-$R$ Hierarchical Combination Gaussian Process (`HCGP`) surrogate with uniform within-order subset weights, $O(dR)$ Newton–Girard kernel evaluation, geometric $d_{\mathrm{rms}}$ lengthscale priors, and Yeo–Johnson response standardization.
- Discrete-pool `qLogEI`, `qLogEHVI`, and `UCB` acquisition support, feasible-subset optimization (`load_feasible_rxn_space`), hypervolume diagnostics, and post-hoc factor/combination importance analysis.
- Typer CLI (`synbo create-config`, `validate`, `init`, `optimize`, `hypervolume`, `resave`, `schema`).
- Reorganized reproducible benchmark suite under `benchmark/` (`datasets/`, `landscape/`, `optimization/`, `ablation/`, `interpretability/`, `de_mayo/`).
- Open-source community and CI scaffolding (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, `CHANGELOG.md`, and `.github/` templates/workflow).
- Support for `FeaturedMorgan` and `AtomPairs` fingerprint types in `synbo.descriptor.calc_spoc_desc`.
- `inter_order`, `additive_gp`, and `anova_gp` support in `CLIConfig` (`BayesianOptimizationSettings`).

### Changed
- Aligned `synbo` CLI default surrogate model (`sg_model`) with `ReactionOptimizer` (`HCGP`).
- Made optional `qspoc` import lazy inside `synbo.descriptor.qm_desc` so RDKit descriptors work without `qspoc` installed.
- Updated `README.md`, `docs/`, and `examples/demo_optimization.ipynb` to match the verified CLI and Python API.

### Fixed
- Removed stranded `_is_onehot` block in `synbo.descriptor.desc_proc.array_process` that caused `NameError` during `initialize()` and `optimize()`.
- Fixed `synbo.utils.load_desc_dict(name_suffix=None)` resolving `*_desc.csv` instead of `*None.csv`.
