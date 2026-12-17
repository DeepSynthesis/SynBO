# SynBO

**Bayesian Optimization in Combinatorial Chemical Spaces**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Web App](https://img.shields.io/badge/Web%20Platform-synbo.deepsynthesis.top-176BA0.svg)](https://synbo.deepsynthesis.top)

**SynBO** is an open-source Bayesian optimization (BO) framework designed for combinatorial chemical, biological, and materials search spaces. Its default surrogate—the **Hierarchical Combination Gaussian Process (HCGP)**—explicitly encodes modular factor blocks and low-order reagent interactions, enabling sample-efficient closed-loop optimization and post-hoc factor/interaction attribution from sparse experimental budgets.

---

## Features

- **Hierarchical Combination GP (`HCGP`)**: Factor-block ARD Matérn-5/2 kernels combined into a learned decreasing order hierarchy ($R=2$ by default), evaluated in $O(dR)$ via Newton–Girard elementary symmetric polynomials without combinatorial parameter growth.
- **Scale-calibrated priors & robust response modeling**: Geometric pairwise RMS lengthscale priors ($d_{\mathrm{rms}}$) per factor block and Yeo–Johnson power transformation with standardization for skewed or bounded experimental responses.
- **Single- and multi-objective batch acquisition**: Exact discrete-pool batch selection via `qLogEI`, `qLogEHVI`, and `UCB`, supporting both full Cartesian grids and arbitrary feasible subsets (`load_feasible_rxn_space`).
- **Representation flexibility**: Works with DFT, GFN2-xTB, RDKit, Mordred, protein embeddings, continuous process variables, or zero-setup automatic one-hot encoding.
- **Post-hoc interpretability & progress diagnostics**: Factor and combination importance analysis (`reagent_importance_anal`, `reagent_comb_importance_anal`), hypervolume tracking (`calculate_current_hv`, `calculate_hv_by_batch`), and CSV/JSON/Excel export (with optional rendered molecular structures).
- **Python API + Typer CLI + Web Interface**: Use SynBO programmatically, via the installed `synbo` CLI, or online at https://synbo.deepsynthesis.top.

---

## Installation

Requires **Python >= 3.10**.

```bash
pip install synbo
```

Or install from source for development or running the benchmark suite:

```bash
git clone https://github.com/Deepsynthesis/SynBO.git
cd SynBO
pip install -e .
```

*(Optional)* For quantum-mechanical descriptor generation via `synbo.descriptor.calc_qm_desc`, install `qspoc`:

```bash
pip install qspoc
```

---

## Quick Start

### Python API

```python
import pandas as pd
from synbo import ReactionOptimizer

# 1. Initialize optimizer (single- or multi-objective)
optimizer = ReactionOptimizer(
    opt_metrics=["yield", "ee"],
    opt_metric_settings=[
        {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0},
        {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0},
    ],
    opt_type="auto",
    random_seed=42,
    save_dir="./results",
)

# 2. Define the discrete combinatorial reaction space
optimizer.load_rxn_space({
    "catalyst": ["Pd(OAc)2", "Pd(PPh3)4", "Pd2(dba)3"],
    "solvent": ["THF", "Dioxane", "Toluene", "DMF", "MeCN"],
    "base": ["Cs2CO3", "K2CO3", "NaOEt", "DBU"],
    "temperature": [25, 50, 80, 100],
})

# 3. Load descriptors (omit to auto-generate one-hot encodings)
optimizer.load_desc()

# 4. Generate initial batch (Batch 0)
optimizer.initialize(batch_size=5, sampling_method="lhs")
batch0_path = optimizer.save_results(filetype="csv")

# 5. After running experiments and replacing `[exp_data]` with measurements:
prev_data = pd.read_csv(batch0_path)
optimizer.load_prev_rxn(prev_data)
optimizer.optimize(batch_size=5, sg_model="HCGP", acq_func="EHVI", inter_order=2)
optimizer.save_results(filetype="excel")
```

### Command-Line Interface (`synbo`)

```bash
# Check installation
synbo --version

# Create and validate a JSON configuration
synbo create-config -o synbo_config.json
synbo validate synbo_config.json

# Generate Batch 0 (initial design)
synbo init synbo_config.json --batch-size 5 --method lhs --output results/

# Recommend the next batch from completed experimental CSV data
synbo optimize synbo_config.json results/batch-0.csv --batch-size 5 --output results/

# Inspect multi-objective hypervolume progress
synbo hypervolume synbo_config.json results/batch-0.csv --by-batch
```

Run `synbo --help` or `synbo schema` to inspect all subcommands and the validated JSON Schema.

---

## Using Chemical Descriptors

Generate RDKit molecular descriptors or fingerprints from a SMILES CSV (`SMILES,name`) using `synbo.descriptor.calc_spoc_desc`:

```python
import pandas as pd
from synbo.descriptor import calc_spoc_desc
from synbo.utils import load_desc_dict

df = pd.read_csv("examples/rxn_space/solvent.csv")
calc_spoc_desc(
    smiles_list=df["SMILES"].tolist(),
    name_list=df["name"].tolist(),
    save_path="examples/descriptors/solvent.csv",
    fp_type="RDKit",
    desc_type_to_filename=True,  # writes examples/descriptors/solvent_RDKit.csv
    index_name="name",
)

# Load descriptor tables and aligned condition levels together
desc_dict, condition_dict = load_desc_dict(
    reagent_types=["alkali", "cobalt_catalyst", "organo_catalyst", "oxidant", "solvent"],
    desc_dir="examples/descriptors",
    name_suffix="_RDKit",
    index_col="name",
    return_condition_dict=True,
)
```

Supported `fp_type` values: `RDKit`, `OneHot`, `Morgan`, `FeaturedMorgan`, `ECFP` (`ECFP0`–`ECFP10`), `RDKitFP`, `RDKitLinear`, `MACCSKeys`, `Avalon`, `LayeredFingerprint`, `AtomPairs`, `TopologicalTorsions`, `Estate`, `EstateIndices`.

---

## Method Overview: HCGP

For a combinatorial condition $\mathbf{x} = (x_1, \dots, x_d)$ represented by $d$ factor descriptor blocks, SynBO models each Yeo–Johnson-standardized response with an exact Gaussian process using the order-$R$ Hierarchical Combination kernel (default $R = 2$):

$$k_{\mathrm{HCGP}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \sum_{r=1}^{R} \frac{\alpha_r}{\binom{d}{r}} \sum_{\substack{S \subseteq \{1,\dots,d\} \\ |S|=r}} \prod_{j \in S} k_j(x_j, x_j'), \qquad \alpha_1 > \alpha_2 > \dots > \alpha_R > 0, \quad \sum_{r=1}^{R} \alpha_r = 1$$

- Each factor block kernel $k_j$ is an ARD Matérn-5/2 kernel initialized at the block's pairwise RMS Euclidean distance $d_{\mathrm{rms},j}$ (lower bound `0.5`) with a $\mathrm{Gamma}(3, 3/d_{\mathrm{rms},j})$ lengthscale prior.
- Order weights follow a learned decreasing hierarchy $\tilde{\alpha}_1 = 1,\ \tilde{\alpha}_{r+1} = \tilde{\alpha}_r \delta_r$ with $\delta_r \in (0, 1)$, initialized at $e^{-1}$.
- Uniform within-order subset weights permit exact kernel evaluation in $O(dR)$ operations via elementary symmetric polynomials.
- Fitted GP hyperparameters are warm-started across sequential rounds via `hcgp_warm_start.pt` in `save_dir`, while $\delta_r$ is reset to its prior on each round.

---

## API Summary

### `ReactionOptimizer`

| Method | Description |
| --- | --- |
| `load_rxn_space(condition_dict)` | Register factor names and allowed levels (Cartesian grid) |
| `load_feasible_rxn_space(feasible_df)` | Restrict optimization to an explicit DataFrame of feasible combinations |
| `load_desc(desc_dict=None)` | Attach per-factor numeric descriptor DataFrames (or auto-generate one-hot if `None`) |
| `load_prev_rxn(df, drop_rxn=False)` | Load completed batches (`batch`, condition columns, objective columns) |
| `initialize(batch_size=5, desc_normalize="zscore", sampling_method="lhs", refine_desc="auto_select")` | Sample initial conditions (`lhs`, `sobol`, `kmeans`, `hypersphere`, `random`) |
| `optimize(batch_size=5, desc_normalize="zscore", refine_desc="auto_select", optimize_method="BO", device="auto", **bo_kwargs)` | Run closed-loop BO; `bo_kwargs` accepts `sg_model`, `acq_func`, `accuracy`, `inter_order` |
| `run(batch_size=5, desc_normalize="zscore")` | Dispatch automatically to `initialize()` or `optimize()` based on loaded history |
| `save_results(filetype="csv", figure_output=None, figure_path=None, suffix=None, transpose=False, save_dir=None)` | Export recommended batch to `csv`, `excel`/`xlsx`, or `json` |
| `calculate_current_hv(...)` / `calculate_hv_by_batch(...)` | Compute current and cumulative normalized hypervolume |
| `reagent_importance_anal(...)` / `reagent_comb_importance_anal(order, ...)` | Compute post-hoc factor and combination importance from HCGP |

### Supported Surrogates & Acquisitions

- **Surrogate models (`sg_model`)**: `HCGP` *(default)*, `GP` (matched flat ARD Matérn-5/2), `additive_gp`, `anova_gp`, `RF`, `BNN`, `BayesianRidge`.
- **Acquisition functions (`acq_func`)**: `EHVI` *(default; uses `qLogEI` for 1 objective and `qLogEHVI` for $\ge 2$ objectives)*, `EI`, `UCB`.
- **Accuracy presets (`accuracy`)**: `tiny`, `low`, `medium` *(default; 128 Sobol QMC samples)*, `high`, `ultra`.

---

## Examples & Benchmarks

- **Interactive tutorial**: [`examples/demo_optimization.ipynb`](examples/demo_optimization.ipynb) walks through a 5-factor, 58,320-condition bi-objective cobalt-catalyzed reaction space using RDKit descriptors, Pareto frontier plots, and hypervolume tracking.
- **Reproducible benchmark suite**: Complete repository benchmarks under [`benchmark/`](benchmark/), organized by experimental study:
  - [`benchmark/datasets/`](benchmark/datasets/) — 7 shared benchmark datasets (B–H, Suzuki, CHA, Ir–Br, TrpB, organic dye lasers, sparse C–N 29k)
  - [`benchmark/landscape/`](benchmark/landscape/) — Exact fANOVA variance hierarchy and shared-factor yield correlation
  - [`benchmark/optimization/`](benchmark/optimization/) — Six-benchmark main comparison ($q=2$), batch-size sensitivity ($q \in \{1,2,5\}$), and bi-objective CHA
  - [`benchmark/ablation/`](benchmark/ablation/) — Kernel/representation ablations (21 arms), component ablations, scale sensitivity, target separability, surrogate probes, and unseen-component transfer
  - [`benchmark/interpretability/`](benchmark/interpretability/) — Post-hoc factor and pairwise attribution on CHA, Suzuki, and sparse C–N 29k
  - [`benchmark/de_mayo/`](benchmark/de_mayo/) — Prospective wet-lab asymmetric de Mayo ring-expansion validation traces and attribution results

---

## Citation

<!-- Citation details will be added upon publication. -->

---

## Community & License

- **License**: Released under the [MIT License](LICENSE).
- **Contributing**: See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`SECURITY.md`](SECURITY.md), and [`CHANGELOG.md`](CHANGELOG.md).
- **Web platform**: https://synbo.deepsynthesis.top
- **Issues & discussions**: https://github.com/Deepsynthesis/SynBO/issues
- **Maintainer**: Zhenzhi Tan (`tanzhenzhi8@gmail.com`)
