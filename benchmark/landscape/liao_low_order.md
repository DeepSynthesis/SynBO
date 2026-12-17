# Low-order structure in non-Pd HTE from the Liao group

Four released HTE studies cover non-metal amide coupling, Ni asymmetric cross-coupling, Cu fluorocyclopropanation, and Ru nitrene C–O coupling. The measured responses are yield, UPLC product-to-internal-standard response ratio, and ee. Exact fANOVA uses the equal-weight product measure on verified complete measured grids, as in SynBO Fig. 2.

## Exact variance shares

| Study and response | Complete grid | Cells | Orders 1 + 2 | Permutation mean, orders 1 + 2 |
| --- | --- | ---: | ---: | ---: |
| Amide coupling, yield | 211 substrate pairs × 2 activators × 3 additives × 3 bases | 3,798 | 92.0% | 33.5% |
| Amide coupling, yield | 208 substrate pairs × 2 activators × 4 additives × 2 bases | 3,328 | 95.3% | 37.7% |
| Amide coupling, yield, separating amine and acid | Five complete grids crossing amine, acid, activator, additive, and base | 216–256 | 85.9–90.7% | 22.8–26.3% |
| Ni asymmetric cross-coupling, UPLC product/IS | 8 reactions × 4 Ni precatalysts × 6 silanes | 192 | 94.9% | 45.0% |
| Ni asymmetric cross-coupling, normalised UPLC product/IS | Same grid | 192 | 90.7% | 45.0% |
| Cu fluorocyclopropanation, acceptor diazo panel, ee | 7 olefins × 6 ligands × 6 solvents × 2 Cu catalysts | 504 | 76.6% | 23.5% |
| Cu fluorocyclopropanation, donor–acceptor diazo panel, ee | 9 olefins × 8 ligands × 6 solvents × 2 Cu catalysts | 864 | 82.3% | 19.9% |

The Ru substrate panels have two factors each. Exact fANOVA gives main-effect shares of 83.4% (480 dioxazolone × phenol measurements), 88.0% (180 dioxazolone × phenol measurements on a component-disjoint panel), and 89.9% (96 dioxazolone × alcohol measurements). The remaining shares are pairwise interactions. These panels measure how additive the response is across the two substrates.

## All measured cells and held-out prediction

Nested least-squares projections use indicators for observed levels and pairs of levels, with equal weight per measured cell. The second-order share of the full observed design is the increment in sample R² from adding pairwise terms to the main effects. Five-fold validation uses fixed seed 42 and the training-fold mean as the baseline.

| Panel | Measured cells | Sample R² through order 2 | Held-out cell R², main → through order 2 | Held-out substrate-pair R², main → through order 2 |
| --- | ---: | ---: | ---: | ---: |
| Amide coupling, yield | 46,211 | 0.852 | 0.52 → 0.77 | 0.46 → 0.59 |
| Cu, acceptor diazo, ee | 951 | 0.779 | 0.55 → 0.64 | |
| Cu, donor–acceptor diazo, ee | 959 | 0.834 | 0.69 → 0.72 | |

For the amide substrate-pair folds, all conditions for each held-out amine–acid combination are scored together. The Cu folds hold out individual cells. The 22.1% and 16.6% unexplained sample variance for Cu describe the pairwise projection residual. The corresponding exact higher-order shares on the complete grids are 23.4% and 17.7%.

## Source and design checks

- **Amide coupling** starts from the authors' 47,015 released HTE yield rows. Main condition IDs 2–96 correspond to 95 nominal recipes and 94 distinct activator/additive/base triples, since IDs 9 and 75 have the same recorded formulation. For each substrate pair and recipe triple, mean yield represents repeated rows. The two exact blocks cross activators R8/R9 with additives A2/A7/A9 and bases B3/B4/B7, or with additives A2/A7/A9/A11 and bases B3/B7. The blocks use all substrate pairs with complete coverage of the corresponding recipes. Five-factor sensitivity keeps the largest complete amine × acid rectangles within each block and reports all ties. Selection depends on measured-cell coverage. The rows from different blocks share measurements. [Chemical Science paper](https://doi.org/10.1039/D5SC03364K) · [Published HTE table](https://github.com/aichemeco/amide_coupling/blob/fa29d551e732c22186a158b536d0579cf40cc03a/data/all_HTE_with_condition.csv)
- **Ni asymmetric cross-coupling** uses Supplementary Table S24 for products P3–P10. Reaction identity is the context factor. The UPLC response ratio is the product peak relative to an internal standard. The paper also releases ratios normalised to the top response separately for each reaction. Reporting both captures sensitivity to differences in response scale across products. [ACS Catalysis paper](https://doi.org/10.1021/acscatal.4c04277) · [Supporting Information](https://acs.figshare.com/articles/journal_contribution/Artificial_Intelligence-Driven_Development_of_Nickel-Catalyzed_Enantioselective_Cross-Coupling_Reactions/27952871)
- **Cu fluorocyclopropanation** reconstructs each experimental panel by concatenating the authors' substrate-training and substrate-test sheets. Each panel planned 960 cells. The source sheets provide 951 and 959 measured ee values after the authors' analytical exclusions. Each exact result uses the largest complete measured subgrid retaining variation on all four axes, selected from coverage alone. [Chem paper](https://doi.org/10.1016/j.chempr.2025.102922) · [Published ee workbooks](https://github.com/TheLiaoGroup/Enantioselecitve-Fluorocyclopropanation/tree/2857817b8a232f07a05dcf8da5407e09152e0da2)
- **Ru nitrene C–O coupling** uses only the fixed-Ru HTE substrate grids in the authors' Excel supplement. The three panels contain separately measured substrate pools and are shown individually. [JACS Au paper](https://doi.org/10.1021/jacsau.6c00160) · [Published yield workbooks](https://doi.org/10.1021/jacsau.6c00160.s002)

## Reproduce

Prepare a source directory with the pinned amide repository at `amide/` and the pinned copper repository at `copper/`. Convert the Ni supplement to `nickel.txt` using `pdftotext -layout`. Extract the Ru dataset ZIP into the same source directory, keeping its `Dataset_carbamate_synthesis 01-03/` folder name.

```sh
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python benchmark/landscape/liao_low_order.py /path/to/source-directory
```

[Numeric results and validation scores](results/liao_low_order.csv)
