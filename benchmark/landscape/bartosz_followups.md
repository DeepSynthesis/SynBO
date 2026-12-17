# Low-order structure in follow-up hyperspace papers

## Biginelli reaction

The reported HPLC dataset has a complete nominal 3 × 3 × 4 × 4 grid across three initial substrate concentrations and acid concentration. Exact fANOVA uses equal weight per measured condition, as in SynBO Fig. 2. The expected order ≤2 share under a yield permutation is 32.9% for all three products. The paper's 960 UV–Vis conditions support product identification. The 144 HPLC conditions provide product-specific quantification. [Nature Synthesis paper, Fig. 3](https://doi.org/10.1038/s44160-026-01096-3) · [HPLC data deposit](https://doi.org/10.5281/zenodo.17875094)

| Product | Main effects, yield | Pairwise effects, yield | Orders ≤2, yield | Orders ≤2, final concentration | Orders ≤2, yield across leave-one-level-out grids |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (`dm065`) | 82.5% | 11.4% | 93.9% | 92.6% | 92.9–97.9% |
| 2 (`dm133`) | 49.1% | 31.9% | 81.0% | 85.9% | 76.5–92.6% |
| 8a (`dm138`) | 5.0% | 42.1% | 47.1% | 71.7% | 41.9–79.5% |

In the released CSV, the largest 8a yield is 38.789%, whereas the article text describes a maximum of about 9% in the plotted map. The analysis keeps the published CSV values and includes a sensitivity analysis that removes each single factor level in turn while retaining complete grids. The low-order yield share of 8a rises to 69.7% when excluding the lowest acid level, which contains the 38.789% entry. With concentration as the response, 8a stays at 65.2–77.5% across those grids, below both other products on the corresponding grids. Its relatively larger high-order contribution is more robust than the statement that a majority of its yield variance is high-order. [Article, Fig. 3 discussion](https://doi.org/10.1038/s44160-026-01096-3) · [Published CSV archive](https://doi.org/10.5281/zenodo.17875094)

## Diphenylethylene bromination

The 54 conditions in Table S10 of the supplementary PDF sample part of a 5 × 7 × 7 grid at fixed additive identity, TBABr. The predictive check uses nested least-squares models with quadratic main effects, then bilinear pairwise terms, then one trilinear term. Concentrations are Z-scored within each training fold. Leave-one-out R² uses the training-fold mean as the baseline. These scores characterize the specified polynomial fits on the 54 tabulated conditions. [Angewandte Chemie paper and supplements](https://pmc.ncbi.nlm.nih.gov/articles/PMC13618300/)

| Product | Main effects | Through order 2 | Through order 3 |
| --- | ---: | ---: | ---: |
| P1 | 0.35 | 0.28 | 0.40 |
| P2 | 0.57 | 0.85 | 0.84 |
| P3 | 0.12 | 0.41 | 0.39 |
| P4 | 0.19 | 0.57 | 0.67 |

P2 is well predicted by the two-factor model on this subset. The trilinear term improves held-out predictions for P1 and P4. Capping the published yields at 100% leaves these comparisons intact. The Zenodo record returned metadata without downloadable files at the time of analysis. The BDA supplement supplies plotted maps and selected entries. [Zenodo record](https://doi.org/10.5281/zenodo.17080099) · [Bromination paper and supplements](https://pmc.ncbi.nlm.nih.gov/articles/PMC13618300/)

## Other follow-up papers

- **Pechmann reaction.** The paper describes a complete 6 × 6 × 5 HPLC grid for nine products at fixed solvent and temperature. Section 8 of the supplementary PDF is the stated source of the individual yields. The publisher's attachment could not be retrieved during this analysis. [Angewandte Chemie paper, Fig. 5](https://doi.org/10.1002/anie.202518394)
- **Perovskite-catalysed radical cascade.** The team used iterative dimensionality reduction during catalyst screening. Supplementary Table S4 provides compound-specific NMR yields for 93 selected runs in a staged, composition-constrained design. Those runs lack the full factorial coverage needed for a direct comparison with the exact fANOVA on Biginelli. [Chem paper](https://doi.org/10.1016/j.chempr.2026.102987) · [Supplementary material](https://ars.els-cdn.com/content/image/1-s2.0-S2451929426000537-mmc1.pdf)

## Reproduce

Extract `HPLC_maps/average_results_HPLCa.csv` from `HPLC_maps.tar` in the Biginelli deposit. Download the PDF titled `ANIE-65-e9132891-s002.pdf` from the bromination article's supplementary material and convert it to text with `pdftotext -layout`.

```sh
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python benchmark/landscape/bartosz_followups.py average_results_HPLCa.csv bromination_si.txt
```

- [Biginelli full grid and level sensitivity](results/bartosz_biginelli_fanova.csv)
- [DPE leave-one-out scores](results/bartosz_dpe_loo.csv)
