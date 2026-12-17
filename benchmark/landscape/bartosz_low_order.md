# Low-order structure in the Robowski hyperspaces

Exact fANOVA attributes 80.5–98.2% of observed yield variance to main and pairwise effects for eight of the nine product responses on complete grids. The SN1 by-product 15d has the largest three-way contribution (34.1%). The corresponding three SynBO reference grids span 80.5–90.2% for orders one and two combined.

| Hyperspace and product | Conditions | Main effects | Pairwise effects | Orders ≥3 | Permutation mean, orders ≤2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 13b | 750 | 88.5% | 9.5% | 2.0% | 38.1% |
| SN1 14b | 620 | 91.9% | 6.3% | 1.8% | 41.8% |
| SN1 15b | 744 | 67.5% | 20.3% | 12.3% | 39.4% |
| SN1 15d | 744 | 24.0% | 41.9% | 34.1% | 39.4% |
| Ugi 16e | 1,344 | 41.5% | 41.2% | 17.3% | 17.6% |
| Hantzsch 19d | 54 | 54.3% | 34.5% | 11.2% | 47.2% |
| Hantzsch 19e | 54 | 60.7% | 36.9% | 2.4% | 47.2% |
| Hantzsch 19k | 54 | 50.3% | 37.5% | 12.2% | 47.2% |
| Hantzsch 19j | 54 | 55.3% | 25.2% | 19.5% | 47.2% |

Replacing yields with final product concentrations gives a combined low-order share of 81.8–98.0% for the same eight product responses and 67.8% for 15d. The Hantzsch estimates describe the nominal HPLC grid across 26 and 80 °C. The 2,582 UV–Vis conditions map a wider region. The authors used HPLC for product-specific yield maps because spectral unmixing with all 16 components was non-unique. [Paper and analytical methods](https://www.nature.com/articles/s41586-025-09490-1)

| Nonfactorial design and product | Conditions | Main effects, in-sample | Through order 2, in-sample | Permutation mean, through order 2 | Grouped CV R², main effects | Grouped CV R², through order 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ugi 16e | 3,234 | 40.1% | 84.0% | 15.7% | 0.38 | 0.75 |
| PBA styrene oxide | 756 | 74.7% | 93.2% | 30.3% | 0.70 | 0.84 |
| PBA benzaldehyde | 756 | 60.8% | 81.2% | 30.3% | 0.56 | 0.53 |

Pairwise terms improve held-out predictions for Ugi and styrene oxide. For benzaldehyde the additive fit has the higher held-out score. The results extend the evidence for low-order structure to several reaction families and a catalyst-composition scan. The variance shares depend on the chosen factors, sampled region, and product. Several product responses come from the same experiments.

## Data and estimands

- **E1** uses the published yield estimates on the 5 × 5 × 30 complete grid. The entire 6.928 mM HBr level is omitted to remove one missing cell from the 774-row source. Keeping all HBr levels and omitting 16 °C gives 98.3% through order two.
- **SN1 14b** uses the 4 × 5 × 31 grid at 16, 26, 36, and 56 °C from the 832-row source. Dispensed stock volumes identify nominal initial concentrations. **SN1 15b/15d** use the 6 × 4 × 31 grid at 16–66 °C from the 864-row source. Concentrations are rounded to 8 decimal places in M to remove floating-point differences. Product 15b uses the authors' individual yield column and the corresponding concentration calculated from initial substrate concentration.
- **Ugi** uses the raw experimental table. The complete grid crosses the four originally planned levels of each of the three substrates with all 21 acid levels. The remaining observations sample the faces more densely. Grouped validation holds out substrate triplets with all acid levels together.
- **Hantzsch** uses the matched HPLC data at both temperatures. The three concentration axes are assigned to nominal centres of 0.011, 0.056, and 0.100 M for the aldehyde and ethyl acetoacetate, and 0.105, 0.255, and 0.400 M for ammonium acetate. A 0.010 M window around each centre retains 27 of the 31 measured conditions at each temperature. The CSV includes each temperature slice. The 19j yield is constant at 26 °C, so its variance shares there are undefined.
- **PBA** uses the released composition table. The model treats each metal fraction at site B and one fraction at site A as factors. Site A has two complementary fractions and the five site B fractions sum to one. Grouped validation holds out site B compositions with all associated site A fractions together. The CSV also includes styrene oxide selectivity.

Exact fANOVA gives equal weight to each cell of a complete Cartesian product and uses the same calculation as SynBO Fig. 2. The analysis uses the measured response scale and treats coordinates as factor level labels. The reported shares are invariant to a one-to-one relabeling of levels. The permutation reference is the fraction of the grid's centred degrees of freedom belonging to main and pairwise effects.

For the nonfactorial designs, nested least-squares projections use indicators for observed levels and pairs of levels. Their cumulative sample R² and increments use equal weight per measured condition. The remaining variance is the residual of the pairwise projection. The corresponding permutation reference is the centred rank of that projection divided by `n - 1`. Five-fold grouped CV uses fixed seed 42 and measures squared prediction error relative to the training-fold mean. Rank-deficient fits use the minimum-norm solution.

## Reproduce

The input is the authors' published CSV summary, pinned to commit `acc52797ca92dcf37292615a5e4ddd60b6392bb6`. [Yield data and column definitions](https://github.com/yaroslavsobolev/robowski-maps/tree/acc52797ca92dcf37292615a5e4ddd60b6392bb6/summary_of_reaction_yield_data) · [Zenodo deposit](https://doi.org/10.5281/zenodo.14880579)

```sh
git clone https://github.com/yaroslavsobolev/robowski-maps.git /tmp/robowski-maps
git -C /tmp/robowski-maps checkout acc52797ca92dcf37292615a5e4ddd60b6392bb6
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python benchmark/landscape/bartosz_low_order.py /tmp/robowski-maps/summary_of_reaction_yield_data
```

- [Numeric results](results/bartosz_low_order.csv)
- [Variance shares by response](figures/bartosz_low_order.png)
