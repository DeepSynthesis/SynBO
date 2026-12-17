# Five non-Pd HTE reaction datasets

These studies sample five reaction classes. Alcohol deoxyfluorination and nucleophilic aromatic substitution are metal-free. The other three use Ni, Rh, or Cu. The table uses the released response scale and equal weights on the measured cells of each complete Cartesian grid. The permutation mean is the share expected after randomly permuting responses over the same grid.

| Reaction | Observed response | Complete design | Cells | Orders 1 + 2 | Permutation mean |
| --- | --- | --- | ---: | ---: | ---: |
| Alcohol deoxyfluorination | Yield | 37 alcohols × 5 sulfonyl fluorides × 4 bases | 740 | 98.1% | 41.5% |
| Ni aryl (pseudo)halide borylation | Yield | 33 electrophiles × 23 ligands × 2 solvents | 1,518 | 93.6% | 53.6% |
| Rh asymmetric olefin hydrogenation | Conversion | 3 substrates × 192 ligands × 2 solvents × 2 times | 2,304 | 89.5% | 41.9% |
| Rh asymmetric olefin hydrogenation | Signed ee | Same grid | 2,304 | 96.3% | 41.9% |
| Cu Chan–Lam coupling | Monoarylation yield | 2 boronic acids × 10 sulfonamides × 4 catalysts × 4 solvents × 6 bases | 1,920 | 71.7% | 9.3% |
| Cu Chan–Lam coupling | Bisarylation yield | Same grid | 1,920 | 56.0% | 9.3% |
| Nucleophilic aromatic substitution | DESI-MS product-ion counts | 8 amines × 12 aryl halides × 4 base settings × 2 temperatures × 3 heating times | 2,304 | 71.3% | 9.6% |

The Chan–Lam yields show the strongest product dependence. On the shared five-factor grid, third- and higher-order contributions account for 28.3% of monoarylation variance and 44.0% of bisarylation variance. Using the raw yield columns gives 25.7% and 40.5%, respectively. For nucleophilic aromatic substitution, taking the log of one plus the ion count gives a 78.0% low-order share, and the article's detection threshold of 150 counts gives 69.2%. Ion counts are an analytical signal whose response can differ across products.

## Source coverage and sensitivity

- **Alcohol deoxyfluorination.** The released Doyle table includes five analytical yields above 100%. Capping them at 100% changes the low-order share from 98.06% to 98.05%. [Nielsen et al., JACS](https://doi.org/10.1021/jacs.8b01523) · [Released table](https://github.com/doyle-lab-ucla/bandit-optimization/blob/ae3e910dcea27cfd1631a28b793b6c63607baedd/datasets/deoxyf.csv)
- **Ni borylation.** The three-factor grid combines the released methanol and ethanol panels, which share electrophile and ligand identifiers. Each solvent contributes 759 cells. The original article reports 1,632 reactions across a broader ligand panel. [Stevens et al., Organometallics](https://doi.org/10.1021/acs.organomet.2c00089) · [Released tables and attribution](https://github.com/doyle-lab-ucla/bandit-optimization/tree/ae3e910dcea27cfd1631a28b793b6c63607baedd/datasets)
- **Rh hydrogenation.** The workbook's main grid holds temperature and hydrogen pressure fixed and varies solvent and observation time. Absolute ee gives a 90.5% low-order share. The supplementary pressure grid crosses the 192 ligands with two solvents and two pressures for the single substrate SM1 at 16 h, giving 97.3% for conversion and 99.1% for signed ee. Its design has a 75.1% permutation mean. The pressure grid shares its low-pressure cells with the main grid. [Kalikadien et al., Chemical Science](https://doi.org/10.1039/D4SC03647F) · [4TU workbook deposit](https://doi.org/10.4121/ecbd4b91-c434-4bdf-a0ed-4e9e0fb05e94.v1)
- **Cu Chan–Lam coupling.** The two boronic-acid panels have 22 and 10 sulfonamides. The six common base settings across all catalyst–solvent combinations define the complete recipe design, including the absence of base. The five-factor analysis retains the ten sulfonamides assayed with both boronic acids. Holding the acid identity fixed gives monoarylation shares of 74.0% and 78.7%, and bisarylation shares of 59.7% and 70.6%, on the respective 2,112- and 960-cell grids. The extra base screens and held-out validation measurements are outside these grids. [ACS Catalysis paper](https://doi.org/10.1021/acscatal.4c07972) · [Released measurements](https://github.com/doyle-lab-ucla/CL-sulfonamides/blob/a98a9e52f0d0afbad1f6a0610bf625ee78c912ed/Modeling/Data/ChanLam_full_dataset.csv)
- **Nucleophilic aromatic substitution.** The analysis reads numerical cell values printed on pages S5–S8 (Figs. S3–S4). It uses the heated microtiter plates from round 2 in NMP at 150 and 200 °C with observations at 1, 4, and 15 h. The zero-heating droplet DESI screen is a different measurement setting. The main response uses the single-addition channel for B12. The 15 h sensitivity keeps both temperatures and all reagents. [Paper](https://doi.org/10.1021/acscombsci.9b00212) · [Published heatmaps with ion counts](https://doi.org/10.1021/acscombsci.9b00212.s001)

## Reproduce

Prepare a source directory with `bandit/` and `chanlam/` checked out at the revisions linked above, `rhodium.xlsx` from the 4TU workbook deposit, and `snar.pdf` from the nucleophilic aromatic substitution supplement. The parser uses `pdftotext` with bounding boxes to check the alignment of amine labels and printed numbers.

```sh
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python benchmark/landscape/diverse_hte_low_order.py /path/to/source-directory
```

[Full variance shares and sensitivity results](results/diverse_hte_low_order.csv)
