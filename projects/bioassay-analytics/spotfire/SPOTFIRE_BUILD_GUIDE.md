# Building the compound selectivity dashboard in Spotfire

`bioassay-selectivity-dashboard.dxp` in this folder is the built analysis
(Spotfire Industry Pro 15.2.0). It has two pages: a selectivity landscape and a
compound-by-target affinity heat map with censored results filtered out
(9,125 of 30,056 rows kept). Open it against the CSVs in `../results/` and
`activity_long.csv`, which the data-prep script regenerates.


These five CSVs are the analysis outputs of the bioassay knowledge graph project,
shaped for direct import. Nothing here needs Python once loaded.

## Getting Spotfire

Sign up for the 30-day trial at <https://buy.spotfire.com/try/>. The trial covers
the browser client and a Spotfire Analyst download. The clock starts the day you
register, so register when you are ready to build.

## The files

| File | Grain | Use it for |
|---|---|---|
| `activity_long.csv` | one compound x target measurement (30,056) | the main analysis table |
| `compound_selectivity.csv` | one compound (68) | S-score, best Kd, properties |
| `kinase_assay_qc.csv` | one kinase construct (442) | per-target hit rates, mutants |
| `tox21_assay_qc.csv` | one Tox21 assay (12) | panel hit rates |
| `cross_panel_compounds.csv` | compounds in both panels (15) | selectivity vs tox liability |

Key columns in `activity_long.csv`:

- `kd_nm` — dissociation constant in nM. Lower is more potent.
- `is_censored` — TRUE means no binding was detected at the top of the tested
  range (10,000 nM). These are bounds, not measurements. **Filter them out of
  any average**, or the mean potency shifts by about 1.04 pKd units.
- `pkd` — -log10(Kd in M), the scale to plot on.
- `is_hit` — TRUE when a measured Kd is at or below 100 nM.
- `gene_symbol`, `mutation`, `is_phosphorylated` — parsed from the target label,
  so drug-resistance mutants such as ABL1(T315I) are first-class rows.

## Pages to build

**Page 1 — Selectivity landscape.** Load `compound_selectivity.csv`.
Scatter plot: X = `best_kd_nm` (log scale, reversed), Y = `s_score`,
marker size = `targets_hit`, colour = `s_score`. Add a filter on `s_score`.
This separates potent-and-selective compounds (bottom left) from promiscuous ones.

**Page 2 — Compound x target heat map.** Load `activity_long.csv`.
Heat map: rows = `compound_id`, columns = `gene_symbol`, cell value = `pkd`.
Put `is_censored` in the filter panel and set it to FALSE by default, so censored
pairs do not read as weak binding.

**Page 3 — Resistance mutants.** Same table, filtered to `mutation` not empty.
Bar chart: X = `target_label`, Y = median `pkd`, trellised by `gene_symbol`.
Compare each mutant against its wild-type gene row.

**Page 4 — Cross-panel liability.** Load `cross_panel_compounds.csv`.
Scatter: X = `s_score`, Y = `tox21_actives`, labelled by `compound_id`.
These are the compounds measured in both panels, linked by chemical structure
because the two sources use unrelated internal identifiers.

## What to say about it honestly

- Both sources publish derived endpoints, so there is **no dose-response curve
  fitting** anywhere in this project.
- The 100 nM hit threshold is a conventional reporting choice, not a property of
  the data. Changing it changes every S-score.
- 15 compounds match across panels on the full InChIKey; 18 match on the first
  InChIKey block, which ignores salt and stereochemistry. Say which one you mean.
