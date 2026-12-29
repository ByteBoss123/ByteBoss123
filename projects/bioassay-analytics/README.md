# Bioassay Analytics: Selectivity Profiling and Dose-Response Curve Fitting

Analysis of two public pharmaceutical screening panels — 108,002 measured assay
results — plus 4-parameter logistic curve fitting on 75,928 compounds from a
third, raw-readings screen. All data is public and all figures below come from
a clean run of the code in this repository.

---

## The use case

A screening team tests thousands of compounds against hundreds of biological
targets. The results end up in separate systems that don't talk to each other,
so the question that actually decides what to take forward is hard to answer:

> **Which compound hits my target hard and leaves everything else alone?**

That question matters because a compound that hits one target treats the
disease, while one that hits many causes side effects. Getting it wrong early
costs years of chemistry on the wrong molecule.

Three follow-on questions decide whether a hit survives:

1. **Is it selective,** or does it hit most of the panel?
2. **Does it still work when the disease mutates?** Resistance mutations are
   why kinase inhibitors stop working in the clinic.
3. **Is the potency number even real?** A screen reports a number for every
   compound, including the ones that showed no binding at all.

---

## What I built

### 1. Two-panel integration and selectivity profiling (`data_prep/`)

Ingests and reconciles two public screening panels into one analysis layer:

| Panel | Shape | Results |
|---|---|---|
| Kinase selectivity panel (Davis et al., *Nat Biotechnol* 2011) | 68 compounds x 442 kinase constructs | 30,056 Kd values |
| Tox21 qHTS panel (NIH/NCATS) | 7,831 compounds x 12 assays | 77,946 active/inactive calls |
| **Total** | | **108,002 measured results** |

The two sources use unrelated internal identifiers, so they are linked on
chemical structure (InChIKey, computed with RDKit): **15 compounds match on the
full InChIKey, 18 on the first block**, which ignores salt and stereochemistry.
That link is what makes a cross-panel question — "is my selective kinase
inhibitor also a toxicity liability?" — answerable at all.

Target labels are parsed into gene, mutation and phosphorylation state, so
drug-resistance constructs such as `ABL1(T315I)` are first-class rows rather
than opaque strings.

### 2. Dose-response curve fitting and assay QC (`dose_response/`)

Fits a 4-parameter logistic to the raw concentration-response readings of
**PubChem AID 1030**, an NIH/NCATS screen for ALDH1A1 inhibitors:

```
activity = bottom + (top - bottom) / (1 + 10^((logAC50 - logC) * hill))
```

Each compound was read at **7 concentrations** (0.0037 to 75.3 uM). The file
also carries the screening centre's own published fit, which was **held out of
the fitting and used only to score the result**.

### 3. Scientist-facing dashboard (`spotfire/`)

Build guide for a Spotfire dashboard over these outputs: a selectivity
landscape (potency against selectivity score) and a compound-by-target heat map
of binding affinity.

---

## The solution, and what it found

### Curve fitting agrees with the lab where the curve supports it

Curve quality is judged **from the data alone** — never from the published
class — using the fit's R2, whether the AC50 falls inside the tested range with
margin, and the size of the response.

| Curve quality | Compounds | Median difference vs published logAC50 | Within 0.5 log | Median R2 |
|---|---|---|---|---|
| Complete | 34,901 (46.0%) | **0.089 log units** | 99.0% | 0.993 |
| Partial | 32,188 (42.4%) | 0.310 | 90.6% | 0.957 |
| Poor | 8,839 (11.6%) | 0.326 | 75.8% | 0.675 |
| All | 75,928 | 0.213 | 92.7% | — |

Spearman correlation against the published logAC50 is 0.804 overall, 0.872 on
complete curves.

**The operationally useful finding:** the screen calls 16,117 compounds active.
Only **87.7%** of those sit on a curve this QC calls complete, so roughly **one
in eight hits carries a potency number the curve does not support** into the
next round of chemistry.

![Example fits](dose_response/curve_examples.png)

### Censoring dominates the kinase panel, and ignoring it is wrong

**69.6%** of the 30,056 kinase results (20,931 of them) sit at the 10,000 nM
tested ceiling. Those are *bounds*, not measurements: no binding was detected.

Treating them as real potencies shifts mean affinity by **1.04 pKd units**
(6.4873 measured-only against 5.4515 naive), which is about 11-fold in Kd.
Every statistic here either excludes those rows or is labelled as a bound, and
the dashboard filters them out by default — otherwise "nothing detected" renders
as weak binding, which is the single easiest way to misread a panel.

### Selectivity varies enormously

S-scores at a 100 nM threshold span 0.0 to 0.5747. The least selective compound
in the panel hits **254 of 442** constructs; 66 of 68 compounds have at least
one hit at that threshold.

---

## Honest limitations

- **No curve fitting on the kinase or Tox21 panels.** Both publish derived
  endpoints rather than per-well readings. The curve fitting is on AID 1030,
  which does publish them. These are different screens and are not combined.
- **7 points, 4 free parameters** leaves 3 degrees of freedom, so R2 flatters
  here. It is reported next to the independent agreement check, not alone.
- **Hill slope agrees far less well than AC50** (correlation 0.62 on complete
  curves). Slope is the least identifiable parameter at this point density, and
  the sign convention for inhibition differs between the two fitters.
- **The published fits are a model output, not ground truth.** The agreement
  figures show two independent fitters concurring, not correctness.
- **The 100 nM hit threshold is a reporting choice**, not a property of the
  data. Changing it changes every S-score.
- All results are from public screens. Nothing here is a claim about any
  company's internal assays.

---

## Bugs found and fixed

Both were caught by plotting fitted curves and looking at them. No summary
statistic showed either.

1. **Clipped asymptotes.** The first fitter bounded the curve at +/-200 and
   +/-300 percent activity. Real readings in this screen run to **-38,950**, so
   9,719 readings were outside the bounds and those fits were wrong. With
   data-driven bounds, agreement within 0.5 log rose from **86.2% to 92.7%**.
2. **Miscounted concentrations.** The file has 25 `Activity at ...` columns,
   but they are the union of series used across the screen; any one compound
   has 7. An early draft said 25.

A third bug was in the Tox21 source: a stray row-index column parsed as a 13th
assay with impossible hit rates. It is excluded by name in `build_extracts.py`.

---

## Running it

```bash
pip install numpy pandas scipy rdkit matplotlib
python data_prep/build_extracts.py    # downloads both panels, writes results/
python dose_response/fit4pl.py 2000   # sample fit, ~45s
python dose_response/run_full.py      # all 75,928 compounds, ~15 min on 2 cores
```

## Data sources

| Source | Link |
|---|---|
| Davis kinase panel | DeepDTA repository mirror (`hkmztrk/DeepDTA`) |
| Tox21 qHTS panel | `GLambard/Molecules_Dataset_Collection` |
| PubChem AID 1030 | PubChem BioAssay bulk FTP, `Bioassay/CSV/Data/` |
