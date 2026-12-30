# Replication Package (Anonymised)

## Same label, different gaps: how corpus delineation, sample and adjustment shape the open access–patent citation association

This repository holds the analysis code, coding rules, validation labels and output tables
that accompany the manuscript above.

---

## Table of contents

1. [Overview](#1-overview)
2. [Research questions](#2-research-questions)
3. [Data and sample](#3-data-and-sample)
4. [Variables](#4-variables)
5. [Corpus delineation and validation](#5-corpus-delineation-and-validation)
6. [Statistical methods](#6-statistical-methods)
7. [Main results](#7-main-results)
8. [Supplementary analyses](#8-supplementary-analyses)
9. [Repository structure](#9-repository-structure)
10. [Script guide](#10-script-guide)
11. [Output-to-manuscript map](#11-output-to-manuscript-map)
12. [How to reproduce](#12-how-to-reproduce)
13. [Reproducibility notes](#13-reproducibility-notes)
14. [Scope and interpretation](#14-scope-and-interpretation)

---

## 1. Overview

Research assessment increasingly reads database labels, such as open access (OA) status,
as signals of wider impact. This study examines the difference in patent citation between
OA and closed papers, using Chinese transportation research published in 2007–2018.

It shows how the estimated gap depends on three reporting choices:

| Choice | Question | Variants examined |
|---|---|---|
| Corpus | Which papers represent the field? | 13 field definitions |
| Comparison | What is held fixed? | Five-rung conditioning ladder |
| Outcome population | Are uncited papers included? | All papers, patent-cited papers, count thresholds |

A fourth element, **resolution**, states how finely each estimate can be distinguished,
using confidence intervals and minimum equivalence margins.

## 2. Research questions

- **RQ1.** How does the OA–closed gap in five-year patent-family citation vary as the
  boundary of the field is tightened or broadened?
- **RQ2.** How does the gap vary across conditioning strategies?
- **RQ3.** How do estimates differ between the full corpus and patent-cited papers, and
  across citation-count thresholds?

## 3. Data and sample

| Item | Description |
|---|---|
| Database | Lens.org (Scholarly Works) |
| Extraction date | 20 November 2026 |
| Query | Keyword "Transportation" with 89 Chinese institution names |
| Retrieved population | 213,328 publications, 2007–2023 |
| Keyword retrieval (analysis) | 81,815 papers, 2007–2018 |
| Validated corpus | 24,713 papers (subset of the keyword retrieval) |
| Excluded by the title rule | 57,102 papers |
| Unit of observation | Paper (Lens ID) |

The 2007–2018 restriction gives every paper a complete five-year citation window ending by
2023. The full query and institution list are in Appendix C of the manuscript.

### Validated corpus at a glance

| Item | OA | Closed | Total |
|---|---|---|---|
| Papers | 4,401 | 20,312 | 24,713 |
| Cited by a patent family within five years | 368 | 695 | 1,063 |
| Citation probability | 8.4% | 3.4% | 4.3% |

## 4. Variables

| Variable | Definition |
|---|---|
| Outcome (probability) | 1 if at least one patent family cites the paper within the window |
| Outcome (count) | Number of distinct citing patent families |
| Citation window | Priority year from publication year to publication year + 5, up to 2023 |
| Treatment | Lens.org binary OA indicator at extraction |
| AC | log(1 + academic citations) |
| Ref | log(1 + references) |
| Other conditioning variables | Publication type, publication year, journal |

Academic citations reflect both prior scholarly visibility and access-related processes.
Estimates with and without AC are therefore read as complementary.

## 5. Corpus delineation and validation

### 5.1 Scope definition
A record is **in scope** when its research question concerns the movement of people or
goods, or the design, operation, safety or environmental impact of vehicles, transport
infrastructure or transport systems. Physical, chemical and biological transport are out
of scope. See `CODING_RULES.md`.

### 5.2 Title-term rule
Regular expressions applied to lower-cased titles, in six term groups: road, rail, air,
water, logistics and general.

### 5.3 Hand coding
- Two coders read titles and abstracts.
- Coding files did not show OA status, patent citations or rule selection.
- Pilot: 60 records, agreement 93.3%, Cohen's kappa 0.86.
- Validation: 350 records (200 selected, 150 not selected), 100 double-coded,
  agreement 93.0%, kappa 0.85.
- Precision 0.93 (95% Wilson interval 0.88–0.95); weighted recall 0.63.

### 5.4 Field definitions

| Definition | Precision | Recall | Papers |
|---|---|---|---|
| Title, ≥1 term (primary) | 0.93 | 0.63 | 24,713 |
| Title, ≥2 terms | 1.00 | 0.08 | 3,695 |
| Title or abstract, ≥1 term | 0.67 | 0.82 | 43,525 |
| Title or abstract, ≥2 terms | 0.90 | 0.48 | 18,808 |
| Title or abstract, ≥3 terms | 0.95 | 0.18 | 7,728 |
| Transport journals | 0.73 | 0.30 | 16,348 |
| Keyword retrieval | 0.45 (in-scope share) | – | 81,815 |

Six further variants omit one term group at a time.

## 6. Statistical methods

### 6.1 Conditioning ladder

| Rung | Specification |
|---|---|
| 1 | Year fixed effects |
| 2 | Year fixed effects + AC, Ref |
| 3 | Year × within-year academic-citation percentile bins (seven bins) |
| 4 | Bins + publication type, AC, Ref |
| 5 | Year and journal fixed effects + AC, Ref |

### 6.2 Models and inference
- **Probability scale:** linear probability model; percentile intervals from 500
  journal-level bootstrap resamples.
- **Count scale:** Poisson quasi-maximum likelihood rate ratios with journal-clustered
  intervals.
- **All versus patent-cited papers:** ratio of the two rate ratios, 1,000 paired
  journal-level resamples.
- **Decomposition:** order-invariant Gelbach decomposition, 200 resamples.
- **Resolution:** minimum margin = |estimate| + 1.645 × journal-clustered SE; a margin of
  ±2 points serves as an illustrative benchmark.

## 7. Main results

### 7.1 OA–closed difference, percentage points (95% CI)

| Rung | Keyword retrieval | Validated corpus |
|---|---|---|
| 1 | 3.36 (1.97, 4.67) | 2.07 (0.38, 4.20) |
| 2 | 0.12 (−1.22, 1.48) | 0.51 (−1.15, 2.61) |
| 3 | 0.68 (−0.60, 1.93) | 1.19 (−0.25, 3.09) |
| 4 | 1.10 (−0.22, 2.35) | 1.88 (0.46, 3.80) |
| 5 | 0.65 (−0.40, 1.60) | 2.12 (0.08, 4.38) |

The analytic interval for rung 5 in the validated corpus is −0.04 to 4.27.
Paired between-corpus intervals include zero in all five specifications.

### 7.2 Field boundary
After adjustment for AC and Ref, the two title-or-abstract definitions meeting the
precision criterion give gaps 2.02 and 2.38 points lower than the primary definition.
With year effects alone or with journal effects, these differences have intervals that
include zero.

### 7.3 Outcome population

| Population (validated corpus, rungs 1–4) | Rate ratio |
|---|---|
| All papers | 1.36–1.53 |
| Patent-cited papers | 1.05–1.11 |
| All ÷ patent-cited | 1.28–1.37 |

### 7.4 Decomposition (journal fixed-effects sample, N = 22,082)

| Component | Points (95% CI) |
|---|---|
| Year-effects gap | 1.91 (−0.19, 3.78) |
| Academic citations | −2.12 (−2.91, −1.27) |
| References | +0.33 (0.08, 0.68) |
| Journal effects | +2.00 (−1.20, 4.79) |
| Conditioned gap | 2.12 (0.27, 4.14) |

## 8. Supplementary analyses

### 8.1 Validated corpus (Part A)
Paired corpus differences (S2), delineation curve (S3), retained versus excluded records
(S4), count thresholds (S5), decomposition and a second label, funding recorded (S6), and
field-of-study contrasts (S7).

### 8.2 Keyword retrieval (Part B)

| Analysis | Supplement |
|---|---|
| Exact matching, double machine learning, probability–intensity reading, period equivalence tests | K0 |
| Strictly nested ladder | K1 |
| Window definition and sample handling | K2 |
| Overlap weighting and E-values | K3 |
| Probability-scale conversion of rate ratios | K4 |
| Zero-truncated Poisson | K5 |
| Power and required sample | K6 |
| Specification summary (120 specifications) | K7 |
| Causal forest | K8 |
| OA colour | K9 |
| Period analysis | K10 |

### 8.3 Double machine learning

| Covariates | Points (95% CI) |
|---|---|
| Base, without academic citations | 1.54 (0.73, 2.36) |
| Base + academic citations | 0.71 (−0.05, 1.48) |
| + funding and author count | 1.42 (0.60, 2.25) |
| + funding, author count and academic citations | 0.59 (−0.16, 1.34) |

## 9. Repository structure

```
.
├── .gitignore
├── CODING_RULES.md
├── README.md
├── SHA256SUMS.txt
├── code/
│   ├── figures/
│   │   ├── make_figures_v18.py
│   │   └── v20_figures.py
│   ├── keyword_corpus/
│   │   ├── v16_verify.py
│   │   ├── v17_final_check.py
│   │   ├── v18_residual.py
│   │   ├── v19_apeCheck.py
│   │   └── v31_dml_window.py
│   ├── v20_mlr.py
│   ├── v21_scope.py
│   ├── v22_refine.py
│   ├── v23_scope.py
│   ├── v24_validate.py
│   ├── v25_final.py
│   ├── v26_release.py
│   ├── v27_fields.py
│   ├── v28_curve.py
│   ├── v29_final.py
│   └── v30_inout.py
├── labels/
│   ├── v21_C_scope_sample.csv
│   ├── v22_C_holdout_key.csv
│   ├── v22_C_holdout_to_label.csv
│   ├── v22_D_scope_flags.csv
│   ├── v24_V_coder1.csv
│   ├── v24_V_coder2.csv
│   ├── v24_V_key.csv
│   ├── v24_pilot_A.csv
│   └── v24_pilot_B.csv
├── requirements.txt
└── results/
    ├── A0_rr_check.csv
    ├── A_definitions.csv
    ├── A_field_interactions.csv
    ├── A_gaps.csv
    ├── A_jfe_by_scope.csv
    ├── A_rr_contrast.csv
    ├── B_differences.csv
    ├── B_thresholds.csv
    ├── B_transport_journals.csv
    ├── B_validation.csv
    ├── C_curve.csv
    ├── C_descriptives.csv
    ├── C_gelbach.csv
    ├── D_funded.csv
    ├── E_funded_jfe.csv
    ├── Figure1_delineation.pdf
    ├── Figure_gaps.pdf
    ├── keyword_dml.csv
    └── retained_excluded.txt
```

| Path | Content |
|---|---|
| `code/` | Validated-corpus and delineation scripts |
| `code/keyword_corpus/` | Keyword-retrieval analyses |
| `code/figures/` | Figure scripts |
| `labels/` | Hand-coded scope labels and definition flags, keyed by Lens ID |
| `results/` | Output tables and figures |
| `CODING_RULES.md` | Scope coding rules |
| `SHA256SUMS.txt` | File checksums |

## 10. Script guide

| Script | Purpose |
|---|---|
| `v20` | Data definitions |
| `v21`, `v23` | Scope-labelling steps |
| `v22` | Term rules |
| `v24` | Validation of the title rule |
| `v25` | Validated-corpus estimates |
| `v26` | Corpus contrasts |
| `v27` | Field-of-study contrasts |
| `v28` | Delineation curve |
| `v29` | Rate-ratio contrast |
| `v30` | Retained versus excluded records |
| `v31` (`keyword_corpus/`) | Double machine learning and window sensitivity |

## 11. Output-to-manuscript map

| Manuscript item | Related scripts |
|---|---|
| Section 3.2, Table S1c | `v22`, `v24` |
| Tables 3, 4, 6 | `v25`, `v26` |
| Table 5, Fig. 4, Tables S3a–b | `v28` |
| Section 4.3, Fig. 5 | `v29`, `keyword_corpus/` |
| Table S2 | `v26` |
| Table S4, Fig. S1 | `v30` |
| Table S7 | `v27` |
| Part B | `keyword_corpus/` |

## 12. How to reproduce

### 12.1 Environment
- Python 3.12
- pyfixest, statsmodels, scikit-learn, EconML 0.17.1, pandas, numpy
- Random seed: 20261208

### 12.2 Input data
Raw Lens.org records are not redistributed. Build these inputs from your own export:

- `data_R1/papers_unique`
- `outputs_R1_v7/paper_family_links.csv.gz`

The scripts that build these two inputs may require adaptation to your export.

### 12.3 Suggested order
1. Prepare the input data.
2. Apply data definitions (`v20`) and term rules (`v22`).
3. Validate against the labels (`v24`).
4. Estimate the validated-corpus models (`v25`–`v30`).
5. Run the keyword-retrieval analyses (`code/keyword_corpus/`).
6. Draw figures (`code/figures/`).

### 12.4 Integrity check
```bash
sha256sum -c SHA256SUMS.txt
```

## 13. Reproducibility notes

- File paths may need to be adjusted to your local directory layout.
- Run `v31_dml_window.py` with `OMP_NUM_THREADS=1`.
- `results/keyword_dml.csv` supersedes the DML reference values in `v16`/`v17`.
- The v22 classifier and the first two labelling rounds were not retained (low agreement).
- Database records change over time, so a later export may give different counts.

## 14. Scope and interpretation

- Estimates are conditional associations, not causal effects.
- The study was not preregistered. The primary definition was adopted after some results
  had been seen.
- The delineation curve and the colour, period, field-of-study and causal-forest analyses
  are exploratory; delineation intervals are unadjusted for multiplicity.
- The scope covers one field, one national system and one database.
