# Whole-slide foundation-model embeddings and prognostic models in head and neck cancer

Code and outputs for the paper *Do whole-slide foundation-model embeddings improve
clinicopathologic prognostic models in head and neck cancer?* (preprint link to follow).

The paper tests whether whole-slide image (WSI) embeddings add prognostic value to a Cox model
that already holds the clinical variables and the pathology-report fields of each patient.
HANCOCK's authors cut the tissue on each slide into tiles of 2,048 by 2,048 pixels, and the
pathology foundation model UNI turned each tile into an embedding, a list of 1,024 numbers.
The Cox models average the embeddings over each slide's tiles and reduce them to 16 principal
components. The data are HANCOCK, a public dataset of 763 patients with head and neck cancer
treated with primary surgery. The endpoints are cancer-specific survival and time to
recurrence.

This repository holds the code behind the results of the paper and its supplement, and the
outputs that code wrote, with the exceptions given under [Reproducibility](#reproducibility)
and [Differences from the printed paper](#differences-from-the-printed-paper). It does not hold
the HANCOCK data.

## Contents

| Folder | Content |
|---|---|
| `src/hancock_prognosis/` | The Python package: data loading and encoding, the Cox model analyses, the paired bootstrap, the power calculation, Figure 1 |
| `src/hancock_prognosis/supplement/` | The analyses of the supplementary notes |
| `src/hancock_prognosis/deep/` | The deep survival models of Supplementary Notes S4 to S6 |
| `analyses/main/` | One script per analysis of the main text, numbered in run order |
| `analyses/supplement/` | One script per analysis of the supplement, named after its note |
| `configs/` | Data paths and endpoint definitions for the two endpoints |
| `data/` | The HANCOCK files go here (see [`data/README.md`](data/README.md)) |
| `results/` | The outputs of the scripts, one folder per analysis |
| `figures/` | Figure 1, as PDF and PNG |

## Installation

The outputs were made with Python 3.12.3 on Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

`requirements.txt` pins the versions with which every analysis in `run_all.sh` was rerun for
this repository. The deep models of Supplementary Notes S4 to S6 also need PyTorch and Optuna:
`pip install -r requirements-deep.txt` installs them, and the packages that pip installed with
them on our computer, at the same versions.

## Data

HANCOCK is free to download from <https://hancock.research.fau.eu/download> under the CC BY 4.0
license. Download these archives and unzip them into `data/`:

- "Structured data" (clinical, pathology and blood data);
- "Data splits and data dictionaries" (the training and test split);
- "Pre-extracted UNI Encodings of the Primary Tumor and Lymph Node Whole Slide Images"
  (1,078 files, 9 GB).

The deep models of Supplementary Notes S5 and S6 also read the CD3 and CD8 cell densities per
patient, `features/tma_cell_density.csv` of HANCOCK's code repository
(<https://github.com/ankilab/HANCOCK_MultimodalDataset>). [`data/README.md`](data/README.md)
gives the folder layout the scripts expect.

## Running the analyses

```bash
bash run_all.sh
```

`run_all.sh` runs every script of the main text and the supplement, except the deep models of
Notes S4 to S6, in an order that respects their inputs. On our computer, with a 6-core Intel
Core i7-10750H processor, it took 41 minutes. Each script can also be run alone, for example
`python analyses/main/01_clinpath_vs_staging.py`; its docstring names the paper's result it
produces, its output and the scripts that must run first. Rerunning a script overwrites its
output in `results/`.

The scripts of the deep models are in `analyses/supplement/deep_models/`, and
`results/deep_models/` holds the outputs printed in the paper. Note S5's scripts train on the
CPU. The others train on a GPU when PyTorch finds one, and on the CPU otherwise. The stored runs
of Note S4 used the GPU, except three earlier runs on the CPU (see
[Reproducibility](#reproducibility)). The stored runs of Note S5 used the CPU, and those of
Note S6 the GPU.

The deep models' test concordance index uses one of two risk scores. Notes S4 and S6 and Note
S5's standard deviations use 1 minus the predicted survival at the last time bin of the
discrete-time model (`survival_metrics.py`). Their values are stored in `ten_seed_summary.json`
and `retuning_results.json` for Note S4, in `sweep.tsv` for Note S5 and in the two
`test_metrics.json` files for Note S6. The changes in concordance index of Notes S5 and S13 use
1 minus the mean predicted survival over the time bins (`fusion_bootstrap.py`), and
`bootstrap_summary.json` stores them. For Note S5's WSI reference model with seed 42
(`wsi_only`; the 323 patients with both slide types; 69 test patients, 13 events), the first
score gives a concordance index of 0.743 and the second 0.706.

## Where each result comes from

Scripts are in `analyses/main/` (numbered) or `analyses/supplement/` (named after a note).
R² is the share of the variance of the Clin+Path model's martingale residuals that the added
modality predicts. CI is a confidence interval.

| Paper | Scripts |
|---|---|
| Methods 2.1, Cohort and Endpoints: histologic types, days from diagnosis to first treatment | `07_descriptive_counts` |
| Methods 2.4, Criterion for Added Prognostic Value: the rule's false-positive rate (at most 3.75%) | `06_power` |
| Methods 2.5, Statistical Power: minimum detectable effect | `06_power`, `07_descriptive_counts` |
| Results 3.1, Clin+Path Model Performance: cancer-specific survival | `01_clinpath_vs_staging`, `02_clinpath_model_ci` |
| Results 3.1, Clin+Path Model Performance: recurrence | `03_clinpath_model_recurrence` |
| Results 3.2, Added Prognostic Value: the penalties chosen (9 of 12 WSI fits) | `04_wsi_comparisons` |
| Results 3.3, Staging-Only Model | `01_clinpath_vs_staging`, `05_paired_bootstrap` |
| Table 1 | `04_wsi_comparisons` (the WSI rows' test patients and events, concordance indexes, changes in concordance index and R²), `05_paired_bootstrap` (every 95% CI, the last row's included), `01_clinpath_vs_staging` (the last row's concordance indexes and change in concordance index), `table_S8_patients` (the patients of each row) |
| Figure 1 | `08_figure1` |
| Discussion: models by tumor site (0.615 and 0.833) | `S12_first_analysis` |
| Discussion, Clinical Use and Next Steps: events needed to detect a gain of 0.05 (65) | `06_power` |
| Note S1, Table S1: R² against a permutation test | `S01_permutation_tests` (blood biomarker rows), `S01_S02_r2_all_patients` (WSI rows) |
| Note S2, Table S2: R² in training, validation and test patients | `S02_r2_by_fold` (blood biomarker rows), `S01_S02_r2_all_patients` (WSI rows) |
| Note S3: competing risks and proportional hazards | `S03_competing_risks`, `S03_proportional_hazards` |
| Note S4: deep model retuning and ten seeds | `deep_models/S04_deep_model_retuning`, `deep_models/S04_deep_clinical_only_ten_seeds` |
| Note S5: WSI and tissue-microarray architectures | `deep_models/S05_wsi_tma_architectures`, `deep_models/S05_wsi_tma_paired_bootstrap` |
| Note S6: attention pooling | `deep_models/S06_attention_pooling` |
| Note S7, Table S3: the variables of the Clin+Path model, missing values | `S07_model_inputs`, `07_descriptive_counts` |
| Note S8: models of the modality alone, number of resamples, false-positive rate | `04_wsi_comparisons`, `S12_first_analysis`, `05_paired_bootstrap`, `06_power`, `S08_monte_carlo_error` |
| Note S9: minimum detectable effect, power of the decision rule, risk-score correlations | `02_clinpath_model_ci`, `03_clinpath_model_recurrence`, `06_power`, `07_descriptive_counts` |
| Note S10: proportional hazards by nodal category, lymph-node ratio for recurrence, integrated Brier score | `S10_nodal_category_ph`, `S10_lymph_node_ratio`, `S10_recurrence_calibration` |
| Note S11: models by tumor site, HPV/p16 testing | `S12_first_analysis`, `S11_hpv_counts` |
| Note S12, Table S4: the first analysis and the main analysis | `S12_first_analysis`, `S12_design_comparison`, `S12_clinpath_pca`, `04_wsi_comparisons`, `05_paired_bootstrap`, `07_descriptive_counts` |
| Note S13: blood biomarkers, WSI and tissue microarrays | `S12_first_analysis`, `S12_design_comparison`, `deep_models/S05_wsi_tma_paired_bootstrap` |
| Note S15: endpoints, features, splits and seeds | `S15_time_origin`, `S15_pca_variance`, `S15_tiles`, `table_S8_patients`, `S10_recurrence_calibration`, `07_descriptive_counts`, `04_wsi_comparisons` and `S12_design_comparison` (the penalties chosen) |
| Note S16, Table S5: WSI comparisons by nodal stage and in the 323 patients with both slide types | `04_wsi_comparisons`, `05_paired_bootstrap`, `S12_design_comparison`, `07_descriptive_counts` |
| Note S17: recurrence with the 10 patients whose first event precedes first treatment | `S17_recurrence_ten_patients` |
| Note S18: the clinical variables alone and the pathology-report fields alone | `S18_clinical_vs_pathology` |
| Table S8: patient characteristics, median follow-up | `table_S8_patients` |

`S01_permutation_tests` and `S02_r2_by_fold` also write WSI rows for the 323 patients with both
slide types; Tables S1 and S2 do not print them. Note S14 (three limitations in detail), Table S6
(the checklist of TRIPOD+AI, the reporting guideline for prediction models that use regression
or machine learning) and Table S7 (the published studies) contain no computed results.

## Names in the code

Some names in the code and its outputs differ from the paper's words.

| In the code | In the paper |
|---|---|
| `target_kind = "os"` | Cancer-specific survival, counted from diagnosis: death from the cancer is the event, other deaths are censored, and the 9 deaths without a recorded cause count as events. It is not overall survival. |
| `target_kind = "rfs_disease"` | Time to recurrence, counted from first treatment to the first recurrence, progression or metastasis; deaths are censored (753 patients) |
| `clinical`, `clinicopathological` | The Clin+Path model's 25 variables (8 clinical, 17 pathology-report fields), encoded as 101 features |
| `complementarity` (module and output folder) | The first analysis (Note S12), with the models of the modality alone (Note S8) and the models by tumor site (Note S11) |
| design `nested` (`combined_clinical = "full"`, `baseline_penalizer = "cv"`) | The main analysis: the model with the added modality keeps every Clin+Path feature, and both models choose their penalty by fivefold cross-validation |
| design `main` or `as_published` (`combined_clinical = "pca"`, `baseline_penalizer = "fixed"`) | The first analysis (Note S12) |
| Test A, Test B, Test C | The Clin+Path model's concordance index; a Cox model with the added modality alone; the comparison of the Clin+Path model with and without the added modality (the change in concordance index, Δc, with its paired bootstrap 95% CI, and the R²) |
| `ci_envelope_lo`, `ci_envelope_hi` | The lowest lower bound and the highest upper bound of the three seeds' 95% CIs |
| `matched`, `323` | The 323 patients with both a primary-tumor and a lymph-node slide |
| `passes_gate` (Test B), `screen_applies` | The first analysis's threshold for the model of the modality alone: a concordance index above 0.60 in all three seeds, applied for cancer-specific survival only. The paper reports these concordance indexes without a threshold. |
| `gate_pass_train`, `gate_pass_val`, `gate_pass_test` | An R² of at least 0.05 in the training, validation or test patients (Table S2) |
| `n_seeds_gate_pass` (Test C) | The number of seeds with the label `INDEPENDENT_SIGNAL` |
| `thin`, `full` in the comparison with the staging-only model (for example `c_thin`, `c_full`) | The staging-only model and the Clin+Path model |
| the labels `INDEPENDENT_SIGNAL`, `UNDERPOWERED`, `REDUNDANT`, `AMBIGUOUS` | The first analysis's labels for one seed: a 95% CI of Δc with its lower bound above zero and an R² above 0.05; a lower bound at or below zero and an R² above 0.05; a lower bound at or below zero and an R² at or below zero; any other case. The paper does not use these labels. Its criterion (Note S8) is a 95% CI of Δc above zero in at least two of the three seeds. |

## Splits and seeds

The analyses use HANCOCK's own split of 611 training and 152 test patients. The Cox model
analyses are repeated with seeds 42, 7 and 123. Each seed draws its own random 85% of the
training patients for fitting and, where the penalty is cross-validated, its own folds. All
seeds of one comparison are scored on the same test patients: 152 for cancer-specific survival
and 148 for recurrence in the models of all patients, and fewer in the models by tumor site (74
oropharyngeal test patients and 78 others) and in the analyses that need a slide. With
the 10 added patients, Note S17's Clin+Path model uses 152 test patients, and its WSI
comparisons use 146 and 73.

## Reproducibility

Every script draws its random numbers from fixed seeds. We ran `run_all.sh` again on our
computer, from a fresh clone of this repository and in a new environment installed from
`requirements.txt`. The JSON files it wrote held the same values as the stored ones, apart from
the dates, times and durations of the runs. The checksum that `r2_all_patients.json` records
for its input `wsi_comparisons.json` also differed, because that input holds its own run time.
The other files it wrote, Figure 1 included, were the same byte for byte.

We also compared the outputs with the unpublished result files from which the paper's numbers
were taken. The values agreed, apart from small floating-point differences. On our computer,
after an update of its system libraries, a rerun of the WSI comparisons changed the R² by at
most 3 × 10⁻⁷ and the WSI models' test risk scores by at most 2 × 10⁻⁶. No printed digit,
concordance index or bootstrap interval changed. On another computer, floating-point libraries
can also change the last digits of some values. Three outputs have no counterpart in those files,
and we checked them against the printed paper: the block `paper_values` of `power.json`, the
count `n_primarily_metastasis` of `recurrence_ten_patients.json` and the block
`penalty_shrinkage` of `descriptive_counts.json`.

One statement of the supplement has no output of its own. Note S9 says that, averaged over the
seeds, the observed 95% CIs of Δc for cancer-specific survival in Table S5 were wider than the
formula predicts in the first analysis, except for primary-tumor WSI in node-negative patients,
and narrower in the main analysis. The observed width is the upper bound minus the lower bound
of each seed's 95% CI, averaged over the three seeds: `hi` and `lo` in `paired_bootstrap.json`,
and `delta_ci_hi` and `delta_ci_lo` in `design_comparison.json` for the 323 patients with both
slide types. The predicted width is 2 × 1.96 × the standard error of Δc for the comparison's
test events (`se_delta_c` in `power.py`, with ρ = 0.7).

PyTorch does not promise identical results across releases, platforms, or CPU and GPU, even with
the same seeds. With the versions in `requirements-deep.txt`, reruns of single training runs of
Notes S4 to S6 on our computer reproduced the stored test results exactly. The 40-trial search of
Note S4, the full sets of runs of Note S5 and the attention-pooling run of Note S6 were not
rerun. The files in `results/deep_models/` come from the original runs, made with an earlier
layout of this code. In them we changed only file paths and descriptive labels, and removed
labels and sentences that the paper does not use. The logs of Note S6 still name the modules of
that earlier layout. Note S4's ten runs of the deep clinical-only model include three test
results from earlier runs on the CPU (seeds 42, 7 and 123: 0.7283, 0.7299 and 0.7134), which no
script in this repository trains. A run of seed 7 with the same settings and `"device": "auto"`,
one of the ten, gave 0.7275, so a rerun of the three may differ in the third decimal. Note S4's
change in the test concordance index after retuning, −0.001, compares the retuned runs, trained
on the GPU, with these three CPU results. The first step of the retuning trained the fixed
configuration for seed 42 on the GPU, with a test concordance index of 0.7255. The script prints
this value, and `retuning_results.json` stores only that run's validation concordance index.
With this value and seed 7's 0.7275 in place of the CPU results for those two seeds, the change
is +0.0005.

## Differences from the printed paper

- The Clin+Path model's concordance index for cancer-specific survival, the mean of the three
  seeds, is 0.77050 in the outputs (`clinpath_ci.json`, `clinpath_vs_staging.json`), which
  rounds to 0.770. The paper prints 0.771, rounded from 0.7705. No change in concordance index
  depends on it.
- The minimum detectable effect for recurrence is 0.103 from the unrounded standard error
  (`descriptive_counts.json`, `detectable_delta_c`). The paper prints 0.102, computed with the
  standard error rounded to 0.047 (`detectable_delta_c_with_se_0_047`).
- Note S6 gives the attention-pooling model's concordance index "in the 150 test patients with
  at least one slide". The stored log of that run scored all 152 test patients: 150 with a slide
  and 2 whose slide inputs were masked.

## License and citation

The code is released under the Apache License 2.0 ([`LICENSE`](LICENSE)). If you use it, please
cite the paper (reference to follow) and the HANCOCK dataset:

Dörrich M, Balk M, Heusinger T, et al. A multimodal dataset for precision oncology in head and
neck cancer. *Nature Communications* 16, 7163 (2025). <https://doi.org/10.1038/s41467-025-62386-6>
