# Whole-slide foundation-model embeddings and prognostic models in head and neck cancer

Code and outputs for the paper *Do whole-slide foundation-model embeddings improve
clinicopathologic prognostic models in head and neck cancer?* (preprint link to follow).

The paper tests whether whole-slide image (WSI) embeddings add prognostic value to a Cox model
that already holds the clinical variables and the pathology-report fields of each patient. The
embeddings come from the pathology foundation model UNI, averaged over each slide's tiles and
reduced to 16 principal components. The data are HANCOCK, a public dataset of 763 patients
with head and neck cancer treated with primary surgery. The outcomes are cancer-specific
survival and time to recurrence.

This repository holds the code behind the results of the paper and its supplement, and the
outputs that code wrote. It does not hold the HANCOCK data.

## Contents

| Folder | Content |
|---|---|
| `src/hancock_prognosis/` | The Python package: data loading and encoding, the Cox model analyses, the paired bootstrap, the power calculation, Figure 1 |
| `src/hancock_prognosis/supplement/` | The analyses of the supplementary notes |
| `src/hancock_prognosis/deep/` | The deep survival models of Supplementary Notes S4 to S6 |
| `analyses/main/` | One script per analysis of the main text, numbered in run order |
| `analyses/supplement/` | One script per analysis of the supplement, named after its note |
| `configs/` | Data paths and outcome definitions for the two outcomes |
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

`requirements.txt` pins the versions with which every analysis was rerun for this repository.
The deep models of Supplementary Notes S4 to S6 also need PyTorch and Optuna:
`pip install -r requirements-deep.txt`.

## Data

HANCOCK is free to download from <https://hancock.research.fau.eu/download> under the CC BY 4.0
license. Download these archives and unzip them into `data/`:

- "Structured data" (clinical, pathology and blood data);
- "Data splits and data dictionaries" (the training and test split);
- "Pre-extracted UNI Encodings of the Primary Tumor and Lymph Node Whole Slide Images"
  (1,078 files, 9 GB).

The deep models also read the CD3 and CD8 cell densities per patient,
`features/tma_cell_density.csv` of HANCOCK's code repository
(<https://github.com/ankilab/HANCOCK_MultimodalDataset>). [`data/README.md`](data/README.md)
gives the folder layout the scripts expect.

## Running the analyses

```bash
bash run_all.sh
```

`run_all.sh` runs every script of the main text and the supplement in an order that respects
their inputs. On our computer, with a 6-core Intel Core i7-10750H processor, it took 41
minutes. Each script can also be run alone, for example
`python analyses/main/01_clinpath_vs_staging.py`; its docstring names the paper's result it
produces, its output and the scripts that must run first. Rerunning a script overwrites its
output in `results/`.

The deep models are not part of `run_all.sh`. Their scripts are in
`analyses/supplement/deep_models/`, and `results/deep_models/` holds the outputs printed in the
paper. They train on a GPU when PyTorch finds one, and on the CPU otherwise.

## Where each result comes from

Scripts are in `analyses/main/` (numbered) or `analyses/supplement/` (named after a note).

| Paper | Scripts |
|---|---|
| Methods, patients: histologic types, days from diagnosis to surgery | `07_descriptive_counts` |
| Methods, statistical power: minimum detectable effect | `06_power`, `07_descriptive_counts` |
| Results: the Clin+Path model, cancer-specific survival | `01_clinpath_vs_staging`, `02_clinpath_model_ci` |
| Results: the Clin+Path model, recurrence | `03_clinpath_model_recurrence` |
| Results: the staging-only model and the Clin+Path model's gain over it | `01_clinpath_vs_staging`, `05_paired_bootstrap` |
| Table 1 | `04_wsi_comparisons` (changes in concordance index, R²), `05_paired_bootstrap` (95% CIs), `01_clinpath_vs_staging` (last row) |
| Figure 1 | `08_figure1` |
| Note S1, Table S1: R² against a permutation test | `S01_permutation_tests`, `S01_S02_r2_all_patients` |
| Note S2, Table S2: R² in training, validation and test patients | `S02_r2_by_fold`, `S01_S02_r2_all_patients` |
| Note S3: competing risks and proportional hazards | `S03_competing_risks`, `S03_proportional_hazards` |
| Note S4: deep model retuning and ten seeds | `deep_models/S04_deep_model_retuning`, `deep_models/S04_deep_clinical_only_ten_seeds` |
| Note S5: WSI and tissue-microarray architectures | `deep_models/S05_wsi_tma_architectures`, `deep_models/S05_wsi_tma_paired_bootstrap` |
| Note S6: attention pooling | `deep_models/S06_attention_pooling` |
| Note S7, Table S3: the variables of the Clin+Path model, missing values | `S07_model_inputs`, `07_descriptive_counts` |
| Note S8: models of the modality alone, number of resamples | `04_wsi_comparisons`, `S12_first_analysis`, `05_paired_bootstrap`, `S08_monte_carlo_error` |
| Note S9: minimum detectable effect, risk-score correlations | `02_clinpath_model_ci`, `03_clinpath_model_recurrence`, `06_power`, `07_descriptive_counts` |
| Note S10: proportional hazards by nodal category, lymph-node ratio, integrated Brier score | `S10_nodal_category_ph`, `S10_lymph_node_ratio`, `S10_recurrence_calibration` |
| Note S11: models by tumor site, HPV/p16 testing | `S12_first_analysis`, `S11_hpv_counts` |
| Note S12, Table S4: the first analysis and the main analysis | `S12_first_analysis`, `S12_design_comparison`, `04_wsi_comparisons`, `05_paired_bootstrap`, `07_descriptive_counts` |
| Note S13: blood biomarkers, WSI and tissue microarrays | `S12_first_analysis`, `S12_design_comparison`, `deep_models/S05_wsi_tma_paired_bootstrap` |
| Note S15: outcomes, features, splits and seeds | `S15_time_origin`, `S15_pca_variance`, `S15_tiles`, `table_S8_patients`, `S10_recurrence_calibration`, `07_descriptive_counts` |
| Note S16, Table S5: WSI comparisons by nodal stage and in the 323 patients with both slide types | `04_wsi_comparisons`, `05_paired_bootstrap`, `S12_design_comparison`, `07_descriptive_counts` |
| Note S17: recurrence with the 10 patients whose first event precedes first treatment | `S17_recurrence_ten_patients` |
| Note S18: the clinical variables alone and the pathology-report fields alone | `S18_clinical_vs_pathology` |
| Table S8: patient characteristics, median follow-up | `table_S8_patients` |

Note S14 and Tables S6 and S7 (the TRIPOD+AI checklist and the published studies) contain no
computed results.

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
| Test A, Test B, Test C | The Clin+Path model's concordance index; a Cox model with the added modality alone; the comparison of the Clin+Path model with and without the added modality (the change in concordance index, Δc, with its paired bootstrap 95% CI, and the R² of martingale residuals) |
| `ci_envelope_lo`, `ci_envelope_hi` | The lowest lower bound and the highest upper bound of the three seeds' 95% CIs |
| `matched`, `323` | The 323 patients with both a primary-tumor and a lymph-node slide |
| `passes_gate` (Test B), `screen_applies` | The first analysis's threshold for the model of the modality alone: a concordance index above 0.60 in all three seeds, applied for cancer-specific survival only. The paper reports these concordance indexes without a threshold. |
| `gate_pass_train`, `gate_pass_val`, `gate_pass_test` | An R² of at least 0.05 in the training, validation or test patients (Table S2) |
| `n_seeds_gate_pass` (Test C) | The number of seeds with the label `INDEPENDENT_SIGNAL` |
| `thin`, `full` in the comparison with the staging-only model (for example `c_thin`, `c_full`) | The staging-only model and the Clin+Path model |
| the labels `INDEPENDENT_SIGNAL`, `UNDERPOWERED`, `REDUNDANT`, `AMBIGUOUS` | The first analysis's labels for one seed: a 95% CI of Δc with its lower bound above zero and an R² above 0.05; a lower bound at or below zero and an R² above 0.05; a lower bound at or below zero and an R² at or below zero; any other case. The paper does not use these labels. Its criterion (Note S8) is a 95% CI of Δc above zero in at least two of the three seeds. |

The analyses use HANCOCK's own split of 611 training and 152 test patients. The Cox model
analyses are repeated with seeds 42, 7 and 123. Each seed draws its own random 85% of the
training patients for fitting and, where the penalty is cross-validated, its own folds. Every
seed is scored on the same 152 test patients.

## Reproducibility

Every script draws its random numbers from fixed seeds. We ran `run_all.sh` again on our
computer, from a fresh clone of this repository and in a new environment installed from
`requirements.txt`. The JSON files it wrote held the same values as the stored ones, apart from
the dates, times and durations of the runs. The checksum that `r2_all_patients.json` records
for its input `wsi_comparisons.json` also differed, because that input holds its own run time.
The other files it wrote, Figure 1 included, were the same byte for byte. Every output was also
checked against the result files behind the paper. On another computer, floating-point
libraries can change the last digits of some values. On our computer, after an update of its
system libraries, a rerun of the WSI comparisons changed the R² of martingale residuals by at
most 3 × 10⁻⁷ and the WSI models' test risk scores by at most 2 × 10⁻⁶. No printed digit,
concordance index or bootstrap interval changed.

PyTorch does not promise identical results across releases, platforms, or CPU and GPU, even with
the same seeds. With the versions in `requirements-deep.txt`, reruns of single training runs of
Notes S4 to S6 on our computer reproduced the stored test results exactly. The 40-trial search of
Note S4, the full sets of runs of Note S5 and the attention-pooling run of Note S6 were not rerun.

## License and citation

The code is released under the Apache License 2.0 ([`LICENSE`](LICENSE)). If you use it, please
cite the paper (reference to follow) and the HANCOCK dataset:

Dörrich M, Balk M, Heusinger T, et al. A multimodal dataset for precision oncology in head and
neck cancer. *Nature Communications* 16, 7163 (2025). <https://doi.org/10.1038/s41467-025-62386-6>
