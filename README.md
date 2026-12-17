# reuma_prediction_ds

Predicts **fibromyalgia (FMG)**, **inflammatory rheumatic disease (IRD)** and
**osteoarthritis (OA)** from the T0 rheumatology questionnaire ("Heb ik reuma?", Castor).
There are two models for each disease:

| Model | Predicts | Label | Trained on |
|---|---|---|---|
| `exist_*` | the patient **already has** the diagnosis at baseline (T0/T0b) | `T0_T0b_FM/IRD/OA` | all patients |
| `new_*` | a **new** diagnosis during follow-up (T1–T3) | `new_FM/IRD/OA` | patients without that diagnosis at baseline |

The model is an EasyEnsemble (26 AdaBoost learners on balanced undersamples) with sigmoid
calibration. The features are the 370 questionnaire items: one-hot / ordinal encoded, with
15 near-duplicate items (|r| > 0.9) and every self-reported `Diagnose*` item removed.

## Install

```bash
git clone <this repo> && cd reuma_prediction_ds
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -e .            # add [dev] for pytest + jupyter
reuma-predict --help
```

Requires Python ≥ 3.10. Tested with scikit-learn 1.7.1, imbalanced-learn 0.14.0, pandas 2.3.1
and numpy 2.2.6. The shipped models are pickles: load them with the same major versions of
scikit-learn and imbalanced-learn, or retrain with `reuma-predict train`.

## Input

A `;`-separated file with one row per patient, containing `Castor.Record.ID` and all 370 T0
questionnaire variables, named by their Castor `Variable name`. Label columns are needed
only for `kfold` and `train`.

**The full specification is in [docs/INPUT_FORMAT.md](docs/INPUT_FORMAT.md).** The
variable list with allowed codes is in [docs/input_variables.csv](docs/input_variables.csv),
and [examples/synthetic_questionnaire.csv](examples/synthetic_questionnaire.csv) is a
synthetic example. Always start with:

```bash
reuma-predict validate-input my_export.csv                 # --targets all to also check labels
```

## Usage

```bash
# Predict with the shipped models -> Castor.ID;new_FMG;exist_FMG;new_IRD;exist_IRD;new_OA;exist_OA
reuma-predict predict -i new_export.csv -m models -o probabilities.csv

# k-fold evaluation (out-of-fold probabilities, ROC AUC, PR AUC)
reuma-predict kfold -i export.csv --targets exist --out results/exist --n-jobs 6 \
    [--split exist=KfoldIDlistfor_existingdia.csv]           # optional fixed split
reuma-predict kfold -i export.csv --targets new --out results/new --n-jobs 6 \
    --split new_FMG=fm_ids.csv --split new_IRD=ird_ids.csv --split new_OA=oa_ids.csv

# Train your own models (several --input files are combined; duplicates kept once)
reuma-predict train -i export.csv -i external.csv --targets all -m my_models
```

| Option | Meaning |
|---|---|
| `--targets` | any of `exist_FMG exist_IRD exist_OA new_FMG new_IRD new_OA`, or `exist` / `new` / `all` |
| `--calibration prefit\|cv` | `prefit` (default) calibrates on the training data, as in the original analysis; `cv` uses internal 5-fold calibration |
| `--mask-existing` (`predict`) | leave `new_X` empty when the input has `T0_T0b_X = 1` |
| `--repeats`, `--folds`, `--seed` | used by `kfold` when no `--split` is given (default 5 × 3, seed 42) |

`python -m reuma_prediction …` does the same as `reuma-predict …`.

The step-by-step tutorial is [notebooks/tutorial.ipynb](notebooks/tutorial.ipynb). It runs
on synthetic data.

## Shipped models (`models/`)

Each model is trained on all of the latest labelled data. Each `models/<target>.json`
records the training size, prevalence and library versions.

| Model | Training data | n | positives |
|---|---|---|---|
| `exist_FMG` / `exist_IRD` / `exist_OA` | existing-diagnosis cohort (12,700) + external set (1,953) | 14,653 | 1,942 / 2,109 / 5,094 |
| `new_FMG` | new-diagnosis cohort (12,411) + external set (2,034), without existing FM | 12,541 | 504 |
| `new_IRD` | same, without existing IRD | 12,383 | 853 |
| `new_OA` | same, without existing OA | 9,420 | 1,156 |

**k-fold performance.** Same pipeline, 5 repeats × 3 folds with fixed split files, on the
cohorts without the external sets. Values are mean ± sd over the 15 test folds:

| Model | n | Prevalence | ROC AUC | PR AUC |
|---|---|---|---|---|
| `exist_FMG` | 12,700 | 0.138 | 0.852 ± 0.008 | 0.516 ± 0.018 |
| `exist_IRD` | 12,700 | 0.147 | 0.718 ± 0.006 | 0.310 ± 0.014 |
| `exist_OA` | 12,700 | 0.355 | 0.798 ± 0.006 | 0.680 ± 0.012 |
| `new_FMG` | 10,694 | 0.040 | 0.807 ± 0.015 | 0.162 ± 0.013 |
| `new_IRD` | 10,581 | 0.069 | 0.749 ± 0.012 | 0.283 ± 0.035 |
| `new_OA` | 7,982 | 0.124 | 0.668 ± 0.008 | 0.215 ± 0.013 |

PR AUC should be compared with the prevalence, which is what a random model scores.

The models are derived from patient data, although they contain no patient records:
no answers, no IDs, and the undersampling row indices are removed on save. Check your data
governance rules before sharing them outside the project.

## Data protection

**No patient data belongs in this repository.** `.gitignore` blocks every `*.csv`, `*.xlsx`,
`*.parquet` and `*.zip`, plus the `data/` and `results/` folders. The only exceptions are the
codebook in `src/reuma_prediction/resources/`, the documentation tables in `docs/`, and the
synthetic files in `examples/`. Keep real exports and outputs outside the repository, or in
`data/` / `results/`.

## Layout

```
src/reuma_prediction/
  preprocessing.py   questionnaire -> features (same encoding as the original analysis)
  model.py           targets, EasyEnsemble + calibration, k-fold, train, predict
  validate.py        input checks
  cli.py             reuma-predict command
  resources/         codebook_t0_fields.csv, correlated_columns_dropped.txt
models/              the six trained models + metadata
docs/                INPUT_FORMAT.md, input_variables.csv
examples/            make_synthetic_data.py + synthetic files
notebooks/           tutorial.ipynb
tests/               pytest, synthetic data only
```

## Provenance

The code is ported from the `digital-twin` project (`scripts/preprocessing_pipeline.py`,
`TrainPipeline`). On the same data and splits it reproduces the earlier out-of-fold
probabilities exactly (max abs difference 0.0). There is one deliberate change: the sex
variable is one-hot encoded against a fixed reference code (1) instead of `drop_first`. This
gives the same features on the training data, but stays correct for input files that contain
only one sex.

Run the tests with `pytest`.
