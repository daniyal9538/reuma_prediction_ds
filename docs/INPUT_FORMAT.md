# Input file format

The pipeline reads one file with **one row per patient**: the answers to the T0
questionnaire ("Heb ik reuma?", Castor), exported as a table. Check a file with:

```bash
reuma-predict validate-input my_file.csv                    # for prediction
reuma-predict validate-input my_file.csv --targets all      # for training / k-fold (also checks labels)
```

`examples/synthetic_questionnaire.csv` is a complete example in this format. Its values
are random and come from no patient.

## File

| Property | Requirement |
|---|---|
| Type | Plain text (CSV), UTF-8 |
| Separator | `;` (semicolon). Use `--sep` for anything else |
| Header | First row contains the column names |
| Rows | One per patient |
| Decimal mark | `.` |
| Missing values | Empty cell |
| Extra columns | Allowed and ignored |

## Columns

### 1. Patient ID (required)

| Column | Content |
|---|---|
| `Castor.Record.ID` | Unique ID per row. It's copied to the output as `Castor.ID` |

### 2. Questionnaire answers (required: all 370)

Use one column for each variable in the codebook
[`src/reuma_prediction/resources/codebook_t0_fields.csv`](../src/reuma_prediction/resources/codebook_t0_fields.csv).
The column name must be exactly the Castor **`Variable name`**, including the option text and
the bracketed field ID, e.g. `EersteVraag#(Zeurende) Pijn [OgeZnz]`.
This is what the Castor export produces.

[`docs/input_variables.csv`](input_variables.csv) lists every variable with its type, the
allowed codes and the English question text. The table below summarises the types.

| Type | # | Example column | Allowed values | Empty cell means |
|---|---|---|---|---|
| `multi` (checkbox option) | 342 | `EersteVraag#Zwelling [O1XRfS]` | `0` / `1` | not ticked (0) |
| `yn` (yes / no / don't know) | 14 | `Pijn_Bil` | `1`, `2`, `3` (Castor option codes) | question not shown (own category) |
| `binary` | 1 | `Geslacht` (biological sex) | `1`, `2` | must not be empty |
| `scale` (ordinal) | 13 | `PijnHoeveel` | integer between the codebook `min` and `max` | question not shown (0) |

Special cases:

* **`Leeft`, `Lengte`, `Gewicht`** (age, height, weight) are **category codes** from the
  questionnaire (1–8, 1–12 and 1–12). They are *not* years, cm or kg.
* **`Alcohol`** has codes 1–6. Code 5 is treated as missing and code 6 as "don't know".
* **`RokenHoeveel`** (cigarettes per day, 1–3) is empty for non-smokers.
* **Required answers:** a row is **dropped and not scored** if any of `Leeft`,
  `Geslacht`, `Lengte` or `Gewicht` is empty.
* **`Diagnose1#…` / `Diagnose2#…`** (24 variables) must be present for the file to pass
  validation, but they are **never used as features**. The models do not see a
  self-reported diagnosis.

### 3. Labels (only for `kfold` and `train`)

Prediction needs no labels. For training and evaluation, add 0/1 columns:

| Model (output column) | Label column | Population |
|---|---|---|
| `exist_FMG` | `T0_T0b_FM` | all rows |
| `exist_IRD` | `T0_T0b_IRD` | all rows |
| `exist_OA` | `T0_T0b_OA` | all rows |
| `new_FMG` | `new_FM` | rows with `T0_T0b_FM` ≠ 1 |
| `new_IRD` | `new_IRD` | rows with `T0_T0b_IRD` ≠ 1 |
| `new_OA` | `new_OA` | rows with `T0_T0b_OA` ≠ 1 |

* **Existing diagnosis** (`T0_T0b_*`): the patient already has the diagnosis at baseline
  (T0/T0b).
* **New diagnosis** (`new_*`): the diagnosis is made during follow-up (T1–T3). These
  models are trained only on patients without that diagnosis at baseline.
* Rows with an empty label are left out of that model.

## Optional: k-fold split file

`reuma-predict kfold --split [TARGET=]ids.csv` takes a `;`-separated file. Each column is a
list of patient IDs (`Castor.Record.ID`) and is named `Train_<repeat>_<fold>` or
`Test_<repeat>_<fold>`. Text between the prefix and the numbers is allowed, e.g.
`Test_exist_dia_1_2`. Columns may have different lengths. Without `--split`, the pipeline
uses repeated stratified k-fold (default 5 × 3).

## Output

`predict` writes a `;`-separated file with one row per scored patient:

```
Castor.ID;new_FMG;exist_FMG;new_IRD;exist_IRD;new_OA;exist_OA
```

Each value is a calibrated probability between 0 and 1. With `--mask-existing`, `new_X` is
left empty for patients whose input has `T0_T0b_X = 1`.

`kfold` writes the same wide file (`kfold_probabilities.csv`, the mean over repeats) plus:
`kfold_probabilities_long.csv`, `kfold_metrics_per_fold.csv` (ROC AUC, PR AUC),
`kfold_metrics_summary.csv` and `run_info.json`.
