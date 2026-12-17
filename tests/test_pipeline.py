"""Tests run on synthetic data only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from make_synthetic_data import make  # noqa: E402

from reuma_prediction.cli import main  # noqa: E402
from reuma_prediction.model import TARGETS, kfold, load_models, predict, read_split_file, train  # noqa: E402
from reuma_prediction.preprocessing import ID_COL, Encoder  # noqa: E402
from reuma_prediction.validate import validate  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return make(n=240, seed=3)


@pytest.fixture(scope="module")
def enc():
    return Encoder.default()


def test_encoding_has_no_diagnosis_or_label_features(data, enc):
    x = enc.encode(data)
    assert x.shape == (240, 373)
    assert not set(enc.excluded_features) & set(x.columns)
    assert not [c for c in x.columns if c.startswith(("T0_T0b", "new_"))]
    assert x.isna().sum().sum() == 0


def test_rows_missing_required_are_dropped(data, enc):
    d = data.copy()
    d.loc[:4, "Leeft"] = np.nan
    assert len(enc.encode(d)) == len(d) - 5


def test_single_sex_file_is_encoded_correctly(data, enc):
    both = enc.encode(data)
    only_men = data[data.Geslacht == 2]
    x = enc.encode(only_men)
    assert (x["Geslacht_2.0"] == 1).all()
    # aligned to the full feature list, every column is still there
    assert set(both.columns) >= set(x.columns)


def test_int_and_float_input_give_same_columns(data, enc):
    as_int = data.copy()
    as_int["Pijn_Bil"] = as_int["Pijn_Bil"].fillna(1).astype(int)
    as_float = as_int.copy()
    as_float["Pijn_Bil"] = as_float["Pijn_Bil"].astype(float)
    assert list(enc.encode(as_int).columns) == list(enc.encode(as_float).columns)


def test_validate_flags_bad_input(data):
    assert validate(data, list(TARGETS))["errors"] == []
    bad = data.drop(columns=["Leeft"]).copy()
    bad["Pijn_Bil"] = 7
    bad = pd.concat([bad, bad.iloc[:1]])
    errs = " ".join(validate(bad)["errors"])
    assert "missing" in errs and "unexpected codes" in errs and "duplicated" in errs


def test_split_file_parsing(tmp_path, data):
    ids = data[ID_COL].tolist()
    cols = {}
    for r in (1, 2):
        for f in (1, 2):
            test = ids[f - 1 :: 2]
            cols[f"Train_x_{r}_{f}"] = pd.Series([i for i in ids if i not in test])
            cols[f"Test_x_{r}_{f}"] = pd.Series(test)
    p = tmp_path / "split.csv"
    pd.DataFrame(cols).to_csv(p, sep=";", index=False)
    s = read_split_file(p)
    assert sorted(s) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    long, wide, metrics, notes = kfold(data, ["exist_OA"], {"*": str(p)}, log=lambda *_: None)
    assert len(long) == 2 * len(data) and len(metrics) == 4


def test_kfold_train_predict_roundtrip(tmp_path, data):
    long, wide, metrics, _ = kfold(data, ["exist_OA", "new_OA"], n_repeats=1, n_folds=3, log=lambda *_: None)
    assert (long.groupby(["target", "Castor.ID"]).size() == 1).all()
    assert wide.columns.tolist() == ["Castor.ID", "new_OA", "exist_OA"]
    # new_OA population excludes existing OA
    assert wide.loc[wide["Castor.ID"].isin(data.loc[data.T0_T0b_OA == 1, ID_COL]), "new_OA"].isna().all()

    for m in train(data, ["exist_OA", "new_OA"]):
        m.save(tmp_path)
    models = load_models(tmp_path)
    out, report = predict(data.drop(columns=[c for c in data if c.startswith(("T0_T0b", "new_"))]), models)
    assert out.shape == (len(data), 3) and out.iloc[:, 1:].stack().between(0, 1).all()
    assert report["exist_OA"]["features_missing_set_to_0"] == 0


def test_shipped_models_load_and_predict(data):
    models = load_models(ROOT / "models")
    assert {m.target for m in models} == set(TARGETS)
    out, report = predict(data, models)
    assert out.columns.tolist() == ["Castor.ID"] + list(TARGETS)
    assert all(report[t]["unexpected_features_ignored"] == 0 for t in TARGETS)


def test_cli_validate(tmp_path, data):
    p = tmp_path / "d.csv"
    data.to_csv(p, sep=";", index=False)
    assert main(["validate-input", str(p), "--targets", "all"]) == 0
