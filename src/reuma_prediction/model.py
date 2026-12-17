"""Targets, model, k-fold evaluation, training and prediction."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.ensemble import EasyEnsembleClassifier
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .preprocessing import ID_COL, Encoder, align

MODEL_PARAMS = {"random_state": 42, "sampling_strategy": "majority", "n_estimators": 26}
CALIBRATION_CV_FOLDS = 5


@dataclass(frozen=True)
class Target:
    name: str  # output column, e.g. "new_FMG"
    label: str  # label column in the input file
    exclude_if: str | None = None  # population: rows where this column == 1 are excluded
    description: str = ""


TARGETS: dict[str, Target] = {
    t.name: t
    for t in [
        Target("new_FMG", "new_FM", "T0_T0b_FM", "new fibromyalgia diagnosis (T1-T3)"),
        Target("exist_FMG", "T0_T0b_FM", None, "existing fibromyalgia diagnosis (T0/T0b)"),
        Target("new_IRD", "new_IRD", "T0_T0b_IRD", "new inflammatory rheumatic disease diagnosis (T1-T3)"),
        Target("exist_IRD", "T0_T0b_IRD", None, "existing inflammatory rheumatic disease (T0/T0b)"),
        Target("new_OA", "new_OA", "T0_T0b_OA", "new osteoarthritis diagnosis (T1-T3)"),
        Target("exist_OA", "T0_T0b_OA", None, "existing osteoarthritis diagnosis (T0/T0b)"),
    ]
}
TARGET_GROUPS = {
    "all": list(TARGETS),
    "exist": [t for t in TARGETS if t.startswith("exist_")],
    "new": [t for t in TARGETS if t.startswith("new_")],
}


def resolve_targets(spec: list[str]) -> list[str]:
    out: list[str] = []
    for s in spec:
        names = TARGET_GROUPS.get(s, [s])
        for n in names:
            if n not in TARGETS:
                raise ValueError(f"Unknown target {n!r}. Choose from {list(TARGETS)} or {list(TARGET_GROUPS)}")
            if n not in out:
                out.append(n)
    return out


def population(df: pd.DataFrame, target: Target) -> pd.DataFrame:
    """Rows that belong to the modelling population of a target (label known, not excluded)."""
    if target.label not in df.columns:
        raise ValueError(f"Label column {target.label!r} for {target.name} not in input")
    pop = df[df[target.label].notna()]
    if target.exclude_if is not None:
        if target.exclude_if not in df.columns:
            raise ValueError(f"Column {target.exclude_if!r} needed to select the {target.name} population")
        pop = pop[pop[target.exclude_if] != 1]
    return pop


# -- model -----------------------------------------------------------------------------
def fit_model(x: pd.DataFrame, y: np.ndarray, calibration: str = "prefit"):
    """EasyEnsemble + sigmoid calibration.

    prefit (default, as in the original analysis): calibrate on the same data the
    ensemble was fit on. cv: CalibratedClassifierCV with internal 5-fold CV.
    """
    if calibration == "prefit":
        clf = EasyEnsembleClassifier(**MODEL_PARAMS).fit(x, y)
        try:
            from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6

            return CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(x, y)
        except ImportError:
            return CalibratedClassifierCV(clf, method="sigmoid", cv="prefit").fit(x, y)
    if calibration == "cv":
        return CalibratedClassifierCV(
            EasyEnsembleClassifier(**MODEL_PARAMS), method="sigmoid", cv=CALIBRATION_CV_FOLDS
        ).fit(x, y)
    raise ValueError("calibration must be 'prefit' or 'cv'")


@dataclass
class TrainedModel:
    target: str
    feature_names: list[str]
    model: object
    metadata: dict = field(default_factory=dict)

    def predict(self, features: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
        x, added, ignored = align(features, self.feature_names)
        return self.model.predict_proba(x)[:, 1], added, ignored

    def strip_training_traces(self) -> None:
        """Remove ``sample_indices_`` (row numbers of the training patients picked by each
        undersampler). They are not needed for prediction and should not be shared."""
        for cal in getattr(self.model, "calibrated_classifiers_", []):
            ens = getattr(cal.estimator, "estimator", cal.estimator)  # unwrap FrozenEstimator
            for pipe in getattr(ens, "estimators_", []):
                for step in getattr(pipe, "named_steps", {}).values():
                    if hasattr(step, "sample_indices_"):
                        del step.sample_indices_

    def save(self, folder: str | Path) -> Path:
        self.strip_training_traces()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.target}.joblib"
        joblib.dump(self, path, compress=3)
        (folder / f"{self.target}.json").write_text(json.dumps(self.metadata, indent=2))
        return path

    @staticmethod
    def load(path: str | Path) -> "TrainedModel":
        return joblib.load(path)


def _versions() -> dict:
    import imblearn
    import sklearn

    from . import __version__

    return {"reuma_prediction": __version__, "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imblearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}


def train(df: pd.DataFrame, targets: list[str], calibration: str = "prefit",
          encoder: Encoder | None = None, source: str = "") -> list[TrainedModel]:
    encoder = encoder or Encoder.default()
    models = []
    for name in targets:
        t = TARGETS[name]
        pop = population(df, t)
        x = encoder.encode(pop)
        y = pop.loc[x.index, t.label].astype(int).values
        model = fit_model(x, y, calibration)
        meta = {
            "target": name, "label_column": t.label, "excluded_if": t.exclude_if, "description": t.description,
            "n_train": int(len(y)), "n_positive": int(y.sum()), "prevalence": float(y.mean()),
            "n_features": int(x.shape[1]), "model_params": MODEL_PARAMS, "calibration": calibration,
            "trained_on": date.today().isoformat(), "training_data": source, "versions": _versions(),
        }
        models.append(TrainedModel(name, list(x.columns), model, meta))
    return models


def load_models(folder: str | Path, targets: list[str] | None = None) -> list[TrainedModel]:
    folder = Path(folder)
    names = targets or [t for t in TARGETS if (folder / f"{t}.joblib").exists()]
    if not names:
        raise FileNotFoundError(f"No <target>.joblib model files in {folder}")
    return [TrainedModel.load(folder / f"{n}.joblib") for n in names]


def predict(df: pd.DataFrame, models: list[TrainedModel], encoder: Encoder | None = None,
            mask_existing: bool = False) -> tuple[pd.DataFrame, dict]:
    """Wide table: one row per patient, one probability column per model."""
    encoder = encoder or Encoder.default()
    x = encoder.encode(df)
    out = pd.DataFrame({"Castor.ID": df.loc[x.index, ID_COL].values}, index=x.index)
    report = {"n_input": len(df), "n_scored": len(x), "n_dropped_missing_required": len(df) - len(x)}
    for m in models:
        p, added, ignored = m.predict(x)
        out[m.target] = p
        t = TARGETS[m.target]
        if mask_existing and t.exclude_if and t.exclude_if in df.columns:
            out.loc[df.loc[x.index, t.exclude_if].eq(1).values, m.target] = np.nan
        report[m.target] = {"features_missing_set_to_0": len(added), "unexpected_features_ignored": len(ignored)}
    order = ["Castor.ID"] + [t for t in TARGETS if t in out.columns]
    return out[order].reset_index(drop=True), report


# -- k-fold ----------------------------------------------------------------------------
_SPLIT_RE = re.compile(r"^(Train|Test)_(?:.+_)?(\d+)_(\d+)$")


def read_split_file(path: str | Path, sep: str = ";") -> dict[tuple[int, int], tuple[set, set]]:
    """Read a k-fold ID list with columns Train_<r>_<f> / Test_<r>_<f> (any infix allowed,
    e.g. Test_exist_dia_1_2). Returns {(repeat, fold): (train_ids, test_ids)}."""
    df = pd.read_csv(path, sep=sep)
    folds: dict[tuple[int, int], dict] = {}
    for c in df.columns:
        m = _SPLIT_RE.match(c)
        if not m:
            raise ValueError(f"Unrecognised split column {c!r}; expected Train_<repeat>_<fold> / Test_<repeat>_<fold>")
        folds.setdefault((int(m[2]), int(m[3])), {})[m[1]] = set(df[c].dropna())
    out = {}
    for k, v in sorted(folds.items()):
        if set(v) != {"Train", "Test"}:
            raise ValueError(f"Repeat/fold {k} needs both a Train and a Test column")
        if v["Train"] & v["Test"]:
            raise ValueError(f"Repeat/fold {k}: train and test overlap")
        out[k] = (v["Train"], v["Test"])
    return out


def _fold_job(x, y, train_idx, test_idx, calibration):
    model = fit_model(x.iloc[train_idx], y[train_idx], calibration)
    return model.predict_proba(x.iloc[test_idx])[:, 1]


def kfold(df: pd.DataFrame, targets: list[str], split_files: dict[str, str] | None = None,
          n_repeats: int = 5, n_folds: int = 3, seed: int = 42, calibration: str = "prefit",
          n_jobs: int = 1, encoder: Encoder | None = None, log=print):
    """Out-of-fold probabilities. Returns (long, wide, metrics, notes)."""
    encoder = encoder or Encoder.default()
    split_files = split_files or {}
    long_frames, metric_rows, notes = [], [], {}
    for name in targets:
        t = TARGETS[name]
        pop = population(df, t)
        split_path = split_files.get(name) or split_files.get("*")
        if split_path:
            splits = read_split_file(split_path)
            split_ids = set().union(*(a | b for a, b in splits.values()))
            in_data = set(pop[ID_COL])
            notes[name] = {"split_file": str(split_path), "ids_in_split": len(split_ids),
                           "ids_in_split_not_in_population": len(split_ids - in_data),
                           "population_not_in_split_skipped": len(in_data - split_ids)}
            pop = pop[pop[ID_COL].isin(split_ids)]
        x = encoder.encode(pop).reset_index(drop=True)
        pop = pop.loc[encoder.filter_rows(pop).index].reset_index(drop=True)
        y = pop[t.label].astype(int).values
        ids = pop[ID_COL].values
        if split_path:
            jobs = [(r, f, np.flatnonzero(np.isin(ids, list(tr))), np.flatnonzero(np.isin(ids, list(te))))
                    for (r, f), (tr, te) in splits.items()]
        else:
            rskf = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
            jobs = [(i // n_folds + 1, i % n_folds + 1, tr, te) for i, (tr, te) in enumerate(rskf.split(x, y))]
        log(f"{name}: n={len(y)}, positives={y.sum()}, features={x.shape[1]}, folds={len(jobs)}")
        probs = Parallel(n_jobs=n_jobs)(delayed(_fold_job)(x, y, tr, te, calibration) for _, _, tr, te in jobs)
        for (r, f, _, te), p in zip(jobs, probs):
            long_frames.append(pd.DataFrame({"Castor.ID": ids[te], "target": name, "repeat": r, "fold": f,
                                             "probability": p, "label": y[te]}))
            metric_rows.append({"target": name, "repeat": r, "fold": f, "n_test": len(te),
                                "prevalence": y[te].mean(), "roc_auc": roc_auc_score(y[te], p),
                                "pr_auc": average_precision_score(y[te], p)})
    long = pd.concat(long_frames, ignore_index=True)
    wide = (long.groupby(["Castor.ID", "target"]).probability.mean().unstack("target")
            .reindex(columns=[t for t in TARGETS if t in targets]).reset_index())
    wide.columns.name = None
    metrics = pd.DataFrame(metric_rows)
    return long, wide, metrics, notes


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return metrics.groupby("target", sort=False).agg(
            prevalence=("prevalence", "mean"),
            roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
            n_folds=("roc_auc", "size"),
        ).round(3)
