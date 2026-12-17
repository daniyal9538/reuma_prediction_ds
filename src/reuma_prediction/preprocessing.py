"""Encoding of the T0 questionnaire into model features.

This is a dependency-light port of ``NaivePipeline`` / ``ModelPipeline.all_pipe`` from the
digital-twin project. The encoding is deliberately identical so results reproduce:

* rows missing any of the required columns are dropped,
* multi-choice options (0/1) are used as-is,
* yes/no questions (codes 1/2/3) are one-hot encoded with an extra "missing" column,
* ``RokenHoeveel`` is reversed (1 <-> 3), ``Alcohol`` code 5 -> missing, code 6 -> separate flag,
* the binary question (``Geslacht``) is one-hot encoded (drop-first),
* scale questions are used as numbers,
* remaining missing values -> 0,
* columns are renamed to codebook ``question_id``,
* every ``Diagnose*`` question and 15 near-duplicate questions (|r| > 0.9) are removed.

The trained feature list is stored with each model and every new input is aligned to it,
so a file with a different set of observed answers still gets the same columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

ID_COL = "Castor.Record.ID"
REQUIRED_COLS = ["Gewicht", "Lengte", "Geslacht", "Leeft"]
# Columns that hold a diagnosis must never be used as features.
DIAGNOSIS_KEYWORD = "diagnose"


def _resource(name: str) -> Path:
    return Path(str(resources.files("reuma_prediction") / "resources" / name))


def load_codebook(path: str | Path | None = None) -> pd.DataFrame:
    """The Castor codebook of the T0 questionnaire (one row per variable)."""
    path = path or _resource("codebook_t0_fields.csv")
    return pd.read_csv(path, sep=";", dtype={"question_id": str, "parent_id": str})


def load_correlated_columns(path: str | Path | None = None) -> list[str]:
    """Questions dropped because they correlate |r| > 0.9 with another question."""
    path = path or _resource("correlated_columns_dropped.txt")
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def read_input(path: str | Path, sep: str = ";") -> pd.DataFrame:
    """Read a questionnaire export. Values that are empty strings are treated as missing."""
    return pd.read_csv(path, sep=sep, low_memory=False)


@dataclass
class Encoder:
    codebook: pd.DataFrame
    correlated_columns: list[str]

    @classmethod
    def default(cls) -> "Encoder":
        return cls(load_codebook(), load_correlated_columns())

    # -- codebook views -------------------------------------------------------------
    def vars_of(self, qtype: str) -> list[str]:
        return self.codebook.loc[self.codebook.ques_type == qtype, "Variable name"].tolist()

    @property
    def all_vars(self) -> list[str]:
        return self.codebook["Variable name"].tolist()

    @property
    def name_to_qid(self) -> dict[str, str]:
        return dict(zip(self.codebook["Variable name"], self.codebook.question_id))

    @property
    def excluded_features(self) -> list[str]:
        """Encoded (question_id) names that are never used as features."""
        m = self.name_to_qid
        diag = [v for v in self.all_vars if DIAGNOSIS_KEYWORD in v.lower()]
        return [m.get(v, v) for v in diag + self.correlated_columns]

    # -- encoding -------------------------------------------------------------------
    def filter_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.dropna(subset=REQUIRED_COLS)

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode rows (index is preserved). Rows missing a required column are dropped."""
        missing = [v for v in self.all_vars if v not in df.columns]
        if missing:
            raise ValueError(
                f"{len(missing)} codebook variables missing from input, e.g. {missing[:5]}. "
                "Run `reuma-predict validate-input` for a full report."
            )
        df = self.filter_rows(df)
        # Cast answers to float so one-hot column names do not depend on int/float parsing.
        answers = df[self.all_vars].apply(pd.to_numeric, errors="coerce").astype(float)

        yn = self.vars_of("yn")
        binary = self.vars_of("binary")
        scale = self.vars_of("scale")
        multi = self.vars_of("multi")

        yn_data = pd.get_dummies(answers[yn], columns=yn, dummy_na=True, dtype=float)
        smoke = answers["RokenHoeveel"].apply(lambda x: 3 if x == 1 else (1 if x == 3 else x))
        alcohol = answers["Alcohol"].apply(lambda x: np.nan if x == 5 else x)
        alcohol_idk = alcohol.apply(lambda x: 1 if x == 6 else 0)
        alcohol = alcohol.apply(lambda x: np.nan if x == 6 else x)
        # Original code used drop_first=True, which drops whichever category sorts first *in
        # the data at hand*. Drop the reference code (1) explicitly instead, so a file that
        # only contains one sex is still encoded correctly.
        binary_data = pd.get_dummies(
            answers[binary].astype(object).where(answers[binary].notna(), "na"), columns=binary, dtype=float
        )
        binary_data = binary_data.drop(columns=[f"{v}_1.0" for v in binary], errors="ignore")
        data = pd.concat(
            [answers[multi], yn_data, alcohol, alcohol_idk, smoke, binary_data, answers[scale]], axis=1
        )
        data = data.fillna(0.0)
        # NB: as in the original pipeline, the alcohol "don't know" flag and the raw scale
        # copies of Alcohol/RokenHoeveel share a column name and are removed here; only the
        # first (transformed) column survives. Kept as-is so results reproduce.
        data = data.loc[:, ~data.columns.duplicated()]
        data = data.rename(columns=self.name_to_qid)
        data.columns = [str(c) for c in data.columns]
        return data.drop(columns=[c for c in self.excluded_features if c in data.columns])


def align(features: pd.DataFrame, feature_names: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Reorder to the trained feature list. Returns (aligned, added_as_zero, ignored)."""
    added = [c for c in feature_names if c not in features.columns]
    ignored = [c for c in features.columns if c not in feature_names]
    return features.reindex(columns=feature_names, fill_value=0.0), added, ignored
