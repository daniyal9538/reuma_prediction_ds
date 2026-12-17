"""Check an input file against the expected format (see docs/INPUT_FORMAT.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import TARGETS
from .preprocessing import ID_COL, REQUIRED_COLS, Encoder

ALLOWED = {"multi": {0, 1}, "yn": {1, 2, 3}, "binary": {1, 2}}
# Codes outside the codebook range that the encoder handles explicitly.
SCALE_RANGE_OVERRIDES = {"Alcohol": (1, 6)}  # 5 -> missing, 6 -> "don't know"


def validate(df: pd.DataFrame, targets: list[str] | None = None, encoder: Encoder | None = None) -> dict:
    """Return {"errors": [...], "warnings": [...], "info": [...]}. ``targets``: also check label columns."""
    enc = encoder or Encoder.default()
    cb = enc.codebook
    errors, warns, info = [], [], []

    info.append(f"{len(df)} rows, {df.shape[1]} columns")
    if df.shape[1] == 1:
        errors.append("Only one column found: is the file semicolon (;) separated? Use --sep otherwise.")
    if ID_COL not in df.columns:
        errors.append(f"Missing patient id column {ID_COL!r}")
    elif df[ID_COL].duplicated().any():
        errors.append(f"{df[ID_COL].duplicated().sum()} duplicated values in {ID_COL!r}")

    missing = [v for v in enc.all_vars if v not in df.columns]
    if missing:
        errors.append(f"{len(missing)} of {len(enc.all_vars)} codebook variables missing, e.g. {missing[:5]}")
    present = [v for v in enc.all_vars if v in df.columns]

    for r in REQUIRED_COLS:
        if r in df.columns and df[r].isna().any():
            warns.append(f"{df[r].isna().sum()} rows have no {r!r}; these rows are dropped (not scored)")

    for _, row in cb[cb["Variable name"].isin(present)].iterrows():
        v, qt = row["Variable name"], row["ques_type"]
        col = pd.to_numeric(df[v], errors="coerce")
        non_numeric = df[v].notna() & col.isna()
        if non_numeric.any():
            errors.append(f"{v!r}: {non_numeric.sum()} non-numeric values, e.g. {df.loc[non_numeric, v].iloc[0]!r}")
        vals = set(col.dropna().unique())
        if qt in ALLOWED:
            bad = vals - ALLOWED[qt]
            if bad:
                errors.append(f"{v!r} ({qt}): unexpected codes {sorted(bad)[:5]}; allowed {sorted(ALLOWED[qt])}")
        elif qt == "scale":
            lo, hi = SCALE_RANGE_OVERRIDES.get(v, (row["min"], row["max"]))
            if not np.isnan(lo) and vals and (min(vals) < lo or max(vals) > hi):
                errors.append(f"{v!r} (scale): values outside [{lo:g}, {hi:g}]: min={min(vals):g}, max={max(vals):g}")

    multi_present = [v for v in enc.vars_of("multi") if v in df.columns]
    if multi_present:
        frac_na = df[multi_present].isna().mean().mean()
        if frac_na > 0.5:
            warns.append(f"{frac_na:.0%} of multiple-choice cells are empty; empty is read as 'not ticked' (0)")

    for name in targets or []:
        t = TARGETS[name]
        for c in [t.label] + ([t.exclude_if] if t.exclude_if else []):
            if c not in df.columns:
                errors.append(f"Label column {c!r} (needed for {name}) missing")
            else:
                bad = set(pd.to_numeric(df[c], errors="coerce").dropna().unique()) - {0, 1}
                if bad:
                    errors.append(f"Label column {c!r} must be 0/1, found {sorted(bad)[:5]}")

    diag_cols = [c for c in df.columns if "diagnose" in c.lower()]
    if diag_cols:
        info.append(f"{len(diag_cols)} 'Diagnose*' columns present: they are never used as features")
    return {"errors": errors, "warnings": warns, "info": info}
