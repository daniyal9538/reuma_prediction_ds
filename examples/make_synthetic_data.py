"""Generate a synthetic questionnaire file in the expected input format.

No patient data is used: every value is drawn at random from the code ranges in the
codebook. Labels are generated from a few random answers, so the models have something
to learn, but the numbers mean nothing clinically.

    python examples/make_synthetic_data.py --n 600 --out examples/synthetic_questionnaire.csv
"""

from __future__ import annotations

import argparse
import uuid

import numpy as np
import pandas as pd

from reuma_prediction.preprocessing import ID_COL, load_codebook


def make(n: int = 600, seed: int = 0, with_labels: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cb = load_codebook()
    cols = {ID_COL: [str(uuid.UUID(int=int(rng.integers(0, 2**63)) << 64 | int(rng.integers(0, 2**63)))) for _ in range(n)]}
    for _, r in cb.iterrows():
        v, qt = r["Variable name"], r["ques_type"]
        if qt == "multi":
            cols[v] = rng.binomial(1, rng.uniform(0.02, 0.4), n).astype(float)
        elif qt == "yn":
            x = rng.integers(1, 4, n).astype(float)
            x[rng.random(n) < 0.2] = np.nan  # question not shown
            cols[v] = x
        elif qt == "binary":
            cols[v] = rng.choice([1, 2], n, p=[0.8, 0.2])
        elif qt == "scale":
            lo, hi = (1, 6) if v == "Alcohol" else (int(r["min"]), int(r["max"]))
            x = rng.integers(lo, hi + 1, n).astype(float)
            if v == "RokenHoeveel":  # only asked to smokers
                x[rng.random(n) < 0.85] = np.nan
            cols[v] = x
    df = pd.DataFrame(cols)
    if not with_labels:
        return df

    multi = cb.loc[cb.ques_type == "multi", "Variable name"].tolist()
    multi = [m for m in multi if "diagnose" not in m.lower()]

    def signal(k: int) -> np.ndarray:
        feats = rng.choice(multi, k, replace=False)
        return df[feats].values @ rng.normal(1.5, 0.5, k)

    for d, base in [("FM", -3.0), ("IRD", -3.0), ("OA", -1.5)]:
        exist = rng.random(n) < 1 / (1 + np.exp(-(base + signal(8))))
        new = (~exist) & (rng.random(n) < 1 / (1 + np.exp(-(base - 1 + signal(8)))))
        df[f"T0_T0b_{d}"] = exist.astype(int)
        df[f"new_{d}"] = new.astype(int)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-labels", action="store_true", help="omit the label columns (prediction-only file)")
    p.add_argument("--out", default="examples/synthetic_questionnaire.csv")
    a = p.parse_args()
    make(a.n, a.seed, not a.no_labels).to_csv(a.out, sep=";", index=False)
    print(f"wrote {a.out}")
