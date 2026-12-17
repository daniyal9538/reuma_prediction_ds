"""reuma-predict: command line interface.

  reuma-predict validate-input DATA.csv [--targets exist new]
  reuma-predict kfold   --input DATA.csv --targets exist --out results/ [--split exist=ids.csv]
  reuma-predict train   --input DATA.csv [--input MORE.csv] --targets all --models-dir models/
  reuma-predict predict --input NEW.csv --models-dir models/ --out probabilities.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

from . import __version__
from .model import TARGET_GROUPS, TARGETS, kfold, load_models, predict, resolve_targets, summarise, train
from .preprocessing import ID_COL, read_input
from .validate import validate

TARGET_HELP = f"targets: any of {list(TARGETS)} or groups {list(TARGET_GROUPS)}"


def _read_inputs(paths: list[str], sep: str) -> pd.DataFrame:
    frames = [read_input(p, sep) for p in paths]
    if len(frames) == 1:
        return frames[0]
    common = set.intersection(*(set(f.columns) for f in frames))
    cols = [c for c in frames[0].columns if c in common]
    df = pd.concat([f[cols] for f in frames], ignore_index=True)
    dups = df[ID_COL].duplicated(keep="first")
    if dups.any():
        print(f"note: {dups.sum()} patients occur in more than one input file; keeping the first occurrence")
        df = df[~dups].reset_index(drop=True)
    return df


def _print_report(rep: dict) -> int:
    for k in ("info", "warnings", "errors"):
        for msg in rep[k]:
            print(f"[{k[:-1] if k != 'info' else 'info'}] {msg}")
    print("OK" if not rep["errors"] else f"{len(rep['errors'])} error(s)")
    return 1 if rep["errors"] else 0


def _check(df: pd.DataFrame, targets: list[str] | None) -> None:
    rep = validate(df, targets)
    if rep["errors"]:
        _print_report(rep)
        sys.exit("Input file is not valid; fix the errors above (see docs/INPUT_FORMAT.md).")
    for w in rep["warnings"]:
        print(f"[warning] {w}")


def cmd_validate(a) -> int:
    df = _read_inputs(a.input, a.sep)
    return _print_report(validate(df, resolve_targets(a.targets) if a.targets else None))


def _parse_splits(items: list[str] | None) -> dict[str, str]:
    out = {}
    for s in items or []:
        name, _, path = s.rpartition("=")
        for t in resolve_targets([name]) if name else ["*"]:
            out[t] = path
    return out


def cmd_kfold(a) -> int:
    targets = resolve_targets(a.targets)
    df = _read_inputs(a.input, a.sep)
    _check(df, targets)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    long, wide, metrics, notes = kfold(df, targets, _parse_splits(a.split), a.repeats, a.folds, a.seed,
                                       a.calibration, a.n_jobs)
    long.to_csv(out / "kfold_probabilities_long.csv", sep=";", index=False)
    wide.to_csv(out / "kfold_probabilities.csv", sep=";", index=False)
    metrics.to_csv(out / "kfold_metrics_per_fold.csv", sep=";", index=False)
    summary = summarise(metrics)
    summary.to_csv(out / "kfold_metrics_summary.csv", sep=";")
    (out / "run_info.json").write_text(json.dumps({"inputs": a.input, "targets": targets, "splits": notes,
                                                   "calibration": a.calibration, "version": __version__}, indent=2))
    for t, n in notes.items():
        print(f"{t}: {n}")
    print(summary.to_string())
    print(f"written to {out.resolve()}")
    return 0


def cmd_train(a) -> int:
    targets = resolve_targets(a.targets)
    df = _read_inputs(a.input, a.sep)
    _check(df, targets)
    source = ", ".join(Path(p).name for p in a.input)
    for m in train(df, targets, a.calibration, source=source):
        path = m.save(a.models_dir)
        md = m.metadata
        print(f"{m.target}: n={md['n_train']} (positives {md['n_positive']}), {md['n_features']} features -> {path}")
    return 0


def cmd_predict(a) -> int:
    df = _read_inputs(a.input, a.sep)
    _check(df, None)
    models = load_models(a.models_dir, resolve_targets(a.targets) if a.targets else None)
    wide, report = predict(df, models, mask_existing=a.mask_existing)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(a.out, sep=";", index=False)
    print(json.dumps(report, indent=2))
    print(f"{len(wide)} patients scored -> {Path(a.out).resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="reuma-predict", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, multi_input=True):
        sp.add_argument("--input", "-i", action="append", required=True,
                        help="questionnaire file (; separated). Repeat to combine files." if multi_input else "")
        sp.add_argument("--sep", default=";", help="column separator (default ;)")

    v = sub.add_parser("validate-input", help="check a file against the input format")
    v.add_argument("input", nargs="+")
    v.add_argument("--sep", default=";")
    v.add_argument("--targets", nargs="*", help="also check the label columns for these " + TARGET_HELP)
    v.set_defaults(func=cmd_validate)

    k = sub.add_parser("kfold", help="out-of-fold probabilities + ROC/PR AUC")
    common(k)
    k.add_argument("--targets", nargs="+", default=["all"], help=TARGET_HELP)
    k.add_argument("--out", "-o", required=True, help="output folder")
    k.add_argument("--split", action="append",
                   help="k-fold ID list, as [TARGET_OR_GROUP=]PATH (e.g. exist=ids.csv, new_OA=oa.csv). "
                        "Without --split: repeated stratified k-fold.")
    k.add_argument("--repeats", type=int, default=5)
    k.add_argument("--folds", type=int, default=3)
    k.add_argument("--seed", type=int, default=42)
    k.add_argument("--calibration", choices=["prefit", "cv"], default="prefit")
    k.add_argument("--n-jobs", type=int, default=1, help="parallel folds (-1 = all cores)")
    k.set_defaults(func=cmd_kfold)

    t = sub.add_parser("train", help="fit final models on all rows and save them")
    common(t)
    t.add_argument("--targets", nargs="+", default=["all"], help=TARGET_HELP)
    t.add_argument("--models-dir", "-m", required=True)
    t.add_argument("--calibration", choices=["prefit", "cv"], default="prefit")
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="apply saved models to new questionnaires")
    common(pr)
    pr.add_argument("--models-dir", "-m", required=True)
    pr.add_argument("--targets", nargs="*", help="subset of models to apply (default: all in models-dir)")
    pr.add_argument("--out", "-o", required=True, help="output csv")
    pr.add_argument("--mask-existing", action="store_true",
                    help="leave new_* empty for patients whose T0_T0b_* column in the input is 1")
    pr.set_defaults(func=cmd_predict)
    return p


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
