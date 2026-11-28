"""Command line: xaiaudit --model model.joblib --train train.csv --explain test.csv --target y --out report.html"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .audit import AuditConfig, audit


def _read(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix in {".parquet", ".pq"} else pd.read_csv(p)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="xaiaudit", description="Audit SHAP and LIME explanations of a tree classifier.")
    ap.add_argument("--model", required=True, help="fitted classifier saved with joblib")
    ap.add_argument("--train", required=True, help="training data (.csv or .parquet)")
    ap.add_argument("--explain", required=True, help="held-out data to explain (.csv or .parquet)")
    ap.add_argument("--target", help="outcome column; enables stratified sampling and the retraining check")
    ap.add_argument("--features", help="comma-separated feature columns (default: all except --target)")
    ap.add_argument("--categorical", default="", help="comma-separated categorical columns")
    ap.add_argument("--out", default="xaiaudit_report.html", help="HTML report path")
    ap.add_argument("--json", help="optional JSON output path")
    ap.add_argument("--n-explain", type=int, default=200)
    ap.add_argument("--lime-seeds", type=int, default=3)
    ap.add_argument("--n-refit", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    model, train, explain = joblib.load(a.model), _read(a.train), _read(a.explain)
    features = a.features.split(",") if a.features else [c for c in explain.columns if c != a.target]
    cfg = AuditConfig(n_explain=a.n_explain, lime_seeds=a.lime_seeds, n_refit=a.n_refit, seed=a.seed)
    report = audit(model, train[features], explain[features],
                   y_train=train[a.target] if a.target else None, y_explain=explain[a.target] if a.target else None,
                   categorical=[c for c in a.categorical.split(",") if c], config=cfg)
    report.to_html(a.out)
    if a.json:
        report.to_json(a.json)
    print(report.summary().to_string(index=False))
    print(f"\nReport written to {a.out}")


if __name__ == "__main__":
    main()
