"""Validation: run xaiaudit on the dissertation's fixed LightGBM model and compare with the thesis results.

Run from the project root:  python tools/xaiaudit/examples/nhanes_validation.py
Thesis reference values (Chapter 4): global rho 0.950, top-5 shared 4, 63% of instances share <=3 of top 5,
LIME R^2 0.35, refit mean rho 0.931, TreeSHAP exact.
"""
from pathlib import Path

import joblib
import pandas as pd
import yaml

from xaiaudit import AuditConfig, audit

root = Path(__file__).resolve().parents[3]
cfg = yaml.safe_load(open(root / "config.yaml", encoding="utf-8"))
features = cfg["predictors"]["numeric"] + cfg["predictors"]["categorical"]
outcome = cfg["outcome"]["name"]
cohort = pd.read_parquet(root / "data/processed/cohort.parquet").merge(
    pd.read_parquet(root / "data/processed/split.parquet"), on="SEQN")
train, test = cohort[cohort.split == "train"], cohort[cohort.split == "test"]
model = joblib.load(root / "models/lightgbm.joblib")

report = audit(model, train[features], test[features], y_train=train[outcome].to_numpy(),
               y_explain=test[outcome].to_numpy(), categorical=cfg["predictors"]["categorical"],
               config=AuditConfig(n_explain=500, background_sets=5, lime_seeds=3, perturb_repeats=1,
                                  n_refit=10, seed=cfg["seed"]))
out = Path(__file__).parent / "nhanes_audit_report.html"
report.to_html(out, title="Explanation reliability audit: NHANES multimorbidity model")
report.to_json(out.with_suffix(".json"))
print(report.summary().to_string(index=False))
print({k: report.metrics[k] for k in ["global_rho", "local_frac_shared_le_k_minus_2", "lime_r2_mean",
                                      "refit_rho_mean", "shap_local_accuracy_max"]})
