import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from xaiaudit import AuditConfig, audit
from xaiaudit import metrics as m

FAST = AuditConfig(n_explain=30, n_background=50, background_sets=2, lime_seeds=2, lime_samples=500,
                   n_bootstrap=5, perturb_noise=(0.1,), perturb_repeats=1, n_refit=2, seed=1)


def make_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(20, 80, n), "bmi": rng.normal(28, 5, n),
                      "smoker": rng.integers(0, 2, n).astype(float), "group": rng.integers(0, 4, n).astype(float),
                      "noise": rng.normal(0, 1, n)})
    logit = 0.08 * (X.age - 50) + 0.1 * (X.bmi - 28) + 0.8 * X.smoker + 0.4 * (X.group == 2)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


@pytest.fixture(scope="module")
def data():
    X, y = make_data()
    return X.iloc[:450], y[:450], X.iloc[450:].reset_index(drop=True), y[450:]


def test_metrics():
    a, b = np.array([3.0, 2, 1, 0.5]), np.array([3.0, 1, 2, 0.5])
    assert m.ranks(a).tolist() == [1, 2, 3, 4]
    assert m.jaccard(m.topk(a, 2), m.topk(b, 2)) == pytest.approx(1 / 3)
    assert m.grade(0.85) == "strong" and m.grade(0.7) == "moderate" and m.grade(0.2) == "weak"
    loc = m.local_agreement(np.array([[1.0, -2, 0.1]]), np.array([[1.0, -2, 0.1]]), k=2)
    assert loc["shared_topk"][0] == 2 and loc["sign_agreement_topk"][0] == 1


def test_full_audit(data, tmp_path):
    Xtr, ytr, Xte, yte = data
    model = LGBMClassifier(n_estimators=60, num_leaves=7, verbose=-1, random_state=0).fit(Xtr, ytr)
    rep = audit(model, Xtr, Xte, y_train=ytr, y_explain=yte, categorical=["smoker", "group"], config=FAST,
                progress=None)
    checks = {f.check: f for f in rep.findings}
    assert set(checks) == {"Exactness", "Explainer agreement (global)", "Explainer agreement (per instance)",
                           "Explainer uncertainty", "Stability (model frozen)", "Retraining sensitivity"}
    assert checks["Exactness"].status == "good"
    assert rep.metrics["shap_local_accuracy_max"] < 1e-6
    assert rep.global_importance.feature.iloc[0] in {"age", "bmi", "smoker"}
    rep.to_html(tmp_path / "r.html")
    rep.to_json(tmp_path / "r.json")
    assert "Explanation reliability audit" in (tmp_path / "r.html").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "r.json").read_text())["metrics"]["n_explained"] == 30


def test_detects_native_categorical_inexactness(data):
    Xtr, ytr, Xte, yte = data
    Xc, Xtc = Xtr.copy(), Xte.copy()
    model = LGBMClassifier(n_estimators=60, num_leaves=7, min_data_per_group=5, cat_smooth=1, verbose=-1,
                           random_state=0).fit(Xc, ytr, categorical_feature=["group"])
    cfg = AuditConfig(**{**FAST.__dict__, "n_refit": 0, "lime_seeds": 1})
    rep = audit(model, Xc, Xtc, categorical=["smoker", "group"], config=cfg, progress=None)
    ex = next(f for f in rep.findings if f.check == "Exactness")
    assert rep.metrics["shap_local_accuracy_max"] > 0.01
    assert ex.status == "fail" and "group" in ex.headline


def test_missing_values_are_skipped_with_note(data):
    Xtr, ytr, Xte, yte = data
    Xte = Xte.copy()
    Xte.loc[:4, "bmi"] = np.nan
    model = LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(Xtr, ytr)
    cfg = AuditConfig(**{**FAST.__dict__, "n_refit": 0, "lime_seeds": 1})
    rep = audit(model, Xtr, Xte, categorical=["smoker", "group"], config=cfg, progress=None)
    assert any("missing values" in n for n in rep.notes)
