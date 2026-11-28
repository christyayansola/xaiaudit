# xaiaudit

**Check whether SHAP and LIME explanations of a tree-based classifier can be trusted before anyone relies on them.**

Explanation methods are routinely attached to clinical and other high-stakes models, yet two methods applied to the same model can disagree, an explanation can change when an equally accurate model is retrained, and an explainer can silently violate its own assumptions. `xaiaudit` measures these problems on your model and data and writes a one-page report.

It grew out of the MRes dissertation *Towards Trust-Calibrated Explainable AI* (University of Greater Manchester, 2026), where these checks found, among other things, that LightGBM's native categorical splits break TreeSHAP's exactness and create a spurious disagreement between explainers.

## What it checks

| Check | Question it answers | How |
|---|---|---|
| Exactness | Is SHAP an exact account of this model? | Each instance's SHAP values plus the expected output must reproduce its predicted probability; LightGBM native categorical splits are detected and named |
| Explainer agreement (global) | Do SHAP and LIME rank features the same way? | Spearman ρ and top-k overlap of mean absolute attributions, with bootstrap intervals |
| Explainer agreement (per instance) | Do they agree for individual cases? | Share of instances whose top-k features overlap by k−2 or fewer; LIME surrogate R² |
| Explainer uncertainty | How much does each explainer vary with its own settings? | SHAP across background sets; LIME across random seeds |
| Stability (model frozen) | Do explanations survive small input changes? | Gaussian noise on numeric features and random category reassignment; global and local agreement, change by feature type |
| Retraining sensitivity | Would an equally specified retrained model be explained the same way? | Bootstrap refits of the same estimator; SHAP ranking agreement and AUROC spread |

Each check is reported on its own, as Good, Caution or Poor (or Fail for exactness). There is deliberately no single overall score.

## Install

```bash
pip install git+https://github.com/christyayansola/xaiaudit.git
```

Requires Python 3.10+, shap, lime, scikit-learn, pandas and scipy.

## Use

```python
from xaiaudit import audit, AuditConfig

report = audit(model, X_train, X_test, y_train=y_train, y_explain=y_test,
               categorical=["sex", "smoking_status"])
print(report.summary())
report.to_html("audit.html")
report.to_json("audit.json")
```

Or from the command line:

```bash
xaiaudit --model model.joblib --train train.csv --explain test.csv --target outcome \
         --categorical sex,smoking_status --out audit.html
```

`AuditConfig` controls cost and thresholds. LIME dominates run time, which grows with `n_explain × lime_seeds × lime_samples`. The defaults (200 instances, 3 seeds) take a few minutes for about 25 features.

## How statuses are decided

| Check | Good | Caution | Poor |
|---|---|---|---|
| Exactness | max error < 10⁻⁶ | — | Fail otherwise |
| Global agreement | ρ ≥ 0.8 and top-5 Jaccard ≥ 0.6 | ρ ≥ 0.6 | ρ < 0.6 |
| Per-instance agreement | < 20% of instances share ≤ 3 of top 5 | < 50% | ≥ 50% |
| Explainer uncertainty | min ρ across runs ≥ 0.95 | ≥ 0.8 | < 0.8 |
| Stability | min ρ ≥ 0.95 and top 5 unchanged | ≥ 0.8 | < 0.8 |
| Retraining sensitivity | mean ρ ≥ 0.95 | ≥ 0.85 | < 0.85 |

These thresholds are judgement calls, not standards. The ρ bands follow common conventions for rank agreement, and the others were set from the dissertation's experience. Change them for your setting and report the values you used.

## Scope and limitations

- Binary classifiers with `predict_proba`, explained with interventional TreeSHAP. Tree models only: LightGBM, XGBoost, and scikit-learn trees, forests and gradient boosting.
- LIME cannot sample from rows with missing values, so only complete cases are explained. The report notes how many rows were skipped.
- The retraining check refits `sklearn.base.clone(model)` with default fit arguments. Fit-time options such as LightGBM's `categorical_feature` are not reapplied.
- The audit measures explanation reliability. It says nothing about whether the model itself is accurate, fair or clinically valid.

## Validation

`examples/nhanes_validation.py` runs the audit on the dissertation's NHANES 2017–March 2020 multimorbidity model and closely reproduces its findings (`examples/nhanes_audit_report.html`; for example, global SHAP–LIME ρ = 0.95 and mean LIME surrogate R² = 0.35). The script needs the dissertation's project files and fitted model, which are not part of this repository; it is included as a record of the validation. `tests/` covers the metrics, a full audit, detection of LightGBM categorical inexactness, and handling of missing values.

## Licence

MIT. See `LICENSE`.
