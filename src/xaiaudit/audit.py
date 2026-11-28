"""The explanation reliability audit: one call, five checks, one report."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from . import metrics as m
from .explainers import lightgbm_native_categorical, lime_values, shap_local_accuracy, shap_values

EXACT_TOL = 1e-6


@dataclass
class AuditConfig:
    n_explain: int = 200            # instances explained (LIME cost grows linearly)
    n_background: int = 200         # SHAP background size
    background_sets: int = 3        # alternative SHAP background sets
    lime_seeds: int = 3             # repeated LIME runs
    lime_samples: int = 5000        # LIME perturbation samples per instance
    n_bootstrap: int = 30           # bootstrap resamples of explained instances
    perturb_noise: tuple = (0.05, 0.10)   # Gaussian noise, fraction of each numeric feature's SD
    perturb_flip: float = 0.05      # probability of reassigning a categorical value
    perturb_repeats: int = 2
    n_refit: int = 10               # bootstrap refits of the model (0 to skip)
    top_k: tuple = (5, 10)
    strong: float = 0.8             # Spearman thresholds for grading agreement
    moderate: float = 0.6
    seed: int = 0


@dataclass
class Finding:
    check: str
    status: str          # good | caution | poor | fail | skipped
    headline: str
    details: dict = field(default_factory=dict)


@dataclass
class AuditReport:
    findings: list[Finding]
    global_importance: pd.DataFrame
    metrics: dict
    config: AuditConfig
    notes: list[str]

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([{"check": f.check, "status": f.status, "headline": f.headline} for f in self.findings])

    def to_dict(self) -> dict:
        return {"findings": [asdict(f) for f in self.findings],
                "global_importance": self.global_importance.to_dict(orient="records"),
                "metrics": self.metrics, "config": asdict(self.config), "notes": self.notes}

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=_jsonable), encoding="utf-8")

    def to_html(self, path, title: str = "Explanation reliability audit") -> None:
        from .report import render_html
        Path(path).write_text(render_html(self, title), encoding="utf-8")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _perturb(X: pd.DataFrame, train: pd.DataFrame, numeric, categorical, noise, flip, rng) -> pd.DataFrame:
    Xp = X.copy()
    for c in numeric:
        sd = train[c].std()
        Xp[c] = np.clip(X[c] + rng.normal(0, noise * sd, len(X)), train[c].min(), train[c].max())
    for c in categorical:
        levels, freq = np.unique(train[c], return_counts=True)
        for i in np.where(rng.random(len(X)) < flip)[0]:
            others = levels != X[c].iloc[i]
            if others.any():
                Xp.iloc[i, Xp.columns.get_loc(c)] = rng.choice(levels[others], p=freq[others] / freq[others].sum())
    return Xp


def _sample(X: pd.DataFrame, y, n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray | None]:
    if len(X) <= n:
        return X.reset_index(drop=True), None if y is None else np.asarray(y)
    rng = np.random.default_rng(seed)
    if y is None:
        idx = rng.choice(len(X), n, replace=False)
    else:  # stratified on the outcome
        y = np.asarray(y)
        idx = np.concatenate([rng.choice(np.where(y == v)[0], max(1, round(n * np.mean(y == v))), replace=False)
                              for v in np.unique(y)])
    return X.iloc[idx].reset_index(drop=True), None if y is None else y[idx]


def audit(model, X_train: pd.DataFrame, X_explain: pd.DataFrame, *, y_train=None, y_explain=None,
          categorical=(), config: AuditConfig | None = None,
          progress: Callable[[str], None] | None = print) -> AuditReport:
    """Audit SHAP and LIME explanations of a fitted binary tree classifier.

    model      fitted classifier with predict_proba (LightGBM, XGBoost, scikit-learn trees/forests/boosting)
    X_train    data the model was trained on (background data, LIME statistics, refits)
    X_explain  held-out instances to explain
    y_train    training labels; needed for the retraining check
    y_explain  held-out labels; used to stratify the explained sample and report refit AUROC
    categorical  names of categorical (incl. binary/ordinal-coded) columns
    """
    cfg = config or AuditConfig()
    say = progress or (lambda s: None)
    rng = np.random.default_rng(cfg.seed)
    features = list(X_explain.columns)
    categorical = [c for c in categorical if c in features]
    numeric = [c for c in features if c not in categorical]
    notes: list[str] = []

    # LIME's sampling statistics cannot use missing values: explain complete cases only.
    train_cc = X_train[features].dropna().reset_index(drop=True)
    keep = X_explain[features].notna().all(axis=1).to_numpy()
    if (~keep).any():
        notes.append(f"{(~keep).sum()} of {len(keep)} instances with missing values were not explained "
                     "(LIME cannot sample from incomplete rows).")
    ye = None if y_explain is None else np.asarray(y_explain)[keep]
    X, ye = _sample(X_explain[features][keep], ye, cfg.n_explain, cfg.seed)
    backgrounds = [train_cc.sample(min(cfg.n_background, len(train_cc)), random_state=cfg.seed + b)
                   for b in range(cfg.background_sets)]
    say(f"Explaining {len(X)} instances with {len(features)} features")

    findings: list[Finding] = []
    mets: dict = {"n_explained": len(X), "n_features": len(features)}

    # 1. Exactness.
    err = shap_local_accuracy(model, backgrounds[0], X)
    native_cat = lightgbm_native_categorical(model)
    mets["shap_local_accuracy_max"] = float(err.max())
    if err.max() < EXACT_TOL:
        findings.append(Finding("Exactness", "good", "SHAP values add up to the model's predictions exactly.",
                                {"max_error": float(err.max())}))
    else:
        cause = (f" The model uses LightGBM native categorical splits on {', '.join(native_cat)}; "
                 "refit with integer-coded categories to make TreeSHAP exact.") if native_cat else ""
        findings.append(Finding("Exactness", "fail",
                                f"SHAP values miss the predictions by up to {err.max():.3f} (probability scale), "
                                "so SHAP is not an exact account of this model and comparisons with it are biased."
                                + cause, {"max_error": float(err.max()), "native_categorical": native_cat}))

    # 2. Explanations under each source of variation.
    shap_runs = np.stack([shap_values(model, bg, X) for bg in backgrounds])
    say("SHAP done")
    lime_runs, r2_runs = [], []
    for s in range(cfg.lime_seeds):
        att, r2 = lime_values(model, train_cc, X, categorical, cfg.seed + s, cfg.lime_samples)
        lime_runs.append(att); r2_runs.append(r2)
        say(f"LIME seed {s + 1}/{cfg.lime_seeds} done")
    lime_runs, r2_runs = np.stack(lime_runs), np.stack(r2_runs)
    shap_ref, lime_ref = shap_runs[0], lime_runs.mean(axis=0)
    g_shap, g_lime = m.global_importance(shap_ref), m.global_importance(lime_ref)

    # 3. Global agreement between explainers.
    k1 = cfg.top_k[0]
    glob = m.compare_global(g_shap, g_lime, cfg.top_k)
    boot = []
    boot_rank_s, boot_rank_l = [], []
    for _ in range(cfg.n_bootstrap):
        i = rng.integers(0, len(X), len(X))
        bs, bl = m.global_importance(shap_ref[i]), m.global_importance(lime_ref[i])
        boot.append(m.rho(bs, bl)); boot_rank_s.append(m.ranks(bs)); boot_rank_l.append(m.ranks(bl))
    mets.update({"global_rho": glob["spearman_rho"], **{f"global_{k}": v for k, v in glob.items() if k != "spearman_rho"},
                 "global_rho_bootstrap": [float(np.min(boot)), float(np.max(boot))]})
    r, j = glob["spearman_rho"], glob[f"jaccard_top{k1}"]
    shared = round(j * 2 * k1 / (1 + j))
    status = "good" if r >= cfg.strong and j >= 0.6 else "caution" if r >= cfg.moderate else "poor"
    findings.append(Finding("Explainer agreement (global)", status,
                            f"SHAP and LIME rank features with Spearman ρ = {r:.2f} ({m.grade(r, cfg.strong, cfg.moderate)}) "
                            f"and share {shared} of their top {k1} features.",
                            {"spearman_rho": r, f"jaccard_top{k1}": j,
                             "bootstrap_rho_range": mets["global_rho_bootstrap"]}))

    # 4. Local agreement.
    loc = m.local_agreement(shap_ref, lime_ref, k1)
    frac_low = float(np.mean(loc["shared_topk"] <= k1 - 2))
    mets.update({"local_rank_rho_mean": float(np.nanmean(loc["rank_rho"])),
                 "local_shared_topk_dist": {int(v): int((loc["shared_topk"] == v).sum()) for v in range(k1 + 1)},
                 "local_frac_shared_le_k_minus_2": frac_low, "lime_r2_mean": float(r2_runs.mean())})
    status = "good" if frac_low < 0.2 else "caution" if frac_low < 0.5 else "poor"
    findings.append(Finding("Explainer agreement (per instance)", status,
                            f"For {frac_low:.0%} of instances the explainers share {k1 - 2} or fewer of their top {k1} "
                            f"features; LIME's local fit averages R² = {r2_runs.mean():.2f}.",
                            {"shared_topk_distribution": mets["local_shared_topk_dist"],
                             "local_rank_rho_mean": mets["local_rank_rho_mean"],
                             "sign_agreement_topk_mean": float(np.nanmean(loc["sign_agreement_topk"]))}))

    # 5. Within-explainer uncertainty.
    g_shap_runs = [m.global_importance(a) for a in shap_runs]
    g_lime_runs = [m.global_importance(a) for a in lime_runs]
    shap_bg = m.pairwise(g_shap_runs, m.rho) if len(g_shap_runs) > 1 else [1.0]
    lime_seed = m.pairwise(g_lime_runs, m.rho) if len(g_lime_runs) > 1 else [1.0]
    worst = min(min(shap_bg), min(lime_seed))
    mets.update({"shap_background_rho_min": float(min(shap_bg)), "lime_seed_rho_min": float(min(lime_seed)),
                 "shap_instance_sd": float(shap_runs.std(axis=0).mean()),
                 "lime_instance_sd": float(lime_runs.std(axis=0).mean())})
    status = "good" if worst >= 0.95 else "caution" if worst >= cfg.strong else "poor"
    findings.append(Finding("Explainer uncertainty", status,
                            f"Rankings stay at ρ ≥ {min(shap_bg):.3f} across SHAP background sets and ρ ≥ "
                            f"{min(lime_seed):.3f} across LIME seeds; per-instance attribution SD is "
                            f"{mets['shap_instance_sd']:.4f} (SHAP) vs {mets['lime_instance_sd']:.4f} (LIME).",
                            {k: mets[k] for k in ["shap_background_rho_min", "lime_seed_rho_min",
                                                  "shap_instance_sd", "lime_instance_sd"]}))

    # 6. Stability under perturbation (model frozen).
    rows, feat_rows = [], []
    for noise in cfg.perturb_noise:
        for rep in range(cfg.perturb_repeats):
            Xp = _perturb(X, train_cc, numeric, categorical, noise, cfg.perturb_flip, rng)
            pairs = [("SHAP", shap_ref, shap_values(model, backgrounds[0], Xp)),
                     ("LIME", lime_runs[0], lime_values(model, train_cc, Xp, categorical, cfg.seed, cfg.lime_samples)[0])]
            for name, a0, a1 in pairs:
                g = m.compare_global(m.global_importance(a0), m.global_importance(a1), cfg.top_k)
                la = m.local_agreement(a0, a1, k1)
                rows.append({"noise": noise, "explainer": name, **g,
                             "local_rank_rho": float(np.nanmean(la["rank_rho"])),
                             "local_jaccard": float(la["jaccard_topk"].mean())})
                rel = np.abs(a1 - a0).mean(axis=0) / np.maximum(np.abs(a0).mean(axis=0), 1e-12)
                for jj, f in enumerate(features):
                    feat_rows.append({"explainer": name, "feature": f, "noise": noise, "relative_change": rel[jj],
                                      "type": "categorical" if f in categorical else "numeric"})
            say(f"perturbation {noise:.0%} repeat {rep + 1} done")
    pert = pd.DataFrame(rows)
    fr = pd.DataFrame(feat_rows)
    by_type = (fr[np.isclose(fr.noise, max(cfg.perturb_noise))]
               .groupby(["explainer", "type"]).relative_change.median().round(3))
    min_global = float(pert.spearman_rho.min())
    top_ok = bool((pert[f"jaccard_top{k1}"] == 1).all())
    mets.update({"perturb_global_rho_min": min_global, "perturb_topk_unchanged": top_ok,
                 "perturb_relative_change_median": {f"{e}/{t}": v for (e, t), v in by_type.items()}})
    status = "good" if min_global >= 0.95 and top_ok else "caution" if min_global >= cfg.strong else "poor"
    findings.append(Finding("Stability (model frozen)", status,
                            f"Under input noise up to {max(cfg.perturb_noise):.0%} of SD, global rankings stay at "
                            f"ρ ≥ {min_global:.3f} and the top {k1} {'never changes' if top_ok else 'changes in some repeats'}.",
                            {"relative_change_median_by_type": mets["perturb_relative_change_median"],
                             "local_rank_rho_min": float(pert.local_rank_rho.min())}))

    # 7. Retraining sensitivity.
    if y_train is not None and cfg.n_refit > 0:
        refit_rows = []
        yt = np.asarray(y_train)
        for b in range(cfg.n_refit):
            i = rng.integers(0, len(X_train), len(X_train))
            mb = clone(model).fit(X_train[features].iloc[i], yt[i])
            g = m.compare_global(g_shap, m.global_importance(shap_values(mb, backgrounds[0], X)), cfg.top_k)
            if ye is not None and len(np.unique(ye)) > 1:
                g["auroc"] = roc_auc_score(ye, mb.predict_proba(X)[:, 1])
            refit_rows.append(g)
            say(f"refit {b + 1}/{cfg.n_refit} done")
        refit = pd.DataFrame(refit_rows)
        k2 = cfg.top_k[-1]
        mets.update({"refit_rho_mean": float(refit.spearman_rho.mean()), "refit_rho_min": float(refit.spearman_rho.min()),
                     "refit_topk_changed": int((refit[f"jaccard_top{k2}"] < 1).sum()),
                     "refit_auroc_sd": float(refit.auroc.std()) if "auroc" in refit else None})
        r = mets["refit_rho_mean"]
        status = "good" if r >= 0.95 else "caution" if r >= 0.85 else "poor"
        auc = f" while AUROC varies by SD {mets['refit_auroc_sd']:.3f}" if mets["refit_auroc_sd"] is not None else ""
        findings.append(Finding("Retraining sensitivity", status,
                                f"Equally specified refits agree with this model's SHAP ranking at mean ρ = {r:.3f}"
                                f"{auc}; the top {k2} changes in {mets['refit_topk_changed']} of {cfg.n_refit} refits.",
                                {k: mets[k] for k in ["refit_rho_mean", "refit_rho_min", "refit_topk_changed",
                                                      "refit_auroc_sd"]}))
    else:
        findings.append(Finding("Retraining sensitivity", "skipped", "Not run: pass y_train (and n_refit > 0)."))

    gi = pd.DataFrame({
        "feature": features, "shap_importance": g_shap, "lime_importance": g_lime,
        "shap_rank": m.ranks(g_shap), "lime_rank": m.ranks(g_lime),
        "shap_rank_lo": np.percentile(boot_rank_s, 2.5, axis=0), "shap_rank_hi": np.percentile(boot_rank_s, 97.5, axis=0),
        "lime_rank_lo": np.percentile(boot_rank_l, 2.5, axis=0), "lime_rank_hi": np.percentile(boot_rank_l, 97.5, axis=0),
    }).sort_values("shap_rank").reset_index(drop=True)
    return AuditReport(findings, gi, mets, cfg, notes)
