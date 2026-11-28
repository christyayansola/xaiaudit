"""SHAP and LIME wrappers that return attributions for the positive class on the probability scale."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer


def _positive_class(values) -> np.ndarray:
    values = values[1] if isinstance(values, list) else values
    return values[..., 1] if np.ndim(values) == 3 else values


def _tree_explainer(model, background: pd.DataFrame):
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.TreeExplainer(model, data=masker, feature_perturbation="interventional",
                              model_output="probability")


def shap_values(model, background: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Interventional TreeSHAP on the probability scale (the scale LIME explains)."""
    return _positive_class(_tree_explainer(model, background).shap_values(X, check_additivity=False))


def shap_local_accuracy(model, background: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """|sum(SHAP) + E[f(X)] - f(x)| per instance. Near zero when SHAP is an exact decomposition."""
    explainer = _tree_explainer(model, background)
    sv = _positive_class(explainer.shap_values(X, check_additivity=False))
    ev = np.ravel(explainer.expected_value)
    ev = ev[-1] if ev.size > 1 else ev[0]
    return np.abs(sv.sum(axis=1) + ev - model.predict_proba(X)[:, 1])


def predict_fn(model, features: list[str]):
    def f(arr: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(arr, columns=features))
    return f


def lime_values(model, train: pd.DataFrame, X: pd.DataFrame, categorical: list[str], seed: int,
                num_samples: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    """LIME attributions [instances, features] for class 1 and the local surrogate R^2 per instance."""
    features = list(X.columns)
    explainer = LimeTabularExplainer(
        train[features].to_numpy(), feature_names=features, class_names=["0", "1"], mode="classification",
        categorical_features=[features.index(c) for c in categorical], discretize_continuous=True,
        random_state=seed)
    f = predict_fn(model, features)
    att, r2 = np.zeros((len(X), len(features))), np.zeros(len(X))
    for i, row in enumerate(X[features].to_numpy()):
        exp = explainer.explain_instance(row, f, labels=(1,), num_features=len(features), num_samples=num_samples)
        for j, w in exp.as_map()[1]:
            att[i, j] = w
        r2[i] = exp.score
    return att, r2


def lightgbm_native_categorical(model) -> list[str]:
    """Names of features a LightGBM model split on as native categoricals (these break TreeSHAP exactness)."""
    booster = getattr(model, "booster_", None)
    if booster is None:
        return []
    dump = booster.dump_model()
    names, found = dump.get("feature_names", []), set()

    def walk(node):
        if "split_index" in node:
            if node.get("decision_type") == "==":
                found.add(names[node["split_feature"]])
            walk(node["left_child"]); walk(node["right_child"])

    for tree in dump.get("tree_info", []):
        walk(tree["tree_structure"])
    return sorted(found)
