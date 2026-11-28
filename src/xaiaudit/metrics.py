"""Agreement metrics between attribution vectors."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import spearmanr


def global_importance(att: np.ndarray) -> np.ndarray:
    """Mean absolute attribution per feature, from an [instances, features] array."""
    return np.abs(att).mean(axis=0)


def ranks(importance: np.ndarray) -> np.ndarray:
    """Rank 1 = most important."""
    return (-importance).argsort().argsort() + 1


def topk(importance: np.ndarray, k: int) -> set[int]:
    return set(np.argsort(-importance)[:k].tolist())


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def rho(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def pairwise(vectors, fn) -> list[float]:
    return [fn(a, b) for a, b in combinations(vectors, 2)]


def compare_global(a: np.ndarray, b: np.ndarray, top_k=(5, 10)) -> dict:
    """Rank correlation and top-k overlap of two global-importance vectors."""
    out = {"spearman_rho": rho(a, b)}
    for k in top_k:
        out[f"jaccard_top{k}"] = jaccard(topk(a, k), topk(b, k))
    return out


def local_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> dict:
    """Per-instance agreement between two [instances, features] attribution arrays."""
    rank_rho, jac, shared, sign_top = [], [], [], []
    for x, y in zip(a, b):
        rank_rho.append(rho(np.abs(x), np.abs(y)))
        tx, ty = topk(np.abs(x), k), topk(np.abs(y), k)
        jac.append(jaccard(tx, ty))
        shared.append(len(tx & ty))
        idx = np.array(sorted(tx))
        nz = idx[(x[idx] != 0) & (y[idx] != 0)]
        sign_top.append(np.mean(np.sign(x[nz]) == np.sign(y[nz])) if len(nz) else np.nan)
    return {"rank_rho": np.array(rank_rho), "jaccard_topk": np.array(jac),
            "shared_topk": np.array(shared), "sign_agreement_topk": np.array(sign_top)}


def grade(r: float, strong: float = 0.8, moderate: float = 0.6) -> str:
    if np.isnan(r):
        return "n/a"
    return "strong" if r >= strong else "moderate" if r >= moderate else "weak"
