"""Top-K reranking — выбор среди лучших кандидатов декодера."""
import numpy as np

PARAMS = {
    "k": {"default": 3, "min": 1, "max": 100, "step": 1, "integer": True, "label": "Число кандидатов K"},
    "lm_weight": {"default": 1, "min": 0, "max": 3, "step": .05, "label": "Вес БЯМ"},
}


def combine(prior, likelihood, params):
    k = int(params["k"])
    indices = np.argsort(-likelihood, kind="stable")[:k]
    scores = likelihood[indices] + params["lm_weight"] * prior[indices]
    result = np.full_like(likelihood, scores.min() - 1000., dtype=float)
    result[indices] = scores
    return result
