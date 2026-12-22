"""Адаптивный Байес — меньше влияния БЯМ при уверенном выборе."""
import numpy as np

PARAMS = {
    "scale": {"default": 1, "min": 0, "max": 3, "step": .05, "label": "Множитель веса БЯМ"},
}


def weight(confidence):
    thresholds = [.10, .30, .50, .70, .85, .95]
    weights = [.80, .60, .35, .15, .05, .01]
    return float(np.interp(confidence, thresholds, weights))


def combine(prior, likelihood, params):
    confidence = params.get("confidence", np.exp(likelihood.max()))
    return likelihood + params["scale"] * weight(confidence) * prior
