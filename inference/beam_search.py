"""Beam Search — несколько гипотез текущего слова."""
import numpy as np

from eeg_speller.core.keyboard import BACKSPACE, typed_char

PARAMS = {
    "width": {"default": 10, "min": 1, "max": 100, "step": 1, "integer": True, "label": "Число гипотез"},
    "lm_weight": {"default": .2, "min": 0, "max": 3, "step": .05, "label": "Вес БЯМ"},
    "candidates": {"default": 3, "min": 0, "max": 100, "step": 1, "integer": True,
                   "label": "Кандидатов от декодера (0 — все)"},
    "use_margins": {"default": 1, "min": 0, "max": 1, "step": 1, "integer": True,
                    "label": "Учитывать отрыв по ЭЭГ (1 — да, 0 — нет)"},
}


def combine(prior, likelihood, params):
    return likelihood + params["lm_weight"] * prior


class Beam:
    def __init__(self):
        self.paths = []
        self.pending = []

    def preview(self, text, model, prior, likelihood, params):
        """Score a replacement observation without consuming another character."""
        rep = prior.repertoire
        paths = self.paths if self.paths and self.paths[0][1] == text else [(0., text)]
        scores = []
        for total, prefix in paths:
            distribution = prior if prefix == text else model.predict(prefix, rep)
            scores.append(total + combine(distribution.log_p, likelihood, params))
        matrix = np.stack(scores)
        limit = int(params["candidates"])
        if limit:
            excluded = np.argsort(-likelihood, kind="stable")[limit:]
            matrix[:, excluded] = -np.inf
        # Deletion always acts on the text visible to the operator.
        if BACKSPACE in rep.symbols:
            matrix[1:, rep.index(BACKSPACE)] = -np.inf
        self.pending = []
        seen = set()
        for index in np.argsort(-matrix.ravel(), kind="stable"):
            row, col = divmod(int(index), len(rep.symbols))
            symbol = rep.symbols[col]
            candidate = paths[row][1] + typed_char(symbol)
            if candidate in seen or not np.isfinite(matrix[row, col]):
                continue
            seen.add(candidate)
            self.pending.append((float(matrix[row, col]), candidate, symbol))
            if len(self.pending) >= params["width"]:
                break
        best = matrix.max(axis=0)
        return np.where(np.isfinite(best), best, best.max() - 1000.)

    def commit(self, text, symbol):
        """Return the revised prefix, then let PrimaryText apply the chosen key."""
        pending, self.pending = self.pending, []
        self.paths = []
        if not pending or symbol == BACKSPACE or pending[0][2] != symbol:
            return text
        best, winner, _ = pending[0]
        if winner[-1].isalpha():
            # Freeze everything before the last four positions and all completed words.
            for score, candidate, _ in pending:
                if candidate[-1].isalpha() and candidate[:-4] == winner[:-4]:
                    self.paths.append((score - best, candidate))
        return winner[:-1]
