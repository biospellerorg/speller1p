"""Subject calibration and single-flash predictions for the lab P300 application."""
from pathlib import Path
import hashlib
import json

import numpy as np
from services.eeg_decoder import LiveDecoder
from services.eeg_preprocessing import EEG_CHANNELS

CAL = 'ts_calibration'
RUN = 'ts_svm'
MIN_CHARS = 8


def fingerprint(layout, metadata):
    # Extra channels and wire order are irrelevant after EEGPreprocessor.
    config = dict(channels=list(EEG_CHANNELS), rate=float(metadata['sample_rate']),
                  timing=[layout[k] for k in ('stimulus_duration_ms', 'inter_stimulus_interval_ms')],
                  rows=layout['num_rows'], cols=layout['num_cols'], version=1)
    return json.dumps(config, sort_keys=True)


def fit(x, y):
    """MOABB XdawnCov_TS_SVM, with a fixed C and kernel chosen before evaluation."""
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    if (x.ndim != 3 or x.shape[1:] != (16, 46) or not np.isfinite(x).all()
            or y.shape != (len(x),) or set(np.unique(y)) != {0, 1}
            or min(np.bincount(y.astype(int))) < 2 * MIN_CHARS):
        raise ValueError('Недостаточно корректных примеров двух классов для калибровки.')
    model = make_pipeline(
        XdawnCovariances(estimator='oas', xdawn_estimator='scm'),
        TangentSpace(metric='riemann'),
        SVC(C=1.0, kernel='rbf', class_weight='balanced'),
    )
    with threadpool_limits(limits=1):
        model.fit(x.astype(np.float64), y)
    return model


class Predictor:
    def __init__(self, path):
        # No pickle. Only load numeric arrays produced by our calibration.
        with np.load(path, allow_pickle=False) as data:
            self.signature = str(data['signature'])
            self.model = fit(data['x'], data['y'])

    def decision_function(self, x):
        return self.model.decision_function(x.astype(np.float64))


class Calibration(LiveDecoder):
    """Collect labelled windows only in a dedicated, operator-selected run."""
    def __init__(self, layout):
        super().__init__(CAL, layout, predictor=self)
        self.layout = layout
        self.examples = {}
        self.completed = set()

    def add_epoch(self, epoch, payload):
        if self.error or payload['stimulus_type'] == 'standalone':
            return
        i = payload['target_index']
        key = (i, int(payload['sequence_index']), payload['stimulus_type'], int(payload['stimulus_index']))
        if key in self.examples or type(payload.get('is_target')) is not bool:
            self.invalidate('Повторная вспышка или отсутствует разметка калибровки.')
            return
        self.examples[key] = (epoch.data, int(payload['is_target']))
        self._decide(i)

    def _decide(self, i):
        trial = self.trials[i]
        if not trial['closed'] or trial['invalid'] or trial['done']:
            return
        for seq in range(self.layout['num_sequences']):
            for group, n in [('row', self.rows), ('column', self.cols)]:
                keys = [(i, seq, group, k) for k in range(n)]
                if not all(k in self.examples for k in keys):
                    return
                if sum(self.examples[k][1] for k in keys) != 1:
                    self.invalidate('Нужны ровно одна целевая строка и один столбец.')
                    return
        trial['done'] = True
        self.completed.add(i)
        self.latest = dict(target_index=i, predicted_label='Готово', decoding_latency_ms=0)
        self.text = f'Калибровка • {len(self.completed)}'

    def save(self, path, metadata, expected):
        if (self.error or expected < MIN_CHARS or self.completed != set(range(expected))
                or len(self.examples) != expected * (self.rows + self.cols) * self.layout['num_sequences']):
            raise ValueError('Калибровка не завершена. Проверьте поток и повторите запись.')
        x, y = zip(*self.examples.values())
        x, y = np.stack(x), np.asarray(y, dtype=np.int8)
        fit(x, y)  # Reject unusable calibrations before exposing a profile in the UI.
        path = Path(path)
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.savez(stream, x=x, y=y, signature=fingerprint(self.layout, metadata))
        temp.replace(path)


def score_hash(trial):
    values = np.asarray([trial['scores'][k][2] for k in sorted(trial['scores'])], dtype='<f8')
    return hashlib.sha256(values.tobytes()).hexdigest()


class Scoring(LiveDecoder):
    def __init__(self, layout, profile):
        super().__init__(RUN, layout, predictor=Predictor(profile))
        self.layout = layout

    def _decide(self, i):
        trial = self.trials[i]
        before = trial['done']
        super()._decide(i)
        if not before and trial['done']:
            self.latest['flash_sha256'] = score_hash(trial)
            self.latest['flash_scores'] = [trial['scores'][k][2] for k in sorted(trial['scores'])]
            self.results[-1] = self.latest.copy()
