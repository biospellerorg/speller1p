"""One acquisition path for live EEG, deterministic playback and verification."""
import json
from pathlib import Path
import shutil

import numpy as np
from services.inference_session import InferenceSession
from p300_riemann import CAL, RUN, Calibration, Scoring, fingerprint

EVENTS = ('stimulus_started', 'stimulation_finished')
FIELDS = ('paradigm', 'target_index', 'sequence_index', 'sequence_position',
          'stimulus_type', 'stimulus_index')


class Audit:
    """Save exactly the chunks seen by inference, in callback order under its lock."""
    def __init__(self, path, layout, profile):
        self.path = Path(path)
        self.path.mkdir(exist_ok=False)
        shutil.copyfile(profile, self.path / 'profile.npz')
        (self.path / 'layout.json').write_text(json.dumps(layout), encoding='utf-8')
        self.log = (self.path / 'order.jsonl').open('w', encoding='utf-8')
        self.raw = (self.path / 'input.f64').open('wb')

    def write(self, *record):
        self.log.write(json.dumps(record, allow_nan=False) + '\n')

    def chunk(self, data, stamps):
        block = np.column_stack((stamps, data)).astype('<f8', copy=False)
        self.raw.write(block.tobytes())
        self.write('chunk', len(stamps))

    def close(self, completed):
        self.raw.close()
        if completed:
            self.write('end')
        self.log.close()


class Stream(InferenceSession):
    def __init__(self, backend, layout, profile=None, trace=None):
        super().__init__()
        self.layout = layout
        self.calibrating = backend == CAL
        if backend not in (CAL, RUN):
            raise ValueError(backend)
        self.set_decoder(Calibration(layout) if self.calibrating else Scoring(layout, profile))
        self.audit = Audit(trace, layout, profile) if trace and not self.calibrating else None
        self.failure = None

    def fail(self, reason):
        self.failure = str(reason)
        self.decoder.invalidate(self.failure)

    def configure_stream(self, metadata):
        with self._lock:
            if self.metadata:
                self.fail('LSL переподключён. Перезапустите сеанс.')
                return
            super().configure_stream(metadata)
            if self.preprocessing_error:
                self.fail(self.preprocessing_error)
            elif not self.calibrating and fingerprint(self.layout, metadata) != self.decoder.predictor.signature:
                self.fail('Частота или стимуляция отличаются от калибровки. Создайте новый профиль.')
            if self.audit:
                self.audit.write('stream', metadata)

    def receive_chunk(self, samples, timestamps):
        with self._lock:
            if self.failure:
                return
            try:
                if self.audit:
                    self.audit.chunk(samples, timestamps)
                super().receive_chunk(samples, timestamps)
                if self.preprocessing_error or self.decoder.error:
                    self.fail(self.preprocessing_error or self.decoder.error)
            except Exception as error:
                self.fail(error)

    def receive_event(self, timestamp, event_type, payload):
        if event_type not in EVENTS or payload.get('paradigm') != 'flashing':
            return
        with self._lock:
            if self.failure:
                return
            if self.preprocessor is None or self.preprocessor.last_timestamp is None:
                self.fail('Нет отсчётов ЭЭГ к началу стимуляции. Проверьте LSL и перезапустите сеанс.')
                return
            clean = {k: payload[k] for k in FIELDS if k in payload}
            if self.calibrating and event_type == 'stimulus_started':
                clean['is_target'] = payload['is_target']
            if self.audit:
                self.audit.write('event', timestamp, event_type, clean)
            super().receive_event(timestamp, event_type, clean)
            if self.preprocessing_error or self.decoder.error:
                self.fail(self.preprocessing_error or self.decoder.error)

    def drain_decisions(self):
        with self._lock:
            decisions = super().drain_decisions()
            if self.audit:
                for d in decisions:
                    self.audit.write('decision', *identity(d))
            return decisions

    def close(self, completed):
        if self.audit:
            self.audit.close(completed and not self.failure and not self.pending)


def identity(d):
    return [d[k] for k in ('target_index', 'flash_sha256', 'predicted_label', 'top3', 'text')]


def verify(folder):
    folder = Path(folder)
    layout = json.loads((folder / 'layout.json').read_text(encoding='utf-8'))
    session = Stream(RUN, layout, folder / 'profile.npz')
    expected, actual = [], []
    channels = None
    finished = False
    with (folder / 'input.f64').open('rb') as raw, (folder / 'order.jsonl').open(encoding='utf-8') as log:
        for line in log:
            kind, *args = json.loads(line)
            if finished:
                raise ValueError('Data after end of run')
            if kind == 'stream':
                channels = len(args[0]['labels'])
                session.configure_stream(*args)
            elif kind == 'chunk':
                n = args[0]
                block = np.fromfile(raw, dtype='<f8', count=n * (channels + 1)).reshape(n, channels + 1)
                session.receive_chunk(block[:, 1:], block[:, 0])
            elif kind == 'event':
                session.receive_event(*args)
            elif kind == 'decision':
                expected.append(args)
            elif kind == 'end':
                finished = True
            else:
                raise ValueError(kind)
            actual.extend(identity(d) for d in session.drain_decisions())
            if session.failure:
                raise ValueError(session.failure)
        if not finished or raw.read(1) or session.pending or not expected or actual != expected:
            raise ValueError('Неполная запись или расхождение оценок, кандидатов или текста.')
    return len(actual)


if __name__ == '__main__':
    import sys
    print(f'Совпадение всех оценок и решений. Эпох: {verify(sys.argv[1])}')
