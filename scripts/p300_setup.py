"""Controls for the two personal decoder modes in the lab configuration window."""
from pathlib import Path
import json

from PySide6.QtWidgets import QComboBox, QGroupBox, QFormLayout, QLabel, QSpinBox
from p300_riemann import CAL, RUN, MIN_CHARS


class PersonalSettings(QGroupBox):
    def __init__(self, window):
        super().__init__('Персональный декодер')
        self.window = window
        self.directory = None
        self.participant = None
        self.profiles = QComboBox()
        self.repeats = QSpinBox()
        self.repeats.setRange(1, 15)
        self.repeats.setValue(7)
        self.help = QLabel()
        self.help.setWordWrap(True)
        form = QFormLayout(self)
        form.addRow('Трайлов на символ', self.repeats)
        form.addRow(self.profiles)
        form.addRow(self.help)
        window.decoder_model_input.currentIndexChanged.connect(self.refresh)
        window.paradigm_input.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def bind(self, directory, participant):
        self.directory = Path(directory)
        self.participant = participant
        self.refresh()

    def refresh(self):
        w = self.window
        backend = w.decoder_model_input.currentData()
        self.setVisible(backend in (CAL, RUN))
        if backend not in (CAL, RUN):
            return
        w.lsl_controls.enabled.setChecked(True)
        w.correction_enabled_input.setChecked(False)
        w.prediction_enabled_input.setChecked(False)
        w.decoding_view_input.setChecked(True)
        self.profiles.setVisible(backend == RUN)
        if backend == CAL:
            self.help.setText(
                'Введите 12 символов для тренировки, например МОРЕ И ЗАКАТ. '
                'Выберите поток ЭЭГ. Набор в браузере пока не запускайте. '
                'После последней буквы нажмите пробел. Профиль сохранится на этом ПК.')
            return
        self.profiles.clear()
        if self.directory:
            for path in sorted(self.directory.glob('session_*/calibration.npz'), reverse=True):
                try:
                    owner = json.loads((path.parent / 'participant.json').read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                if owner.get('participant_id') == self.participant:
                    stamp = path.parent.name.removeprefix('session_')[:19].replace('_', ' ')
                    self.profiles.addItem('Калибровка  ' + stamp, str(path))
        self.help.setText(
            'Выберите свой профиль, проверьте LSL и укажите новую фразу. '
            'Начните сессию в браузере перед показом первой буквы. '
            'Галочка записи EDF также сохраняет вход декодера для точного повтора.'
            if self.profiles.count() else 'Для этого ID ещё нет профиля. Выберите «Калибровка SVM».'
        )

    def options(self, text):
        backend = self.window.decoder_model_input.currentData()
        if backend not in (CAL, RUN):
            return {}
        if not text.strip():
            raise ValueError('Введите фразу в поле «Таргетный текст».')
        if backend == CAL and len(text.strip()) < MIN_CHARS:
            raise ValueError(f'Введите минимум {MIN_CHARS} символов, рекомендуется 12.')
        if backend == RUN and self.profiles.currentData() is None:
            raise ValueError('Сначала пройдите калибровку с тем же ID участника.')
        return {'flashing': dict(num_sequences=self.repeats.value(),
                                 svm_profile=self.profiles.currentData() if backend == RUN else None)}
