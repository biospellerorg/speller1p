"""Headless integration test in the extracted app. Use a loopback-only LSL config."""
from pathlib import Path
import json
import os
import sys
import tempfile
import threading
import time

repo = Path(__file__).resolve().parents[1]
os.environ.update(LSLAPICFG=str(repo / 'tests' / 'lsl_local.cfg'), SDL_VIDEODRIVER='dummy',
                  SDL_AUDIODRIVER='dummy', QT_QPA_PLATFORM='offscreen')
sys.path.insert(0, str(repo.parent / 'p300_app'))

import numpy as np
import pygame
from PySide6.QtWidgets import QApplication
from pylsl import StreamInfo, StreamOutlet, local_clock

from core.schemas import GlobalMode
from core.randomization import resolve_randomization
from runtime.participant_runtime import ParticipantRuntime
from services.eeg_preprocessing import EEG_CHANNELS
from ui.configuration_window import ConfigurationWindow
from p300_stream import CAL, RUN, verify

import services.eeg_decoder
ROOT = Path(services.eeg_decoder.__file__).resolve().parents[1]


def publish(outlet, stop):
    rng = np.random.default_rng(42)
    anchor = local_clock()
    n = 0
    while not stop.is_set():
        n += 20
        outlet.push_chunk(rng.normal(size=(20, 16)).tolist(), timestamp=anchor + (n - 1) / 1000)
        stop.wait(max(0, anchor + n / 1000 - local_clock()))


def run_check(directory):
    config = json.loads((ROOT / 'config/defaults.json').read_text(encoding='utf-8'))['participant_runtime']
    config.update(countdown_seconds=1, fps=120)
    layout = config['paradigms']['flashing']
    layout.update(stimulus_duration_ms=25, inter_stimulus_interval_ms=20, target_cue_duration_ms=20,
                  pre_trial_rest_ms=30, post_trial_rest_ms=80, wait_for_space_before_each_target=False)
    win = ConfigurationWindow(GlobalMode.INFERENCE, '', config['paradigms'])
    win.personal.bind(directory, 'test')
    win.show()
    QApplication.processEvents()
    settings = []
    win.configuration_submitted.connect(settings.append)
    for mode, text in [(CAL, 'ПРИВЕТ МИР'), (RUN, 'ЯБ')]:
        session = directory / ('session_' + mode)
        session.mkdir()
        (session / 'participant.json').write_text('{"participant_id":"test"}', encoding='utf-8')
        win.decoder_model_input.setCurrentIndex(win.decoder_model_input.findData(mode))
        win.target_text_input.setText(text)
        win.personal.repeats.setValue(2)
        win.lsl_controls.stream.setEditText('LocalSimSVM')
        win.lsl_controls.record_edf.setChecked(True)
        win._submit()
        entry = settings.pop().to_dict()
        assert entry['decoder_backend'] == mode and entry['lsl_input_enabled']
        assert entry['lsl_input_stream']['shared_local_clock']
        entry['randomization'] = resolve_randomization(137)
        layout.update(entry['paradigm_settings']['flashing'])
        config['session_folder'] = str(session)
        logged = []

        def on_event(kind, payload):
            logged.append((kind, payload))

        runtime = ParticipantRuntime(config, entry, session.name, on_event)

        def start_when_ready():
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if runtime.lsl_receiver and runtime.lsl_receiver.snapshot()[0] == 'Receiving':
                    return True
                time.sleep(.02)
            raise TimeoutError('No loopback EEG')

        def stop_after_last():
            while not any(kind.endswith('target_sequence_finished') for kind, _ in logged):
                if not pygame.get_init():
                    return
                time.sleep(.05)
            time.sleep(.15)
            if pygame.get_init():
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))

        def ready():
            start_when_ready()
            threading.Thread(target=stop_after_last, daemon=True).start()
            return True

        runtime._show_instruction_screen = ready
        assert runtime.run() == 'completed'
        choices = [p for k, p in logged if k == 'decoding_prediction']
        if mode == CAL:
            assert not choices and (session / 'calibration.npz').exists()
            assert not any(k == 'target_started' for k, _ in logged)
        else:
            assert len(choices) == len(text) and all(len(p['flash_scores']) == 32 for p in choices)
            assert verify(session / 'decoder_trace') == len(text)
        print(mode, 'OK', len(text), flush=True)


if __name__ == '__main__':
    app = QApplication([])
    info = StreamInfo('LocalSimSVM', 'EEG', 16, 1000, 'double64', 'local-physiology-test')
    channels = info.desc().append_child('channels')
    for ch in EEG_CHANNELS:
        item = channels.append_child('channel')
        item.append_child_value('label', ch)
        item.append_child_value('unit', 'uV')
    outlet = StreamOutlet(info)
    stop = threading.Event()
    sender = threading.Thread(target=publish, args=(outlet, stop), daemon=True)
    sender.start()
    try:
        with tempfile.TemporaryDirectory() as root:
            run_check(Path(root))
    finally:
        stop.set()
        sender.join()
