"""Apply the physiology extension to the extracted dev_cpu_sync copy only.

This keeps the lab application, its models and all participant data out of Git.
Require unique source anchors to avoid a partially integrated third-party update.
"""
import shutil


def install(source, app):
    patched = {}

    def edit(file, before, after, count=1):
        path = app / file
        if path not in patched:
            patched[path] = path.read_text(encoding='utf-8')
        if patched[path].count(before) != count:
            raise ValueError(f'Unsupported p300_app-dev_cpu_sync: {file} near {before!r}')
        patched[path] = patched[path].replace(before, after)

    ui = 'ui/configuration_window.py'
    edit(ui, 'main_layout.setContentsMargins(70, 35, 70, 35)',
         'main_layout.setContentsMargins(24, 24, 24, 24)')
    edit(ui, 'Qt.ScrollBarPolicy.ScrollBarAlwaysOff', 'Qt.ScrollBarPolicy.ScrollBarAsNeeded')
    edit(ui, 'from ui.lsl_stream_controls import LSLStreamControls',
         'from ui.lsl_stream_controls import LSLStreamControls\nfrom p300_setup import PersonalSettings')
    edit(ui, '        experiment_group.setLayout(experiment_layout)',
         '        self.personal = PersonalSettings(self)\n'
         '        experiment_layout.addRow(self.personal)\n'
         '        experiment_group.setLayout(experiment_layout)')
    edit(ui, '                self.decoder_model_input.addItem("EEGNet", "eegnet")',
         '                self.decoder_model_input.addItem("EEGNet", "eegnet")\n'
         '                self.decoder_model_input.addItem("1. Калибровка SVM", "ts_calibration")\n'
         '                self.decoder_model_input.addItem("2. Набор • xDAWN + TS + SVM", "ts_svm")\n'
         '                self.decoder_model_input.setMinimumWidth(310)')
    edit(ui, "in ('eegnet', 'xlda'):", "in ('eegnet', 'xlda', 'ts_calibration', 'ts_svm'):", 2)
    edit(ui, '        paradigm_settings = {}',
         '        try:\n'
         '            paradigm_settings = self.personal.options(target_text)\n'
         '        except ValueError as exc:\n'
         '            QMessageBox.warning(self, "Калибровка", str(exc))\n'
         '            return')
    controller = 'core/controller.py'
    # A local LSL publisher and the screen use the same monotonic clock.
    # Preserve the recorded time base instead of estimating it over loopback.
    receiver = 'services/lsl_receiver.py'
    edit(receiver, 'from services.lsl_timestamp_fix import TimestampMapper',
         'from services.lsl_timestamp_fix import TimestampMapper, local_host')
    edit(receiver, '                inlet = StreamInlet(matches[0], max_buflen=10, recover=False,',
         """                same_clock = (self.selection.get('shared_local_clock', False)
                              and local_host(matches[0].hostname()) and not fix)
                inlet = StreamInlet(matches[0], max_buflen=10, recover=False,""")
    edit(receiver, 'processing_flags=0 if fix else proc_clocksync',
         'processing_flags=0 if fix or same_clock else proc_clocksync')
    edit(receiver, "                if fix:\n                    self.metadata['timestamp_fix'] = dict(fix)",
         """                if same_clock:
                    self.metadata['clock_mode'] = 'local_lsl'
                if fix:
                    self.metadata['timestamp_fix'] = dict(fix)""")
    edit(ui, '        settings = SessionSettings(',
         """        if self.decoder_model_input.currentData() in ('ts_calibration', 'ts_svm'):
            stream['shared_local_clock'] = True
        settings = SessionSettings(""")
    edit(controller, '        self.configuration_window.configuration_submitted.connect(',
         '        self.configuration_window.personal.bind(self.logger.session_directory.parent,\n'
         '                                                self.participant.participant_id)\n'
         '        self.configuration_window.configuration_submitted.connect(')
    edit(controller, '            runtime = ParticipantRuntime(',
         '            runtime_config["session_folder"] = str(self.logger.session_directory)\n'
         '            runtime = ParticipantRuntime(')
    edit(controller, '            self.configuration_window.show()\n\n            message = (',
         '            if result == "completed" and self.session_settings.decoder_backend == "ts_calibration":\n'
         '                win = self.configuration_window\n'
         '                win.decoder_model_input.setCurrentIndex(win.decoder_model_input.findData("ts_svm"))\n'
         '                win.target_text_input.clear()\n'
         '                win.target_text_input.setPlaceholderText("Введите фразу для проверки")\n'
         '                win.show()\n'
         '                QMessageBox.information(win, "Калибровка", "Профиль сохранён и выбран. Укажите новую фразу.")\n'
         '                return\n'
         '            self.configuration_window.show()\n\n            message = (')
    runtime = 'runtime/participant_runtime.py'
    edit(runtime, 'from services.eeg_decoder import LiveDecoder',
         'from services.eeg_decoder import LiveDecoder\nfrom pathlib import Path\n'
         'from p300_stream import Stream, RUN, CAL')
    edit(runtime, "            if self.inference_session and backend in ('xlda', 'eegnet'):",
         """            if self.inference_session and backend in (CAL, RUN):
                layout = self.config['paradigms']['flashing']
                folder = Path(self.config['session_folder'])
                trace = folder / 'decoder_trace' if self.session_settings.get('edf_recording_enabled') else None
                self.inference_session = Stream(backend, layout, layout.get('svm_profile'), trace)
            if self.inference_session and backend in ('xlda', 'eegnet'):""")
    edit(runtime, '        self._runtime_start_ns = time.perf_counter_ns()',
         '        self._runtime_start_ns = time.perf_counter_ns()\n        outcome = "aborted"')
    edit(runtime, '            return self._run_selected_paradigm()',
         '            outcome = self._run_selected_paradigm()\n            return outcome')
    edit(runtime, '            pygame.quit()',
         """            pygame.quit()
            if isinstance(self.inference_session, Stream):
                self.inference_session.close(outcome == 'completed')
                if backend == CAL and outcome == 'completed':
                    session = self.inference_session
                    session.decoder.save(folder / 'calibration.npz', session.metadata,
                                         len(self._get_target_text()[0]))""")
    # Keep profiles and prompts separate from a spelling task. The bridge only
    # sees standard flashing events once an actual prediction session starts.
    edit(runtime, '        self.event_callback(\n            event_type,\n            enriched_payload,',
         '        if self.session_settings.get("decoder_backend") == CAL:\n'
         '            event_type = "calibration_" + event_type\n'
         '        self.event_callback(\n            event_type,\n            enriched_payload,')
    for file in ('p300_setup.py', 'p300_riemann.py', 'p300_stream.py', 'p300_replay.py'):
        shutil.copyfile(source / file, app / file)
    shutil.copyfile(source / 'P300_SVM.txt', app.parent / 'P300_SVM.txt')
    for path, content in patched.items():
        compile(content, str(path), 'exec')
        path.write_text(content, encoding='utf-8')
