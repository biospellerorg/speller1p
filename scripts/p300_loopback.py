"""Pass a previously captured decoder input through local LSL and compare every score.

Use only on an isolated machine. LSLAPICFG must be the repository's loopback file.
A trace contains EEG. This check is deliberately opt-in, never started by the UI.
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def run(source, destination):
    cfg = Path(__file__).resolve().parents[1] / 'tests' / 'lsl_local.cfg'
    if Path(os.environ.get('LSLAPICFG', '')).resolve() != cfg.resolve() or not cfg.is_file():
        raise ValueError('Set LSLAPICFG to tests/lsl_local.cfg before starting this process.')
    sys.path.insert(0, str(cfg.parents[2] / 'p300_app'))
    from pylsl import StreamInfo, StreamOutlet
    from services.lsl_receiver import LSLReceiver
    from p300_stream import Stream, RUN, identity, verify

    records = [json.loads(line) for line in (source / 'order.jsonl').read_text(encoding='utf-8').splitlines()]
    if records[0][0] != 'stream' or records[-1] != ['end']:
        raise ValueError('Need one complete input trace')
    meta = records[0][1]
    expected = [r[1:] for r in records if r[0] == 'decision']
    events = [r[1:] for r in records if r[0] == 'event']
    layout = json.loads((source / 'layout.json').read_text(encoding='utf-8'))
    session = Stream(RUN, layout, source / 'profile.npz', destination)
    count = len(meta['labels'])
    name = f'BioSpellerLoopback-{os.getpid()}'
    info = StreamInfo(name, 'EEG', count, meta['sample_rate'], 'double64', name)
    channels = info.desc().append_child('channels')
    for label, unit in zip(meta['labels'], meta['units']):
        channel = channels.append_child('channel')
        channel.append_child_value('label', label)
        channel.append_child_value('unit', unit)
    outlet = StreamOutlet(info)
    received = 0

    def receive(samples, timestamps):
        nonlocal received
        session.receive_chunk(samples, timestamps)
        received += len(samples)

    receiver = LSLReceiver({'name': name, 'shared_local_clock': True}, eeg_buffer=session.eeg_buffer,
                           on_stream=session.configure_stream, on_chunk=receive)
    raw = np.memmap(source / 'input.f64', dtype='<f8', mode='r').reshape(-1, count + 1)
    actual = []
    cursor = 0
    receiver.start()
    completed = False
    try:
        deadline = time.monotonic() + 15
        while not session.metadata or not outlet.have_consumers():
            if time.monotonic() > deadline:
                raise TimeoutError(receiver.snapshot()[0])
            time.sleep(.02)
        if session.metadata.get('clock_mode') != 'local_lsl':
            raise ValueError('This test needs a local publisher and shared LSL clock')
        for pos in range(0, len(raw), 1024):
            block = raw[pos:pos + 1024]
            while cursor < len(events) and events[cursor][0] <= block[-1, 0]:
                session.receive_event(*events[cursor])
                cursor += 1
            outlet.push_chunk(block[:, 1:].copy(), timestamp=block[:, 0].tolist())
            deadline = time.monotonic() + 5
            while received < pos + len(block):
                if session.failure or time.monotonic() > deadline:
                    raise RuntimeError(session.failure or receiver.snapshot()[0])
                time.sleep(.001)
            actual.extend(identity(d) for d in session.drain_decisions())
            if session.failure:
                raise RuntimeError(session.failure)
        completed = (received == len(raw) and cursor == len(events) and bool(expected) and actual == expected)
    finally:
        receiver.stop()
        session.close(completed)
    if not completed:
        raise ValueError('Mismatch in samples, events, flash scores, candidates or choices')
    print(f'LSL samples: {received}, matched decisions: {verify(destination)}')


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
