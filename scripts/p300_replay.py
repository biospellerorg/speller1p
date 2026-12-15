"""Causal EDF reconstruction for a NeoRec recording with external SYNC markers.

Usage: python p300_replay.py record.edf session_dir new_output_dir
No classifier labels outside the calibration prefix. Only elapsed time is compressed.
"""
import argparse
from pathlib import Path
import json

import numpy as np
import pyedflib
from p300_stream import Stream, CAL, RUN, identity, verify, FIELDS


def read_record(edf, folder):
    layout = json.loads((folder / 'config_snapshot.json').read_text(encoding='utf-8')
                        )['participant_runtime']['paradigms']['flashing']
    with pyedflib.EdfReader(str(edf)) as reader:
        times, _, desc = reader.readAnnotations()
        sync = {d[4:]: t for t, d in zip(times, desc) if d.startswith('LSL SYNC_')}
        rate = reader.getSampleFrequencies()
        if not np.all(rate == rate[0]):
            raise ValueError('Mixed channel rates')
        metadata = dict(sample_rate=float(rate[0]), labels=reader.getSignalLabels(),
                        units=[reader.getPhysicalDimension(i) for i in range(len(rate))])
        data = np.column_stack([reader.readSignal(i) for i in range(len(rate))])
    markers, events, truth = [], [], []
    with (folder / 'events.jsonl').open(encoding='utf-8') as log:
        for line in log:
            e = json.loads(line)
            p, kind = e['payload'], e['event_type']
            if kind == 'sync' and p['marker'] in sync:
                markers.append((p['runtime_time_ms'] / 1000, sync[p['marker']]))
            if kind == 'target_started':
                if p['target_index'] != len(truth):
                    raise ValueError('Expected one continuous copy-spelling run')
                truth.append(p['target_item']['label'])
            if kind not in ('stimulus_started', 'stimulation_finished'):
                continue
            if len(markers) < 10:
                raise ValueError('Need 10 common markers before the first flash')
            # No global regression using future SYNC events or reference letters.
            slope, offset = np.polyfit(*np.array(markers[-120:]).T, 1)
            t = float(slope * p['runtime_time_ms'] / 1000 + offset)
            if (events and t <= events[-1][0]) or not 0 < t < len(data) / rate[0]:
                raise ValueError('Event outside recording or out of order')
            events.append((t, kind, p))
    return layout, metadata, data, events, truth, len(markers)


def feed(session, data, metadata, events, start, end, size):
    session.configure_stream(metadata)
    fs = metadata['sample_rate']
    cursor, results = 0, []
    for pos in range(start, end, size):
        stop = min(pos + size, end)
        while cursor < len(events) and events[cursor][0] <= (stop - 1) / fs:
            session.receive_event(*events[cursor])
            cursor += 1
        session.receive_chunk(data[pos:stop], np.arange(pos, stop) / fs)
        if session.failure:
            raise RuntimeError(session.failure)
        results.extend(session.drain_decisions())
    if cursor != len(events) or session.pending:
        raise ValueError('Incomplete run')
    session.close(True)
    return results


def evaluate(edf, folder, out, calibration=12):
    layout, meta, x, events, truth, count = read_record(edf, folder)
    if not 8 <= calibration < len(truth):
        raise ValueError('Need at least 8 calibration symbols and a disjoint test set')
    out.mkdir(parents=True, exist_ok=False)
    profile = out / 'calibration.npz'
    train = [e for e in events if e[2]['target_index'] < calibration]
    test = []
    for t, kind, p in events[len(train):]:
        # Redact targets before the data even enters the inference path.
        clean = {k: p[k] for k in FIELDS if k in p}
        clean['target_index'] -= calibration
        test.append((t, kind, clean))
    fs = meta['sample_rate']
    split = round((train[-1][0] + 1.0) * fs)
    if split >= (test[0][0] - 0.1) * fs:
        raise ValueError('No gap between calibration and evaluation')
    cal = Stream(CAL, layout)
    feed(cal, x, meta, train, 0, split, 128)
    cal.decoder.save(profile, meta, calibration)
    print('Calibration complete', calibration, flush=True)
    results = []
    for size in (32, 257):
        stream = Stream(RUN, layout, profile, out / 'trace' if size == 32 else None)
        decisions = feed(stream, x, meta, test, split, len(x), size)
        if [d['target_index'] for d in decisions] != list(range(len(truth)-calibration)):
            raise ValueError('Missing or duplicate decisions')
        results.append(decisions)
        print('Chunk size', size, 'decisions', len(decisions), flush=True)
    first, second = results
    if list(map(identity, first)) != list(map(identity, second)):
        raise ValueError('Chunk-dependent prediction or score')
    n = verify(out / 'trace')
    correct = sum(d['predicted_label'] == y for d, y in zip(first, truth[calibration:]))
    report = dict(source='EDF, past SYNC only; original LSL sample timestamps unavailable',
                  markers=count, calibration=calibration, test=n, correct=correct,
                  accuracy=correct / n, repetitions=layout['num_sequences'],
                  test_flashes=sum(d['epochs'] for d in first),
                  chunk_sizes=[32, 257], different_scores=0, different_decisions=0,
                  trace_replay_matches=n)
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('edf', 'folder', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--calibration', type=int, default=12)
    evaluate(**vars(parser.parse_args()))
