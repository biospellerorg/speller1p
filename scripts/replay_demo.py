"""Offline operator demo using a de-identified P300 decoder trace."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_speller.epoch.plugins import list_plugins
from eeg_speller.evaluation.online import edit_distance
from eeg_speller.external.controller import ExternalSession, likelihood_vector
from eeg_speller.external.server import build_session_config
from eeg_speller.external.transport import MemoryTransport
from eeg_speller.llm.backends import bundled_qwen
from eeg_speller.physiology.base import PhysiologyObservation
from stimulus_kit.modules.p300_app_bridge.bridge import likelihood_from_top3


def replay(trace, mode, slow, folder):
    cfg, passport = build_session_config({
        "fast": {"backend": "ngram", "model_file": "lingua_ru4.npz"},
        "inference": {"plugin": mode},
        "slow": {"backend": "bundled_qwen" if slow else "off", "every_k_symbols": 21},
    })
    session = ExternalSession(cfg, "", folder, transport=MemoryTransport(), passport=passport)
    symbols = tuple(trace["symbols"])
    session.pending_keyboard = (symbols, (5, 10), "replay")
    session._apply_pending_keyboard()
    mapping = {s: s for s in symbols}
    raw = ""
    if slow:
        session.correction_thread.start()
    try:
        for index, event in enumerate(trace["events"]):
            top = event["top"]
            raw = raw[:-1] if top[0] == "⌫" else raw + session.typed[top[0]]
            signal = likelihood_from_top3(top, symbols, mapping)
            info = {"agreement": event["agreement"], "cell_margins": dict(zip(symbols, event["scores"], strict=True))}
            obs = PhysiologyObservation(index, likelihood_vector(signal, symbols), "likelihood",
                                        module_metrics={"info": info})
            prior = session._prior()[0]
            post = session.fusion.combine(prior, obs, model=session.fast, text=session.primary.value)
            if session.fusion.last_error:
                raise RuntimeError(session.fusion.last_error)
            key = session.detector.decide(post, len(session.primary.value)).symbol
            session._apply_symbol(key, post)
            session.secondary.synchronize(session.primary.value)
            print(f"{index + 1:2}   {raw:<26} {session.primary.value}", flush=True)
            if slow:
                session._request_correction(index)
                session.correction_queue.join()
        for correction in session.corrections:
            if not correction["accepted"]:
                raise RuntimeError(correction["reason"])
        return raw, session.primary.value, session.secondary.value, len(session.corrections)
    finally:
        if slow:
            session._flush_corrections(35)
        session.rec.close()
        session.transport.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="beam_search", choices=[p["id"] for p in list_plugins()])
    parser.add_argument("--no-qwen", action="store_true")
    args = parser.parse_args()
    slow = not args.no_qwen and bundled_qwen.available()
    trace = json.loads((ROOT / "data/demo_p300.json").read_bytes())
    reference = trace.pop("reference")
    print(f"BioSpeller · {args.mode} · запись оценок декодера P300")
    print("     Декодер                    Быстрая БЯМ")
    with TemporaryDirectory() as folder:
        raw, fast, corrected, calls = replay(trace, args.mode, slow, Path(folder))
    print(f"\nЗадание       {reference}")
    for label, text in (("Декодер", raw), ("Быстрая БЯМ", fast), ("После Qwen", corrected)):
        if label == "После Qwen" and not slow:
            continue
        print(f"{label:<13} {text:<26} CER {edit_distance(reference, text)/len(reference):.2%}")
    print(f"Проверок Qwen: {calls}" if slow else "Qwen выключена")


if __name__ == "__main__":
    main()
