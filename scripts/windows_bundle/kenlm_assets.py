"""Prepare the pinned KenLM cache used by the operator UI in an offline bundle."""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

MODEL_REPO = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"
MODEL_REVISION = "2329100508896c6d9b157019803ab5601e6f3406"
CACHE_NAME = MODEL_REPO.replace("/", "__")
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "models" / "kenlm" / CACHE_NAME
FILES = {
    "lm.binary": (1486935543, "01a8fba99ad0d5157e060ea7bee83adb7bc7025606e6f98a783da1413b6edbaf"),
    "unigrams.txt": (32849086, "e7c72ae916afa54951fe3bd6094c95e2895c1c7881a20e02ef640aa27cdb4874"),
}


def verify(path: Path, size: int, sha256: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == sha256


def prepare_kenlm(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "files.json"
    manifest.unlink(missing_ok=True)
    for name, (size, sha256) in FILES.items():
        target = folder / name
        if verify(target, size, sha256):
            continue
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/language_model/{name}"
        print(f"Downloading KenLM {name} ({size / 10**6:.0f} MB)", flush=True)
        with NamedTemporaryFile(dir=folder, prefix=name, suffix=".part", delete=False) as output:
            temporary = Path(output.name)
        try:
            request = Request(url, headers={"User-Agent": "BioSpeller-Windows/0.2"})
            with urlopen(request, timeout=90) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
            if not verify(temporary, size, sha256):
                raise ValueError(f"KenLM checksum or size mismatch: {name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    manifest.write_text(json.dumps({
        "repo": MODEL_REPO,
        "files": [f"language_model/{name}" for name in FILES],
        "license": "apache-2.0",
        "sha": MODEL_REVISION,
        "downloaded": date.today().isoformat(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    prepare_kenlm(parser.parse_args().cache)
