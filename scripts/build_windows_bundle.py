"""Build a self-contained Windows x64 release from Git and the lab's P300 archive."""

import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import tomllib
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from windows_bundle.kenlm_assets import CACHE_NAME, DEFAULT_CACHE, FILES, prepare_kenlm

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "scripts" / "windows_bundle"
PYTHON_VERSION = "3.12.10"
PYTHON_URL = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip"
PYTHON_SHA256 = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"
P300_RUNTIME = {"main.py", "config", "core", "models", "paradigms", "runtime", "services", "storage", "training", "ui"}
P300_REQUIRED = {"main.py", "config/defaults.json", "models/xlda/model.joblib", "models/eegnet/model.pt"}


def copy_p300(archive_path: Path, destination: Path) -> list[str]:
    with ZipFile(archive_path) as archive:
        mains = [PurePosixPath(name).parent for name in archive.namelist() if name.endswith("/main.py") or name == "main.py"]
        roots = [path for path in mains if (path / "config/defaults.json").as_posix() in archive.namelist()]
        if len(roots) != 1:
            raise ValueError("Expected one P300 application with main.py and config/defaults.json")
        root = roots[0]
        names = set(archive.namelist())
        missing = sorted(name for name in P300_REQUIRED if (root / name).as_posix() not in names)
        if missing:
            raise ValueError(f"Missing P300 files: {', '.join(missing)}")
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if info.is_dir() or not path.is_relative_to(root) or path == root:
                continue
            relative = path.relative_to(root)
            if relative.parts[0] not in P300_RUNTIME:
                continue
            if any(part == ".." or ":" in part or "\\" in part for part in relative.parts):
                raise ValueError(f"Invalid path in P300 archive: {info.filename}")
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)

        requirements = []
        for name in ("requirements.txt", "requirements-cpu.txt", "requirements-correction.txt"):
            lines = archive.read((root / name).as_posix()).decode("utf-8-sig").splitlines()
            requirements.extend(line.strip() for line in lines if line.strip() and not line.lstrip().startswith(("#", "-")))
        # The participant UI imports QtCore and QtWidgets only. Essentials also
        # supplies the Windows platform plugin without the WebEngine binaries.
        return list(dict.fromkeys(
            "PySide6-Essentials" + requirement[len("PySide6"):] if requirement.startswith("PySide6>=")
            else requirement for requirement in requirements
        ))


def build_bundle(p300_archive: Path, windows_python: Path | None, output: Path, *,
                 kenlm_wheel: Path | None = None, kenlm_cache: Path = DEFAULT_CACHE) -> None:
    if kenlm_wheel is not None:
        if not kenlm_wheel.is_file() or not (
            kenlm_wheel.name.startswith("kenlm-") and kenlm_wheel.name.endswith("-cp312-cp312-win_amd64.whl")
        ):
            raise ValueError("Expected a KenLM wheel for CPython 3.12 and Windows x64")
        prepare_kenlm(kenlm_cache)
    with tempfile.TemporaryDirectory(prefix="biospeller-windows-") as temp:
        stage = Path(temp) / "BioSpeller-Windows"
        stage.mkdir()
        speller = stage / "speller1p"
        source = subprocess.check_output(["git", "archive", "--format=zip", "HEAD"], cwd=ROOT)
        with ZipFile(io.BytesIO(source)) as archive:
            archive.extractall(speller)
        requirements = copy_p300(p300_archive, stage / "p300_app")
        requirements.extend(tomllib.loads((speller / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"])
        if kenlm_wheel is not None:
            requirements.append(kenlm_wheel.resolve().as_uri())
            cache = speller / "models" / "kenlm" / CACHE_NAME
            cache.mkdir(parents=True, exist_ok=True)
            for name in (*FILES, "files.json"):
                shutil.copy2(kenlm_cache / name, cache / name)
            shutil.copyfile(SUPPORT / "APACHE-2.0.txt", cache / "LICENSE.txt")

        if windows_python is None:
            with urlopen(PYTHON_URL, timeout=60) as response:
                interpreter = response.read()
        else:
            interpreter = windows_python.read_bytes()
        if hashlib.sha256(interpreter).hexdigest() != PYTHON_SHA256:
            raise ValueError(f"Expected the official Python {PYTHON_VERSION} Windows x64 embeddable ZIP")
        runtime = stage / "python"
        with ZipFile(io.BytesIO(interpreter)) as archive:
            archive.extractall(runtime)
        (runtime / "python312._pth").write_text(
            "python312.zip\n.\n..\\speller1p\n..\\speller1p\\stimulus_kit\n"
            "..\\speller1p\\stimulus_kit\\examples\n..\\p300_app\n..\nLib\\site-packages\nimport site\n",
            encoding="ascii",
        )
        requirements_path = Path(temp) / "requirements.txt"
        requirements_path.write_text("\n".join(requirements) + "\n", encoding="utf-8")
        subprocess.run([
            "uv", "--no-config", "pip", "install", "--only-binary", ":all:",
            "--target", str(runtime / "Lib" / "site-packages"), "--python", sys.executable,
            "--python-version", PYTHON_VERSION, "--python-platform", "x86_64-pc-windows-msvc",
            "--index", "https://download.pytorch.org/whl/cpu", "-r", str(requirements_path),
        ], check=True)
        # pylsl loads its DLL in a separate process that never imports Qt.
        # The directory of python.exe is on the Windows DLL search path.
        qt = runtime / "Lib" / "site-packages" / "PySide6"
        for name in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_codecvt_ids.dll",
                     "concrt140.dll", "vcomp140.dll"):
            shutil.copy2(qt / name, runtime / name)
        for name in ("start.bat", "launch.py", "README.txt"):
            shutil.copyfile(SUPPORT / name, stage / name)

        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="biospeller-output-", dir=output.parent) as temp_output:
            pending = Path(temp_output) / output.name
            with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=3) as archive:
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(stage.parent))
            pending.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p300-zip", type=Path, required=True, help="Path to p300_app-dev_cpu_sync.zip")
    parser.add_argument("--python-zip", type=Path, help="Optional local copy of the official embeddable Python ZIP")
    parser.add_argument("--kenlm-wheel", type=Path, help="Include this Windows x64 CPython 3.12 KenLM wheel and the Russian model")
    parser.add_argument("--kenlm-cache", type=Path, default=DEFAULT_CACHE, help="Directory containing the cached KenLM model files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_name = "BioSpeller-Windows-KenLM.zip" if args.kenlm_wheel else "BioSpeller-Windows.zip"
    output = args.output or ROOT / "dist" / default_name
    build_bundle(args.p300_zip, args.python_zip, output, kenlm_wheel=args.kenlm_wheel, kenlm_cache=args.kenlm_cache)
    print(output.resolve())


if __name__ == "__main__":
    main()
