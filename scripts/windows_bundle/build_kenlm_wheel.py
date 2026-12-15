"""Cross-compile the official KenLM Python module for Windows x64 using Zig 0.15.2."""

import argparse
from base64 import urlsafe_b64encode
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

KENLM_VERSION = "0.3.0"
TAG = "cp312-cp312-win_amd64"
SOURCE_URL = ("https://files.pythonhosted.org/packages/02/6e/"
              "f4e159cef39ea4ef2244b4aa32857d447d60a5d0ee269e1b1f8d3723c03e/kenlm-0.3.0.tar.gz")
SOURCE_SHA = "c4628bb9fb63c8a6f9240035b8b037385cfc404cb72e933cf48878291edac1e8"
PYTHON_URL = "https://www.nuget.org/api/v2/package/python/3.12.10"
PYTHON_SHA = "0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8"


def read_verified(path: Path | None, url: str, sha256: str) -> bytes:
    if path is None:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Checksum mismatch: {path or url}")
    return data


def write_wheel(output: Path, extension: Path, source: Path) -> None:
    meta = f"kenlm-{KENLM_VERSION}.dist-info"
    files = {
        extension.name: extension.read_bytes(),
        f"{meta}/METADATA": f"Metadata-Version: 2.1\nName: kenlm\nVersion: {KENLM_VERSION}\n\n".encode("ascii"),
        f"{meta}/WHEEL": (f"Wheel-Version: 1.0\nGenerator: BioSpeller (Zig)\nRoot-Is-Purelib: false\n"
                          f"Tag: {TAG}\n").encode("ascii"),
    }
    for name in ("LICENSE", "COPYING", "COPYING.3", "COPYING.LESSER.3"):
        files[f"{meta}/licenses/{name}"] = (source / name).read_bytes()
    record = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as wheel:
        for name, data in files.items():
            digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode("ascii").rstrip("=")
            record.append(f"{name},sha256={digest},{len(data)}")
            wheel.writestr(name, data)
        filename = f"{meta}/RECORD"
        wheel.writestr(filename, "\n".join([*record, f"{filename},,"]) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional local copy of the official KenLM source archive")
    parser.add_argument("--python-nupkg", type=Path, help="Optional local copy of the official CPython NuGet package")
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    output = args.output_dir / f"kenlm-{KENLM_VERSION}-{TAG}.whl"
    with tempfile.TemporaryDirectory(prefix="kenlm-build-") as directory:
        work = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(read_verified(args.source, SOURCE_URL, SOURCE_SHA))) as archive:
            archive.extractall(work, filter="data")
        source = work / f"kenlm-{KENLM_VERSION}"
        with ZipFile(io.BytesIO(read_verified(args.python_nupkg, PYTHON_URL, PYTHON_SHA))) as archive:
            for name in archive.namelist():
                if name.startswith("tools/include/") or name == "tools/libs/python312.lib":
                    archive.extract(name, work)
        extension = work / "kenlm.cp312-win_amd64.pyd"
        files = [str(path.relative_to(source))
                 for pattern in ("lm/*.cc", "util/*.cc", "util/double-conversion/*.cc", "python/*.cc")
                 for path in sorted(source.glob(pattern)) if not path.name.endswith(("main.cc", "test.cc"))]
        subprocess.run([
            sys.executable, "-m", "ziglang", "c++", "-target", "x86_64-windows-gnu", "-shared", "-O2",
            "-std=c++14", "-DNDEBUG", "-DKENLM_MAX_ORDER=6", "-D_LIBCPP_ENABLE_CXX17_REMOVED_UNARY_BINARY_FUNCTION",
            "-I.", "-I" + str(work / "tools" / "include"), *files, "python/kenlm.cpp",
            str(work / "tools" / "libs" / "python312.lib"), "-lpsapi", "-o", str(extension),
        ], cwd=source, check=True)
        write_wheel(output, extension, source)
    print(output.resolve())


if __name__ == "__main__":
    main()
