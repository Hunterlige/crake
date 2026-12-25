"""Crake's build backend: uv_build, and the compiled loops of `native/` beside it.

uv_build packs only Python, so this puts the library in the package before it runs, and
names the platform in the wheel after. Without Rust, or on a platform that the loops don't
support, the package is the same without them. `python native/build_crake.py` builds the
library alone.
"""

import base64
import csv
import hashlib
import importlib
import io
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

NATIVE = Path(__file__).parent
LIBRARY = NATIVE.parent / "crake/native/libcrake_native.dylib"
# The oldest macOS with `BLASSetThreading`.
MACOS = 15
TAG = f"py3-none-macosx_{MACOS}_0_arm64"


def build_library() -> bool:
    """Whether there is one now. Fails if Rust is there but the build fails."""
    LIBRARY.unlink(missing_ok=True)
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        reason = "they need Apple silicon"
    elif int(platform.mac_ver()[0].split(".")[0]) < MACOS:
        reason = f"they need macOS {MACOS}"
    elif not (cargo := shutil.which("cargo")):
        reason = "there is no cargo"
    else:
        target = NATIVE / "target"
        subprocess.run(
            [cargo, "build", "--release", "--locked", "--target-dir", str(target)],
            cwd=NATIVE,
            env=os.environ | {"MACOSX_DEPLOYMENT_TARGET": f"{MACOS}.0"},
            check=True,
            # A build backend's standard output is not for messages.
            stdout=sys.stderr,
        )
        # Replaced and not rewritten, which would crash processes that have it loaded.
        new = LIBRARY.with_suffix(".new")
        shutil.copyfile(target / "release" / LIBRARY.name, new)
        new.replace(LIBRARY)
        return True
    print(f"crake without its compiled loops: {reason}", file=sys.stderr)
    return False


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    built = build_library()
    name = _uv_build().build_wheel(wheel_directory, config_settings, metadata_directory)
    return _name_platform(Path(wheel_directory) / name) if built else name


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    build_library()
    return _uv_build().build_editable(
        wheel_directory, config_settings, metadata_directory
    )


def build_sdist(
    sdist_directory: str, config_settings: dict[str, Any] | None = None
) -> str:
    return _uv_build().build_sdist(sdist_directory, config_settings)


def _uv_build() -> ModuleType:
    # Only build environments have it.
    return importlib.import_module("uv_build")


def _name_platform(wheel: Path) -> str:
    named = wheel.with_name(wheel.name.replace("py3-none-any", TAG))
    with zipfile.ZipFile(wheel) as old, zipfile.ZipFile(named, "w") as new:
        info = next(n for n in old.namelist() if n.endswith(".dist-info/WHEEL"))
        tagged = old.read(info).replace(b"py3-none-any", TAG.encode())
        tagged = tagged.replace(b"Root-Is-Purelib: true", b"Root-Is-Purelib: false")
        for item in old.infolist():
            content = old.read(item)
            if item.filename == info:
                content = tagged
            elif item.filename.endswith(".dist-info/RECORD"):
                content = _record(content.decode(), info, tagged)
            new.writestr(item, content, zipfile.ZIP_DEFLATED)
    wheel.unlink()
    return named.name


def _record(record: str, changed: str, content: bytes) -> bytes:
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode()
    out = io.StringIO()
    rows = csv.writer(out, lineterminator="\n")
    for row in csv.reader(io.StringIO(record)):
        if row[0] == changed:
            row = [changed, f"sha256={digest.rstrip('=')}", len(content)]
        rows.writerow(row)
    return out.getvalue().encode()


if __name__ == "__main__":
    build_library()
