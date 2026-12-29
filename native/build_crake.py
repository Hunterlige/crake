"""Crake's build backend: uv_build, and the compiled loops of `native/` beside it.

uv_build packs only Python, so this puts the library in the package before it runs, and
names the platform in the wheel after. Without Rust or a C linker, or on a platform that
the loops don't support, the package is the same without them.
`python native/build_crake.py` builds the library alone.
"""

import base64
import csv
import hashlib
import importlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

NATIVE = Path(__file__).parent
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
LIBRARY = NATIVE.parent / f"crake/native/libcrake_native{SUFFIX}"
# The oldest macOS with `BLASSetThreading`.
MACOS = 15
# The oldest Rust with AVX-512.
RUST = (1, 89)


def build_library() -> bool:
    """Whether there is one now. Fails if the build does, unless a linker is missing."""
    LIBRARY.unlink(missing_ok=True)
    cargo = shutil.which("cargo")
    if reason := _unsupported():
        pass
    elif not cargo:
        reason = "there is no cargo"
    elif _version(cargo) < RUST:
        reason = f"they need Rust {RUST[0]}.{RUST[1]}"
    else:
        target = NATIVE / "target"
        build = subprocess.run(
            [cargo, "build", "--release", "--locked", "--target-dir", str(target)],
            cwd=NATIVE,
            env=os.environ | {"MACOSX_DEPLOYMENT_TARGET": f"{MACOS}.0"},
            check=False,
            # A build backend's standard output is not for messages.
            stdout=sys.stderr,
        )
        if build.returncode == 0:
            # Replaced and not rewritten, which would crash processes that have it loaded.
            new = LIBRARY.with_suffix(".new")
            shutil.copyfile(target / "release" / LIBRARY.name, new)
            new.replace(LIBRARY)
            return True
        # Not checked before, since Cargo's settings can name another linker.
        if shutil.which("cc"):
            build.check_returncode()
        reason = "Rust needs a C linker, and there is no cc; install gcc or clang"
    print(f"crake without its compiled loops: {reason}", file=sys.stderr)
    return False


def _unsupported() -> str | None:
    """Why this machine can't build them, if it can't."""
    if os.environ.get("CRAKE_NATIVE") == "0":
        return "CRAKE_NATIVE is 0"
    match sys.platform, platform.machine():
        case "darwin", "arm64":
            if int(platform.mac_ver()[0].split(".")[0]) < MACOS:
                return f"they need macOS {MACOS}"
        case "linux", "x86_64":
            if platform.libc_ver()[0] != "glibc":
                return "they need glibc"
        case _:
            return "they need Apple silicon, or x86-64 with Linux"
    return None


def _version(cargo: str) -> tuple[int, ...]:
    out = subprocess.run(
        [cargo, "--version"], cwd=NATIVE, stdout=subprocess.PIPE, check=True, text=True
    ).stdout
    # "cargo 1.89.0 (c24e10642 2025-06-23)"
    return tuple(int(part) for part in out.split()[1].split(".")[:2])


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


def _tag() -> str:
    if sys.platform == "darwin":
        return f"py3-none-macosx_{MACOS}_0_arm64"
    # The newest version of glibc that the library asks for by name.
    asked = re.findall(rb"GLIBC_2\.(\d+)", LIBRARY.read_bytes())
    return f"py3-none-manylinux_2_{max(map(int, asked))}_{platform.machine()}"


def _name_platform(wheel: Path) -> str:
    tag = _tag()
    named = wheel.with_name(wheel.name.replace("py3-none-any", tag))
    with zipfile.ZipFile(wheel) as old, zipfile.ZipFile(named, "w") as new:
        info = next(n for n in old.namelist() if n.endswith(".dist-info/WHEEL"))
        tagged = old.read(info).replace(b"py3-none-any", tag.encode())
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
