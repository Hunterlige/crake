import importlib
import logging
import os
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from crake import native
from crake.models.blocks import Block, GatedLogScale, LogScale, QASSMax
from crake.native.sdm import BlockWeights

SOURCES = Path(__file__).parents[1] / "native/src"
compiled_only = pytest.mark.skipif(
    native.library() is None, reason="no compiled loops here"
)


@compiled_only
def test_the_library_is_up_to_date():
    built = native.LIBRARY.stat().st_mtime
    changed = [f.name for f in SOURCES.rglob("*.rs") if f.stat().st_mtime > built]
    assert not changed, "run `python native/build_crake.py`"


@pytest.fixture
def install_without(tmp_path, monkeypatch):
    """The package as it is where the library is missing."""
    monkeypatch.setattr(native, "LIBRARY", tmp_path / native.LIBRARY.name)
    monkeypatch.delenv(native.MODE, raising=False)
    native._load.cache_clear()
    yield native.LIBRARY
    native._load.cache_clear()


def test_a_missing_library_is_logged_once(install_without, caplog):
    with caplog.at_level(logging.INFO):
        assert native.library() is None
        assert native.library() is None
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "this install has none" in caplog.text


def test_a_library_for_another_platform_is_logged(install_without, caplog):
    install_without.write_bytes(b"not a library")
    assert native.library() is None
    assert len(caplog.records) == 1


def test_a_cpu_without_the_instructions_is_logged(install_without, monkeypatch, caplog):
    loops = SimpleNamespace(crake_instructions=lambda: None)
    monkeypatch.setattr(native.ctypes, "CDLL", lambda path: loops)
    assert native.library() is None
    assert "this CPU has no AVX2 and FMA" in caplog.text


def test_the_environment_forces_either_path(install_without, monkeypatch, caplog):
    monkeypatch.setenv(native.MODE, "0")
    assert native.library() is None
    assert not caplog.records
    monkeypatch.setenv(native.MODE, "1")
    with pytest.raises(RuntimeError, match="can't run here"):
        native.library()
    with pytest.raises(RuntimeError, match="too narrow"):
        native.unsupported("a network", "too narrow")


@pytest.mark.parametrize("rows", [1, 31, 5000, 70_000])
@pytest.mark.parametrize("context", [1, 1000, 100_000])
def test_a_fit_is_split_into_whole_jobs_for_every_thread(rows, context):
    units = list(native.fit_units(rows, context))
    assert [r for unit in units for r in unit] == list(range(rows))
    full = {len(unit) for unit in units[:-1]}
    assert len(full) <= 1
    assert all(size % (32 * torch.get_num_threads()) == 0 for size in full)


def test_units_follow_the_number_of_threads():
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        units = native.units(100, 10)
        assert next(units) == range(40)
        torch.set_num_threads(2)
        assert [*units] == [range(40, 60), range(60, 80), range(80, 100)]
    finally:
        torch.set_num_threads(before)


def test_only_what_rust_expects_gets_a_pointer():
    x = torch.zeros(3, 4)
    assert native.pointer(x, 3, 4) == x.data_ptr()
    for wrong in (x.mT, x.double(), x[:2]):
        with pytest.raises(ValueError, match="expected contiguous float32"):
            native.pointer(wrong, 3, 4)


def kumo_block(scaling):
    return Block(
        128, 4, torch.nn.RMSNorm, context_norm=True, scaling=scaling, head_norm=True
    )


def tabicl_block(scaling, *, bias):
    norm = partial(torch.nn.LayerNorm, bias=bias)
    return Block(128, 8, norm, context_norm=False, scaling=scaling)


BLOCKS = {
    "kumo column": lambda: kumo_block(None),
    "kumo row": lambda: kumo_block(GatedLogScale(32, 4)),
    "kumo context": lambda: kumo_block(LogScale(4)),
    "tabicl column": lambda: tabicl_block(None, bias=True),
    "tabicl context": lambda: tabicl_block(QASSMax(16, 8), bias=False),
}


@compiled_only
@pytest.mark.parametrize("name", BLOCKS)
@torch.inference_mode()
def test_a_compiled_block_equals_pytorch(name):
    generator = torch.Generator().manual_seed(0)
    block = BLOCKS[name]()
    for parameter in block.parameters():
        parameter.normal_(std=0.2, generator=generator)
    context, x = (torch.randn(n, 128, generator=generator) for n in (77, 45))
    keys, values = stored = block.store(context)
    expected = block(x, stored, lambda: None)
    # Of [rows, heads, channels], the loops keep keys as [heads, channels, rows] and values
    # as [heads, rows, channels].
    expected_keys = keys.movedim(-3, -1).contiguous()
    expected_values = values.transpose(-3, -2).contiguous()

    loops = native.library()
    assert loops
    # Kept in a name: the block holds only its tensors' addresses.
    weights = BlockWeights(block)
    ours, _factor = weights.scaled(len(context))
    keys, values = torch.empty_like(expected_keys), torch.empty_like(expected_values)
    size, address = native.ctypes.c_size_t, native.ctypes.c_void_p
    for threads in (1, 3):
        loops.sdm_block_store(
            native.ctypes.byref(ours),
            size(len(context)),
            address(native.pointer(context, 77, 128)),
            address(keys.data_ptr()),
            address(values.data_ptr()),
            size(threads),
        )
        torch.testing.assert_close(keys, expected_keys, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(values, expected_values, atol=2e-6, rtol=2e-6)
        for rows in (1, 3, 45):
            out = x[:rows].clone()
            loops.sdm_block_run(
                native.ctypes.byref(ours),
                size(rows),
                address(out.data_ptr()),
                size(len(context)),
                address(keys.data_ptr()),
                address(values.data_ptr()),
                size(threads),
            )
            torch.testing.assert_close(out, expected[:rows], atol=1e-5, rtol=1e-5)


@pytest.fixture
def build_crake(monkeypatch, tmp_path):
    # The build backend is not part of the package.
    monkeypatch.syspath_prepend(str(SOURCES.parent))
    build_crake = importlib.import_module("build_crake")
    monkeypatch.setattr(build_crake, "LIBRARY", tmp_path / native.LIBRARY.name)
    monkeypatch.delenv(native.MODE, raising=False)
    return build_crake


@pytest.mark.parametrize("reason", ["platform", "environment", "no Rust", "old Rust"])
def test_the_package_builds_without_a_library_elsewhere(
    build_crake, monkeypatch, tmp_path, reason
):
    if reason == "platform":
        monkeypatch.setattr(build_crake.platform, "machine", lambda: "riscv64")
    elif reason == "environment":
        monkeypatch.setenv(native.MODE, "0")
    else:
        found = "cargo" if reason == "old Rust" else None
        monkeypatch.setattr(build_crake, "_unsupported", lambda: None)
        monkeypatch.setattr(build_crake.shutil, "which", lambda name: found)
        monkeypatch.setattr(build_crake, "_version", lambda cargo: (1, 88))
    build_crake.LIBRARY.write_bytes(b"built elsewhere")
    assert not build_crake.build_library()
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("linker", [None, "/usr/bin/cc"])
def test_a_failed_build_is_forgiven_only_without_a_linker(
    build_crake, monkeypatch, capsys, linker
):
    found = {"cargo": "cargo", "cc": linker}
    monkeypatch.setattr(build_crake, "_unsupported", lambda: None)
    monkeypatch.setattr(build_crake, "_version", lambda cargo: build_crake.RUST)
    monkeypatch.setattr(build_crake.shutil, "which", found.get)
    monkeypatch.setattr(
        build_crake.subprocess,
        "run",
        lambda command, **_: subprocess.CompletedProcess(command, 101),
    )
    if linker:
        with pytest.raises(subprocess.CalledProcessError):
            build_crake.build_library()
    else:
        assert not build_crake.build_library()
        assert "there is no cc" in capsys.readouterr().err


def test_a_linux_wheel_names_the_glibc_it_needs(build_crake, monkeypatch):
    monkeypatch.setattr(build_crake.sys, "platform", "linux")
    monkeypatch.setattr(build_crake.platform, "machine", lambda: "x86_64")
    build_crake.LIBRARY.write_bytes(b"\0GLIBC_2.2.5\0GLIBC_2.28\0GLIBC_2.4\0")
    assert build_crake._tag() == "py3-none-manylinux_2_28_x86_64"
