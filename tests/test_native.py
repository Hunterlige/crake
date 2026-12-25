import importlib
import logging
import os
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sdm")

from sdm.cache import Cache, KVCacheEntry
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.tabiclv2.block import TabICLv2TransformerBlock
from sdm.nn import GatedLogScale, LogScale

from crake import native
from crake.native import tabicl
from crake.native.sdm import BlockWeights

SOURCES = Path(__file__).parents[1] / "native/src"
compiled_only = pytest.mark.skipif(
    native.library() is None, reason="no compiled loops here"
)


@compiled_only
def test_the_library_is_up_to_date():
    built = native.LIBRARY.stat().st_mtime
    changed = [f.name for f in SOURCES.glob("*.rs") if f.stat().st_mtime > built]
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
    return KumoTabularTransformerBlock(128, 4, query_scaling=scaling)


BLOCKS = {
    "kumo column": lambda: kumo_block(None),
    "kumo row": lambda: kumo_block(GatedLogScale(32, 4, 64)),
    "kumo context": lambda: kumo_block(LogScale(4)),
    "tabicl column": lambda: TabICLv2TransformerBlock(
        128, 8, norm_bias=True, qassmax=False
    ),
    "tabicl context": lambda: TabICLv2TransformerBlock(
        128, 8, norm_bias=False, qassmax=True
    ),
}


@compiled_only
@pytest.mark.parametrize("name", BLOCKS)
@torch.inference_mode()
def test_an_sdm_block_equals_sdms(name):
    generator = torch.Generator().manual_seed(0)
    block = BLOCKS[name]()
    for parameter in block.parameters():
        parameter.normal_(std=0.2, generator=generator)
    context, x = (torch.randn(n, 128, generator=generator) for n in (77, 45))
    expected, entry = block(x, context, return_key_value=True)
    assert isinstance(entry, KVCacheEntry)
    keys: Any = entry.key
    values: Any = entry.value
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


class Network(torch.nn.Module):
    def forward(self, x, y, *, cache=None):
        return x + 1


class Loops:
    def __init__(self, runs):
        self.runs = runs

    def fit(self, *, cache, checkpoint, x, y):
        checkpoint()
        return x + 10 if self.runs else None

    def predict(self, *, cache, x):
        return x + 100 if self.runs else None


@pytest.mark.parametrize("runs", [True, False])
def test_loops_take_the_place_of_a_networks_forward(monkeypatch, runs):
    network, calls = Network(), []
    monkeypatch.setattr(tabicl, "load", lambda _: Loops(runs))
    assert tabicl.install(network, lambda: calls.append(None))
    x, cache = torch.zeros(1), Cache()
    assert network.forward(x=x, y=x) == 1
    assert network.forward(x, x, cache=cache) == (10 if runs else 1)
    assert network.forward(x=x, y=x, cache=cache.freeze()) == (100 if runs else 1)
    assert len(calls) == 1


def test_a_network_without_loops_is_left_alone(monkeypatch):
    network = Network()
    monkeypatch.setattr(tabicl, "load", lambda _: None)
    assert not tabicl.install(network, lambda: None)
    assert network.forward(torch.zeros(1), None) == 1


def test_the_package_builds_without_a_library_elsewhere(monkeypatch, tmp_path):
    # The build backend is not part of the package.
    monkeypatch.syspath_prepend(str(SOURCES.parent))
    build_crake = importlib.import_module("build_crake")
    monkeypatch.setattr(build_crake, "LIBRARY", tmp_path / native.LIBRARY.name)
    monkeypatch.setattr(build_crake.platform, "machine", lambda: "x86_64")
    build_crake.LIBRARY.write_bytes(b"built elsewhere")
    assert not build_crake.build_library()
    assert os.listdir(tmp_path) == []
