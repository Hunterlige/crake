# Compiled loops

The models' networks in Rust, in place of PyTorch's operations. Answers stay the same up to float32 rounding.

| Network | Fit | Predict |
| --- | --- | --- |
| TabDPT | compiled | compiled |
| Kumo-Tabular | compiled | compiled |
| TabICL | PyTorch | PyTorch |
| SurvivalPFN, CausalPFN | PyTorch | PyTorch |

They run on Apple silicon with macOS 15 or later. Elsewhere, or where the package was built from source without Rust, models run on PyTorch, and a single line in the log says so.

`CRAKE_NATIVE` forces a path when a model loads: `0` is PyTorch, and `1` fails where the network can't run compiled. For a network that isn't written yet, `1` changes nothing.

## Build

```bash
uv sync --all-extras                        # rebuilds the library after a change to it
uv run --no-sync python native/build_crake.py  # the library alone
cargo test --release --manifest-path native/Cargo.toml
uv run --no-sync python native/bench.py tabdpt-1.3  # PyTorch against compiled, a few minutes
```

`build_crake.py` is the package's build backend: uv_build, which packs only Python, plus a `cargo build`. maturin would do the same, but it needs Rust on every machine that installs Crake from source, and wants cffi or PyO3 to load the library. Here a machine without Rust gets the package without the loops.

## Where the speed comes from

1. **Layout.** Weights and keys are stored transposed, so BLAS doesn't repack them on every call.
2. **Threads.** Query rows and estimators don't read each other, so each thread takes some of them through the whole network. PyTorch splits every operation instead. With too few rows for that, `attend` gives each head a thread. In a fit, a thread takes a block of rows through one layer, up to storing their keys and values for the next.
3. **Attention.** On an M4 or later, blocks of 4 or more rows use the SME2 kernels in `sme.rs`. They keep the scores of 16 query rows as a panel, which the softmax then runs down. Other rows and CPUs use Accelerate.

## Source

| File | |
| --- | --- |
| `team.rs` | Threads: `share` for any jobs, `share_queries` for query rows. Scratch memory. |
| `ops.rs` | The steps networks are made of: norms, linear layers, activations, rotation, `store_keys` and `store_values`, `attend`. |
| `blas.rs`, `kernels.rs`, `sme.rs` | Accelerate's products, NEON loops, SME2 kernels. Only these and `ops.rs` know the CPU. |
| `sdm.rs` | The transformer block that Kumo-Tabular and TabICL share. |
| `kumo.rs`, `kumo_recipe.rs` | Kumo-Tabular, and how it prepares query rows. |
| `tabdpt.rs` | A whole network: start here. |

Each network's file has a binding of the same name in `crake/native/`, which mirrors its structs and checks every shape before Rust gets an address.

## Add a network

1. Write its file in `src/` and list it in `lib.rs`. Export two functions:
   - Predict: `share_queries` over all layers.
   - Fit: one layer for a range of rows, with `share`. It must return after each unit of work, since the engine's checkpoint runs in Python between two units. It may run a predict or raise.
2. Write the binding in `crake/native/`. `load` returns None if `library()` does, and `unsupported(...)` if the kernels don't fit the network. Heads need a multiple of 16 channels.
   - Pass every tensor through `pointer`, and keep the tensors: Rust holds addresses only.
   - `by_input` gives a weight in the right layout, without a copy after `store_by_column`.
   - `fit_units` splits a layer into units of up to some 25 ms.
   - `torch.get_num_threads()` is the number of threads, so there is one setting for both paths.
3. Use it in the model's backend. The path is chosen when the model loads, and a context's keys and values have the layout of that path. For TabICL this is done: `tabicl.load` returns a `NetworkLoops` from `crake/native/sdm.py`.
4. Test it with `tests/parity.py`: `check` compares both paths for 1 to 300 rows and several thread counts, and `check_checkpoints` interrupts a fit. `tests/test_native_tabdpt.py` shows how.

Scratch memory isn't initialised, and asking for more than announced aborts the process. A few kernels write past their last row or read whole panels: `attend_scratch` counts that.

x86 needs kernels of its own in `blas.rs`, `kernels.rs` and `ops.rs`, and a BLAS.
