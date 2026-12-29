# Compiled loops

The models' networks in Rust, in place of PyTorch's operations. Answers stay the same up to float32 rounding.

| Network | Fit | Predict |
| --- | --- | --- |
| TabDPT | compiled | compiled |
| Kumo-Tabular | compiled | compiled |
| TabICL | compiled | compiled |
| SurvivalPFN, CausalPFN | compiled | compiled |

They run on two platforms:

- Apple silicon with macOS 15 or later.
- x86-64 Linux with glibc, on CPUs with AVX2 and FMA. They use AVX-512 where the CPU has it.

Elsewhere, or where the package was built from source without Rust, models run on PyTorch, and a single line in the log says so.

`CRAKE_NATIVE` forces a path when a model loads: `0` is PyTorch, and `1` fails where the network can't run compiled. For a network that isn't written yet, `1` changes nothing. `0` also builds the package without the loops.

`CRAKE_AVX512=0` keeps to AVX2 on a CPU that has AVX-512, to compare or test the two.

## Build

```bash
uv sync --all-extras                        # rebuilds the library after a change to it
uv run --no-sync python native/build_crake.py  # the library alone
cargo test --release --manifest-path native/Cargo.toml
uv run --no-sync python native/bench.py     # PyTorch against compiled for Kumo-Tabular, some minutes
```

`build_crake.py` is the package's build backend: uv_build, which packs only Python, plus a `cargo build`. maturin would do the same, but it needs Rust on every machine that installs Crake from source, and wants cffi or PyO3 to load the library. Here a machine without Rust or a C linker, or with a Rust older than 1.89, gets the package without the loops.

A Linux wheel is named after the newest glibc that its library asks for, so build it on an old system to support others. The release does so in the `manylinux_2_28` container, as PyTorch's wheels do.

## Where the speed comes from

1. **Layout.** Weights and keys are stored transposed, so BLAS doesn't repack them on every call.
2. **Threads.** Query rows and estimators don't read each other, so each thread takes some of them through the whole network. PyTorch splits every operation instead. With too few rows for that, `attend` gives each head a thread. In Kumo-Tabular, a `Crew` then shares every step instead, and its threads stay awake between steps, which take less time than waking a thread up does. In a fit, a thread takes a block of rows through one layer, up to storing their keys and values for the next.
3. **Linear layers.** On an M4 or later, `affine` uses SME2 kernels too, and the blocks' weights are packed once, when the model loads, in panels of 64 columns (`ops::Weight`). Accelerate copies weights on every call. Up to 4 rows multiply one weight of each panel at a time, and more go 16 at a time as outer products.
4. **Attention.** On an M4 or later, it uses the SME2 kernels in `sme.rs`. Up to 4 query rows, or heads that share their keys, read the context in the order it lies in. More rows keep the scores of 16 query rows as a panel, which the softmax then runs down. It runs down once and not twice where the lengths of the queries and keys show that no score can overflow, which takes keys of a known length, as Kumo's are. Other Apple CPUs use Accelerate.

On x86 the first two hold as well. The products there are small kernels of our own, in `x86/blas.rs`: up to 6 rows by 2 vectors at a time with AVX2, or 12 by 2 with AVX-512. The [gemm](https://github.com/sarah-ek/gemm) crate was about as fast in a comparison under emulation, and would add some 25 crates to a library that has none. Attention reads a large context some keys at a time, as many as keep the scores of all its query rows within 1 MiB. Rows that read all keys at once would each time fetch them from memory again: one predict of the small Kumo-Tabular reads some 490 MB of them for a context of 10,000 rows.

These choices were measured on one CPU, a Xeon Gold 6438M with AVX-512 and 2 MiB of L2 cache per core. The small Kumo-Tabular with 14 features and 8 threads, in milliseconds:

| Context rows | | PyTorch | compiled |
| ---: | --- | ---: | ---: |
| 1,000 | fit | 284 | 165 |
| | 1 row | 7.8 | 1.6 |
| | 256 rows | 61 | 43 |
| 10,000 | fit | 8,600 | 3,677 |
| | 1 row | 15.6 | 5.5 |
| | 256 rows | 175 | 135 |

These are calls of the model itself. `FEW_ROWS_THREADS` in `cpu.rs` tells the engine how many threads help with few rows on this CPU.

## Source

| File | |
| --- | --- |
| `team.rs` | Threads: `share` for any jobs, `share_queries` for query rows. Scratch memory. |
| `ops.rs` | The steps networks are made of: norms, linear layers, activations, rotation, `store_keys` and `store_values`, `attend`. |
| `blas.rs`, `kernels.rs`, `sme.rs` | Accelerate's products, NEON loops, SME2 kernels. |
| `x86/blas.rs`, `x86/kernels.rs` | Take the place of the files of the same name on x86, and of the NEON loops in `ops.rs`. |
| `x86/vector.rs` | AVX2 and AVX-512 behind one trait. Each x86 loop is written once, and `dispatch!` compiles it for both. |
| `cpu.rs` | Which instructions the loops use, and how many threads help with few rows, for Python. |
| `sdm.rs` | The transformer block that Kumo-Tabular and TabICL share. |
| `kumo.rs`, `kumo_recipe.rs` | Kumo-Tabular, and how it prepares query rows. |
| `tabicl.rs` | TabICL. |
| `survivalpfn.rs` | SurvivalPFN and CausalPFN. |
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
3. Use it in the model's backend. The path is chosen when the model loads, and a context's keys and values have the layout of that path. `crake/models/tabicl.py` shows both paths.
4. Test it with `tests/parity.py`: `check` compares both paths for 1 to 300 rows and several thread counts, and `check_checkpoints` interrupts a fit. `tests/test_native_tabdpt.py` shows how.

Scratch memory isn't initialised, and asking for more than announced aborts the process. A few kernels write past their last row or read whole panels: `attend_scratch` counts that.

## Test on x86 without such a CPU

QEMU's user mode runs AVX2, and Bochs runs AVX-512. Docker's Rosetta runs neither, so models there run on PyTorch. QEMU needs `--ulimit stack=-1`, or PyArrow crashes. Speeds under emulation mean nothing.
