# Changelog

## 0.1.0 (unreleased)

The first release. Crake is alpha software: its Python and HTTP APIs may still change between minor versions.

**Models**

- Kumo-Tabular (small, medium and large), TabICL v2 and TabDPT 1.3, for classification and regression.
- TabPFN 3.5, with `pip install "crake[tabpfn]"`. Its weights are for non-commercial use only.
- SurvivalPFN 0.1, for the time until an event, and CausalPFN 0, for the effect of a treatment.
- The tests hold each model's answers against the library that it follows. The [README](README.md#models) lists the size limits and the license of each model's weights.

**Serving**

- `crake serve` fits a table once, keeps the result in memory, and answers later queries from it. One server can hold several models and many tables.
- Queries of the same table that arrive together are answered in one batch, and predictions go on while another table is being fitted.
- The HTTP API follows NVIDIA's NIM, with sessions, and tables as JSON or Arrow.
- `CrakeClassifier` and `CrakeRegressor` are scikit-learn estimators that use the server. They take polars, pandas, DuckDB and pyarrow tables, with text and missing values as they are.
- The engine also runs inside a Python program, without a server.

**Speed**

- Compiled Rust loops for every model but TabPFN, on Apple silicon with macOS 15 or later, and on x86-64 Linux with glibc and AVX2. The wheels include them, so no Rust is needed.
- On other platforms the models run on PyTorch, with the same answers up to rounding.
- The [README](README.md#benchmarks) has the measurements.

**Limits to know about**

- CPU only.
- Python 3.13 or later.
- The server has no authentication, and listens on localhost only unless told otherwise. [Put a gateway in front](docs/deployment.md#gateway) before others may use it.
- What a fit needs while it runs is not limited, so set a memory limit on the process. [SECURITY.md](SECURITY.md) says what else is left to you.
