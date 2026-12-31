# syntax=docker/dockerfile:1

# Serves one model on the CPU. The first start downloads its weights into the volume.
#   docker build -t crake .
#   docker run --rm -p 127.0.0.1:8000:8000 -v crake-weights:/weights crake
# Another model, any but TabPFN: docker run ... tabdpt-1.3
# For an NVIDIA GPU, with driver 580 or newer and the NVIDIA Container Toolkit:
#   docker build --build-arg TORCH=2.16.0+cu132 -t crake-cuda .
#   docker run --gpus all ... crake-cuda kumo-tabular-small --device cuda
# With an older driver, from 525: TORCH=2.13.0+cu129

FROM ghcr.io/astral-sh/uv:0.12.17@sha256:10787c682e4184e4f290de1171fd4703dc63de99221f10fe1c99002ce7fa9acc AS uv
FROM rust:1.100-slim-trixie@sha256:ad7ede69a91f2774ba938f9beeb7971568f056854f269b7be7b27cfb4d72062e AS rust

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS build
# The compiled loops need Rust, and Rust needs a linker.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV PATH=/usr/local/cargo/bin:$PATH CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable
# The lock file has PyTorch for the CPU. Another build brings gigabytes of CUDA libraries.
ARG TORCH=
RUN --mount=type=cache,target=/root/.cache/uv \
    [ -z "$TORCH" ] || uv pip install --python .venv "torch==$TORCH" \
        --index "https://download.pytorch.org/whl/${TORCH#*+}"

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
RUN useradd --create-home --uid 10001 crake && install -d -o crake -g crake /weights
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 HF_HOME=/weights
USER 10001
WORKDIR /home/crake
VOLUME /weights
EXPOSE 8000
# Ready once the weights are downloaded and loaded, which the start period leaves time for.
HEALTHCHECK --start-period=15m --start-interval=5s --interval=30s --timeout=5s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/v1/health/ready', timeout=4)"]
# The server has no authentication. Naming the allowed hosts keeps web pages out.
ENTRYPOINT ["crake", "serve", "--host", "0.0.0.0", "--allowed-host", "localhost", "--allowed-host", "127.0.0.1"]
CMD ["kumo-tabular-small"]
