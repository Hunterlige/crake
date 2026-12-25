# syntax=docker/dockerfile:1

# Serves one model on the CPU. The first start downloads its weights into the volume.
#   docker build -t crake .
#   docker run --rm -p 127.0.0.1:8000:8000 -v crake-weights:/weights crake
# Another model: docker build --build-arg EXTRA=tabdpt ..., then docker run ... --model tabdpt-1.3

FROM ghcr.io/astral-sh/uv:0.12.17@sha256:10787c682e4184e4f290de1171fd4703dc63de99221f10fe1c99002ce7fa9acc AS uv

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS build
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The model family's extra: sdm, tabdpt, survivalpfn or causalpfn.
ARG EXTRA=sdm
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --extra server --extra "$EXTRA"
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --extra server --extra "$EXTRA"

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
ENTRYPOINT ["python", "-m", "crake.server", "--host", "0.0.0.0", "--allowed-host", "localhost", "--allowed-host", "127.0.0.1"]
CMD ["--model", "kumo-tabular-small"]
