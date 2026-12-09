FROM python:3.12.9-slim

WORKDIR /app

# Pin a specific uv version (e.g., 0.13.13) for reproducible builds
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

COPY pyproject.toml uv.lock ./

# Install dependencies first (cached unless lockfile changes)
RUN uv sync --no-dev --frozen --no-install-project --no-cache

COPY api ./api
COPY README.md README.md
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p models && \
  uv sync --no-dev --frozen --no-cache

ENV PATH="/app/.venv/bin:$PATH"
CMD ["/bin/sh", "-c", "./scripts/docker-init.sh"]
