# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1: build a self-contained virtualenv with the package and its deps.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

# Non-editable install; [all] adds LAS/LAZ support (laspy + lazrs) and CRS reprojection (pyproj).
RUN pip install ".[all]"

# ---------------------------------------------------------------------------
# Stage 2: slim runtime image, non-root, no build tooling.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="TrenchTwin" \
      org.opencontainers.image.description="Point cloud of an open trench in; measured, QA-checked digital twin out (3D viewer, REST API, PDF as-built report, DXF R2018/GeoJSON/CSV, HTML report)." \
      org.opencontainers.image.licenses="MIT"

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TRENCHTWIN_DATA_DIR=/data

# Unprivileged user with a fixed uid/gid (friendly to Kubernetes runAsNonRoot).
RUN groupadd --system --gid 10001 trenchtwin \
 && useradd --system --uid 10001 --gid trenchtwin \
      --create-home --home-dir /home/trenchtwin --shell /usr/sbin/nologin trenchtwin \
 && mkdir -p /data && chown trenchtwin:trenchtwin /data

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
USER trenchtwin
VOLUME ["/data"]
EXPOSE 8000

# python:3.12-slim ships no curl/wget, so probe with the stdlib.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).status == 200 else 1)"]

CMD ["trenchtwin", "serve", "--host", "0.0.0.0", "--port", "8000"]
