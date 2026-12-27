# FastAPI + Qwen3 + RAG backend.
#   docker build -t medai-backend backend
# CPU build by default. For an NVIDIA GPU build:
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 -t medai-backend:gpu backend
FROM python:3.11-slim-bookworm

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/backend

# Torch first, from the selected wheel index, so pip does not pull the CUDA build.
RUN pip install --index-url "${TORCH_INDEX_URL}" "torch>=2.5,<3"

# Dependencies from pyproject (cached unless pyproject changes).
COPY pyproject.toml ./
RUN python - <<'EOF' > /tmp/requirements.txt
import tomllib
print("\n".join(tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]))
EOF
RUN pip install -r /tmp/requirements.txt

# The API runs from source; app/inference.py loads models via training.modeling.
COPY app ./app
COPY training ./training
COPY configs ./configs
COPY data/rag_index ./data/rag_index

RUN useradd --create-home --uid 10001 medai \
 && mkdir -p /models/hf /srv/backend/models \
 && chown -R medai:medai /models /srv/backend
USER medai

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# Only the edge proxy can reach this port inside the compose network, so the
# forwarded client IP it sets is trusted.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
