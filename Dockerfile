# syntax=docker/dockerfile:1
# Multi-stage build for the RAG app.
#
# Stage 1 builds wheels (needs pip's build cache and any compilers); stage 2 installs only
# those wheels into a clean slim image. Result: no build tools, no pip cache, no eval/test code
# in the image that ships. The eval harness runs *against* this image, not inside it.

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip wheel --wheel-dir /wheels -r requirements.txt


FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CHROMA_DIR=/data/chroma \
    SEED_DOCS_DIR=/srv/seed \
    PORT=8000 \
    ANONYMIZED_TELEMETRY=False

# Non-root user: a compromised process can't write outside /data or its home.
RUN useradd --create-home --uid 10001 app \
 && mkdir -p /data/chroma && chown -R app:app /data

COPY --from=builder /wheels /wheels
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-index --find-links=/wheels -r /tmp/requirements.txt \
 && rm -rf /wheels /tmp/requirements.txt

USER app
# Bake the ~80 MB embedding model into the image. Otherwise every new container (every CI run,
# every Fargate task) downloads it on its first request, which is slow and can fail.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm up'])"

WORKDIR /srv
COPY --chown=app:app app ./app
# Demo documents, indexed on startup when the index is empty (free hosts have no persistent disk).
COPY --chown=app:app eval/documents/*.pdf ./seed/

EXPOSE 8000
VOLUME ["/data"]
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4).status == 200 else 1)"

# PORT: hosts like Render tell the container which port to listen on; 8000 locally.
# One worker: embedded Chroma expects a single writer process. Scale out only after moving to
# a client/server vector store. exec makes uvicorn PID 1 so it gets stop signals directly.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
