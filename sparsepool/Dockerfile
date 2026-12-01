FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SPARSEPOOL_DB=/data/sparsepool.db

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY store.py replay.py app.py ./
COPY templates ./templates

RUN mkdir -p /data && chown -R nobody:nogroup /data
# gunicorn's default control socket lives under $HOME, which the unprivileged
# user may not own; point it at a writable location instead.
ENV HOME=/tmp GUNICORN_CMD_ARGS="--control-socket /tmp/gunicorn.ctl"
USER nobody:nogroup

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status==200 else 1)"

# One worker: all writes are short SQLite transactions serialised by the
# database's own write lock, so extra workers add contention, not throughput.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "8", \
     "--access-logfile", "-", "app:app"]
