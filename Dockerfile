# The self-hosted matching server (docs/engine/serving.md).
#
#   docker build -t joinless .
#   docker run --rm -p 127.0.0.1:8080:8080 \
#     -v "$PWD/model.jl:/models/model.jl:ro" joinless
#
# Add a watchlist for /v1/screen by mounting the cache written by
# scripts/fetch_sanctions_lists.py and passing it:
#
#   docker run --rm -p 127.0.0.1:8080:8080 \
#     -v "$HOME/.cache/joinless/sanctions:/data/sanctions:ro" \
#     joinless --watchlist /data/sanctions
#
# Inside the container the server binds 0.0.0.0 so the published port reaches it;
# publish it on 127.0.0.1 as above unless something with authentication fronts it.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 10001 joinless
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY joinless ./joinless
RUN pip install ".[engine]"

USER joinless
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4)"
ENTRYPOINT ["joinless", "serve", "--host", "0.0.0.0", "--port", "8080"]
CMD ["--model", "/models/model.jl"]
