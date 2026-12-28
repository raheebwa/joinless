# SPDX-License-Identifier: MIT
# The matching server, for its user to run. See docs/engine.md.
# python:3.13-slim, pinned: a tag can be moved. Raise it for security updates.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY joinless joinless
RUN pip install --no-cache-dir '.[engine]' \
    && useradd --system --uid 10001 --no-create-home joinless

USER 10001
# Models and lists are mounted here, never copied into the image.
WORKDIR /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import http.client as h; c = h.HTTPConnection('127.0.0.1', 8080, timeout=4); c.request('GET', '/health'); raise SystemExit(c.getresponse().status != 200)"]

# Reachable from outside the container, so it needs JOINLESS_TOKEN and will not start without.
ENTRYPOINT ["joinless", "serve", "--host", "0.0.0.0"]
