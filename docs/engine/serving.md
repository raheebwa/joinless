# Running the engine: command line and self-hosted server

The matching engine (ADR-0018) ships three ways: the Python package
(`joinless.engine`), the command line below, and an HTTP server you run yourself. None of
them calls a hosted model, sends telemetry, or makes any outbound network call.

Install the engine extra first:

```sh
pip install ".[engine]"
```

## Files

**Records** are JSON Lines (one object per line) or CSV with a header row; the suffix
decides (`.csv` is CSV, anything else is JSON Lines). Every record needs an `id`. Other
fields are compared by kind (name, text, code, number, date, categorical), inferred from
the data unless you give a schema. In a CSV an empty cell is read as missing.

**Pairs** use the same two formats with `left_id`, `right_id` and, to fit, `label`
(`1`/`0`, `true`/`false`, `yes`/`no`).

**Output** is JSON Lines, one object per pair:

```json
{"left_id": "L1", "right_id": "R7", "probability": 0.93, "decision": "unsure", "reason": "t_lo (0.120) <= p < t_hi (0.970)"}
```

`decision` is `match`, `non-match` or `unsure`. The thresholds behind it are fitted on
the validation pairs to reach the target precision in both answered bands; `unsure` is
everything between them, the pairs a person should look at.

## Command line

```sh
# Learn a matcher. --schema is optional: a JSON list of {"name", "kind", "left"?, "right"?}.
joinless engine fit --left left.jsonl --right right.csv \
  --train train.csv --valid valid.csv --out model.jl [--target-precision 0.98]

# Link two whole lists: blocking, scoring, and with --one-to-one at most one link per record.
joinless engine link --model model.jl --left left.jsonl --right right.csv \
  --one-to-one --out links.jsonl

# Score given pairs, in the order given.
joinless engine score --model model.jl --left left.jsonl --right right.csv \
  --pairs pairs.csv [--out scores.jsonl]

# Screen one name against sanctions lists on disk (see sanctions.md).
joinless engine screen --watchlist ~/.cache/joinless/sanctions "Name To Check" \
  [--birth-date 1970-01-01] [--country Freedonia] [--kind person]
```

`link` and `score` write to standard output when `--out` is omitted, and print a count of
each decision to standard error. Any refused input (an unknown id, a record without an
id, pairs with only one kind of label, a malformed schema, a file that is not a model)
exits with status 1, names the file and line, and writes nothing.

`link` writes every candidate pair not answered `non-match`; with `--one-to-one`, a pair
that loses a conflict to a better one is written as `non-match` with that reason.

The model file is a Python pickle, because the fitted scikit-learn objects have no other
stable format. **Loading a pickle runs code chosen by whoever wrote the file: load only
model files you made or trust.**

## HTTP server

```sh
joinless serve --model model.jl [--watchlist ~/.cache/joinless/sanctions] \
  [--host 127.0.0.1] [--port 8080] [--max-body-bytes 10485760]
```

Give `--model`, `--watchlist` (repeatable), or both; an endpoint whose model or list was
not loaded answers 503. It binds to `127.0.0.1` by default. **There is no
authentication**: bind beyond the machine only behind something that has it (the server
warns when you do).

It is the standard library's `ThreadingHTTPServer`; there is no third-party web
dependency. Request bodies are never logged; the server writes no per-request log line at all.

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/healthz` | | `{"status": "ok"}` |
| GET | `/v1/model` | | `{"version", "matcher": {"sha256", "schema", "thresholds"}, "watchlist": {"entries", "names", "sources", "match_threshold", "review_threshold"}}` |
| POST | `/v1/score` | `{"left": [records], "right": [records], "pairs": [[l, r], ...]}` | `{"results": [...]}`, one per pair, in order |
| POST | `/v1/link` | `{"left", "right", "one_to_one": false}` | `{"results": [...]}`, best first |
| POST | `/v1/screen` | `{"name", "birth_date"?, "country"?, "kind"?, "limit"?: 10, "include_non_matches"?: false}` | `{"decision", "hits": [...]}` |

Pairs may also be objects, `{"left_id": ..., "right_id": ...}`. A threshold that was never
reached on validation is infinite and is reported as `null`.

Example:

```sh
curl -s -X POST localhost:8080/v1/score -H 'Content-Type: application/json' -d '{
  "left":  [{"id": "a", "title": "Varokin camera AB-123 256GB"}],
  "right": [{"id": "b", "title": "VAROKIN Camera AB 123 256 GB"}],
  "pairs": [["a", "b"]]}'
```

### Errors

Every error is `{"error": {"status": <code>, "message": "..."}}`:

| Status | When |
|---|---|
| 400 | the body is not JSON, or a field has the wrong type or shape |
| 404 | no endpoint at that path |
| 405 | wrong method (the `Allow` header names the right one) |
| 411 | a POST without `Content-Length` |
| 413 | the body is over `--max-body-bytes`; refused before it is read |
| 415 | the body is declared as something other than `application/json` |
| 422 | the engine refused the content: an unknown id, a record without one, an unknown kind or unreadable birth date |
| 503 | the endpoint's model or watchlist was not loaded |

Requests time out after 60 seconds of silence. Scoring requests are served one at a
time per model (they share one fitted model); screening requests run concurrently.

## Container

```sh
docker build -t joinless .
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/model.jl:/models/model.jl:ro" joinless
docker run --rm -p 127.0.0.1:8080:8080 \
  -v "$HOME/.cache/joinless/sanctions:/data/sanctions:ro" \
  joinless --watchlist /data/sanctions
```

The image is `python:3.13-slim` with `pip install .[engine]`, runs as an unprivileged
user (uid 10001), and has a health check on `/healthz`. Inside the container the server
binds `0.0.0.0` so the published port reaches it; publish it on `127.0.0.1` as above
unless something with authentication fronts it. Models and lists are mounted, never
built into the image.

The image build itself has not been run in this repository's CI yet; the same
`pip install .[engine]` into a fresh Python 3.13 environment, then `fit`, `link`,
`score` and `serve` with real requests, has.
