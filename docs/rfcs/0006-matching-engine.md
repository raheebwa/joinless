# RFC-0006 — The matching engine

**Status:** Draft · **Date:** 2026-12-28 · **Implements:** ADR-0018

## Shape

```text
rows ──► Index ──► candidate pairs ──► Comparer ──► evidence ──► Model ──► probability
                                                                              │
              match / unsure / no match ◄── Policy ◄── one-to-one assignment ◄┘
```

| Module | Responsibility | Needs |
|---|---|---|
| `engine/types.py` | `Row`, `Pair`, `Decision`, `Link` | standard library |
| `engine/index.py` | candidate generation, in memory or on disk | `numpy` |
| `engine/compare.py` | turns two rows into a fixed-order evidence vector | `rapidfuzz` |
| `engine/model.py` | loads and runs a fitted tree model from JSON | `numpy` |
| `engine/fit.py` | fits that model from labelled pairs | `lightgbm` (extra `fit`) |
| `engine/assign.py` | one-to-one assignment over scored pairs | standard library |
| `engine/decide.py` | probability to `match`, `unsure`, `no match` | standard library |
| `engine/second.py` | which doubtful pairs a slow `Reader` is shown, and how its answer is weighed | `numpy` |
| `engine/reading.py` | the deep reader as commands use it: its question, and progress | `engine/deep` (extra `deep`) |
| `engine/pipeline.py` | `Engine`: the one object callers use | the above |
| `engine/server.py` | HTTP server a company runs itself | standard library |
| `engine/files.py` | reads lists and labelled pairs, writes links | standard library |
| `engine/sanctions/` | name screening against public sanctions lists | `rapidfuzz` |

`numpy` arrives with the extra `engine`; nothing in `import joinless` reaches it (ADR-0014).

## Contract

- A row is an identifier and a mapping of field name to text. Missing is absent or empty,
  never a sentinel. Numbers, dates and codes arrive as text and are parsed by the comparer.
- `Index.candidates(row, limit)` returns identifiers with a cheap score, best first.
  Recall at `limit` is the figure it is judged on.
- A probability is calibrated: of pairs scored 0.9, about nine in ten are matches.
- `unsure` is an answer with a reason. It is given when the probability falls inside the
  policy's band, or when two candidates are too close to separate.
- One-to-one is a policy, not a law. Lists that hold their own duplicates turn it off.
- Two sides may be one list. An identifier is then one record on either side, which rivals,
  confirmed links and the assignment all respect. Links are pairs; nothing groups them.
- Every answer carries its evidence, so a reviewer sees why.

## Failure

ADR-0013 applies. A malformed row is reported with its file and line; a model file with an
unknown schema is refused; a missing optional tier is reported and never silently replaced.
