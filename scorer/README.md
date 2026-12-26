# scorer

The independent scorer. It holds the test labels of the public benchmarks in a vault
(`JL_VAULT`, default `/root/jl-vault`) that engine builders do not read, and records
every look at them in `benchmarks/vault-ledger.jsonl` (append-only). It never imports
`joinless`.

    python -m scorer status
    python -m scorer check  <bench> <predictions.jsonl>      # format only; no score, no record
    python -m scorer submit <bench> <predictions.jsonl> --note "<what this is>" [--engine-commit <sha>]

Predictions: one JSON object per line, `{"pair_id", "label": 0|1}` plus optionally
`"decision": "match"|"non-match"|"unsure"` (on every line or none; must agree with
`label` unless unsure) and `"probability"` in [0, 1]. Every test pair exactly once,
nothing else, or the file is refused and nothing is recorded.

`submit` reports precision, recall and F1 (x100) on `label` over the full test set and
over each subset in the vault (`matchgpt-sampled`: the reduced test sets of Peeters et
al., arXiv 2310.11244, on which the GPT-4 numbers were reported), and with decisions:
the share answered unsure, P/R/F1 over answered pairs and errors per 1,000 answered.

Data is built by `scorer/prepare.py` (raw downloads -> `JL_DATA` and the vault) and the
subsets by `scorer/map_matchgpt.py`; both are meant to be run with `python -I`.

Tests: `.venv/bin/python -m pytest scorer/tests --no-cov`.
