# Frozen encoders and rank-against-the-table features — validation experiments

Smoke measurements on **validation pairs only**, not a published benchmark record. No
test file was read; nothing here looked at test labels. Every number below comes from
one of two runs on the machine named at the end.

## Protocol

As in [`run_valid.py`](../run_valid.py): training pairs shuffled with a seed, the
gradient-boosted classifier fitted on 80 %, isotonic calibration and the three-answer
thresholds fitted on the other 20 % of **train**, then the official validation pairs
scored once with the forced two-way label (`p >= t_forced`). Valid is never used for
fitting anything.

- **Exploration** (tables 1–3) used a scratch harness that reproduces that protocol on
  cached feature matrices and averages validation F1 over three split seeds (0, 1, 2)
  to damp threshold noise (seed-to-seed spread is 1–3 points on amazon-google and
  wdc-products). Configurations were chosen by validation F1 of this protocol
  (train → valid selection, which the brief allows); valid was then reported, so the
  exploration numbers carry selection optimism of roughly the seed spread.
- **Shipped configuration** (table 4) is `run_valid.py` itself, seed 0, on the code in
  this branch: `--context` and `--context --encoder DIR`.

## 1. Frozen bi-encoder cosine, and a logistic regression on |u−v| and u⊙v

Per pair: cosine of two frozen embeddings (`kv` = `field: value …` over every field;
`title` = first text field; `field:x` = one field). `lr:` = logistic regression on
`[|u−v|, u⊙v]`, fitted on the 80 % with 5-fold out-of-fold scores as the classifier
feature. Valid F1, mean of 3 seeds.

| benchmark | baseline | best cos | best lr | all cos + lr, 5 encoders |
|---|---|---|---|---|
| abt-buy | 85.7 | 85.6 (bge-small `field:description`) | 84.9 (bge-small kv) | 85.3 (bge-small only) |
| amazon-google | 66.0 | 67.3 (bge-base kv) | 68.0 (e5-base title) | 68.2 |
| wdc-products | 50.7 | 51.2 (bge-small kv) | 52.8 (bge-small title) | 51.3 (bge-small only) |

Encoders tried on amazon-google: bge-small-en-v1.5, e5-small-v2, gte-small,
all-MiniLM-L6-v2, bge-base-en-v1.5, e5-base-v2. All land within about ±2 points of the
baseline, inside the seed spread. **Per-field and whole-record cosines are not worth
their cost.**

## 2. Frozen cross-encoder score

ms-marco-MiniLM-L6-v2 on the serialized pair (`field: value`, each value cut to 200
characters), raw logit as one feature. Valid F1, mean of 3 seeds.

| benchmark | baseline | + ms-marco score | cost |
|---|---|---|---|
| amazon-google | 66.0 | 67.2 | 9,167 pairs in 33 s |
| wdc-products | 50.7 | 50.8 | 24,335 pairs in 433 s (17.8 s per 1,000 pairs) |

Not pursued further: within noise on wdc-products and paid per pair, not per record, so
it cannot scale to blocking output. mxbai-rerank-xsmall-v1 and bge-reranker-base were
downloaded but not run for lack of CPU time on a shared machine — **TBD**.

## 3. How a pair stands against the whole other table

For each pair and each view: the cosine, the rank of the partner among **all** records
of the other table (`log(1 + records strictly closer)`), and the gap to the best
cosine, both directions. Valid F1, mean of 3 seeds; bge-small-en-v1.5 vectors unless
named.

| benchmark | baseline | + bge-small ranks | + char TF-IDF ranks | + char & word TF-IDF ranks | + char TF-IDF & bge-small ranks |
|---|---|---|---|---|---|
| abt-buy | 85.7 | 92.8 | 93.1 | 93.6 | **95.3** |
| amazon-google | 66.0 | 72.6 | **73.7** | 73.4 | 73.3 |
| walmart-amazon | 87.0 | 86.5 | — | — | — |
| dblp-scholar | 94.9 | 95.2 | — | — | — |
| wdc-products | 50.7 | 52.9 | 52.9 | 53.8 | **54.8** |

The finding is that **the gain is the rank features, not the encoder**: the same
features over TF-IDF vectors match or beat bge-small on every benchmark tried, for a
fraction of the CPU. A frozen encoder on top adds about one point on abt-buy and
wdc-products and nothing on amazon-google. walmart-amazon (a 22k-record right table
full of near-identical listings) and dblp-scholar (already near its ceiling) do not
move.

## 4. Shipped configuration, end to end (before the product features)

`python benchmarks/public/run_valid.py [--context] [--encoder DIR --threads 2]`, seed 0,
validation F1 (forced label). `--context` = rank features over character and word
TF-IDF; `--encoder` adds the same over frozen bge-small-en-v1.5 (both views).

| benchmark | baseline | `--context` | `--context --encoder` | local SOTA (test) |
|---|---|---|---|---|
| abt-buy | 85.6 | 94.7 | 96.3 | 94.9 |
| amazon-google | 64.1 | 73.9 | 73.2 | 80.6 |
| walmart-amazon | 87.1 | 85.8 | 85.5 | 91.6 |
| dblp-scholar | 94.9 | 95.8 | 96.1 | 95.6 |
| wdc-products | 51.9 | 54.6 | 55.5 | 82.2 |

Baseline is the figure stated for `run_valid.py` before this branch. Validation and
test F1 are not the same quantity; the SOTA column is there for orientation only.

## 5. On top of the product features (merge of `1e04587`)

The product-feature work added its own "pair against each record's best alternative
among the candidates", a training-label memory and a second blocking view, and
`run_valid.py` now fits on train, calibrates on valid and reports a 5-fold
cross-fitted validation F1 (`valid_crossfit`). Re-measured with that protocol,
`--no-blocking --seeds 0 1 2`, mean of the three seeds (per-seed values in brackets):

| benchmark | merged base | `--context` | `--context --encoder` | `--encoder` alone |
|---|---|---|---|---|
| walmart-amazon | 88.0 [87.8, 87.6, 88.7] | 87.2 [87.4, 86.5, 87.8] | 87.1 [86.8, 85.6, 88.8] | — |
| wdc-products | 70.8 [70.6, 72.1, 69.7] | 70.6 [71.0, 71.7, 69.1] | 71.9 [71.0, 72.8, 72.1] | 71.1 [71.4, 72.8, 69.1] |
| amazon-google | 78.9 [80.5, 76.9, 79.3] | 76.7 [78.4, 76.2, 75.7] | 78.0 [79.8, 78.4, 75.8] | — |
| abt-buy | 95.9 [95.8, 95.8, 96.3] | 96.9 [97.0, 97.3, 96.3] | 96.0 [95.6, 97.3, 95.1] | — |
| dblp-scholar | 95.6 [95.6, 95.4, 95.8] | 95.9 [95.7, 95.9, 95.9] | not run | — |

**Once the product features are in, neither family adds beyond seed noise**: the
best-alternative feature already carries most of what the whole-table ranks carried.
TF-IDF ranks cost 2.2 points on amazon-google and 0.8 on walmart-amazon and gain a
point on abt-buy (already past its target) and 0.3 on dblp-scholar; bge-small adds
0.3–1.1 on wdc-products, inside a seed spread of about 3 points, for roughly
3× the fit time. Both stay optional and off by default; neither is recommended for
the benchmarks.

## Cost

bge-small-en-v1.5 (33M parameters, fp32 ONNX, 384-d, 128-token cap), 2 ONNX Runtime
threads, measured while other jobs shared the 4 cores, so these are upper bounds:

| benchmark | records encoded | `record` view | `title` view |
|---|---|---|---|
| abt-buy | 2,173 | 24.3 s | 7.2 s |
| amazon-google | 4,589 | 17.3 s | 10.5 s |
| wdc-products | 9,663 | 89.4 s | 22.4 s |
| walmart-amazon | 24,628 | 240.3 s | 127.8 s |
| dblp-scholar | 66,879 | 767.7 s | 197.2 s |

That is 90–300 records per second depending on text length, roughly 3–11 s per 1,000
records per view, paid once per record (not per pair). The rank features cost one
chunked matrix product per table and are a small part of fit time. TF-IDF ranks need no
model: `--context` fit times are in the `run_valid.py` output (7.6 s abt-buy to 176 s
dblp-scholar).

int8 (dynamic quantization of the same graph, 34 MB vs 133 MB): **TBD**.

## Licences

| model | licence | used |
|---|---|---|
| BAAI/bge-small-en-v1.5 | MIT | shipped (pinned in `PRETRAINED`) |
| intfloat/e5-small-v2, e5-base-v2 | MIT | tried |
| thenlper/gte-small | MIT | tried |
| BAAI/bge-base-en-v1.5 | MIT | tried |
| sentence-transformers/all-MiniLM-L6-v2 | Apache-2.0 | tried |
| cross-encoder/ms-marco-MiniLM-L6-v2 | Apache-2.0 | tried |

## Machine

Intel Xeon @ 2.30 GHz, 4 vCPU shared with other jobs, Linux 6.18, Python 3.13.18,
onnxruntime 1.32.0, scikit-learn 1.10.0, numpy 2.5.5, tokenizers 1.0.1;
`OMP_NUM_THREADS=1`.
