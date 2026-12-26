# Integration: entity classifier, short lists and the memory rule on one branch

Development log for merging the WDC Products work ([wdc.md](wdc.md)) and the short-list
work ([robustness.md](robustness.md)) onto the branch that holds the Walmart-Amazon and
DBLP-Scholar work ([wa-dblp.md](wa-dblp.md)). **Validation numbers only**: no test file
was read.

## One rule for the label-memory blocks

The branches chose what the training labels may add in two different ways:

- main kept the memory of known entities only if a paired bootstrap showed it ranking
  the validation pairs better on at least 95% of resamples (`win_share`), which ended
  the seed-to-seed flipping on Walmart-Amazon;
- the WDC branch fitted one pair classifier per allowed mix of {memory, entity
  classifier} and kept the mix with the best validation average precision (AP), with no
  test of reliability.

They are now one rule (`joinless.engine.matcher._choose`): mixes are tried best AP
first, fewer blocks first on a tie, and a mix is kept only if it beats **every** simpler
mix it contains on at least 95% of paired bootstrap resamples. A block therefore stays
only when it adds reliably to what the others already give; the simplest allowed mix
contains no other and is the fallback. With one block it is exactly main's rule.

What it chose, seeds 0-2 (`Matcher.selection`, `Matcher.win_shares` in the run record):

| | AP none / memory / classifier / both (seed 0) | kept | deciding win shares |
|---|---|---|---|
| Abt-Buy | 0.989 / 0.993 / 0.989 / 0.993 | memory 3/3 | memory over none 0.98-1.0 |
| Amazon-Google | 0.849 / 0.894 / 0.837 / 0.877 | memory 3/3 | 1.0 |
| Walmart-Amazon | 0.948 / 0.949 / 0.947 / 0.948 | none 3/3 | memory over none 0.53-0.69 |
| DBLP-Scholar | 0.994 / 0.995 / 0.992 / 0.990 | none 3/3 | memory over none 0.67-0.86 |
| WDC Products | 0.646 / 0.793 / 0.890 / 0.890 | classifier 3/3 | classifier over none 1.0; both over classifier 0.52 |

The WDC branch's rule, best AP alone, took the memory on every Walmart-Amazon seed
(88.4 there, against 89.4 without it), the classifier as well on one of them, and
both blocks on WDC seed 0, on AP differences in the third or fourth decimal; the joint
rule drops all of them. On WDC seed 0 the two give 79.8 (classifier) here against 80.3
(both) on the branch, inside the seed spread below.

## Results (crossfit valid F1, `run_valid.py --seeds 0 1 2`)

`OMP_NUM_THREADS=1 PYTHONPATH=<worktree> python benchmarks/public/run_valid.py --seeds 0
1 2 --only <benchmark>`, one process per benchmark, 4 cores. Run record:
[`integration-valid-run.json`](integration-valid-run.json).

| | Abt-Buy | Amazon-Google | Walmart-Amazon | DBLP-Scholar | WDC Products |
|---|---|---|---|---|---|
| main ([wa-dblp.md](wa-dblp.md)) | 96.0 | 78.8 | 89.4 | 96.2 | 70.4 |
| WDC branch ([wdc.md](wdc.md)) | 95.9 | 78.9 | 88.4 | 95.8 | 81.1 |
| short-list branch ([robustness.md](robustness.md)) | 96.0 | 77.0 | 88.0 | 95.6 | 70.8 |
| **integrated, mean of 3 seeds** | **95.9** | **78.9** | **89.4** | **95.9** | **80.5** |
| integrated per seed | 96.0 / 95.5 / 96.0 | 78.8 / 79.7 / 78.4 | 89.4 / 89.4 / 89.4 | 96.0 / 95.8 / 96.1 | 79.8 / 81.1 / 80.4 |
| in-sample threshold, mean | 96.6 | 79.8 | 89.6 | 96.2 | 81.8 |
| blocking recall (train + valid matches) | 99.8% | 99.8% | 100% | 99.9% | 85.5% |
| fit, seconds per seed | 22-24 | 26-27 | 81-91 | 323-415 | 221-299 |

Fit times were measured with four or five benchmark processes sharing the 4 cores.

### WDC Products: three more seeds

WDC read 0.6 below the WDC branch, so seeds 3-5 were run on both (`--no-blocking`):

| | seeds 0-2 | seeds 3-5 | mean of 6 |
|---|---|---|---|
| WDC branch | 80.3 / 81.3 / 81.7 | 81.5 / 81.5 / 80.6 | 81.2 |
| integrated | 79.8 / 81.1 / 80.4 | 82.1 / 81.1 / 81.4 | 81.0 |

Over six seeds the gap is 0.2, inside the seed spread of either. Part of what is left
is main's "found in the other record" features, which the WDC branch did not have:
with them switched off (scratch ablation, seeds 0-2) WDC reads 80.4 / 81.0 / 81.3. They
are kept: they are worth two points on Walmart-Amazon ([wa-dblp.md](wa-dblp.md)).

DBLP-Scholar at 95.9 sits between main (96.2, early stopping on, memory kept on one
seed) and the WDC branch (95.8, early stopping off); [wa-dblp.md](wa-dblp.md) measured
early stopping on DBLP as noise.

## Short lists

`run_small_lists.py abt-buy --max-pairs 1000` (structured), and `--flatten --demo` on
all 1916 validation pairs, the try-it page's setting (records flattened to one text
field, defaults as `demo/build_model.py` uses them: memory chosen by the rule, which
keeps it). Seed 0. Run record: [`integration-small-lists.json`](integration-small-lists.json).

| | mean abs diff | F1 whole tables | F1 short lists | unsure, short lists | answer changed |
|---|---|---|---|---|---|
| Abt-Buy, short-list branch | 0.012 | 97.6 | 94.0 | 1.4% | 1.6% |
| Abt-Buy, integrated | 0.013 | 97.6 | 94.0 | 1.4% | 1.7% |
| flattened Abt-Buy, short-list branch (memory off) | 0.024 | | 90.8 | | 3.7% |
| flattened Abt-Buy, integrated (memory kept) | 0.015 | 97.3 | 94.3 | 1.0% | 1.4% |

The demo's sample lists (model as `demo/build_model.py` builds it; true matches a1-b2,
a2-b1, a4-b4):

| Pair | Truth | short-list branch | integrated |
|---|---|---|---|
| a1 Canon SD1100 IS / b2 Canon SD1100IS | match | 31.4%, non-match | 75.3%, unsure |
| a2 Sony DSC-W120 / b1 Sony DSC-W120 | match | 100%, match | 100%, match |
| a2 Sony DSC-W120 / b6 Sony DSC-W130 | different | 3.0%, non-match | 75.0%, unsure (dropped by one-to-one) |
| a3 Samsung 46in LN46A650 / b5 Samsung LN52A650 52 inch | different | 2.2%, non-match | 40.0%, non-match |
| a4 Logitech MX Revolution / b4 Logitech MX Revolution | match | 100%, match | 92.7%, match |
| a5 iPod nano 8GB / b3 iPod nano 16GB | different | 100%, match | 92.7%, match |
| short-list thresholds lo / forced / hi | | 0.38 / 0.38 / 0.83 | 0.70 / 0.70 / 0.90 |

Every pair that is linked is right except the iPod capacities, which neither version
reads; the Canon match comes back as `unsure` instead of a wrong `non-match`.

## Machine

Intel Xeon @ 2.30 GHz, 4 vCPU, Linux 6.18, Python 3.13.18, `OMP_NUM_THREADS=1`.
