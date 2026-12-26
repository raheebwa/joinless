# Short lists: answers that do not hinge on how many records are in the lists

Development log. These are **validation** numbers, never test: no test label was read.
All runs: Python 3.13.18, x86_64 Linux, 4 shared cores, `OMP_NUM_THREADS=1`.

## The defect

Version 2 judges a pair against each record's best alternative among its candidates
(the `all__context_*` margins, [products.md](products.md)). On a benchmark table of
thousands of records that is how a listing is told from its sibling. In a list of five
it misleads: the sibling's own match is usually not there, so the sibling is the best
the record can do, and a margin that large had only ever meant "match" in training.
On the try-it page's sample lists (5 rows against 6, model fitted on Abt-Buy with
records flattened to one text field, `demo/build_model.py`), version 2 called
"Samsung 46in LN46A650" against "Samsung LN52A650 52 inch" 96.3% and
"Apple iPod nano 8GB" against "16GB" 100%. Its calibration had also collapsed:
`t_lo = t_forced = t_hi = 0.5`, a step isotonic regression had made out of two pairs.

## How it is measured

`benchmarks/public/run_small_lists.py`. Each validation pair is scored twice:

- in the whole tables (`p_full`), as `run_valid.py` scores it;
- inside a short list drawn around it (`p_small`): its two records plus others, 3 to 20
  records a side, half of the others drawn from the records blocking proposes next to
  the pair (the confusable ones, often without their own match) and half at random.

Reported: the mean absolute difference `|p_small - p_full|`, the F1 of the forced label
in each context, the share answered `unsure`, and the share of pairs whose three-way
answer changes between the two contexts. The calibration and thresholds were fitted on
the same validation pairs, so the F1 here is in-sample for the threshold; the
whole-table `crossfit` F1 is `run_valid.py`'s honest figure.

## What was tried (Abt-Buy, flattened to one text field, known entities off, seed 0)

All 1916 validation pairs, except the calibration rows (1000 pairs, sampled).

| Variant | crossfit F1, whole tables | F1, short lists | mean abs diff | answer changed |
|---|---|---|---|---|
| version 2 (before) | 96.3 | 70.7 | 0.110 | 8.6% |
| margins NaN without an alternative, + alternative counts | 95.6 | 65.4 | 0.119 | 11.2% |
| one classifier, + one short-list row per training pair, 2-50 records | 92.3 | 90.8 | 0.033 | 1.8% |
| same, half a row per training pair | 95.0 | 89.6 | 0.031 | 2.6% |
| same, a quarter | 95.3 | 89.0 | 0.040 | 3.4% |
| same as the first, 2-200 records | 92.3 | 82.7 | 0.041 | 4.0% |
| same as the first, early stopping off | 92.3 | 88.4 | 0.032 | 2.0% |
| one classifier, + list-size features, 2-50 records | 94.3 | 88.5 | 0.027 | 1.6% |
| one classifier, + list-size features, 2 to 2000 records | 94.6 | 90.3 | 0.027 | 2.7% |
| two classifiers, short one without pairs-alone rows | 95.6 | 89.0 | 0.029 | 3.5% |
| **two classifiers, whole one without size columns, short one with pairs alone** | **96.3** | **91.3** | **0.024** | 2.5% |
| the same, with the calibration below (shipped) | 96.3 | 90.8 | 0.024 | 3.7% |

Reading it:

1. **NaN margins alone do nothing useful.** A pair with no alternative now has an
   unknown margin instead of its whole similarity, but whole tables almost never
   produce that case (7 of 6874 training pairs on Amazon-Google), so the classifier
   never learned what to do with it.
2. **Training on short lists fixes short lists and costs whole tables.** Describing
   training pairs again inside short lists cut from the tables lifts short-list F1
   from 70.7 to about 90 and cuts the gap between contexts by a factor of three to
   four, but every mix cost whole-table F1 (92.3 to 95.3 against 96.3), even with
   features that say how many records and alternatives the lists held, which
   should have let the trees tell the regimes apart. Early stopping (which
   scikit-learn switches on past 10,000 rows) was not the cause.
3. **So the two regimes get two classifiers.** The whole-table classifier is fitted
   exactly as before, and is not given the size columns. The short-list classifier is
   fitted on every training pair three ways: in its whole tables, inside short lists
   cut from them, and alone (as if its lists held only its two records, re-read from
   the whole-table row by `FeatureSpace.alone`, so it costs no extra scoring). It is
   calibrated, with its own thresholds, on validation pairs met in short lists and
   alone. Tables whose smaller side holds fewer than half the records of the smaller
   training table are scored by the short-list classifier. Without the pairs-alone
   rows, the short classifier had never seen a pair with no alternative at all, which
   is the common case in a five-row list of short titles: it scored the demo's true
   Logitech match 5%.

### Calibration and thresholds (1000 validation pairs)

| Calibration | whole-table thresholds lo / forced / hi | short-list thresholds lo / forced / hi | F1 short |
|---|---|---|---|
| isotonic, in-sample thresholds (before) | 0.50 / 0.50 / 0.50 | 0.45 / 0.45 / 0.75 | 90.2 |
| steps of 20 pairs or more, in-sample | 0.90 / 0.90 / 0.90 | 0.45 / 0.45 / 1.00 | 89.9 |
| steps of 10 or more, thresholds cross-fitted (shipped) | 0.86 / 0.86 / 0.86 | 0.38 / 0.38 / 0.83 | 89.9 |
| steps of 20 or more, cross-fitted | 0.86 / 0.86 / 0.86 | 0.61 / 0.61 / 0.88 | 90.8 |
| steps of 50 or more, cross-fitted | 0.98 / 0.98 / 0.98 | 0.63 / 0.63 / 0.78 | 90.8 |

- The `0.5` step of version 2 came from two pairs, one of each label. A floor on the
  number of pairs per step (`min_calibration_points`, 10) removes such steps.
- Thresholds are now fitted on cross-fitted calibrated probabilities (5 folds): each
  validation pair calibrated by a map fitted on the other folds.
- **The whole-table thresholds still coincide** on flattened Abt-Buy, and that is not a
  defect: validation there is separable enough that answering every pair keeps both
  sides at 98% precision, which is what the rule in `thresholds.py` asks. The short-list
  thresholds, where the evidence is thinner, open an unsure band.
- The floor is not a tuned value: 10, 20 and 50 are within noise of each other on
  short-list F1, and none changes whole-table ranking.

## The demo's sample lists

Every pair of `SAMPLE_A` against `SAMPLE_B` in `demo/site/index.html` that either
version scores above 1%, model built as `demo/build_model.py` builds it, scored with
`link` (one link per record). True matches: a1-b2, a2-b1, a4-b4.

| Pair | Truth | version 2 | this branch |
|---|---|---|---|
| a1 Canon SD1100 IS / b2 Canon SD1100IS | match | 100%, match | 31.4%, non-match |
| a2 Sony DSC-W120 / b1 Sony DSC-W120 | match | 100%, match | 100%, match |
| a2 Sony DSC-W120 / b6 Sony DSC-W130 | different | 85.7%, match (dropped by one-to-one) | 3.0%, non-match |
| a3 Samsung 46in LN46A650 / b5 Samsung LN52A650 52 inch | different | 96.3%, match | 2.2%, non-match |
| a4 Logitech MX Revolution / b4 Logitech MX Revolution | match | 100%, match | 100%, match |
| a5 iPod nano 8GB / b3 iPod nano 16GB | different | 100%, match | 100%, match |
| thresholds lo / forced / hi | | 0.50 / 0.50 / 0.50 | 0.38 / 0.38 / 0.83 (short-list) |

Two of the three wrong answers are fixed; the iPod capacities are not, and the Canon
match is lost. Both come down to evidence other than the margin: `SD1100 IS` and
`SD1100IS` are read as two different model numbers, a code conflict that the
short-list classifier has learned to trust, and `8gb` against `16gb` is not
something the Abt-Buy training pairs teach. Read alone, without context, the model is
only as good as its non-context features, and these two pairs are where those are weak.

## Whole tables: no regression

`OMP_NUM_THREADS=1 PYTHONPATH=<worktree> python benchmarks/public/run_valid.py --seeds 0 1 2
--no-blocking`, crossfit validation F1. Run record:
[`robustness-valid-run.json`](robustness-valid-run.json). Before: the run record of
[products.md](products.md).

| | Abt-Buy | Amazon-Google | Walmart-Amazon | DBLP-Scholar | WDC Products |
|---|---|---|---|---|---|
| version 2, mean of 3 seeds | 95.9 | 78.9 | 88.0 | 95.6 | 70.8 |
| this branch, mean of 3 seeds | **96.0** | **77.0** | **88.0** | **95.6** | **70.8** |
| this branch, per seed | 96.0 / 96.0 / 96.0 | 78.2 / 77.4 / 75.2 | 87.8 / 87.6 / 88.7 | 95.9 / 95.5 / 95.5 | 70.6 / 72.1 / 69.7 |

Walmart-Amazon and WDC are identical seed for seed: the whole-table classifier is
fitted as before, on the same columns. The only difference it sees is that a margin
with no alternative is now NaN, which whole tables almost never produce (on
Amazon-Google 7 of 6874 training pairs and 4 of 2293 validation pairs). That was enough
to reshuffle Amazon-Google's trees, which [products.md](products.md) already found move
±1.5 to 3 points on the fold seed alone. Five more seeds (3 to 7) settle it:
version 2 77.1, this branch 77.4; over all eight seeds 77.8 against 77.3, inside the
noise.

## Short lists on the five benchmarks (seed 0, 1000 validation pairs each)

`run_small_lists.py <benchmark> --max-pairs 1000`, schema inferred, known entities
chosen as in `run_valid.py`. "F1 whole tables" uses the in-sample forced threshold on
the 1000 sampled pairs. Run record: [`robustness-small-lists.json`](robustness-small-lists.json).

| Benchmark | version | mean abs diff | diff, matches | diff, non-matches | F1 whole tables | F1 short lists | unsure, short lists | answer changed |
|---|---|---|---|---|---|---|---|---|
| Abt-Buy | version 2 | 0.091 | 0.011 | 0.101 | 96.7 | 71.3 | 0.0% | 7.7% |
| Abt-Buy | this branch | **0.012** | 0.034 | 0.010 | 97.6 | **94.0** | 1.4% | 1.6% |
| Amazon-Google | version 2 | 0.051 | 0.073 | 0.048 | 84.9 | 75.7 | 11.1% | 5.2% |
| Amazon-Google | this branch | **0.023** | 0.092 | 0.015 | 84.7 | **83.3** | 10.5% | 3.9% |
| Walmart-Amazon | version 2 | 0.042 | 0.040 | 0.042 | 89.2 | 82.2 | 4.3% | 3.1% |
| Walmart-Amazon | this branch | **0.014** | 0.034 | 0.012 | 88.7 | **92.2** | 2.3% | 1.3% |
| DBLP-Scholar | version 2 | 0.012 | 0.021 | 0.010 | 92.1 | 92.0 | 0.0% | 0.7% |
| DBLP-Scholar | this branch | **0.008** | 0.028 | 0.004 | 93.7 | **95.1** | 0.9% | 1.4% |
| WDC Products | version 2 | 0.016 | 0.043 | 0.013 | 71.2 | 67.6 | 15.2% | 2.8% |
| WDC Products | this branch | 0.022 | 0.064 | 0.018 | 71.2 | **68.9** | 13.9% | 2.9% |

Flattened Abt-Buy (all 1916 pairs, the demo's setting): mean abs diff 0.110 → 0.024,
short-list F1 70.7 → 90.8, answer changed 8.6% → 3.7%.

The defect was a product-benchmark one: on DBLP-Scholar and WDC the gap was already
small. Everywhere, the change moves non-matches (version 2 inflated them in short
lists) and costs matches a little: a true match in a short list now loses a few points
of probability, because its context is thinner evidence than a whole catalogue.

## Cost

Fitting trains two classifiers and describes every training pair in short lists, so
it takes 2 to 3 times as long (mean of 3 seeds, seconds): Abt-Buy 10 → 24,
Amazon-Google 11 → 31, Walmart-Amazon 32 → 101, DBLP-Scholar 106 → 235, WDC 53 → 157.
Scoring is unchanged: one classifier per call.

## What is left

- The two demo pairs above: a model-number reader that takes `SD1100 IS` as
  `SD1100IS`, and capacity words as conflicts, would help short lists most, because
  there nothing else carries the decision.
- The switch between classifiers is a step at half the training table size. A list of
  539 records against a model fitted on 1081 is scored as a short list; 541, as a
  whole table. The short-list classifier was trained on lists of every size up to the
  whole table, so it is in range on its side; the whole-table classifier, just past
  the step, meets lists half as full as any it learned from.
- Only seed 0 of the short-list measurement was run on the structured benchmarks.
