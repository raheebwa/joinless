# Product benchmarks: what was tried, and what it did

Development log for Amazon-Google and WDC Products (80% corner cases, seen, large),
with the other three benchmarks re-run at every step so that none regresses. These are
**validation** numbers, never test: no test label was read.

## Protocol

All numbers are F1 (%) of the match class on the official validation split.

- **Fit** the classifier on all the official training pairs.
- **Calibrate** (isotonic) and fit the forced threshold on the official validation
  pairs. That is what the validation split is for, and it matters on WDC Products,
  where training is 43% matches and validation 11%: a threshold fitted on a slice of
  train lands in the wrong place.
- **Report** the honest development figure, `crossfit`: the classifier's uncalibrated
  validation scores are split into 5 stratified folds, and each fold is labelled by a
  calibration and threshold fitted on the other four. `benchmarks/public/run_valid.py`
  prints it as `valid_crossfit`, next to the optimistic in-sample `valid`.
- Feature work was screened with a development harness that did the same on cached
  feature matrices, with one or two classifier seeds. Differences under about 1.5 points
  on the 2k-pair DeepMatcher validation sets are within noise.
- All runs used `OMP_NUM_THREADS=1` (4 shared cores; OpenMP threads stall under
  contention).

The baseline before this work used a different protocol (fit on 80% of train,
calibrate on the other 20%). Re-scored with the protocol above it reads:
AG 67.4, WDC 54.4, Abt-Buy 86.3, Walmart-Amazon 85.6, DBLP-Scholar 94.9.

## Results, step by step (crossfit valid F1)

| Step | AG | WDC | Abt-Buy | Walmart-Amazon | DBLP-Scholar |
|---|---|---|---|---|---|
| Baseline (protocol above) | 67.4 | 54.4 | 86.3 | 85.6 | 94.9 |
| + words one side lacks (unmatched counts, IDF-weighted unmatched words) | 69.4 | 59.8 | 88.4 | 87.3 | 95.6 |
| + model numbers that nearly agree (edit similarity, same shape other digits) | 70.4 | 61.1 | 89.2 | 87.3 | 95.8 |
| + context: pair cosine minus each record's best alternative | 73.1 | 60.6 | 95.5 | 87.9 | 95.6 |
| + known entities from training labels (chosen on valid AP) | **80.5** | **69.8** | **96.5** | **88.0** | 95.6 (not chosen) |

Rows 1-4 come from the development harness (1 seed); the last row is
`run_valid.py` end to end.

### Final, three seeds end to end

The final state adds identity-field blocking (below). It was run with
`OMP_NUM_THREADS=1 python benchmarks/public/run_valid.py --seeds 0 1 2 --no-blocking`.
The seed drives the memory cross-fit folds and the classifier. Run record:
[`products-valid-run.json`](products-valid-run.json) (Python 3.13.18, x86_64 Linux,
4 shared cores).

| | AG | WDC | Abt-Buy | Walmart-Amazon | DBLP-Scholar |
|---|---|---|---|---|---|
| Baseline, same protocol | 67.4 | 54.4 | 86.3 | 85.6 | 94.9 |
| Baseline, as first reported (80/20 train protocol) | 64.1 | 51.9 | 85.6 | 87.1 | 94.9 |
| **crossfit, mean of 3 seeds** | **78.9** | **70.8** | **95.9** | **88.0** | **95.6** |
| crossfit per seed | 80.5 / 76.9 / 79.3 | 70.6 / 72.1 / 69.7 | 95.8 / 95.8 / 96.3 | 87.8 / 87.6 / 88.7 | 95.6 / 95.4 / 95.8 |
| in-sample threshold, mean | 79.8 | 71.5 | 96.6 | 88.9 | 96.0 |
| memory kept (by valid AP) | 3/3 | 3/3 | 3/3 | 2/3 | 2/3 |

Targets on test: AG 80.6, WDC 82.2. On validation, AG is about 1.7 short and WDC
about 11 short.

## What helped

1. **Unmatched words and numbers.** Product variants differ by something on one side
   only ("pro", "2010", "2 pack", "16CH" against "8CH"), and overlap scores dilute it.
   The features count codes, quantities and words each side lacks, and weigh unmatched
   words by IDF. This helped on all five.
2. **Near-miss model numbers.** The hardest WDC negatives carry codes one character
   apart (`06-5161.2.04.007` against `.003`, `DS-7208HUHI-K2/P` against `-K1`). A
   shared-code count reads them as plain disagreement, the same as unrelated codes. The
   closest edit similarity between codes each side lacks, plus a
   same-shape-different-digits flag, gave WDC +1.3.
3. **Context margins.** On AG a large share of false positives were near-identical
   listings labelled non-match, because the right table holds duplicates and only one
   is the match. The pair's cosine minus each record's best cosine with any *other*
   record (over blocking candidates) is how a human picks the closest listing.
   Abt-Buy +6.3, AG +2.7. Char n-grams beat words for this.
4. **Known entities from the training labels** (`joinless/engine/memory.py`).
   - WDC is the *seen-products* variant: validation offers never occur in training
     pairs, but their products do. Two offers that each resemble the same known product
     are probably the same product (+5 to +10).
   - On the DeepMatcher splits, records recur between train and valid. A right record
     already matched in training is never a valid positive on AG and Abt-Buy, but is in
     32% and 57% of the negatives. Direct link features capture that.
   - Memory text uses identity fields only (name and code kinds). On WDC this scored
     71.1 against 66.2 for all text, because descriptions drown titles.
   - **Memory dropout** is essential. Training pairs are described cross-fitted (5
     folds), and for a random half the direct evidence is hidden. Without that, WDC fell
     to 51: training records recur across folds, valid records never do, so the "not
     labelled" regime was barely trained.
   - The matcher keeps memory only if it raises validation average precision. It was
     kept for AG, WDC, Abt-Buy and Walmart-Amazon (marginally), and dropped for
     DBLP-Scholar.

## What did not help, or was not kept

- **Direct link features without dropout:** WDC 61.7 → 51.0 (see above).
- **Memory on Walmart-Amazon** in the harness: −1.6 (87.9 → 86.3, 4 seeds). End to
  end, the validation-AP choice kept it at +0.1. It is within noise either way, which is
  why the choice is made on validation and not hard-wired.
- **Context over word TF-IDF alone** was weaker than char n-grams (AG 73.3 vs 75.0,
  Abt-Buy 92.5 vs 95.5 in the harness). Both are kept.
- **Classifier settings**, on the full feature set (2 seeds; WDC and AG):

  | Setting | WDC | AG |
  |---|---|---|
  | default (300 iterations, lr 0.08, 31 leaves) | 70.3 | 80.5 |
  | 800 iterations, lr 0.03 | 70.6 | 77.5 |
  | `class_weight="balanced"` | 70.9 | 81.4 |
  | 63 leaves, min leaf 20 | 70.1 | 77.5 |
  | 15 leaves | 70.3 | 79.7 |
  | l2 5.0 | 70.7 | 79.8 |
  | 600 iterations, lr 0.05, 15 leaves, min leaf 20 | 70.8 | 78.3 |

  Nothing clears noise, so the defaults stay. Monotonic constraints were not tried:
  with about 170 features, many of them two-sided (margins, unmatched counts), there is
  no clean monotone subset to constrain.
- **Train-time augmentation:**

  | Augmentation | WDC | AG | Abt-Buy |
  |---|---|---|---|
  | none | 70.3 | 80.5 | 95.8 |
  | both pair directions (tables share records) | 71.3 | n/a | n/a |
  | transitivity within train | 70.7 | 77.7 | 95.8 |
  | both | 70.8 | n/a | n/a |

  Transitivity added only 1 pair on AG and 0 on Abt-Buy, yet AG moved 2.8 points. That
  is the memory cross-fit folds reshuffling, and it shows that **AG validation F1
  moves ±1.5 to 3 points with the fold seed alone**. Nothing here was shipped.
- **Remaining WDC errors**, read by hand:
  - false positives are mostly sibling products that the memory places in one known
    entity (DDR4 kits of different speeds, privacy filters of different sizes, single
    against twin-pack fans);
  - false negatives are often multilingual offers ("Disque Dur ... 6 To" against "6TB
    ... HDD") or look like label noise ("UniFi CloudKey Gen2 Plus" against "UniFi AP AC
    Lite" labelled a match).

  Closing the gap to the 82.2 target likely needs a stronger representation of the
  text than TF-IDF, such as the frozen-encoder features being built separately.

## Blocking recall on WDC Products (0.76)

The cause is WDC's shape: each product has many offers, and the 80% corner cases put
near-identical sibling products next to them. Missed true matches ranked 12th to 50th
by whole-record word cosine (median 29), so a fixed top-10 can't hold all of a
product's offers. Long descriptions also drown titles. None of the misses had zero
cosine, and the df cap and the code-frequency cap were not the cause.

Measured over train + valid positives, excluding each offer's own copy:

| Candidates | Recall | Per record |
|---|---|---|
| whole text, top 10 (before) | 0.760 | 18.4 |
| whole text, top 20 | 0.872 | 29.7 |
| whole text, top 40 | 0.947 | 52.0 |
| identity fields alone, top 10 | 0.807 | 18.3 |
| **whole text + identity fields, top 10** (shipped) | **0.855** | **21.8** |
| whole text + identity fields, top 20 | 0.942 | 37.0 |

The fix that shipped is a second blocking view over identity fields (name and code
kinds), added only when other string fields exist. It is general, and costs nothing
where the identity fields are all the strings (AG). Raising `top_k` remains the
caller's lever for recall against candidate count.

## Continued in `wdc.md`

The WDC Products work after this point (an entity classifier over the training
labels, a multilingual lexicon, early stopping off) is logged in [`wdc.md`](wdc.md).
