# Walmart-Amazon and DBLP-Scholar: what was tried, and what it did

Development log for the two DeepMatcher structured benchmarks, with the other three
re-run at the end so that none regresses. These are **validation** numbers, never test:
no test file was read.

## Protocol

As in [`products.md`](products.md): fit on the official training pairs, calibrate and
fit the forced threshold on the official validation pairs, report `valid_crossfit`
(5-fold cross-fitted calibration and threshold over the validation scores).

- **Screening** used a scratch harness that reproduces `Matcher.fit` on cached feature
  matrices, with the candidate feature block appended. To take the memory choice out of
  the comparison, every candidate was scored twice, with the training-label memory
  forced **off** and forced **on**, over 3-5 seeds, and validation average precision
  (AP) was read next to F1: AP does not depend on a threshold, so it moves less than F1.
- **End to end** is `benchmarks/public/run_valid.py --seeds 0 1 2 --no-blocking` on the
  code in this branch. Run record: [`wa-dblp-valid-run.json`](wa-dblp-valid-run.json).
- All runs used `OMP_NUM_THREADS=1` on 4 shared cores.

## Error analysis first

Out-of-fold valid errors at the forced threshold, before any change: Walmart-Amazon
23 false positives and 24 false negatives (193 matches); DBLP-Scholar 33 and 56 (1,070
matches).

- **Walmart-Amazon.** False positives are mostly sibling products whose model numbers
  differ by a suffix (`gbu421w6` / `gbu421`, `hdmimm1` / `hdmimm10`, `pex1pci1r` /
  `pex1pci1`) and remanufactured supplies sold under another brand. False negatives are
  often a model number held in the `modelno` field on one side and written only inside
  the title on the other, sometimes split (`AB 123`), or a brand empty on one side and
  in the title on the other. Several look like label noise (a pink and a red camera
  labelled a match).
- **DBLP-Scholar.** Most errors look like label noise or need knowledge the records do
  not carry: a DBLP paper against a Scholar entry for its journal version, a tutorial,
  or an erratum; Scholar titles with author names or garbage prefixed; broken
  characters (`zimbrã # o`). Author truncation (`b bohrerâ ? ¦`) and venue spellings
  occur, but the classifier already separates most of those.

## What shipped

| Step | Walmart-Amazon | DBLP-Scholar |
|---|---|---|
| Before (products.md, end to end, mean of 3 seeds) | 88.0 | 95.6 |
| Both changes below (end to end, mean of 3 seeds) | **89.4** | **96.2** |

The two changes were measured together end to end; screening tables for each follow.

1. **A field's value found in the other record's text**
   (`<field>__found_in_other_{min,max}`, every name, code and categorical field). Each
   side's value, spaces and dots removed, is looked for inside the other record's string
   fields joined the same way. It catches a model number kept in its own field on one
   side and written in the title on the other, also when the title splits it, and a
   brand left empty on one side. Screening, Walmart-Amazon, 5 seeds:

   | | F1, memory off | AP, memory off | F1, memory on | AP, memory on |
   |---|---|---|---|---|
   | before | 87.16 | 94.14 | 88.17 | 94.14 |
   | brand and model number only, min length 3 | 88.89 | 94.76 | 88.38 | 94.67 |
   | every name, code and categorical field, min length 2 (shipped) | 89.35 | 94.79 | 87.35 | 94.69 |

   DBLP-Scholar, 3 seeds: memory off 95.78 → 95.91 (AP 99.39 → 99.37), memory on
   96.08 → 96.05. Neutral there, as expected: its fields are titles, authors and venues.

2. **Memory kept only when it wins reliably.** The matcher kept the training-label
   memory whenever it raised validation AP at all. On Walmart-Amazon the two rankings
   tie to the third decimal, so the choice flipped with the seed, and with the new
   feature memory costs about two F1 points (table above). The rule is now a paired
   bootstrap: over 200 resamples of the validation pairs, memory must rank them better
   on at least 95% (`Matcher.memory_win_share`, `joinless.engine.matcher.win_share`).
   Screening, base features, share of resamples won by memory per seed:

   | | seed 0 | seed 1 | seed 2 |
   |---|---|---|---|
   | Abt-Buy | 0.985 | 1.0 | 1.0 |
   | Amazon-Google | 1.0 | 1.0 | 1.0 |
   | WDC Products | 1.0 | 1.0 | 1.0 |
   | DBLP-Scholar | 0.425 | 0.85 | 0.96 |
   | Walmart-Amazon (with the new feature) | 0.685 | 0.525 | 0.26 |

   Where memory carries real evidence (Abt-Buy +1 F1, Amazon-Google +3 to +6, WDC +7
   to +11 in the same screening) it still passes; on Walmart-Amazon it is now dropped
   on every seed.

## What did not help, or was not kept

All screening numbers, memory off unless said, mean over the seeds shown.

| Idea | Benchmark | Before | After | Verdict |
|---|---|---|---|---|
| Bagging: 5 models, `max_features=0.5` | WA (3 seeds, auto memory) | 88.02 | 87.76 | noise |
| Bagging: same | DBLP | 95.97 | 95.90 | noise |
| Averaging the with- and without-memory models | WA / DBLP | 88.02 / 95.97 | 87.60 / 96.05 | noise |
| No early stopping (DBLP has >10k pairs, so 10% is held out) | DBLP | 95.97 | 95.82 | noise |
| Classifier grid: lr 0.04 × 600, 15 / 63 leaves, min leaf 5 / 20, l2 5, 150 / 600 iterations, `max_features` 0.5, balanced classes | WA (3 seeds) | 89.35 | 87.48 to 89.01 | default best |
| Codes containing one another, shared digit runs (≥3 digits) | WA (auto memory) | 88.02 | 87.38 | worse |
| Same, split by direction (suffix added, prefix added, inside) | WA (5 seeds) | 89.35 | 88.75 | worse |
| Signed log price ratio | WA (5 seeds) | 89.35 | 89.01 | noise |
| Cross-fitted match rate of the (left category, right category) pair | WA (5 seeds) | 89.35 | 88.66 | worse |
| Fuzzy partial ratio and partial token-set ratio of titles | WA / DBLP (5 seeds) | 89.35 / 95.94 | 86.51 / 95.81 | worse |
| Author lists: counts, exact and fuzzy (Jaro-Winkler ≥ 0.85) surname overlap, first author, order kept, shorter list a prefix (et-al truncation) | DBLP (5 seeds) | 95.94 | 96.12 | +0.2, noise; not shipped |
| Venue acronym found in the other venue's initials (VLDB / very large data bases) | DBLP (5 seeds) | 95.94 | 95.94 | fires on 2% of matches; no change |

Since the classifier is deterministic on Walmart-Amazon (fewer than 10,000 training
pairs, so no early-stopping split), bagging over seeds alone changes nothing there;
only feature subsampling adds variety, and it did not help. A per-benchmark
hyperparameter procedure (inner CV over a small grid, chosen on train) was not built:
on Walmart-Amazon no setting of the grid beat the defaults on validation, so it would
have nothing to choose.

DBLP-Scholar validation AP is 99.4 before and after every change; what is left is
mostly label noise and missing knowledge, and this feature family does not reach it.

## Final, three seeds end to end

`OMP_NUM_THREADS=1 python benchmarks/public/run_valid.py --seeds 0 1 2 --no-blocking`,
run record [`wa-dblp-valid-run.json`](wa-dblp-valid-run.json) (Python 3.13.18, x86_64
Linux, 4 shared cores).

| | Abt-Buy | Amazon-Google | Walmart-Amazon | DBLP-Scholar | WDC Products |
|---|---|---|---|---|---|
| before (products.md) | 95.9 | 78.9 | 88.0 | 95.6 | 70.8 |
| **crossfit, mean of 3 seeds** | **96.0** | **78.8** | **89.4** | **96.2** | **70.4** |
| crossfit per seed | 95.8 / 96.0 / 96.3 | 80.7 / 78.2 / 77.4 | 89.4 / 89.4 / 89.4 | 96.0 / 96.5 / 96.1 | 70.1 / 72.0 / 69.1 |
| in-sample threshold, mean | 96.6 | 79.8 | 89.6 | 96.3 | 71.1 |
| memory kept | 3/3 | 3/3 | 0/3 | 1/3 | 3/3 |
| memory win share per seed | 0.985 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.685 / 0.525 / 0.26 | 0.96 / 0.315 / 0.77 | 1.0 / 1.0 / 1.0 |

Walmart-Amazon gains 1.4 and DBLP-Scholar 0.6; the other three move by 0.1 to 0.4,
inside their seed spread (about 3 points on Amazon-Google and WDC Products).
Walmart-Amazon reads the same on every seed because, with memory dropped, its
classifier is deterministic and the seed only reshuffles the cross-fit folds.

## Machine

Intel Xeon @ 2.30 GHz, 4 vCPU shared with other jobs, Linux 6.18, Python 3.13.18,
scikit-learn 1.10.0, numpy 2.5.5, scipy 1.18.1, rapidfuzz 4.0.1; `OMP_NUM_THREADS=1`.
