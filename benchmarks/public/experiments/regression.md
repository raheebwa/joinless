# Regression: Abt-Buy after the transfer merge

Development log. **Validation pairs only**: no test file was read.

After round 4 (a22bd68) the branch with the transfer work was merged (458c407):
c16a16f (suffixed codes, units), 78cb744 (qty features), 0702cef (monotone, off by
default), e390f0f (context switch, on by default). Abt-Buy crossfit validation F1 went
from 95.9 to 95.0 on seeds 0-2.

## Protocol

`OMP_NUM_THREADS=1 PYTHONPATH=<tree> python benchmarks/public/run_valid.py --only
<benchmark> --seeds ...`, crossfit validation F1 (`valid_crossfit`). Every tree is a
`git archive` of one commit, with `joinless.__file__` checked. To bisect, c16a16f and
then 78cb744 were cherry-picked onto a22bd68, so the round-4 engine changes are in all
four trees. Six seeds, because Amazon-Google moves by ±2 points between seeds.
2 of 4 shared cores.

## Bisect (crossfit valid F1, seeds 0-5)

| tree | Abt-Buy | Amazon-Google |
|---|---|---|
| a22bd68 (round 4) | **95.33** [96.0 95.5 96.0 93.9 96.0 94.5] | 77.91 [78.8 79.7 78.4 76.2 77.4 77.1] |
| + c16a16f codes and units | **95.83** [96.3 96.3 94.8 96.0 96.1 95.5] | 77.44 [79.1 76.8 77.2 75.5 77.7 78.3] |
| + 78cb744 qty features | **95.10** [95.1 94.9 95.1 94.8 96.1 94.6] | 77.44 (same per seed) |
| c19ae0e (merged head) | **95.10** (same per seed) | 77.44 (same per seed) |
| head + fix (2f8dddc) | **95.59** [95.1 96.0 95.3 95.5 96.1 95.5] | 77.72 (seeds 0-2, same as head) |

- The round-4 figure, 95.9, was three lucky seeds: seeds 3 and 5 read 93.9 and 94.5,
  and six seeds give 95.3.
- c16a16f does not cost Abt-Buy (+0.5, within noise). 78cb744 does: lower or equal on
  5 of 6 seeds, -0.7 on average. 0702cef and e390f0f change nothing at their defaults
  (head equals the c16a16f + 78cb744 tree seed for seed).
- Amazon-Google: c16a16f is -0.5 on six seeds, inside its seed spread; 78cb744 and the
  fix change no Amazon-Google pair's score (its records state almost no units). No cause
  to act on.

## Why the qty features cost Abt-Buy

`qty_agree` asked for the same canonical string on both sides. Abt-Buy cameras are
listed as "10.1 megapixels" on one side and "10 megapixel" on the other (likewise 12.3
against 12, 9.1 against 9). c16a16f began reading "megapixel(s)" as `mp`, so those
matches now carried a quantity conflict in the description: 11 training and 6
validation matches had an `mp` conflict, against 663 training non-matches. The
classifier learns that a description conflict means a non-match, and the pairs it
moves are in the low-score tail where the crossfit thresholds sit. The ranking hardly
changed (in-sample valid F1 96.0 → 96.3, AP of the chosen mix 0.9940 → 0.9937); what
moved is a handful of pairs near the threshold, e.g. seed 0: 8 false positives where
there were 2.

## Fix (2f8dddc)

`quantities_agree`: a value agrees with a less precise one in the same unit when it
rounds or cuts to it at that one's last digit **and** lies within 5% of it. 10.1 and
9.9 agree with 10; 10.1 does not agree with 11, 2.7 not with 2.5, 8GB not with 16GB,
46in not with 52in. The 5% bound matters because "2.0 GHz" is read as `2ghz`, whose
last digit alone cannot tell it from 2.2: without the bound, Abt-Buy GHz conflicts among
validation non-matches fell from 17 to 9. With the fix, validation matches with an
`mp` conflict go from 6 to 0, and GHz conflicts are as before.

The demo-sample behaviour is kept, and its tests still pass: "SD1100 IS" ≡ "SD1100IS",
8GB against 16GB and 46in against 52 inch are conflicts. Nothing traded off.

Left as is (seen in the errors, no general fix yet):
- `x` is read as a unit, and "5x optical zoom" against "2x digital zoom" is a conflict
  (7 validation matches). It is still informative (WDC: 391 training matches agree on an
  `x` value, 72 conflict), so it stays.
- Thousands separators: "1,920 x 1,080" reads as `1` and `920x`. Reading them would
  change the `num_*` features on every benchmark; for another round.
- Several values in one unit ("18w rms / 50w max x 4" against "200w") read as a
  conflict.

## Final (crossfit valid F1, seeds 0 1 2, 2f8dddc)

| benchmark | round 4 (a22bd68) | merged head | fixed |
|---|---|---|---|
| Abt-Buy | 95.9 [96.0 95.5 96.0] | 95.0 [95.1 94.9 95.1] | **95.5** [95.1 96.0 95.3] |
| Amazon-Google | 78.9 [78.8 79.7 78.4] | 77.7 [79.1 76.8 77.2] | **77.7** [79.1 76.8 77.2] |
| Walmart-Amazon | 89.4 | 89.3 | **89.3** [89.3 89.3 89.3] |
| DBLP-Scholar | 95.9 | 96.2 | **96.2** [96.2 96.2 96.1] |
| WDC Products | 82.2 | 82.5 [83.5 82.5 81.3] | **82.4** [83.0 81.8 82.4] |

Over six seeds Abt-Buy is 95.59 against 95.10 at the merged head and 95.33 at round 4.
WDC over five seeds: merged head 82.50 [83.5 82.5 81.3 83.5 81.6], fixed 82.76 [83.0
81.8 82.4 83.7 82.9]; the "83.0" read at the head was one seed. Blocking recall is
unchanged (Abt-Buy 0.999, WDC 0.857). Run record:
[`regression-valid-run.json`](regression-valid-run.json).

The page's model (`demo/build_model.py`) was fitted before this change; its qty
features would now read rounded megapixels as agreeing. It has not been rebuilt here.

## Machine

Intel Xeon @ 2.30 GHz, 4 vCPU (2 used), Linux 6.18, Python 3.13.18, NumPy 2.5.5, SciPy
1.18.1, scikit-learn 1.10.0, rapidfuzz 4.0.1, `OMP_NUM_THREADS=1`.
