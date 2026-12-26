# Transfer: does the general model hold on lists it never saw?

Development log. **Validation pairs only**: no test file was read.

The try-it page runs a general-purpose model: every record is flattened to one text
field, so it works on any two lists whatever their columns. It was fitted on Abt-Buy
alone. The brief's next hardest part is accuracy on data never seen; a published
fine-tuned matcher trained on one benchmark fell to 29-49 F1 on WDC Products. This
measures our model the same way.

## Method

`benchmarks/public/run_transfer.py` fits the flattened model on the training pairs of
some benchmarks, calibrates it and fits its three-answer thresholds on their validation
pairs, and scores the **validation** pairs of benchmarks that took no part in fitting
(leave one benchmark out over Abt-Buy, Amazon-Google, Walmart-Amazon and WDC
Products). Nothing about the held-out benchmark is used, thresholds included. Three
readings per held-out benchmark, each the F1 of the forced label:

- **as shipped**: its whole tables, scored by whichever classifier the matcher picks
  (the short-list one when the tables hold fewer than half the records of the smaller
  training table);
- **whole classifier**: the same tables scored by the whole-table classifier whatever
  their size (`—` when not recorded);
- **small lists**: 1000 pairs, each inside a sub-list of 3-20 records a side drawn
  around it, half of them its blocking neighbours, as the page matches a pasted sample.

The run record also holds average precision and the best F1 any threshold could reach
on the held-out pairs; the second is a diagnostic of ranking alone, never a result,
because choosing that threshold reads the held-out labels. One seed unless stated.
`*` marks a benchmark the model was fitted on (not transfer). Run record:
[`transfer-valid-run.json`](transfer-valid-run.json).

## Engine changes measured here

- **Model numbers with a short suffix** (`fix(engine)`): "SD1100 IS" and "SD1100IS"
  gave different codes, so the page's true Canon match read as a code conflict. A one-
  or two-letter suffix written apart now also gives the joined code, and a joined code
  its stem, so both spellings carry the same codes; two suffixes of one stem still
  differ. Two misreadings of flattened records went with it: a price glued to the next
  quantity's digits (`149.00 46in` read as `149.0046in`) and a price glued to a short
  word before it (`blue 199.99` read as code `blue19999`).
- **Quantities unit by unit** (`feat(engine)`): `qty_units_shared`, `qty_agree`,
  `qty_conflict`. `num_conflict` fires whenever two listings differ in price, so a
  classifier learns to discount it; these compare only quantities that carry a unit,
  in units both sides state (8GB against 16GB, 46in against 52 inch), whatever the
  columns. "inches" and "megapixel(s)" now read as units.
- **`monotone=True`** (`feat(engine)`, off by default): similarities may only raise a
  probability and conflicts only lower it.
- **`context=False`** (`feat(engine)`, on by default): drop the context margins.

## Results (F1: as shipped / whole classifier / small lists)

| model | Abt-Buy | Amazon-Google | Walmart-Amazon | WDC Products |
|---|---|---|---|---|
| **A** today's demo: engine at 70b5377, Abt-Buy only, defaults | 95.1 / 95.1 / 92.5* | 65.8 / 65.8 / 23.0 | 53.3 / 53.3 / 20.2 | 5.9 / 5.9 / 36.4 |
| B fixed engine, Abt-Buy only, defaults | 95.5 / 95.5 / 91.2* | 65.8 / 65.8 / 27.3 | 58.3 / 58.3 / 22.9 | 4.8 / 4.8 / 37.0 |
| **C** fixed engine, Abt-Buy only, label memory off (**shipped**) | 96.5 / 96.5 / 91.8* | 63.7 / 63.7 / 44.6 | 66.8 / 66.8 / 64.0 | 4.2 / 4.2 / 20.6 |
| C, seed 1 | 96.5 / 96.5 / 91.1* | 64.0 / 64.0 / 35.6 | 68.0 / 68.0 / 36.5 | 3.8 / 3.8 / 29.3 |
| C, monotone | 95.8 / 95.8 / 90.4* | 58.2 / 58.2 / 38.3 | 47.2 / 47.2 / 45.9 | 10.0 / 10.0 / 19.6 |
| C, smaller trees (8 leaves, 100 per leaf, 200 rounds) | 96.8 / 96.8 / 92.9* | 62.5 / 62.5 / 49.6 | 66.1 / 66.1 / 59.9 | 4.2 / 4.2 / 18.4 |
| C, records read as first column + the rest | 96.0 / 96.0 / 91.9* | 67.2 / 67.2 / 41.5 | 58.7 / 58.7 / 55.1 | 4.5 / 4.5 / 22.7 |
| **L1** all other three, defaults | 62.7 / — / 62.9 | 39.0 / — / 35.3 | 38.9 / — / 36.3 | 18.2 / 18.2 / 33.3 |
| L2 all other three, label memory off | 65.0 / — / 62.1 | 34.8 / — / 33.0 | 56.6 / — / 53.6 | 8.6 / 8.6 / 25.6 |
| L3 L2, each source capped at 6000 / 2000 pairs | 59.9 / — / 57.1 | 37.3 / — / 36.3 | 54.3 / — / 49.4 | 5.7 / 5.7 / 22.7 |
| L4 L3, monotone (stopped after one) | 59.5 / 66.1 / 60.0 | | | |
| **L5** L2 without WDC as a source | 65.7 / 83.4 / 61.5 | 55.3 / 58.2 / 48.4 | 61.9 / 61.9 / 51.4 | 8.6 / 8.6 / 25.6 |
| L6 L5, `context=False` | 60.9 / 60.5 / 55.3 | 32.2 / 33.8 / 33.0 | 41.4 / 41.4 / 41.7 | **39.9 / 39.9 / 37.0** |
| L7 L5, monotone | 35.7 / 73.0 / 46.9 | 59.2 / 63.9 / 51.5 | 63.2 / 63.2 / 58.6 | 6.7 / 6.7 / 16.8 |
| L9 L5, records read as first column + the rest | 38.6 / 62.5 / 35.8 | 60.0 / 57.6 / 51.9 | 63.4 / 63.4 / 42.3 | 7.9 / 7.9 / 27.7 |
| L11 L5, margins clipped at zero (scratch change, not committed) | 56.4 / 79.6 / 59.0 | 51.3 / 56.4 / 46.9 | 65.2 / 65.2 / 51.0 | 13.9 / 13.9 / 27.5 |

In-domain for scale: the structured engine reads 95.9 / 78.9 / 89.4 / 80.5 on these
four (crossfit valid F1, [integration.md](integration.md)). Every transfer number is far
below; the general model is a demonstration, and a model fitted on a customer's own
labelled pairs is the product.

## What the table says

1. **Label memory must be off for lists never seen.** It describes the training lists'
   records. With it on (A, B) the short-list classifier answered 41-60% of
   Amazon-Google and Walmart-Amazon pairs `unsure` in small lists, and small-list F1
   there was 20-27; off (C), 45 / 64. All other three sources with defaults (L1) is
   among the worst models in the table: the selection rule kept the entity classifier,
   whose classes are training products, in three of four fits, and memory in three.
2. **WDC Products as a source hurts every other benchmark.** L2 against L5, held-out
   Amazon-Google 34.8 against 55.3, Walmart-Amazon 56.6 against 61.9, Abt-Buy (whole
   classifier) far lower. Capping each source (L3) does not cure it. WDC's training
   pairs are 43% matches against 11% in its validation pairs, and are mostly corner
   cases.
3. **Adding Amazon-Google or Walmart-Amazon to Abt-Buy does not reliably help the
   benchmark left out.** C against L5: Amazon-Google 63.7 against 58.2 (whole classifier),
   Walmart-Amazon 66.8 against 61.9, WDC 4.2 against 8.6; on small lists 44.6 / 64.0 /
   20.6 against 48.4 / 51.4 / 25.6. The whole-table readings are stable across seeds
   (C seed 1: 64.0 / 68.0 / 3.8); the small-list ones are not (35.6 / 36.5 / 29.3), so
   only large differences there mean anything.
4. **The short-list classifier transfers worse than the whole-table one.** Where both
   were read on the same whole tables, the whole-table classifier is mostly better:
   Abt-Buy 83.4 against 65.7 (L5), 73.0 against 35.7 (L7), Amazon-Google 58.2 against
   55.3 (L5), though 57.6 against 60.0 in L9. A pooled training table is
   no real list, so "half its smaller side" sends a 1000-record customer list to the
   short-list classifier; a single-source model (C, full context 540 records) does not
   have the problem.
5. **Context is what makes thresholds transfer between sparse catalogues, and what
   breaks WDC.** With context margins, the forced threshold lands within 0-6 points
   of the best any threshold could do on Abt-Buy, Amazon-Google and Walmart-Amazon (L5
   whole classifier 83.4 against 83.4, 58.2 against 63.9, 61.9 against 62.1). Without
   them (L6) those fall by 20-25 points. On WDC the opposite: its lists are dense in near-
   identical siblings and long descriptions, true matches are rarely a record's closest
   candidate (median char margin -0.37 for matches in L5's model), and every
   context model answers almost every WDC match `non-match` (F1 4-18 at the transferred
   threshold, though the best threshold reaches 28-45). Without context, WDC reads
   **39.9**, inside the 29-49 the published fine-tuned matcher reached. Clipping
   margins at zero (L11) is not enough (13.9).
6. **Monotone constraints and smaller trees** move the ranking a little but shift
   calibration; at the transferred thresholds they are not better (C-monotone, L7,
   C-smaller trees). Reading records as first column + the rest (H1, L9) is mixed.

## Decision

`demo/build_model.py`: Abt-Buy only, label memory and entity classifier off, engine
defaults otherwise (configuration C). No setting was chosen by the page's sample.
Built with scikit-learn 1.8.0 (the page's Pyodide), the page's sample now reads
(true matches a1-b2, a2-b1, a4-b4; one link per record):

| Pair | Truth | today (A) | rebuilt |
|---|---|---|---|
| a1 Canon SD1100 IS / b2 Canon SD1100IS | match | 75.3%, unsure | 100%, match |
| a2 Sony DSC-W120 / b1 Sony DSC-W120 | match | 100%, match | 100%, match |
| a4 Logitech MX Revolution / b4 Logitech MX Revolution | match | 92.7%, match | 88.9%, unsure |
| a5 iPod nano 8GB / b3 iPod nano 16GB | different | 92.7%, match | 66.7%, unsure |
| a2 Sony DSC-W120 / b6 Sony DSC-W130 | different | 75.0%, unsure | 3.9%, non-match |
| a3 Samsung 46in LN46A650 / b5 Samsung LN52A650 52 inch | different | 40.0%, non-match | 1.8%, non-match |

No pair is linked wrongly. The iPod capacities now reach the classifier as a quantity
conflict, but one Abt-Buy-only model has seen few such pairs; it answers `unsure`
rather than `match`.

## Next

- WDC: no single model here holds both kinds of list. Context helps sparse catalogues
  and breaks dense ones; the next step is a context feature whose meaning does not
  depend on density (for instance a margin read against how close siblings are across
  the whole list), or choosing context per list from what the list itself shows.
- Small lists are where the page lives, and their thresholds swing with the seed in
  transfer; the short-list classifier's calibration is the weak point.
- `full_context` for pooled training: if a model is ever fitted on several sources,
  the size above which a list counts as whole should come from the sources' own
  tables, not their union.

## Machine

Intel Xeon @ 2.30 GHz, 4 vCPU, Linux 6.18, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1,
scikit-learn 1.10.0, rapidfuzz 4.0.1, `OMP_NUM_THREADS=1`, one run at a time. The demo
model was built with scikit-learn 1.8.0, NumPy 2.4.6, SciPy 1.18.0.
