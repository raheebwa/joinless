# ADR-0018 — joinless becomes a full matching engine

**Status:** Accepted · **Date:** 2026-12-26 · **Supersedes:** [0010](0010-claim-scope.md),
[0012](0012-bring-your-own-labelled-pairs.md); amends [0004](0004-synthetic-fixtures-only.md)

## Context

ADR-0010 bounded every claim to four name scorers on one synthetic benchmark, and ruled out
state-of-the-art accuracy as a non-goal. ADR-0012 allowed exactly one scope addition and
explicitly rejected multi-field comparison, more blocking strategies, clustering, model
training, serving and schema mapping.

The owner has decided, on purpose, to reverse both. The product is now a record-matching
engine for payment companies and anyone else holding messy customer, supplier or product
lists, sold at roughly a third of what a hosted large model costs for the same volume.
That needs exactly what ADR-0012 rejected.

## Decision

joinless grows a matching engine under `joinless/engine/`:

- **Many fields.** Records are mappings of field to value. Each field has a type (text,
  name, code, number, date, …) that selects its comparisons.
- **Any size of list.** Candidate generation is blocking, never a cross product; memory
  stays bounded by chunking.
- **Learned pair classifier.** Small classical models (gradient-boosted trees, logistic
  regression, isotonic calibration) may be fitted on labelled pairs. Frozen pretrained
  encoders may be run locally as feature extractors. **No language model is trained or
  fine-tuned, and no hosted model is called** — at fit time or at match time.
- **Three answers, not two.** Every pair is `match`, `non-match` or `unsure`. Unsure is a
  first-class output, chosen when calibrated evidence falls between two thresholds that
  are fitted on validation data, never on test data.
- **One-to-one links** when the caller asks for them, by maximum-weight assignment over
  calibrated probabilities.
- **Three deliveries:** the Python package, a self-hosted HTTP server, and a
  sanctions-name edition.

Claims change accordingly. Accuracy on public benchmarks **may** be claimed, but only:

- on the standard published splits, with test labels held by a separate scorer
  (`scorer/`, never imported by `joinless/`) that records every look at test labels in an
  append-only ledger;
- next to the best published rival on **identical** pairs — a rival scored on a different
  or smaller test set is reported as such and is not a like-for-like comparison;
- as public-benchmark evidence only. The deciding evidence is fresh real pairs collected
  and double-labelled after the engine is frozen.

## Kept from earlier records

ADR-0011 (no tuning on test), ADR-0013 (fail closed), ADR-0014 (optional heavy installs),
ADR-0016 (tests assert behaviour, 100% coverage) all still bind. The original name-scorer
benchmark and its run records stay as they are; they describe what they measured.

## Consequences

- Real public corpora enter the repository's tooling. Their data is downloaded, never
  committed, and keeps its own licence.
- OpenSanctions Pairs is gated and non-commercial: it may be used for research
  measurement only, and not in the product, until permission is obtained.
- The "not claimed" list of ADR-0010 is replaced by the rules above. "Privacy-preserving
  record linkage" remains a term this project does not use.
