# ADR-0018 — joinless becomes a full matching engine

**Status:** Accepted · **Date:** 2026-12-28 · **Supersedes:** [ADR-0010](0010-claim-scope.md)
(claim scope), [ADR-0012](0012-bring-your-own-labelled-pairs.md) (scope) · **Amends:**
[ADR-0004](0004-synthetic-fixtures-only.md)

## Context

ADR-0010 ruled out any claim about best accuracy and ADR-0012 ruled out growing past a
labelled-pairs input path. Both were right for a project asking what a name matcher costs on
a laptop. The owner has since asked a different question: can a matcher that runs on an
ordinary computer, with no hosted model, equal the best published accuracy? That question
cannot be answered inside either decision, so both are reversed on purpose.

## Decision

**1. Scope.** The package links records with many fields, over lists too large to compare
exhaustively, one to one where asked, and answers `unsure` when evidence is thin. Blocking,
multi-field comparison, a fitted classical model, assignment and a self-hosted server are in
scope. The original name scorers and their benchmark stay as they are.

**2. What may be fitted.** Classical models only: gradient-boosted trees, linear models,
calibrators. No language model is trained or tuned. A frozen, openly licensed local model
may be used as one source of evidence, always optional, never hosted.

**3. Claims.** An accuracy claim names the benchmark, the protocol, the published score it is
compared with and that score's source. Three figures are reported wherever they differ:
each pair judged alone, pairs judged with their competing candidates in view, and the same
with one-to-one links enforced. Only the first is the protocol published pairwise scores
use, and a comparison says which one it is.

**4. Test answers.** Test labels are held by a separate scorer (`evals/`), under a different
OS user, with a submission budget and a log. It answers with totals, never with which pairs
were wrong. Development uses training and validation pairs alone. Public labels can be
downloaded by anyone, so this guards against accident and not against intent; the deciding
evidence is fresh pairs collected after the engine is frozen.

**5. Real data.** ADR-0004 still governs this repository: no real corpus is committed, in
code, tests or examples. Evaluation downloads real data to a directory outside it.

## Consequences

- ADR-0010's other limits stand: `privacy-preserving record linkage` is still not claimed,
  nor is `first` or `only`, nor any platform without a run record.
- The work ADR-0012 left to Splink, dedupe and Zingg is now duplicated in part. The reason to
  accept that is a measured accuracy difference; if there is none, this decision was wrong.
- ADR-0014's boundary holds: the base install stays light, and each heavier capability is an
  extra that nothing imports at package load.

## Alternatives rejected

**A separate package.** The scoring, evaluation and record-keeping discipline is what makes a
claim here worth reading, and a second repository would start without it.

**Tune a language model.** It is the published route to these scores and needs a GPU per
customer dataset. A fitted tree model trains in seconds on the machine the data is already on.
