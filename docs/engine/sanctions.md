# The sanctions-name edition

`joinless.engine.sanctions` screens a person or organisation name, optionally with a date
of birth, a country and an entity kind, against sanctions lists held in **local files**.
Every hit carries a score, an answer (`match`, `unsure` or `non-match`) and the reasons
behind it. It is tuned for recall: `unsure` is the review queue, and evidence that
contradicts a name match sends it to review rather than dismissing it.

Screening makes no network call. Only the fetch script below downloads anything.

## Lists and their licences

| Source | Fetched by default | Licence | Notes |
|---|---|---|---|
| US OFAC SDN list (`us-ofac-sdn`) | yes | Public domain: a work of the US Government (17 U.S.C. 105) | `SDN.CSV`, `ALT.CSV` (aliases), `ADD.CSV` (addresses) from `https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/`; the legacy `https://www.treasury.gov/ofac/downloads/sdn.csv` also answered on 2026-12-26, with a file of the same size |
| UK Sanctions List (`uk-sanctions-list`) | opt-in (`--source uk-sanctions-list`) | Open Government Licence v3.0, which allows commercial use with attribution | `https://sanctionslist.fcdo.gov.uk/docs/UK-Sanctions-List.csv`. Attribution: "Contains public sector information licensed under the Open Government Licence v3.0." |
| EU consolidated financial sanctions list | no | not confirmed | The file downloads, but no licence for the file itself that clearly permits commercial reuse was found, so it is not offered |
| OpenSanctions (data or Pairs) | no | CC BY-NC (non-commercial), Pairs gated | **Not downloaded or used** in the product or its evaluation |

Lists are never committed to this repository. They change daily; each keeps its own
licence.

```sh
python scripts/fetch_sanctions_lists.py                       # OFAC only
python scripts/fetch_sanctions_lists.py --source us-ofac-sdn --source uk-sanctions-list
```

The cache is `$JOINLESS_SANCTIONS_DIR`, else `~/.cache/joinless/sanctions`. Each run
writes `manifest.json` with the URL, size, SHA-256, fetch time and licence of every file.

Your own list can be screened too: JSON Lines with `{"id", "name", "aliases"?, "kind"?,
"birth_dates"?, "countries"?}` per line, `kind` one of `person`, `organization`,
`vessel`, `aircraft`.

## Using it

```python
from joinless.engine.sanctions import Screener, load_watchlist

screener = Screener(
    load_watchlist("~/.cache/joinless/sanctions")
)  # a directory or a file
hits = screener.screen(
    "Name To Check", birth_date="1970-01-01", country="Freedonia", kind="person"
)
for hit in hits:
    print(hit.entry_id, hit.matched_name, hit.score, hit.decision, hit.reasons)
```

The same from the shell (`joinless engine screen --watchlist DIR "Name"`) or over HTTP
(`POST /v1/screen` on `joinless serve --watchlist DIR`; see [serving.md](serving.md)).
A response's overall `decision` is `match` if any hit is, else `unsure` if any is, else
`non-match`. Non-match hits are returned only when asked (`include_non_matches`).

The index is built once, when the screener (or the server) starts. The lists of
2026-12-26 hold 19,635 OFAC and 6,478 UK entries (see the run record below).

## How names are compared

1. **Normalisation.** Any script is transliterated to Latin letters with `anyascii`
   (ISC licence; chosen over `unidecode`, which is GPL), except that Arabic-script letters
   are written so their long vowels survive (`anyascii` drops alif and writes waw and yeh
   as `w`/`y`, so "nwr" would never meet *Nur*), and each Han character or Hangul syllable
   stays a word (one syllable of a name). Case and diacritics are folded, apostrophes
   join a word (so a Cyrillic soft sign does not split one), `&` is "and", other
   punctuation becomes a space. For a person, honorifics, ranks and generational suffixes
   are dropped (`Dr`, `Shaykh`, `Haji`, `General`, `Jr` ...). For an organisation, legal
   forms are dropped from either end (`Ltd`, `LLC`, `OOO`, `GmbH`, `S.A.`, `PJSC`,
   `S.A. de C.V.`, `DMCC`, "Limited Liability Company", "Obshchestvo s Ogranichennoy
   Otvetstvennostyu" ...).
2. **Word order** does not matter: tokens are aligned one to one, best pairs first. A
   token may also align with two or three adjacent tokens of the other name written as
   one word: *Abdelghaffar* with *Abdul Ghaffar*, *Jamaleddine* with *Jamal al Din*,
   *Jinghe* with *Jing He*.
3. **Token comparison:** Jaro-Winkler similarity, raised to 0.95 for equivalent given
   names, 0.88 when the phonetic keys agree, 0.86 when only the coarse keys do, 0.8 when
   a word of four letters or more ends the other (*Kader*, *Abdelkader*), 0.9 when one is
   the other's initial, 1 when equal.
4. **Phonetic key:** a Metaphone-style consonant skeleton tuned for transliteration
   (`ph`/`f`, `kh`/`h`, `q`/`k`, `qu`/`kv`, `w`/`v`, `tch`/`ch`, `dh`/`d` ...; a
   Belarusian final `-au`/`-ou` reads as Russian `-ov`; vowels after the first letter
   dropped). *Mohammed*, *Muhammad* and *Mohamad* share a key; so do *Yevgeny*/*Evgeniy*,
   *Kaddafi*/*Qadhafi* and *Marshalau*/*Marshalov*. It is not Double Metaphone. The
   **coarse key** also merges voicing pairs (`b`/`p`, `d`/`t`, `v`/`f`, `z`/`s`) and
   `g`/`h`/`kh`/`ch`/`j`/`k`, for Korean romanisations (*Jong*/*Chong*, *Bak*/*Pak*) and
   Belarusian or Ukrainian *h* for Russian *g* (*Haidukevich*/*Gaidukevich*).
5. **Given names** that no spelling rule brings together are in a small table of
   equivalents, mostly Belarusian, Ukrainian and Russian forms (*Aleh*/*Oleg*,
   *Uladzimir*/*Volodymyr*/*Vladimir*, *Siarhei*/*Sergey*, *Mikalai*/*Nikolay* ...), which
   is also applied to the stem of a patronymic (*Uladzimiravich*/*Vladimirovich*).
6. **Acronyms:** a one-word name (or initials written apart) that is the other's
   initials, with or without minor words such as *of* and *the*, counts as a match of the
   whole name (*NIOC*, *National Iranian Oil Co*).
7. **Weights:** a token is weighted by its rarity in the loaded lists, so a shared
   *Mohammed* counts for less than a shared rare surname. Particles (`al`, `bin`,
   `van` ...) and East Slavic patronymics weigh 0.3.
8. **The name score** is not a hand-set formula. The alignment yields an alignment score
   (the weighted mean of the aligned pairs, where a token the query has and the list
   lacks costs more than a middle name the list has and the query lacks) and the evidence
   behind it: how much of each name was aligned, the weakest aligned pair and its
   letters, the heaviest token left out on each side, token counts, the mean pair, the
   rarest aligned token, the two names written as one word, whether one is the other's
   acronym. A gradient-boosted tree ensemble (300 trees of depth 3) turns that evidence
   and the listed entry's kind into the probability that the two are the same name. It
   was fitted with scikit-learn (`scripts/fit_sanctions_model.py`) on the **development
   half of the OFAC evaluation** below, and ships as plain numbers in
   `joinless/engine/sanctions/_fitted.py`, with what it was fitted on recorded there.
   Nothing is fitted or downloaded at run time, and no language model is trained or
   called. A name with exactly the query's tokens scores 1 by rule.
9. **Candidates:** every listed name is indexed by its tokens' phonetic keys, coarse
   keys and first three letters, its joined phonetic key and its acronyms. The
   candidates sharing keys with the query are ranked by a cheaper alignment, and the best
   100 names are compared in full.
10. **Aliases:** every alias and every non-Latin spelling a list publishes is a name of
    its entry; the hit reports which one matched, with the name score and the alignment
    score behind it.

Then evidence moves the score, each move reported as a reason:

| Evidence | Effect |
|---|---|
| same date of birth | +0.05 |
| birth year inside a listed range | +0.02 |
| every listed birth date two or more years away | -0.10 |
| country (nationality, citizenship, place of birth, address) listed | +0.02 |
| the entry lists countries, and not this one | -0.03 |
| a different entity kind (person against a vessel ...) | -0.15 |

Evidence the list does not carry is ignored. Score `>= 0.96` is `match`, `>= 0.38` is
`unsure`, lower is `non-match` (`Screener(match_threshold=..., review_threshold=...)` to
change them). The name score is a probability, so these thresholds are on a different
scale from the first version's (0.94 and 0.83).

## Evaluation

**This is not the OpenSanctions benchmark.** No labelled screening data that may be used
commercially exists, and OpenSanctions Pairs is CC BY-NC and gated, so it is not used.
The evaluation is built from the public lists themselves
(`joinless.engine.sanctions.evaluation`, run by `scripts/evaluate_sanctions.py`):

- **Positives:** for each entry with an alias that differs from its other names after
  normalisation, one such alias is held out of the list and screened. Finding its entry
  is a hit. These are the lists' own alternative spellings, scripts, former names and
  translations.
- **Negatives:** names on no list but built from list tokens, so they are hard: a listed
  person's given names with another listed person's surname, or an organisation's name
  with its rarest word swapped for another organisation's. Real customer files are mostly
  far less like the lists, so the review rates here are **pessimistic**. Some of them are
  in fact a respelling of another listed name (a made-up "Muhammad Jaber" when the list
  has a "Mohammad JABER"), which any screener should send to review; they are kept, so
  the review rates count them as false alerts.
- **Strata**, fixed by the case and not by the screener:
  - *spelling variant*: every word of the shorter of the alias and one of the entry's
    remaining names has a counterpart in the other, a word whose letters have an Indel
    similarity of at least 0.5 (0.6 when both have five letters or more) or its initial.
    Words the shorter name lacks are allowed (a middle name left out);
  - *partly different*: not that, but the letters of the whole names are at least 0.6
    alike: mostly one word replaced (a changed surname, another first name);
  - *different name*: neither (a former name, a translation, a nickname), which no name
    comparison can be expected to find.

  The first run record counted every alias whose whole letters were 0.6 alike as a
  spelling variant. That put changed surnames (*Given Patronymic X* for *Given
  Patronymic Y*) among the variants, though nothing in a name can tell them from the
  hard negatives, which are built exactly that way; the record keeps that criterion as
  `similar-letters`.
- **Split:** entries are halved by a hash of their id. Thresholds are chosen on the
  development half; figures below are from the test half. Each list is evaluated on its
  own, so an entity listed by both is not counted as a wrong hit. The name scorer was
  fitted on the OFAC development half, so OFAC thresholds chosen on it are chosen on
  the scorer's own training cases and let through more test negatives than their target
  (2.4% for a 1% target); the review rates actually measured on the test half are given
  with every figure. The UK list is out of sample for the scorer.
- **Recall** is the share of positives whose entry scores at or above a threshold. The
  **review rate** is the share of negatives with any hit at or above it.

Figures from the run record
[`benchmarks/20261226T110039Z-sanctions-eval.json`](../../benchmarks/20261226T110039Z-sanctions-eval.json),
compared with the previous screener on the same evaluation, in
[`benchmarks/20261226T110852Z-sanctions-eval.json`](../../benchmarks/20261226T110852Z-sanctions-eval.json)
(produced by the code of commit `e6b797e`: the new strata, the first screener). Both: x86_64,
4 CPUs, Linux, Python 3.13.18, rapidfuzz 4.0.1, anyascii 0.3.3; list files fetched
2026-12-26, SHA-256 in the records. Test half: 2,000 negatives per list; 1,578 OFAC and
1,263 UK person spelling variants, 1,207 OFAC and 316 UK organisation spelling variants.

Recall on **spelling variants** at fixed review rates (threshold set on development
negatives; the review rate then measured on test negatives in brackets):

| Review rate (dev target) | OFAC persons, before | OFAC persons, now | UK persons, before | UK persons, now |
|---|---|---|---|---|
| 1% | 64.5% (1.7%) | 87.7% (2.4%) | 74.4% (0.9%) | 75.7% (1.5%) |
| 5% | 78.9% (5.1%) | 92.9% (7.1%) | 83.1% (5.3%) | 87.9% (5.3%) |
| 10% | 85.1% (9.6%) | 94.1% (11.7%) | 87.1% (10.7%) | 92.4% (9.7%) |

| Review rate (dev target) | OFAC organisations, before | now | UK organisations, before | now |
|---|---|---|---|---|
| 1% | 37.8% | 59.0% | 31.3% | 32.0% |
| 5% | 52.6% | 73.4% | 52.2% | 58.2% |
| 10% | 58.9% | 76.8% | 60.1% | 73.7% |

At the shipped thresholds (test half):

| | OFAC, before (0.83 / 0.94) | OFAC, now (0.38 / 0.96) | UK, before | UK, now |
|---|---|---|---|---|
| hard negatives sent to review | 31.5% | 9.6% | 30.3% | 9.6% |
| recall at `unsure` or better, all aliases | 61.1% | 63.0% | 68.9% | 73.7% |
| ... spelling variants | 83.0% | 85.5% | 85.9% | 88.5% |
| ... persons / organisations | 82.0% / 45.3% | 83.1% / 47.6% | 80.1% / 43.0% | 84.9% / 47.7% |
| hard negatives answered `match` | 1.5% | 0.2% | 0.9% | 0.6% |
| a positive's wrong entry answered `match` | 2.2% | 1.1% | 3.0% | 1.3% |
| recall at `match`, all aliases | 36.0% | 31.9% | 52.5% | 47.4% |
| true entry ranked first, all aliases | 66.8% | 72.4% | 74.8% | 80.2% |
| mean screening time per query | 9.0 ms | 25.6 ms | 7.5 ms | 16.9 ms |

(The "before" spelling-variant row uses the new strata, so it differs from the first
record's 82.5% / 88.1%.) The shipped thresholds are the lowest at which neither list's
development half sends more than 0.5% of its hard negatives to `match` (0.955 on UK,
0.844 on OFAC) or more than 10% to review (0.371 on UK, 0.343 on OFAC), rounded up.

What changed, and what each part bought (judged on the development halves while
building it; those intermediate runs are not run records, so no figure is given):

- **The fitted scorer** did most of it. The hand-set mean could not tell "every word of
  the shorter name found, one middle name left out" from "one word replaced", which is
  what separates a respelled alias from a hard negative.
- **Compounds, coarse keys, given-name equivalents and the Arabic, Han and Hangul
  reading** mostly let more true entries reach the full comparison; most of the UK
  person variants the shortlist missed before were Arabic-script aliases.
- **The review queue** is a third of what it was at the shipped review threshold, at
  slightly higher recall.

What these numbers say:

- The goal of 99% recall on person spelling variants is **not reached**: about 94%
  (OFAC) and 92% (UK) at a 10% review rate on these hard negatives, 88% and 76% at 1%.
  What is left is mostly short or very common names (two-word Korean and Chinese names,
  *Luis Chang* for *Luis Alfonso Chang Navarro*), an alias that is only part of the
  listed name, and the hard negatives that are themselves respellings of listed names,
  which cap recall at low review rates.
- Organisations are found far less often than people. Many organisation aliases are
  translations ("Dubnenskii Kabelnyi Zavod" for "Dubnensky Cable Plant") or unrelated
  trading names, which a name comparison cannot bridge.
- Real customer files are far less like the lists than these negatives, so the same
  thresholds should send fewer names to review there; that is not measured here. A
  birth date or country, when the customer record has one, moves scores apart.
- No figure here is comparable to a vendor's or to the OpenSanctions benchmark.

To reproduce:

```sh
python scripts/fetch_sanctions_lists.py --source us-ofac-sdn --source uk-sanctions-list
python scripts/evaluate_sanctions.py --cache ~/.cache/joinless/sanctions
# Refit the name scorer (needs the engine extra), then format it:
python scripts/fit_sanctions_model.py --cache ~/.cache/joinless/sanctions --trees 300
python -m ruff format joinless/engine/sanctions/_fitted.py
```

The lists change daily, so a later run measures a different list.

## Not claimed

- That the screener meets any regulator's expectation. Screening programmes need their
  own validation, on their own customers, by their own compliance staff.
- Coverage of lists other than those loaded.
- Accuracy on any labelled screening benchmark.
