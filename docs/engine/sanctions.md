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
   (ISC licence; chosen over `unidecode`, which is GPL). Case and diacritics are folded,
   apostrophes join a word (so a Cyrillic soft sign does not split one), other punctuation
   becomes a space. For a person, honorifics, ranks and generational suffixes are dropped
   (`Dr`, `Shaykh`, `Haji`, `General`, `Jr` ...). For an organisation, legal forms are
   dropped from either end (`Ltd`, `LLC`, `OOO`, `GmbH`, `S.A.`, `PJSC`, "Limited
   Liability Company", "Obshchestvo s Ogranichennoy Otvetstvennostyu" ...).
2. **Word order** does not matter: tokens are aligned one to one, best pairs first.
3. **Token comparison:** Jaro-Winkler similarity, raised to 0.88 when the two tokens share
   a phonetic key, 0.9 when one is the other's initial, 1 when equal.
4. **Phonetic key:** a Metaphone-style consonant skeleton tuned for transliteration
   (`ph`/`f`, `kh`/`h`, `q`/`k`, `w`/`v`, `tch`/`ch`, `dh`/`d` ...; vowels after the
   first letter dropped). *Mohammed*, *Muhammad* and *Mohamad* share a key; so do
   *Yevgeny*/*Evgeniy* and *Kaddafi*/*Qadhafi*. It is not Double Metaphone.
5. **Weights:** a token is weighted by its rarity in the loaded lists, so a shared
   *Mohammed* counts for less than a shared rare surname. Particles (`al`, `bin`,
   `van` ...) and East Slavic patronymics weigh 0.3.
6. **Omissions:** a token the list has and the query lacks (a middle name) costs less
   than a token the query has and the list lacks. A surname alone is weak evidence.
7. **Joined forms:** names with different numbers of tokens are also compared written as
   one word, so *Abdalkarim* meets *Abd al Karim*.
8. **Aliases:** every alias and every non-Latin spelling a list publishes is a name of
   its entry; the hit reports which one matched.

Then evidence moves the score, each move reported as a reason:

| Evidence | Effect |
|---|---|
| same date of birth | +0.05 |
| birth year inside a listed range | +0.02 |
| every listed birth date two or more years away | -0.10 |
| country (nationality, citizenship, place of birth, address) listed | +0.02 |
| the entry lists countries, and not this one | -0.03 |
| a different entity kind (person against a vessel ...) | -0.15 |

Evidence the list does not carry is ignored. Score `>= 0.94` is `match`, `>= 0.83` is
`unsure`, lower is `non-match` (`Screener(match_threshold=..., review_threshold=...)` to
change them).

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
  far less like the lists, so the review rates here are **pessimistic**.
- **Strata:** a held-out alias is a *spelling variant* when its letters have an Indel
  similarity of at least 0.6 to one of the entry's remaining names; otherwise it is a
  *different name* (a former name, a translation, a nickname) that no name comparison
  can be expected to find.
- **Split:** entries are halved by a hash of their id. Thresholds are chosen on the
  development half; figures below are from the test half. Each list is evaluated on its
  own, so an entity listed by both is not counted as a wrong hit.
- **Recall** is the share of positives whose entry scores at or above a threshold. The
  **review rate** is the share of negatives with any hit at or above it.

Figures from the run record
[`benchmarks/20261226T093508Z-sanctions-eval.json`](../../benchmarks/20261226T093508Z-sanctions-eval.json)
(x86_64, 4 CPUs, Linux, Python 3.13.18, rapidfuzz 4.0.1, anyascii 0.3.3; list files
fetched 2026-12-26, SHA-256 in the record). Test half: 4,088 OFAC and 1,942 UK positives,
2,000 negatives each.

Recall at fixed review rates (threshold set on development negatives):

| Review rate (dev target) | OFAC: all aliases | OFAC: spelling variants | UK: all aliases | UK: spelling variants |
|---|---|---|---|---|
| 0.5% | 34.8% | 47.9% | 40.6% | 53.3% |
| 1% | 37.0% | 50.9% | 51.2% | 66.8% |
| 2% | 41.5% | 56.9% | 54.8% | 71.4% |
| 5% | 48.0% | 65.4% | 60.1% | 78.3% |
| 10% | 52.8% | 71.7% | 64.4% | 83.2% |

At the shipped thresholds (test half):

| | OFAC | UK |
|---|---|---|
| recall at `unsure` or better (score >= 0.83), all aliases | 61.1% | 68.9% |
| recall at `unsure` or better, spelling variants | 82.5% | 88.1% |
| recall at `unsure` or better, different names | 7.0% | 8.0% |
| hard negatives sent to review (>= 0.83) | 31.5% | 30.3% |
| recall at `match` (>= 0.94), all aliases | 36.0% | 52.5% |
| hard negatives answered `match` | 1.5% | 0.9% |
| true entry ranked first, all aliases | 66.8% | 74.8% |
| recall at `unsure` or better: persons / organisations / vessels | 82.0% / 45.3% / 11.0% | 80.1% / 43.0% / 10.3% |
| mean screening time per query | 10.5 ms | 5.5 ms |

The shipped thresholds are the documented rules applied to the OFAC development half: the
lowest threshold answering at most 0.5% of development negatives `match` (0.942), and the
highest keeping at least 80% of development spelling variants (0.831), rounded.

What these numbers say:

- Spelling variants of person names are found most of the time; organisations,
  vessels and translated names much less. Organisation aliases are often translations
  ("Dubnenskii Kabelnyi Zavod" for "Dubnensky Cable Plant") or unrelated trading names,
  which a name comparison cannot bridge.
- Against these hard negatives, the review queue is large (about 30% at the shipped
  review threshold). That is the price of the recall above with names alone; a birth
  date or country, when the customer record has one, moves scores apart.
- No figure here is comparable to a vendor's or to the OpenSanctions benchmark.

To reproduce:

```sh
python scripts/fetch_sanctions_lists.py --source us-ofac-sdn --source uk-sanctions-list
python scripts/evaluate_sanctions.py --cache ~/.cache/joinless/sanctions
```

The lists change daily, so a later run measures a different list.

## Not claimed

- That the screener meets any regulator's expectation. Screening programmes need their
  own validation, on their own customers, by their own compliance staff.
- Coverage of lists other than those loaded.
- Accuracy on any labelled screening benchmark.
