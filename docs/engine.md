# Running the matching engine

The engine links two lists of records, finds the duplicates within one, matches one record
against a list, and screens names against sanctions lists ([ADR-0018](adrs/0018-full-matching-engine.md),
[RFC-0006](rfcs/0006-matching-engine.md)). It runs on your machine and connects to nothing.

## Install

From a clone of the repository:

```sh
pip install '.[engine,fit]'
```

`fit` is needed only to learn a model. A machine that uses a finished one needs `.[engine]`.

## Files

Lists, pairs and links are CSV with a header, or JSON Lines, told apart by the ending `.csv` or
`.jsonl`. Text is UTF-8. A row that is not well formed stops the command with its file and line.

A list has a column `id`, unique in that list, and any other columns:

```csv
id,name
a0,Quillon kettle model 100
a1,Quillon lamp model 200
```

Labelled pairs have `left_id`, `right_id` and `label` (1 for the same entity, 0 for different
ones), and each list's other columns with `left_` or `right_` in front. Other columns are ignored:

```csv
left_id,left_name,right_id,right_name,label
a0,Quillon kettle model 100,b0,kettle Quillon 100,1
a0,Quillon kettle model 100,b1,lamp Quillon 200,0
```

The columns of a list must have the names the model was fitted on. A list without the column that
names its records is refused. A CSV cell may hold up to 16,777,216 characters.

## Which model to start from

| You have | Start with |
|---|---|
| Companies, research papers or grocery products, and no labels | the ready-made model for that kind |
| The same, and 100 or more labelled pairs | that model, then `joinless tune` |
| Any other list | label 100 to 500 pairs, then `joinless fit`, with `--reader` if you can |

**Ready-made models.** `evals/starters.py` fits one per kind from public records, which
`evals/history.py` collects. The repository holds no fitted model. Rename your columns to these; the
one in bold is required:

| Model | Columns | Fitted on |
|---|---|---|
| `companies` | **`name`**, `address`, `town`, `postcode`, `country`; right list also `former names` | UK contract awards against the UK company register |
| `papers` | **`title`**, `authors`, `journal`, `year` | arXiv against Crossref |
| `products` | **`name`**, `brand`, `size`; right list also `range`, `maker`, `category` | US groceries: Open Food Facts against USDA |

This is how they did on records that were not used to fit them, with each record weighed against its
other candidates. Counts are per 1,000 records of the left list. "Left to a person" are true matches
answered `unsure`; "missed" are those answered `no match`.

| Model | Threshold | Reader | F1 | Wrong links | Missed | Left to a person | Pairs `unsure` |
|---|---|---|---|---|---|---|---|
| `companies` | default | no | 94.5 | 14 | 71 | 0 | 0% |
| `companies` | default | yes | 96.0 | 29 | 36 | 0 | 0% |
| `companies` | `--precision 0.98` | no | 93.4 | 0 | 29 | 71 | 2.1% |
| `companies` | `--precision 0.98` | yes | 94.0 | 7 | 36 | 50 | 0.8% |
| `papers` | default | no | 99.6 | 0 | 7 | 0 | 0% |
| `papers` | `--precision 0.98` | no | 99.6 | 7 | 0 | 0 | 0% |
| `products` | default | no | 55.0 | 15 | 34 | 0 | 0% |
| `products` | default | yes | 50.8 | 23 | 35 | 0 | 0% |
| `products` | `--precision 0.98` | no | 29.3 | 1 | 7 | 47 | 19% |
| `products` | `--precision 0.98` | yes | 37.0 | 8 | 9 | 39 | 20% |

- **At the default threshold a model hardly ever says `unsure`. That does not mean it is certain**: it
  means that one cut gave the best F1. Use a model made with `--precision 0.98` where a wrong link
  costs more than a look by a person, as in payments, and the default where F1 is what counts.
- The samples are small: 140 companies and 138 papers, so 7 in 1,000 is one link.
- **`products` is not good enough to link by itself.** Only 0.7% of its pairs are matches, and with
  `--precision 0.98` about two pairs per record are left to a person. Of the 98 matches it was tried
  on, 9 came up naturally; the others were added and count for less. That is too few to say whether
  the reader helps, or that 98% is kept.

**Any other list.** No ready-made model covers it. One fitted on six sets of pairs and tried on a
seventh did not come close enough to a model fitted on that seventh, so none is offered. These are F1
scores with the reader:

| Tried on | Fitted on six other sets | Fitted on 100 of its own pairs | On 500 | On all, thousands |
|---|---|---|---|---|
| Abt-Buy | 95 | 94 | 94 | 97 |
| Walmart-Amazon | 82 | 82 | 87 | 91 |
| Amazon-Google | 69 | 64 | 68 | 80 |
| Companies | 75 | not measured | not measured | 96 |

Every hundred held at least 10 matches. Tuning a ready-made model of another kind on the same hundred
was no substitute without the reader: 61 against 81 on Abt-Buy and 41 against 70 on Walmart-Amazon.
With it the two came close, and either could win. The scores for 100 and 500 pairs are means of four draws, which lay up to 10
points apart, so check the result on pairs you kept back.

## Commands

**Learn from labelled pairs.** Include pairs that look alike and are different:

```sh
joinless fit pairs.csv -o model.json
```

```text
fitted on 120 pairs, 40 of them matches: match from 0.49, unsure from 0.49, one to one; written to model.json
```

This picks the one threshold with the best F1. To ask for a share of right answers instead, and
have the doubtful pairs answered `unsure`:

```sh
joinless fit pairs.csv -o strict.json --precision 0.98
```

Each record gets at most one match, unless more than 5% of the labelled matches share a record with
another match: then a list holds duplicates of its own, and all of them are linked. `--one-to-one`
and `--many-to-many` settle it by hand. When each record gets one match, two candidates for it within
2 percentage points of each other are both answered `unsure`.

A pair may be listed twice, in either direction within one list, but not with two different labels.

If the labelled pairs were picked, and hold more matches than your lists will, say how common a match
is among the pairs that get compared: `--share 0.01` for one in a hundred. `link` compares each
record with its 20 likeliest candidates, so if half your records have a partner, that is about 0.025.
Otherwise the model expects matches everywhere and links too much. On WDC Products, whose training
pairs are 43% matches and whose validation pairs are 11%, saying so raised F1 from 54 to 66.

**Adjust a finished model to your lists.** A model learned from thousands of pairs of the same kind
can be adjusted once 100 or more of your own pairs are labelled. For another kind of list, `fit` on
those pairs is the safer choice:

```sh
joinless tune model.json checked.csv -o tuned.json
```

It takes the same file, `--precision`, `--one-to-one` and `--many-to-many` as `fit`, needs at least
10 matches and 10 non-matches, and learns the thresholds again. How the fields are weighed stays as
it was. **Use pairs that the model was not fitted on**: it is far too sure of those. As for `fit`,
include pairs that look alike and are different.

Two sets of product pairs show what it brings. A model fitted on a set's training pairs was tuned on
a few of its validation pairs, drawn 8 to 12 times, and scored on the validation pairs of other
records. These are mean F1 scores:

| Labelled pairs | About how many matches | Walmart-Amazon | with the reader | WDC Products | with the reader |
|---|---|---|---|---|---|
| none | | 77 | | 54 | |
| 100 | 12 | 84 | 88 | 75 | 84 |
| 400 | 40 | 84 | 89 | 74 | 86 |
| 1,000 | 100 | 84 | 90 | 75 | 88 |

With `--precision`, a hundred pairs are a weak promise: asked for 95%, single draws of 200 pairs gave
from 84% up.

**Link two lists:**

```sh
joinless link customers.csv suppliers.csv --model model.json -o links.csv
```

```csv
left,right,probability,decision,reason
a0,b0,0.9796572108982684,match,98% likely to be the same
```

Write to `links.jsonl` to get the evidence behind each answer as well. A record that appears in no
link had no candidate worth a look. The output may not be one of the inputs.

While it runs, the lists and what was measured on them are kept in temporary files. They are
deleted at the end, and also after an error, Ctrl-C or SIGTERM. **A hard kill** (SIGKILL, running
out of memory, a power cut) **leaves them behind**, as does closing the terminal: look for
directories named `joinless-*` in the temporary directory (`$TMPDIR`, or `/tmp`) and for
`links.csv.partial` beside the output, and delete them. They can hold identifiers from your lists.
The same goes for a server that is killed while it answers `/link`.

**Find the duplicates in one list.** Label pairs of its own records, both sides from the same list,
and fit with `--one-list`. Then give `link` that list alone:

```sh
joinless fit pairs.csv --one-list -o duplicates.json
joinless link customers.csv --model duplicates.json -o links.csv
```

An identifier is then the same record on either side. Each pair is answered once, and never a
record with itself. Three copies of one customer are three links: nothing groups them. If each
record has at most one double, the answer is one to one, as above. A model fitted this way takes
one list and any other takes two; `link` refuses the wrong number.

Label every likely pair of the records you choose, not a scattering of pairs. When the answer is one
to one, the threshold is set on the pairs that win their records, and a record whose true double is
missing from the labels makes a wrong pair win.

**Screen a name.** Download the lists yourself; nothing here fetches them:

```sh
joinless screen "Quillmarrow, Zorvane" --kind person --sanctions un un.xml
```

```text
unsure 0.98: Zorvane Quillmarrow (person, UN XXi.001)
  - name compared with "Zorvane Quillmarrow"
  - held for review: many people share two names, and no birth date confirms it
```

`--birth`, `--country`, `--identifier` and `--alias` narrow it down; the last three may repeat.
`--sanctions` takes a list's name and its XML file, and repeats for each list:

| Name | File |
|---|---|
| `ofac` | `SDN.XML` or `CONSOLIDATED.XML`; add `SDN_ADVANCED.XML` for names in their own script |
| `un` | UN Security Council consolidated list |
| `eu` | EU consolidated financial sanctions list, format 1.1 |
| `uk` | UK Sanctions List |

The answer narrows down what a reviewer reads. It is not legal advice, and finding nobody is not
clearance.

## Deep reader

`joinless.engine.deep` reads two records the way a person would and says how strongly it leans to
them being the same: one number per pair, above zero for the same entity, below for different ones.
It is optional: no command loads it unless given `--reader`.

It runs a published language model of 4 billion parameters,
[`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3)
(Apache-2.0), as it is: nothing here trains it. It needs an x86-64 processor with AVX2 and no GPU,
and after the download no network.

**Its scores on public benchmarks may be flattered.** The vendor says that the model's training data
included entity-matching data, and does not name the sets. They may be the ones a benchmark uses, so
judge it on pairs of your own.

Install the CPU build of PyTorch first; on Linux the default one brings several GB made for a GPU:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install '.[deep]'
```

Download the model and convert it, once. The files are checked against pinned checksums, and the
checkpoint can be deleted afterwards:

```sh
hf download perplexity-ai/pplx-decider-flash-v1.3 \
  --revision 3df8d577c17facbdc995536bfb65785f1582a1e6 --local-dir checkpoint \
  config.json tokenizer.json readout.safetensors \
  model-00001-of-00002.safetensors model-00002-of-00002.safetensors
python -m joinless.engine.deep.prepare checkpoint reader.safetensors
```

The one file it writes is all another machine needs, besides the install.

Give that file to `fit`, and then to every command that uses the model:

```sh
joinless fit pairs.csv -o model.json --reader reader.safetensors --question party
joinless link customers.csv suppliers.csv --model model.json --reader reader.safetensors -o links.csv
joinless serve --model model.json --reader reader.safetensors --list suppliers.csv
```

It reads only the pairs the model is in doubt about, at most the 4 likeliest for each record of the
left list (for either record of a pair, within one list). That is still about one pair a second, so
`fit` and `link` say on stderr how far they are:

```text
2263 pairs to read
read 32 of 2263 pairs, 37 min left
```

`--question` says what it is asked: whether two records are the same `product` (the default),
`paper` (a publication) or `party` (a person or an organisation: use it for customers and
suppliers). The model remembers the question, so `link` and `serve` have no such option. `party`
has not been measured on any labelled list.

A model fitted with a reader also works without it, less well: it then answers from its first look
and says so, on stderr and in the reason of each link. A model fitted without one refuses a reader.
On a server, a request waits for its pairs to be read.

`joinless tune` takes `--reader` as well, and then also learns how far to trust it, whether or not
the model was fitted with one. Tuned without `--reader`, a model does without.

From Python, the reader is used like this:

```python
from joinless.engine.deep import PAPER, Reader
from joinless.engine.types import Row

reader = Reader("reader.safetensors", threads=4)
pairs = [
    (
        Row("a0", {"name": "Quillon kettle model 100"}),
        Row("b0", {"name": "kettle Quillon 100"}),
    )
]
reader.margins(pairs)  # one float per pair, in order
reader.margins(pairs, question=PAPER)  # for bibliographic records
```

`threads` is how many pairs are read at once, so a single pair takes as long with one as with four.
The question is about products unless you say otherwise, and `Question` holds one of your own. A
margin is a raw score, not a calibrated probability, and only compares with margins made with the
same question. A missing or damaged file is refused with `UnusableModel`.

| | |
|---|---|
| Download | 9.1 GB |
| Converted file | 4.9 GB |
| Memory, converting | 8.4 GB at its peak, in about a minute |
| Memory, reading pairs | 9 GB at its peak, 4.9 GB of it the converted file |
| Speed, 4 cores | about 1 product pair a second |

A processor without VNNI instructions (most desktops before about 2021) is slower and rounds more
coarsely, which moves margins a little.

## Server

```sh
joinless serve --model model.json --list suppliers.csv --sanctions un un.xml
```

```text
answering /link, /match, /screen on http://127.0.0.1:8080
```

Each part is optional, and an endpoint exists only if it was given what it needs: `/link` a model,
`/match` a model and a list, `/screen` a sanctions list. The files are read once, at the start.

```sh
curl http://127.0.0.1:8080/health
```

```json
{"status": "ok", "endpoints": ["/link", "/match", "/screen"]}
```

**`POST /link`** links two lists sent in the request:

```sh
curl http://127.0.0.1:8080/link -d '{
  "left": [{"id": 1, "name": "Quillon kettle model 100"}],
  "right": [{"id": "x", "name": "kettle Quillon 100"}, {"id": "y", "name": "lamp Tanbrook 900"}]
}'
```

It answers `{"links": [...]}`, each with `left`, `right`, `probability`, `decision` (`match`,
`unsure` or `no_match`), `reason` and `evidence`. With a model fitted with `--one-list`, send
`left` alone.

**`POST /match`** compares one record with the list loaded at the start, and answers in the same
form, best first:

```sh
curl http://127.0.0.1:8080/match -d '{"id": "q", "name": "Quillon kettle model 100"}'
```

With a model fitted with `--one-list`, the listed row that has the record's own `id` is left out.
It sees one record at a time, so it cannot know that a listed record suits another one better. Use
`/link` or `joinless link` when you have the whole list.

**`POST /screen`** screens one party. Only `name` is required:

```sh
curl http://127.0.0.1:8080/screen -d '{
  "name": "Zorvane Quillmarrow", "kind": "person", "birth": "1960",
  "aliases": [], "countries": ["FR"], "identifiers": []
}'
```

It answers `{"hits": [...]}`, each with `source`, `id`, `kind`, `listed_as`, `matched_name`,
`score`, `decision` and `evidence`.

An error is `{"error": "..."}` with a status: 400 for a request that is not well formed, 401 for a
wrong token, 403 for a host name other than `127.0.0.1` or `localhost` when there is no token, 404
for an endpoint that was not started, 408 for a request that took over 60 seconds to arrive, 411
without a `Content-Length`, 413 over 16 MiB, 503 when 32 requests are already in hand, or four are
being computed and a fifth has waited ten seconds.

At most 32 more connections may be open that have not yet sent the headers of a request the server
may answer. The next one closes the oldest of them, so idle connections cannot shut out `/health`
or a request with the right token.

### Other machines

Any address but `127.0.0.1` needs a token, read from the environment:

```sh
export JOINLESS_TOKEN=$(openssl rand -hex 32)
joinless serve --host 0.0.0.0 --model model.json --list suppliers.csv
```

```sh
curl http://127.0.0.1:8080/match -H "Authorization: Bearer $JOINLESS_TOKEN" \
  -d '{"id": "q", "name": "Quillon kettle model 100"}'
```

`/health` needs no token. The server speaks plain HTTP: put a proxy that adds TLS in front of it,
or the token and the records can be read on the way. The log holds the time, the client's address,
the endpoint and the status, and never what a request contained.

## Container

The `Dockerfile` has not been built yet: no Docker daemon was available where it was written. The
same install and start command were run there as an unprivileged user, without the container.

```sh
docker build -t joinless .
docker run -p 127.0.0.1:8080:8080 -v "$PWD:/data:ro" -e JOINLESS_TOKEN joinless \
  --model model.json --list suppliers.csv
```
