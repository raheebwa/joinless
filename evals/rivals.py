# SPDX-License-Identifier: MIT
"""How do Splink and dedupe do on exactly the labelled pairs Joinless is judged on?

    python evals/rivals.py [--bench abt-buy ...] [--tool splink dedupe]

Protocol, the same for both tools and every benchmark
  * Everything is fitted on train.jsonl only: weights, token and value frequencies, idf.
  * Each tool gets several set-ups taken from its own docs. The set-up and the threshold are both
    chosen by F1 on train scores; those scores are 5-fold out-of-fold wherever labels were used to fit.
  * The chosen set-up is refitted on all of train and scores valid.jsonl once at that threshold.
  * `optimistic_f1` is the best F1 any threshold could reach on valid. It peeks at the answers.
  * No blocking: every given pair is scored, and the script stops if one is missing.
  * Every set-up's valid numbers are kept in results.json under `all_setups`, but play no part in the choice.

Install: uv venv --python 3.13 venv; uv pip install splink dedupe scikit-learn "btrees==6.1"
  (dedupe 3.0.3 resolves to btrees 6.5, where labelled training crashes: IFBucket has no `byValue`.)

Docs followed
  splink  tutorial and training guide at moj-analytical-services.github.io/splink, and its worked example for
          bag-of-words names (demos/examples/duckdb_no_test/business_rates_match), which multiplies the
          frequencies of the shared tokens. Splink's README warns that it is "not designed for linking a
          single column containing a 'bag of words'".
  dedupe  docs.dedupe.io: Variable-definition, API-documentation (RecordLink) and Troubleshooting >
          "Improving accuracy" (same field as String and as Text, custom comparators, Interaction).
"""

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ[_v] = "1"

import argparse
import gc
import json
import logging
import math
import re
import resource
import time
import warnings
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

DATA = "/srv/joinless-data"
OUT = str(Path(__file__).with_name("results") / "rivals-validation.json")
SEED, FOLDS = 0, 5

# What each column is. `long`: several words; `short`: a name-like value; `money`, `year`: numbers.
SCHEMA = {
    "abt-buy": {
        "long": ["name", "description"],
        "short": [],
        "money": ["price"],
        "year": [],
    },
    "amazon-google": {
        "long": ["title"],
        "short": ["manufacturer"],
        "money": ["price"],
        "year": [],
    },
    "walmart-amazon": {
        "long": ["title"],
        "short": ["brand", "modelno", "category"],
        "money": ["price"],
        "year": [],
    },
    "dblp-scholar": {
        "long": ["title", "authors", "venue"],
        "short": [],
        "money": [],
        "year": ["year"],
    },
    "wdc": {
        "long": ["title", "description"],
        "short": ["brand"],
        "money": ["price"],
        "year": [],
    },
}


# ---------------------------------------------------------------- data and scoring


def load(bench, split):
    with open(f"{DATA}/{bench}/{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def tokens(text):
    """Lower-case words with punctuation removed inside them: 'MB13-PNK' -> 'mb13pnk'."""
    return list(
        dict.fromkeys(
            t for t in (re.sub(r"[\W_]+", "", w) for w in text.lower().split()) if t
        )
    )


def is_code(tok):
    """Looks like a model number: letters and digits mixed, or a long number."""
    digit = any(c.isdigit() for c in tok)
    return digit and (
        (len(tok) >= 3 and any(c.isalpha() for c in tok)) or len(tok) >= 4
    )


def number(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if x > 0 and math.isfinite(x) else None


def clean(rec, schema):
    """One record as both tools see it. Empty is None, which both document as 'missing'."""
    out = {
        f: (rec.get(f) or "").lower().strip() or None
        for f in schema["long"] + schema["short"]
    }
    out |= {f: number(rec.get(f)) for f in schema["money"] + schema["year"]}
    if schema["money"]:
        out["currency"] = rec.get("priceCurrency") or None
        words = [
            t for f in schema["long"] + schema["short"] for t in tokens(out[f] or "")
        ]
        out["codes"] = tuple(sorted({t for t in words if is_code(t)})) or None
    return out


def prf(y, pred):
    tp = int((y & pred).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int(y.sum()), 1)
    return {
        "p": round(p, 4),
        "r": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if tp else 0.0,
    }


def best_threshold(y, s, w=None):
    """The cut with the highest F1, placed halfway between the two scores it separates.
    `w` is how many pairs each one counts for."""
    w = np.ones(len(s)) if w is None else w
    order = np.argsort(-s, kind="stable")
    ss, tp = s[order], np.cumsum((w * y)[order])
    f1 = 2 * tp / (np.cumsum(w[order]) + (w * y).sum())
    ends = np.r_[ss[:-1] != ss[1:], True]  # equal scores cannot be split
    i = int(np.argmax(np.where(ends, f1, -1)))
    return float((ss[i] + ss[i + 1]) / 2 if i + 1 < len(ss) else ss[i]), float(f1[i])


def folds(y):
    return list(
        StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(
            np.zeros(len(y)), y
        )
    )


def report(tr, train_scores, va, valid_scores):
    """Train pairs may carry a `weight`; where pairs to answer have no label, only the answers count."""
    ytr = np.array([p["label"] for p in tr], bool)
    thr, train_f1 = best_threshold(
        ytr, train_scores, np.array([p.get("weight", 1.0) for p in tr])
    )
    if "label" not in va[0]:
        return {
            "threshold": thr,
            "train_f1": round(train_f1, 4),
            "answers": (valid_scores >= thr).tolist(),
        }
    yva = np.array([p["label"] for p in va], bool)
    return {
        "threshold": thr,
        "train_f1": round(train_f1, 4),
        "valid": prf(yva, valid_scores >= thr),
        "optimistic_f1": round(best_threshold(yva, valid_scores)[1], 4),
    }


def best_setup(setups):
    """The one with the best F1 on train, among those the tools' docs describe."""
    return max(
        (k for k in setups if not k.startswith("undocumented")),
        key=lambda k: setups[k]["train_f1"],
    )


# ---------------------------------------------------------------- Splink


def splink_tables(pairs, recs, schema, freq):
    """Left and right record tables. `pair_ids` lists the given pairs a record is in: blocking on it
    makes Splink compare exactly the given pairs. Frequencies come from train; unseen counts as once."""
    import pyarrow as pa

    def row(rid, rec, ids):
        out = {"unique_id": rid, "pair_ids": ids}
        for f in schema["long"]:
            total = sum(freq[f].values())
            toks = [
                {"token": t, "rel_freq": max(freq[f][t], 1) / total}
                for t in tokens(rec[f] or "")
            ]
            out[f] = rec[f]
            out[f + "_tok"] = toks or None
            out[f + "_norm"] = (
                math.sqrt(sum(math.log(t["rel_freq"]) ** 2 for t in toks)) or None
            )
        for f in schema["short"] + schema["year"]:
            out[f] = rec[f]
            out["tf_" + f] = (
                None
                if rec[f] is None
                else max(freq[f][rec[f]], 1) / sum(freq[f].values())
            )
        for f in schema["money"]:
            out |= {
                f: rec[f],
                "currency": rec["currency"],
                "codes": rec["codes"] and list(rec["codes"]),
            }
        return out

    struct = pa.list_(pa.struct([("token", pa.string()), ("rel_freq", pa.float64())]))
    cols = [("unique_id", pa.string()), ("pair_ids", pa.list_(pa.string()))]
    for f in schema["long"]:
        cols += [(f, pa.string()), (f + "_tok", struct), (f + "_norm", pa.float64())]
    cols += [
        c
        for f in schema["short"]
        for c in ((f, pa.string()), ("tf_" + f, pa.float64()))
    ]
    cols += [
        c
        for f in schema["year"]
        for c in ((f, pa.float64()), ("tf_" + f, pa.float64()))
    ]
    if schema["money"]:
        cols += [
            ("price", pa.float64()),
            ("currency", pa.string()),
            ("codes", pa.list_(pa.string())),
        ]

    tables = []
    for side in ("left", "right"):
        ids = {}
        for p in pairs:
            ids.setdefault(p[side + "_id"], []).append(p["pair_id"])
        tables.append(
            pa.Table.from_pylist(
                [row(i, recs[side][i], v) for i, v in ids.items()],
                schema=pa.schema(cols),
            )
        )
    return tables


def splink_comparisons(schema, text):
    """`text` says how word-rich columns are compared:
    library  Splink's ready-made JaroWinklerAtThresholds
    product  the business-names example: multiply the frequencies of the shared words, cut into levels
    cosine   tf-idf cosine over the same word arrays, cut into levels (also punishes unshared words)
    both     product and cosine"""
    import splink.comparison_level_library as cll
    import splink.comparison_library as cl

    def product(f):
        shared = f"list_intersect({f}_tok_l, {f}_tok_r)"
        sql = f"list_sum(list_transform({shared}, lambda x: log10(x.rel_freq)))"
        return cl.CustomComparison(
            output_column_name=f + "_product",
            comparison_levels=[cll.NullLevel(f + "_tok")]
            + [
                cll.CustomLevel(f"coalesce({sql}, 0) < -{c}", f"product < 1e-{c}")
                for c in (32, 24, 18, 14, 10, 7, 4)
            ]
            + [cll.ElseLevel()],
        )

    def cosine(f):
        shared = f"list_intersect({f}_tok_l, {f}_tok_r)"
        sql = f"list_sum(list_transform({shared}, lambda x: ln(x.rel_freq) ** 2)) / ({f}_norm_l * {f}_norm_r)"
        return cl.CustomComparison(
            output_column_name=f + "_cosine",
            comparison_levels=[cll.NullLevel(f + "_tok")]
            + [
                cll.CustomLevel(f"coalesce({sql}, 0) >= {c}", f"cosine >= {c}")
                for c in (0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2)
            ]
            + [cll.ElseLevel()],
        )

    out = []
    for f in schema["long"]:
        if text == "library":
            out.append(cl.JaroWinklerAtThresholds(f, [0.95, 0.88, 0.8, 0.7]))
        if text in ("product", "both"):
            out.append(product(f))
        if text in ("cosine", "both"):
            out.append(cosine(f))
    for f in schema["short"]:
        out.append(
            cl.JaroWinklerAtThresholds(f, [0.92, 0.8]).configure(
                term_frequency_adjustments=True
            )
        )
    for f in schema["year"]:
        out.append(
            cl.CustomComparison(
                output_column_name=f,
                comparison_levels=[
                    cll.NullLevel(f),
                    cll.ExactMatchLevel(f, term_frequency_adjustments=True),
                    cll.AbsoluteDifferenceLevel(f, 1),
                    cll.ElseLevel(),
                ],
            )
        )
    if schema["money"]:
        out.append(
            cl.CustomComparison(
                output_column_name="price",
                comparison_levels=[
                    cll.CustomLevel(
                        "price_l is null or price_r is null or currency_l <> currency_r",
                        "missing",
                    ).configure(is_null_level=True),
                    *[
                        cll.PercentageDifferenceLevel("price", t)
                        for t in (0.01, 0.1, 0.25, 0.5)
                    ],
                    cll.ElseLevel(),
                ],
            )
        )
        out.append(cl.ArrayIntersectAtSizes("codes", [2, 1]))
    return out


class Splink:
    """One set-up: how text is compared x where the m and u probabilities come from.
    labels_m   m from the labelled matches, u by random sampling (docs: estimate_m_from_pairwise_labels)
    labels_mu  as above, but u from the labelled non-matches, which here are hard near-misses
    em         no labels: u by random sampling, m by expectation maximisation over the given pairs"""

    def __init__(self, schema, text, fit):
        self.schema, self.text, self.fit_how = schema, text, fit
        self.con = None

    def linker(self, tables, model=None, prior=1e-4):
        import duckdb
        from splink import DuckDBAPI, Linker, SettingsCreator, block_on

        if self.con:  # each linker is finished with before the next is made
            self.con.close()
            gc.collect()  # Splink's objects refer to each other and keep the database alive otherwise
        self.con = duckdb.connect(
            config={"threads": 1, "async_threads": 1, "memory_limit": "1200MB"}
        )
        api = DuckDBAPI(connection=self.con)
        settings = model or SettingsCreator(
            link_type="link_only",
            probability_two_random_records_match=prior,
            comparisons=splink_comparisons(self.schema, self.text),
            blocking_rules_to_generate_predictions=[
                block_on("pair_ids", arrays_to_explode=["pair_ids"])
            ],
            retain_matching_columns=False,
        )
        sdfs = [
            api.register(t, dataset_display_name=n)
            for t, n in zip(tables, ("lhs", "rhs"), strict=True)
        ]
        return Linker(sdfs, settings, log_level=logging.ERROR), api

    def prepare(self, tables, pairs):
        """The part that needs no labels: u by random sampling."""
        n = [t.num_rows for t in tables]
        self.tables = tables
        # chance that a random left and right record match, from the labels; shifts every score equally
        self.prior = sum(p["label"] for p in pairs) / (n[0] * n[1])
        lk, _ = self.linker(tables, prior=self.prior)
        lk.training.estimate_u_using_random_sampling(max_pairs=2e6, seed=SEED)
        self.base = lk.misc.save_model_to_json()

    def level_shares(self, pairs):
        """Share of `pairs` in each comparison level, by Splink's own label estimator."""
        import pyarrow as pa

        lk, api = self.linker(self.tables, self.base)
        rows = [
            {
                "source_dataset_l": "lhs",
                "unique_id_l": p["left_id"],
                "source_dataset_r": "rhs",
                "unique_id_r": p["right_id"],
            }
            for p in pairs
        ]
        labels = lk.table_management.register_labels_table(
            api.register(pa.Table.from_pylist(rows))
        )
        lk.training.estimate_m_from_pairwise_labels(labels)
        return lk.misc.save_model_to_json()

    def fit(self, pairs):
        if self.fit_how == "em":
            lk, _ = self.linker(self.tables, self.base)
            lk.training.estimate_parameters_using_expectation_maximisation(
                "list_has_any(l.pair_ids, r.pair_ids)"
            )
            return lk.misc.save_model_to_json()
        model = self.level_shares([p for p in pairs if p["label"]])
        if self.fit_how == "labels_mu":
            neg = self.level_shares([p for p in pairs if not p["label"]])
            for c, cn in zip(model["comparisons"], neg["comparisons"], strict=True):
                for lv, ln in zip(
                    c["comparison_levels"], cn["comparison_levels"], strict=True
                ):
                    if "m_probability" in ln:
                        lv["u_probability"] = ln["m_probability"]
        # A level never seen among the labels has no estimate; give it a small one rather than none.
        for c in model["comparisons"]:
            for lv in c["comparison_levels"]:
                if not lv.get("is_null_level"):
                    lv["m_probability"] = max(lv.get("m_probability") or 0, 1e-4)
                    lv["u_probability"] = max(lv.get("u_probability") or 0, 1e-6)
        return model

    def score(self, model, tables, pairs):
        lk, _ = self.linker(tables, model)
        got = (
            lk.inference.predict()
            .as_duckdbpyrelation()
            .select("unique_id_l, unique_id_r, match_weight")
            .fetchall()
        )
        got = {(a, b): w for a, b, w in got}
        want = [(p["left_id"], p["right_id"]) for p in pairs]
        assert set(got) == set(want), "Splink did not score exactly the given pairs"
        return np.array([got[k] for k in want], dtype=float)


def run_splink(schema, tr, va, log):
    recs = {
        s: {p[s + "_id"]: clean(p[s], schema) for p in tr + va}
        for s in ("left", "right")
    }
    seen = [recs[s][i] for s in ("left", "right") for i in {p[s + "_id"] for p in tr}]
    freq = {
        f: Counter(t for r in seen for t in tokens(r[f] or "")) for f in schema["long"]
    }
    freq |= {
        f: Counter(r[f] for r in seen if r[f] is not None)
        for f in schema["short"] + schema["year"]
    }
    ttab, vtab = (splink_tables(p, recs, schema, freq) for p in (tr, va))
    ytr = np.array([p["label"] for p in tr], bool)

    out = {}
    for text in ("library", "product", "cosine", "both"):
        base = Splink(schema, text, "em")
        base.prepare(ttab, tr)
        for how in ("labels_m", "labels_mu", "em"):
            t0 = time.time()
            base.fit_how = how
            full = base.fit(tr)
            if how == "em":  # saw no labels, so its train scores are already honest
                oof = base.score(full, ttab, tr)
            else:
                oof = np.empty(len(tr))
                for fit, held in folds(ytr):
                    oof[held] = base.score(base.fit([tr[i] for i in fit]), ttab, tr)[
                        held
                    ]
            out[f"{text}+{how}"] = report(tr, oof, va, base.score(full, vtab, va))
            log(f"{text}+{how}", out[f"{text}+{how}"], time.time() - t0)
    return out


# ---------------------------------------------------------------- dedupe


def shares_code(a, b):
    """Custom comparator: do the two records share a model number?"""
    return 1.0 if set(a) & set(b) else 0.0


def dedupe_variables(schema, setup, corpus):
    """basic     one variable per column, as the docs' variable guide suggests
    improved  adds what Troubleshooting > Improving accuracy suggests: each word-rich column as String and as
              Text, and a custom comparator for model numbers
    interact  improved, plus Interaction between the main text column and each other column
    crf       improved, with the slower, 'more accurate' edit distance (crf=True) on Strings
    cleaned   improved, with Text reading words stripped of punctuation, as Splink's token arrays do
    cleaned+interact  both of those together"""
    from dedupe import variables as v

    main, rest = schema["long"][0], schema["long"][1:]
    crf = setup == "crf"
    words = "_words" if "cleaned" in setup else ""
    out = []
    if setup == "basic":
        out.append(v.String(main, name=main + "_s"))
    else:
        out += [
            v.String(main, name=main + "_s", crf=crf),
            v.Text(main + words, corpus=corpus[main + words], name=main + "_t"),
        ]
    for f in rest:
        out.append(
            v.Text(f + words, corpus=corpus[f + words], name=f + "_t", has_missing=True)
        )
        if setup != "basic" and f in (
            "authors",
            "venue",
        ):  # short enough for an edit distance
            out.append(v.String(f, name=f + "_s", has_missing=True, crf=crf))
    for f in schema["short"]:
        out.append(v.ShortString(f, name=f + "_s", has_missing=True, crf=crf))
    for f in schema["year"]:
        out.append(v.Exact(f + "_txt", name=f, has_missing=True))
    for f in schema["money"]:
        out.append(v.Price(f, name=f, has_missing=True))
        if setup != "basic":
            out.append(
                v.Custom(
                    "codes", comparator=shares_code, name="codes", has_missing=True
                )
            )
    if "interact" in setup:
        others = [x.name for x in out if not x.name.startswith(main)]
        out += [v.Interaction(main + "_t", o) for o in others]
    return out


def run_dedupe(schema, tr, va, log):
    import dedupe
    from dedupe import variables as v

    # Text takes no `name` in dedupe 3.0.3, but Interaction refers to variables by name: add one.
    text_init = v.Text.__init__

    def named_text(self, field, corpus=None, name=None, **kw):
        text_init(self, field, corpus=corpus, **kw)
        self.name = name or self.name

    v.Text.__init__ = named_text

    def prepare(rec):
        out = clean(rec, schema)
        for f in schema["long"]:
            out[f + "_words"] = " ".join(tokens(out[f] or "")) or None
        for f in schema["year"]:
            out[f + "_txt"] = None if out[f] is None else str(int(out[f]))
        return out

    recs = {
        s: {p[s + "_id"]: prepare(p[s]) for p in tr + va} for s in ("left", "right")
    }

    def pair_view(p):
        a, b = recs["left"][p["left_id"]], recs["right"][p["right_id"]]
        if (
            a.get("currency") != b.get("currency")
            and a.get("currency")
            and b.get("currency")
        ):
            a = a | {
                "price": None
            }  # different currencies: not comparable, same rule as for Splink
        return a, b

    seen = {
        s: {i: recs[s][i] for i in {p[s + "_id"] for p in tr}}
        for s in ("left", "right")
    }
    corpus = {
        f: [r[f] for s in seen.values() for r in s.values() if r[f]]
        for f in schema["long"] + [f + "_words" for f in schema["long"]]
    }
    ytr = np.array([p["label"] for p in tr], bool)
    ex_tr, ex_va = [pair_view(p) for p in tr], [pair_view(p) for p in va]

    def linker(setup):
        lk = dedupe.RecordLink(
            dedupe_variables(schema, setup, corpus), num_cores=0, in_memory=True
        )
        lk.classifier.set_params(n_jobs=1)
        return lk

    out = {}
    for setup in (
        "basic",
        "improved",
        "interact",
        "crf",
        "cleaned",
        "cleaned+interact",
    ):
        t0 = time.time()
        lk = linker(setup)
        xtr, xva = lk.data_model.distances(ex_tr), lk.data_model.distances(ex_va)

        def evaluate(classifier, xtr=xtr, xva=xva):
            """dedupe's train() is `classifier.fit(distances(pairs), labels)` plus learning blocking rules,
            which cannot matter when every given pair is scored; so fit the classifier directly."""
            oof = np.empty(len(tr))
            for fit, held in folds(ytr):
                oof[held] = (
                    clone(classifier)
                    .fit(xtr[fit], ytr[fit])
                    .predict_proba(xtr[held])[:, 1]
                )
            full = clone(classifier).fit(xtr, ytr)
            return full, report(tr, oof, va, full.predict_proba(xva)[:, 1])

        full, out[setup] = evaluate(lk.classifier)
        log(setup, out[setup], time.time() - t0)
        if setup == "improved" and "label" in va[0]:
            # Not in the docs: swap dedupe's logistic regression for a random forest on the same distances.
            forest = RandomForestClassifier(
                300, min_samples_leaf=2, random_state=SEED, n_jobs=1
            )
            out["undocumented: improved+random forest"] = evaluate(forest)[1]
            log(
                "improved+forest",
                out["undocumented: improved+random forest"],
                time.time() - t0,
            )
            if schema is SCHEMA["abt-buy"]:
                check_public_api(
                    linker(setup),
                    seen,
                    tr,
                    ex_tr,
                    ytr,
                    va,
                    ex_va,
                    full.predict_proba(xva)[:, 1],
                )
    v.Text.__init__ = text_init
    return out


def check_public_api(lk, seen, tr, ex_tr, ytr, va, ex_va, expected):
    """Prove the shortcut in evaluate(): prepare_training + mark_pairs + train + score gives the same scores."""
    lk.mark_pairs(
        {
            "match": [e for e, y in zip(ex_tr, ytr, strict=True) if y],
            "distinct": [e for e, y in zip(ex_tr, ytr, strict=True) if not y],
        }
    )
    lk.prepare_training(seen["left"], seen["right"])
    lk.train(index_predicates=False)
    pairs = [
        ((f"L{p['left_id']}", a), (f"R{p['right_id']}", b))
        for p, (a, b) in zip(va, ex_va, strict=True)
    ]
    got = {tuple(r["pairs"]): float(r["score"]) for r in lk.score(iter(pairs))}
    diff = max(
        abs(got.get((a[0], b[0]), 0.0) - e)
        for (a, b), e in zip(pairs, expected, strict=True)
    )
    print(
        f"    public dedupe API vs shortcut on valid: largest score difference {diff:.2e}",
        flush=True,
    )


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="*", default=list(SCHEMA))
    ap.add_argument("--tool", nargs="*", default=["splink", "dedupe"])
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)

    results = (
        json.loads(Path(OUT).read_text(encoding="utf-8"))
        if os.path.exists(OUT)
        else {"benchmarks": {}}
    )
    results["versions"] = {
        p: version(p)
        for p in ("splink", "duckdb", "dedupe", "BTrees", "scikit-learn", "numpy")
    }
    results["protocol"] = __doc__
    for bench in args.bench:
        tr, va = load(bench, "train"), load(bench, "valid")
        for tool in args.tool:
            print(f"== {bench} {tool}: {len(tr)} train, {len(va)} valid", flush=True)

            def log(name, r, secs):
                print(
                    f"  {name:28s} train {r['train_f1']:.3f}  valid P {r['valid']['p']:.3f} R {r['valid']['r']:.3f} "
                    f"F1 {r['valid']['f1']:.3f}  optimistic {r['optimistic_f1']:.3f}  {secs:.0f}s",
                    flush=True,
                )

            setups = (run_splink if tool == "splink" else run_dedupe)(
                SCHEMA[bench], tr, va, log
            )
            chosen = best_setup(setups)
            results["benchmarks"].setdefault(bench, {})[tool] = {
                "chosen": chosen,
                **setups[chosen],
                "all_setups": setups,
            }
            print(f"  chosen on train: {chosen}", flush=True)
            with open(OUT, "w") as f:
                json.dump(results, f, indent=1)
    print("peak memory MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)


if __name__ == "__main__":
    main()
