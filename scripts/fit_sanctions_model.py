# SPDX-License-Identifier: MIT
"""Fit the sanctions name scorer and write it to joinless/engine/sanctions/_fitted.py.

    python scripts/fit_sanctions_model.py --cache DIR [--source us-ofac-sdn]

The training pairs come from the **development half** of the synthetic alias
evaluation of one list (:mod:`joinless.engine.sanctions.evaluation`), built exactly
as ``scripts/evaluate_sanctions.py`` builds it (same seed, same sampled negatives):
every development case is screened with the alignment score alone, and each listed
name on its shortlist becomes one pair, labelled by whether its entry is the case's
true entry (names identical to the query are left out: they score 1 by rule). Test-half entries are never seen. A gradient-boosted tree ensemble
(scikit-learn, from the ``engine`` extra) is fitted on those pairs, checked to give
the same scores once written out, and written as plain numbers, with what it was
fitted on recorded at the top of the file. Run ``ruff format`` on it afterwards.

No language model is trained or called.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier

from joinless.engine.sanctions.evaluation import build_cases
from joinless.engine.sanctions.names import compare, name_tokens
from joinless.engine.sanctions.scorer import FEATURES, TreeModel, pair_features
from joinless.engine.sanctions.screen import Screener
from joinless.engine.sanctions.watchlist import load_watchlist

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "joinless" / "engine" / "sanctions" / "_fitted.py"


def training_pairs(
    cache: Path, source: str, negatives: int, seed: int
) -> tuple[list[tuple[float, ...]], list[int], dict[str, int]]:
    entries = load_watchlist(cache / source)
    reduced, cases = build_cases(entries, seed=seed)
    pool = [c for c in cases if c.truth is None]
    random.Random(seed + 1).shuffle(pool)
    dev = [c for c in cases if c.truth is not None and c.split == "dev"]
    dev += [c for c in pool if c.split == "dev"][:negatives]
    screener = Screener(reduced, model=None)
    x: list[tuple[float, ...]] = []
    y: list[int] = []
    for case in dev:
        tokens = name_tokens(case.query, case.kind)
        for index in screener._shortlist(tokens):
            listed = screener._name_tokens[index]
            if sorted(listed) == sorted(tokens):
                # Scored 1 by rule, not by the model; and in these cases always
                # another entry's name, since a held-out alias is unique.
                continue
            entry = screener.entries[screener._name_entry[index]]
            comparison = compare(tokens, listed, screener._weight)
            x.append(pair_features(comparison, entry.kind))
            y.append(int(entry.id == case.truth))
    counts = {
        "cases": len(dev),
        "positive_cases": sum(c.truth is not None for c in dev),
        "pairs": len(y),
        "positive_pairs": sum(y),
    }
    return x, y, counts


def export(model: GradientBoostingClassifier) -> tuple[float, list[str]]:
    rate = model.learning_rate
    trees = []
    for estimator in model.estimators_[:, 0]:
        t = estimator.tree_
        nodes = []
        for n in range(t.node_count):
            if t.children_left[n] == -1:
                nodes.append(f"-1 {rate * float(t.value[n][0][0])!r} 0 0")
            else:
                # scikit-learn sends x <= threshold left; TreeModel sends x < it.
                threshold = math.nextafter(float(t.threshold[n]), math.inf)
                nodes.append(
                    f"{int(t.feature[n])} {threshold!r} "
                    f"{int(t.children_left[n])} {int(t.children_right[n])}"
                )
        trees.append("|".join(nodes))
    return trees_base(model), trees


def trees_base(model: GradientBoostingClassifier) -> float:
    zero = [[0.0] * len(FEATURES)]
    leaves = sum(
        model.learning_rate * e.predict(zero)[0] for e in model.estimators_[:, 0]
    )
    return float(model.decision_function(zero)[0] - leaves)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", default="us-ofac-sdn")
    parser.add_argument("--negatives-per-split", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trees", type=int, default=150)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    x, y, counts = training_pairs(
        args.cache, args.source, args.negatives_per_split, args.seed
    )
    print(f"fitting on {counts}", file=sys.stderr)
    model = GradientBoostingClassifier(
        n_estimators=args.trees,
        max_depth=args.depth,
        learning_rate=0.1,
        subsample=0.8,
        min_samples_leaf=20,
        random_state=args.seed,
    ).fit(x, y)
    base, trees = export(model)
    from joinless.engine.sanctions.scorer import parse_tree

    written = TreeModel(FEATURES, base, tuple(parse_tree(t) for t in trees))
    expected = model.decision_function(x[:5000])
    worst = max(
        abs(written.raw(r) - e) for r, e in zip(x[:5000], expected, strict=True)
    )
    if worst > 1e-9:
        raise SystemExit(f"the written trees disagree with the fitted model by {worst}")
    manifest_path = args.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    fitted_on = {
        "source": args.source,
        "list": manifest.get(args.source),
        "split": "dev",
        "seed": args.seed,
        "negatives_per_split": args.negatives_per_split,
        **counts,
        "trees": args.trees,
        "depth": args.depth,
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "fitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    lines = [
        "# SPDX-License-Identifier: MIT",
        '"""The fitted name scorer, written by scripts/fit_sanctions_model.py.',
        "",
        "Do not edit by hand: refit instead. See joinless.engine.sanctions.scorer for",
        "the format and FITTED_ON for what it was fitted on.",
        '"""',
        "",
        f"FITTED_ON = {fitted_on!r}",
        f"FEATURES: tuple[str, ...] = {tuple(FEATURES)!r}",
        f"BASE = {base!r}",
        "TREES: tuple[str, ...] = (",
        *(f'    "{t}",' for t in trees),
        ")",
        "",
    ]
    args.out.write_text("\n".join(lines))
    print(f"written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
