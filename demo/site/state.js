// The page's changing content: scores, open asks and next steps.
window.JL_STATE = {
  version: 2,
  updated: "26 December 2026",
  commit: "954bc45",
  looks: 15,
  wheels: ["rapidfuzz-4.0.1-py3-none-any.whl", "joinless-0.1.0-py3-none-any.whl"],
  results: [
    { name: "Abt-Buy (products)", us: 96.0, local: 94.9, localBy: "Qwen3-8B cross-encoder", overall: 97.0, overallBy: "hosted Gemini model",
      note: "Version 1: 84.1. Without the training-label memory: 94.0. On the 1,206-pair GPT-4 subset: joinless 96.0, GPT-4 zero-shot 95.8." },
    { name: "Amazon-Google (software)", us: 80.9, local: 80.6, localBy: "Qwen3-8B cross-encoder", overall: null, overallBy: "",
      note: "Version 1: 71.0. Without the training-label memory: 75.0, so the lead depends on it. On the 1,234-pair GPT-4 subset: joinless 84.9, GPT-4 zero-shot 76.4." },
    { name: "Walmart-Amazon (products)", us: 90.7, local: 91.6, localBy: "Qwen3-4B cross-encoder", overall: 94.2, overallBy: "hosted Claude model",
      note: "Version 1: 87.2. Without memory: 90.1. On the 1,193-pair GPT-4 subset: joinless 91.9, GPT-4 zero-shot 89.7." },
    { name: "DBLP-Scholar (citations)", us: 95.4, local: 95.6, localBy: "Ditto", overall: 98.5, overallBy: "Jellyfish-13B, tuned on this data",
      note: "Version 1: 94.7. Memory was not chosen here. On the 1,250-pair GPT-4 subset: joinless 93.8, GPT-4 zero-shot 89.8." },
    { name: "WDC Products (hard product variants)", us: 65.9, local: 82.2, localBy: "R-SupCon, large training set", overall: null, overallBy: "",
      note: "80% corner cases, seen products. Version 1: 53.9. Without memory: 59.5. On the 1,239-pair GPT-4 subset: joinless 74.7, GPT-4 zero-shot 89.6. Still the hardest gap." }
  ],
  memoryNote: "Version 2 can remember products already confirmed as matches in each benchmark's official training labels and compare new pairs against them. It never sees test answers, but published rivals do not do this, so both scores are shown.",
  needs: [
    ["Two people to label fresh pairs after the engine is frozen",
     "The deciding test is real pairs collected after freezing, each labelled by two people independently. I can draw the candidate pairs from public catalogues or from your own customer or supplier lists; you choose the source and the labellers. About 2,000 pairs takes roughly two working days per labeller."],
    ["Permission for OpenSanctions Pairs, or a decision to skip it",
     "It is gated and licensed CC BY-NC: research use only. The sanctions edition is being built on the public-domain US OFAC list instead. A commercial licence from OpenSanctions is needed to use it in the product."],
    ["A sample of your own messy lists, if you can share one",
     "Even 500 hand-checked pairs from your customer or merchant records would show wrong and missed links per 1,000 against your current tool. It stays on this machine and is never committed."],
    ["Commit sign-off",
     "The repo's hooks expect your Signed-off-by on every commit. I have not signed off on your behalf; the branch carries co-author lines instead."]
  ],
  steps: [
    "Version 2 (now): words one side lacks, model numbers that nearly agree, each pair judged against its records' best alternatives, a memory of confirmed matches, and a second blocking pass over names and codes.",
    "Tried and left out: frozen local text encoders and a frozen cross-encoder. On top of version 2 they added nothing beyond noise; the record is in benchmarks/public/experiments/encoders.md.",
    "Fix found while updating this page: version 2 is overconfident on very small lists (it called an 8GB and a 16GB iPod a sure match), because judging a pair against its records\u2019 alternatives means little when there are almost none. The demo stays on version 1 until that is fixed.",
    "Next: WDC Products (65.9 against 82.2) and Walmart-Amazon (90.7 against 91.6). Sibling products that differ by speed, size or pack count, and listings in other languages, are most of the remaining errors.",
    "Done: command line, self-hosted HTTP server with a Dockerfile.",
    "Sanctions-name screening on the public-domain US OFAC list and the UK list (Open Government Licence), second cut: with 10% of names sent to review it finds 94% (OFAC) and 92% (UK) of person spelling variants, and 74–77% of organisation aliases. Short of the 99% a screening team needs; measured on our own alias test built from the lists, not on OpenSanctions.",
    "Freeze the engine, then collect and double-label fresh pairs for the deciding test."
  ]
};
