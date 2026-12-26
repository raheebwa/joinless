// The page's changing content: scores, open asks and next steps.
window.JL_STATE = {
  version: 3,
  updated: "26 December 2026",
  commit: "ad9f09f",
  looks: 26,
  wheels: ["rapidfuzz-4.0.1-py3-none-any.whl", "joinless-0.1.0-py3-none-any.whl"],
  results: [
    { name: "Abt-Buy (products)", us: 96.0, local: 94.9, localBy: "Qwen3-8B cross-encoder", overall: 97.0, overallBy: "hosted Gemini model",
      note: "Version 1: 84.1; version 2: 96.0. Without the training-label memory: 93.6. On the 1,206-pair GPT-4 subset: joinless 96.0, GPT-4 zero-shot 95.8." },
    { name: "Amazon-Google (software)", us: 81.7, local: 80.6, localBy: "Qwen3-8B cross-encoder", overall: null, overallBy: "",
      note: "Version 1: 71.0; version 2: 80.9. Without the training-label memory: 76.2, so the lead depends on it. On the 1,234-pair GPT-4 subset: joinless 86.2, GPT-4 zero-shot 76.4." },
    { name: "Walmart-Amazon (products)", us: 89.0, local: 91.6, localBy: "Qwen3-4B cross-encoder", overall: 94.2, overallBy: "hosted Claude model",
      note: "Version 1: 87.2; version 2: 90.7. Lower than version 2 on test although higher on validation (89.4 against 88.0); with 193 test matches a point is within noise. Memory is not used here. On the 1,193-pair GPT-4 subset: joinless 91.3, GPT-4 zero-shot 89.7." },
    { name: "DBLP-Scholar (citations)", us: 95.4, local: 95.6, localBy: "Ditto", overall: 98.5, overallBy: "Jellyfish-13B, tuned on this data",
      note: "Version 1: 94.7; version 2: 95.4. Memory is not used here. On the 1,250-pair GPT-4 subset: joinless 93.3, GPT-4 zero-shot 89.8." },
    { name: "WDC Products (hard product variants)", us: 81.4, local: 82.2, localBy: "R-SupCon, large training set", overall: null, overallBy: "",
      note: "80% corner cases, seen products. Version 1: 53.9; version 2: 65.9; version 3: 77.4; this round (only WDC rescored): 81.4. Without the training-label blocks: 60.5 (version 3). On the 1,239-pair GPT-4 subset: joinless 86.4, GPT-4 zero-shot 89.6." }
  ],
  memoryNote: "Since version 2 the engine can learn the products already confirmed as matches in each benchmark's official training labels (a memory, and since version 3 a small classifier per known product) and compare new pairs against them. It keeps either only when it wins on at least 95% of resamples of the validation pairs. It never sees test answers, but published rivals do not do this, so both scores are shown.",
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
    "Version 3 (now): a per-product classifier for sibling variants (DDR4-3200 against DDR4-3600), a small multilingual unit and word table, field values looked for in the other record's text, a short-list classifier so small lists behave like large ones, and one rule for when to use the training-label blocks.",
    "Tried and left out: frozen local text encoders and a frozen cross-encoder; they added nothing beyond noise.",
    "Done: the demo on this page now runs the current engine. Model numbers written apart (SD1100 IS) now equal joined ones, and capacities and sizes in the same unit conflict (8GB against 16GB). Measured by leaving one benchmark out, the general model transfers between catalogue-style benchmarks but scores only 4\u201340 on WDC Products, the dense-variants benchmark, depending on settings; the published fine-tuned matcher got 29\u201349 there.",
    "This round: the per-product classifier now reads words that carry numbers (64GB against 128GB) as whole tokens, and is seeded. WDC Products rose from 77.4 to 81.4 on test, 0.8 under the best local system. Walmart-Amazon did not move on validation and was not rescored.",
    "Fixed: the size-conflict rule had made \u201810.1 megapixels\u2019 and \u201810 megapixel\u2019 disagree, costing Abt-Buy about half a point on validation; rounded quantities within 5% now agree. Validation is back level, so no new test look was taken.",
    "Running now: a small open language model, run frozen on this machine\u2019s CPU, as a tiebreaker for the pairs the engine marks unsure. Then: Walmart-Amazon (89.0 against 91.6), DBLP-Scholar (95.4 against 95.6), WDC (81.4 against 82.2). Test looks are rationed: 26 so far.",
    "Done: command line, self-hosted HTTP server with a Dockerfile.",
    "Sanctions-name screening on the public-domain US OFAC list and the UK list (Open Government Licence), second cut: with 10% of names sent to review it finds 94% (OFAC) and 92% (UK) of person spelling variants, and 74\u201377% of organisation aliases. Short of the 99% a screening team needs; measured on our own alias test built from the lists, not on OpenSanctions.",
    "Freeze the engine, then collect and double-label fresh pairs for the deciding test."
  ]
};
