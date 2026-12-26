// The page's changing content: scores, open asks and next steps.
window.JL_STATE = {
  version: 1,
  updated: "26 December 2026",
  commit: "27fd6d1",
  looks: 5,
  wheels: ["rapidfuzz-4.0.1-py3-none-any.whl", "joinless-0.1.0-py3-none-any.whl"],
  results: [
    { name: "Abt-Buy (products)", us: 84.1, local: 94.9, localBy: "Qwen3-8B cross-encoder", overall: 97.0, overallBy: "hosted Gemini model",
      note: "On the 1,206-pair subset used for GPT-4 zero-shot: joinless 86.1, GPT-4 95.8." },
    { name: "Amazon-Google (software)", us: 71.0, local: 80.6, localBy: "Qwen3-8B cross-encoder", overall: null, overallBy: "",
      note: "On the 1,234-pair GPT-4 subset: joinless 78.8, GPT-4 zero-shot 76.4. No hosted model has a full-test score." },
    { name: "Walmart-Amazon (products)", us: 87.2, local: 91.6, localBy: "Qwen3-4B cross-encoder", overall: 94.2, overallBy: "hosted Claude model",
      note: "On the 1,193-pair GPT-4 subset: joinless 88.4, GPT-4 zero-shot 89.7." },
    { name: "DBLP-Scholar (citations)", us: 94.7, local: 95.6, localBy: "Ditto", overall: 98.5, overallBy: "Jellyfish-13B, tuned on this data",
      note: "On the 1,250-pair GPT-4 subset: joinless 94.9, GPT-4 zero-shot 89.8." },
    { name: "WDC Products (hard product variants)", us: 53.9, local: 82.2, localBy: "R-SupCon, large training set", overall: null, overallBy: "",
      note: "80% corner cases, seen products. On the 1,239-pair GPT-4 subset: joinless 64.6, GPT-4 zero-shot 89.6. This is the hardest gap." }
  ],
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
    "Frozen local encoders as extra features (no training of any language model): running now.",
    "Model-number, version and variant conflict features for Amazon-Google and WDC Products: running now.",
    "Done: command line (joinless engine fit, link, score, screen) and a self-hosted HTTP server with a Dockerfile.",
    "Sanctions-name screening on the public-domain US OFAC list and the UK list (Open Government Licence), second cut: with 10% of names sent to review it finds 94% (OFAC) and 92% (UK) of person spelling variants, and 74–77% of organisation aliases. Short of the 99% a screening team needs; measured on our own alias test built from the lists, not on OpenSanctions.",
    "Score version 2 once on the held-out tests, update this page, and repeat until every benchmark reaches the best local system.",
    "Freeze the engine, then collect and double-label fresh pairs for the deciding test."
  ]
};
