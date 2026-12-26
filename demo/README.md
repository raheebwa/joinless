# Try-it page

`site/` is the page published as a claude.ai artifact: `index.html`, `state.js` (the
scoreboard, the open asks and the next steps), and three built files that are not
committed: the joinless wheel, a pure-Python rapidfuzz wheel, and `model.jl`.

The page runs the engine in the browser with Pyodide 314.0.8, which ships
scikit-learn 1.8.0, NumPy 2.4 and SciPy 1.18 but no rapidfuzz. So:

1. `model.jl` is a pickle and must be fitted with scikit-learn 1.8.0:
   `python demo/build_model.py /root/jl-data demo/site/model.jl` in an environment
   pinned to `scikit-learn==1.8.0 numpy==2.4.* scipy==1.18.0`.
2. rapidfuzz is repacked from its own wheel with the compiled modules removed;
   rapidfuzz falls back to its pure-Python implementation.
3. `uv build --wheel` gives the joinless wheel.

The demo model flattens every record to one text field, so it works on any two lists,
whatever their columns. It is fitted on Abt-Buy alone, with label memory and the entity
classifier off: both settings were chosen by leave-one-benchmark-out transfer, and
[`transfer.md`](../benchmarks/public/experiments/transfer.md) records how the model
holds on benchmarks it never saw, including where it does not.
