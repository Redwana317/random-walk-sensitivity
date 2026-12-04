# One Link at a Time: Random-Walk Rankings and Single-Link Changes

Group 34, Direction 3 (Random Walks and Network Rankings), CourseWorks.
Mussa Zeb (cz2960), Redwana Ahmed (ra3458), Alex Assefa (ada2203).

This repository contains the code for the project. It studies how much a random-walk
ranking (PageRank-style) of a directed network changes when a single link is added or removed,
and which links have the largest effect.

**Main finding.** The rank that a new link carries, `pi_u / (outdeg_u + 1)`, predicts the size
of the change almost perfectly (Spearman 0.99 over 30,409 link additions). This holds in every
one of 40 random networks and across damping values. The full write-up is in `docs/Group34_Draft_Report.pdf`.

## Repository layout

```
src/rwsens/core.py          the math: matrices, exact and iterative rankings, simulation,
                            single-link sweeps, first-order formula
src/rwsens/__init__.py      package exports
scripts/run_experiments.py  reproduces every number and figure in the report
tests/test_core.py          13 tests tying the code to the hand-worked examples
results/                    CSV sweeps and summary.json written by the script
figures/                    plots used in the report
docs/                       draft report (PDF) and hand-work sheets (PDF)
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Check the code against the hand-worked examples
PYTHONPATH=src python tests/test_core.py          # prints 13 x PASS

# 2. Reproduce all results (about 1 minute), writing results/ and figures/
python scripts/run_experiments.py

# 3. Quick smoke test (about 10 seconds)
python scripts/run_experiments.py --quick
```

Random seeds are fixed, so the results match the report exactly.

## Using the library

```python
import sys; sys.path.insert(0, "src")
from rwsens import build_graph, transition_matrix, stationary_exact, apply_change, sensitivity_table

G = build_graph(["A", "B", "C"], [("A", "B"), ("A", "C"), ("B", "C"), ("C", "A")])
pi, _ = stationary_exact(transition_matrix(G))          # -> [0.4, 0.2, 0.4]

G2 = apply_change(G, "add", "B", "A")
pi2, _ = stationary_exact(transition_matrix(G2))        # -> [4/9, 2/9, 3/9]

rows = sensitivity_table(G)                             # every single-link change
```

## Conventions

- `P[v, u] = 1 / outdeg(u)` if the link `u -> v` exists. Columns sum to 1.
- A ranking is a probability vector `pi` with `P pi = pi`.
- **Pure walk:** defined only when the network is strongly connected and has no dead ends.
  `classify_pure` reports `ok`, `dead_end`, or `not_strongly_connected`.
- **Damped (PageRank) walk:** `M = d * P_fixed + (1 - d)/n * 1 1^T`, with `d = 0.85` by default.
  Always defined, so every change is analyzed.
- `stationary_exact` raises `ValueError` when the stationary vector is not unique,
  rather than returning an arbitrary answer.

## Reproducing the report

| Report section | Where it comes from |
|---|---|
| Sec. 2, hand example and matrices | `tests/test_core.py` (network 1 and 2 tests) |
| Sec. 2, first-order formula | `linear_prediction` and `results/summary.json` (`linear_approx`) |
| Sec. 4.2, small sweeps | `results/small_networks_sweep.csv` |
| Sec. 4.3, large sweeps | `results/large_networks_sweep.csv`, `summary.json` (`large`) |
| Sec. 4.4, hypotheses and rank flow | `summary.json` (`large.rank_flow`, `large.ols_adds`) |
| Sec. 4.5, ripple | `summary.json` (`large.median_max_change_untouched`, `ripple_ratio_median`) |
| Sec. 5, robustness to d | `summary.json` (`robustness_d`) |

## Notes and limitations

- The large experiments use one random model (directed Erdős–Rényi, 30 nodes, `p = 0.12`).
- Changes within one network are not independent. Per-network correlations are reported in the report.
- The first-order formula is an approximation (median error about 1%, worst case about 32% on
  random 20-page networks).
- A Google Colab version of the same code is provided separately as a notebook.
