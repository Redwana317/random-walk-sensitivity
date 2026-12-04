"""Tests. Run with:  python -m pytest -q   (or: python tests/test_core.py)

Each test ties code back to a claim in the report: hand-worked examples,
probability/linear-algebra identities, convergence, and the first-order formula.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rwsens import (build_graph, transition_matrix, damped_matrix, stationary_exact,
                    power_iteration, simulate_walk, classify_pure, apply_change,
                    linear_prediction, sensitivity_table, period)

NET1 = (["A", "B", "C"], [("A", "B"), ("A", "C"), ("B", "C"), ("C", "A")])


def net1():
    return build_graph(*NET1)


def test_matrix_matches_hand_work_network1():
    P = transition_matrix(net1())
    expected = np.array([[0, 0, 1], [0.5, 0, 0], [0.5, 1, 0]])
    assert np.allclose(P, expected)


def test_columns_sum_to_one():
    P = transition_matrix(net1())
    assert np.allclose(P.sum(axis=0), 1.0)


def test_network1_ranking_hand_values():
    pi, res = stationary_exact(transition_matrix(net1()))
    assert np.allclose(pi, [0.4, 0.2, 0.4]) and res < 1e-12


def test_network2_ranking_hand_values():
    G2 = apply_change(net1(), "add", "B", "A")
    pi, res = stationary_exact(transition_matrix(G2))
    assert np.allclose(pi, [4 / 9, 2 / 9, 3 / 9]) and res < 1e-12


def test_power_iteration_agrees_with_exact():
    G2 = apply_change(net1(), "add", "B", "A")
    M = transition_matrix(G2)
    x, _, ok = power_iteration(M)
    pi, _ = stationary_exact(M)
    assert ok and np.allclose(x, pi, atol=1e-10)


def test_simulation_close_to_exact_and_improves_with_steps():
    G2 = apply_change(net1(), "add", "B", "A")
    M = transition_matrix(G2)
    exact = np.array([4 / 9, 2 / 9, 3 / 9])
    err_small = np.abs(simulate_walk(M, 2_000, seed=1) - exact).max()
    err_big = np.abs(simulate_walk(M, 400_000, seed=1) - exact).max()
    assert err_big < err_small and err_big < 0.01


def test_dead_end_and_reachability_classification():
    # C has no outgoing link -> dead end
    G_dead = build_graph(["A", "B", "C"], [("A", "B"), ("B", "A"), ("A", "C")])
    assert classify_pure(G_dead) == "dead_end"
    # Two pages that only link to each other, separate from the rest
    G_split = build_graph(["A", "B", "C", "D"],
                          [("A", "B"), ("B", "A"), ("C", "D"), ("D", "C"), ("B", "C")])
    assert classify_pure(G_split) == "not_strongly_connected"


def test_damped_matrix_is_column_stochastic_and_positive():
    G_dead = build_graph(["A", "B", "C"], [("A", "B"), ("B", "A"), ("A", "C")])
    M = damped_matrix(G_dead)
    assert np.allclose(M.sum(axis=0), 1.0) and (M > 0).all()


def test_damped_ranking_defined_even_when_pure_is_not():
    G_dead = build_graph(["A", "B", "C"], [("A", "B"), ("B", "A"), ("A", "C")])
    pi, res = stationary_exact(damped_matrix(G_dead))
    assert abs(pi.sum() - 1) < 1e-12 and (pi > 0).all() and res < 1e-12


def test_period_of_two_cycle_is_two():
    G_cycle = build_graph(["A", "B"], [("A", "B"), ("B", "A")])
    assert period(G_cycle) == 2
    assert period(net1()) == 1  # network 1 has a 2-cycle? A->C->A is length 2, A->B->C->A length 3 -> gcd 1


def test_first_order_prediction_close_for_small_change():
    rng = np.random.default_rng(0)
    G = build_graph(list(range(8)), [(u, v) for u in range(8) for v in range(8)
                                     if u != v and rng.random() < 0.4])
    from rwsens.core import single_link_changes
    errs = []
    for kind, u, v in list(single_link_changes(G))[:20]:
        H = apply_change(G, kind, u, v)
        pi0, _ = stationary_exact(damped_matrix(G))
        pi1, _ = stationary_exact(damped_matrix(H))
        pred = linear_prediction(G, kind, u, v)
        errs.append(np.abs((pi1 - pi0) - pred).max() / np.abs(pi1 - pi0).max())
    assert np.median(errs) < 0.2


def test_non_unique_stationary_vector_is_rejected():
    # Two disjoint 2-cycles: every (a, 1-a, 0, 0) block solution is stationary.
    G4 = build_graph(["A", "B", "C", "D"], [("A", "B"), ("B", "A"), ("C", "D"), ("D", "C")])
    try:
        stationary_exact(transition_matrix(G4))
    except ValueError:
        return
    raise AssertionError("expected ValueError for non-unique stationary vector")


def test_sensitivity_table_size_on_network1():
    rows = sensitivity_table(net1())
    # additions: 3*2 - 4 existing + ... ; total ordered non-edges = 6 - 4 = 2 adds, 4 removes
    assert sum(r["kind"] == "add" for r in rows) == 2
    assert sum(r["kind"] == "remove" for r in rows) == 4


if __name__ == "__main__":
    import inspect
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, e)
    sys.exit(1 if fails else 0)
