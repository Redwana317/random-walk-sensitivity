"""Core math for the random-walk ranking project.

Conventions (match the prospectus and the hand calculations):
  * Nodes are pages. A directed link u -> v means the walker on u can move to v.
  * P is the column-stochastic transition matrix: P[v, u] = 1 / outdeg(u)
    if u -> v, else 0. Column u lists where the walker goes from u.
  * A ranking is a probability vector pi with P pi = pi (the long-run shares).
  * Dead ends (pages with no outgoing link) produce a zero column in the
    "pure" walk. The damped (PageRank) matrix fixes this with a uniform column
    and adds a random jump with probability 1 - d.
"""
from __future__ import annotations

import numpy as np
import networkx as nx

DEFAULT_D = 0.85


# ---------------------------------------------------------------- building
def build_graph(nodes, edges):
    """Create a DiGraph with a fixed node order (important for aligned vectors)."""
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G


def _index(G):
    nodes = list(G.nodes())
    return nodes, {v: i for i, v in enumerate(nodes)}


def transition_matrix(G):
    """Pure walk matrix P. Dead-end columns are left as zeros (not fixed)."""
    nodes, idx = _index(G)
    n = len(nodes)
    P = np.zeros((n, n))
    for u in nodes:
        out = list(G.successors(u))
        for v in out:
            P[idx[v], idx[u]] = 1.0 / len(out)
    return P


def damped_matrix(G, d: float = DEFAULT_D):
    """Google matrix M = d * P_fixed + (1 - d) / n * 1 1^T.

    Dead-end columns are replaced by uniform 1/n (standard PageRank fix).
    The result is column-stochastic, positive everywhere, hence irreducible
    and aperiodic, so it has a unique stationary vector and power iteration converges.
    """
    nodes, idx = _index(G)
    n = len(nodes)
    P = transition_matrix(G)
    for u in nodes:
        if G.out_degree(u) == 0:
            P[:, idx[u]] = 1.0 / n
    return d * P + (1 - d) / n * np.ones((n, n))


# ---------------------------------------------------------------- classification
def classify_pure(G):
    """Return one of: 'ok', 'dead_end', 'not_strongly_connected'.

    'ok' means the pure walk has a unique long-run ranking AND power iteration
    on P converges to it (pure walk is irreducible; periodicity is reported
    separately because it only affects convergence, not the time-average).
    """
    if any(G.out_degree(u) == 0 for u in G.nodes()):
        return "dead_end"
    if not nx.is_strongly_connected(G):
        return "not_strongly_connected"
    return "ok"


def period(G):
    """Period of a strongly connected digraph (1 means aperiodic).

    Periodicity affects whether power iteration converges, not the long-run
    time-average, which is the same stationary vector either way.
    """
    from math import gcd
    nodes = list(G.nodes())
    start = nodes[0]
    level = {start: 0}
    queue = [start]
    g = 0
    while queue:
        nxt = []
        for u in queue:
            for v in G.successors(u):
                if v not in level:
                    level[v] = level[u] + 1
                    nxt.append(v)
                else:
                    g = gcd(g, level[u] + 1 - level[v])
        queue = nxt
    return g if g else 0


# ---------------------------------------------------------------- stationary vector
def stationary_exact(M):
    """Solve M pi = pi, sum(pi) = 1 by least squares. Returns (pi, residual).

    Works for any column-stochastic M whose stationary vector is unique
    (e.g. the damped matrix). Callers should check uniqueness first with classify_pure.
    """
    n = M.shape[0]
    # Guard: the stationary vector must be unique, i.e. the null space of (M - I)
    # is one-dimensional. Otherwise lstsq would return an arbitrary answer silently.
    s = np.linalg.svd(M - np.eye(n), compute_uv=False)
    if n > 1 and s[-2] < 1e-10:
        raise ValueError("stationary vector is not unique (null space of M - I has dimension > 1)")
    A = np.vstack([M - np.eye(n), np.ones((1, n))])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    residual = float(np.linalg.norm(M @ pi - pi, ord=np.inf))
    return pi, residual


def power_iteration(M, x0=None, tol: float = 1e-12, max_iter: int = 100_000):
    """Repeatedly apply x <- M x. Returns (x, iterations, converged).

    Converges for aperiodic irreducible chains. For periodic chains the iterates
    oscillate; use the time-average (simulation) or a damped matrix instead.
    """
    n = M.shape[0]
    x = np.full(n, 1.0 / n) if x0 is None else np.asarray(x0, dtype=float)
    x = x / x.sum()
    for k in range(1, max_iter + 1):
        x_new = M @ x
        if np.linalg.norm(x_new - x, ord=1) < tol:
            return x_new, k, True
        x = x_new
    return x, max_iter, False


def simulate_walk(M, steps: int = 200_000, start: int = 0, seed: int | None = None):
    """Random walker on the column-stochastic matrix M. Returns visit fractions.

    The fraction of time on each state converges to the stationary vector
    (ergodic theorem for irreducible chains). Works for periodic chains too.
    """
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    cum = np.cumsum(M, axis=0)  # cum[:, j] = cumulative probabilities out of j
    counts = np.zeros(n, dtype=np.int64)
    state = start
    u = rng.random(steps)
    for t in range(steps):
        counts[state] += 1
        state = int(np.searchsorted(cum[:, state], u[t], side="right"))
        if state >= n:  # guard against floating round-off at the top end
            state = n - 1
    return counts / steps


# ---------------------------------------------------------------- perturbations
def single_link_changes(G):
    """Yield (kind, u, v): every single-link addition and removal.

    Additions: every ordered pair u != v with no existing link u -> v.
    Removals: every existing link u -> v.
    """
    nodes = list(G.nodes())
    for u in nodes:
        for v in nodes:
            if u != v and not G.has_edge(u, v):
                yield ("add", u, v)
    for u, v in list(G.edges()):
        yield ("remove", u, v)


def apply_change(G, kind, u, v):
    H = G.copy()
    if kind == "add":
        H.add_edge(u, v)
    elif kind == "remove":
        H.remove_edge(u, v)
    else:
        raise ValueError(kind)
    return H


def kendall_tau_distance(x, y):
    """Fraction of node pairs ordered differently by vectors x and y (0 = same order)."""
    n = len(x)
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (x[i] - x[j]) * (y[i] - y[j]) < 0:
                disc += 1
    pairs = n * (n - 1) / 2
    return disc / pairs if pairs else 0.0


def _top_set(pi, tol=1e-12):
    """Indices tied for the top rank (within tol)."""
    return set(np.flatnonzero(pi >= pi.max() - tol).tolist())


def _top_changed(pi0, pi1):
    """True if the new top page is not among the old top page(s). Ties count as no change."""
    new_top = int(np.argmax(pi1))
    return new_top not in _top_set(pi0)


def sensitivity_table(G, d: float = DEFAULT_D):
    """Record the effect of every single-link change.

    Two versions are recorded for every change:
      * damped (PageRank, teleport probability 1 - d): defined for every graph.
        Fields: max_abs_change, node_most_changed, top_changed, kendall, delta.
      * pure walk (no jump): defined only when the pure chain is irreducible
        before and after the change. Fields: max_abs_change_pure, top_changed_pure.
        These are None when the pure ranking is undefined (dead end or split network),
        which is exactly the case the peer review asked us to record.

    Ties: 'top_changed' is False when the new top page was already tied for first.
    Also returns: status_pure (ok / dead_end / not_strongly_connected),
    src_rank, src_outdeg_before, src_outdeg, max_change_untouched.
    """
    nodes, _ = _index(G)
    pi0, _ = stationary_exact(damped_matrix(G, d))
    base_pure = stationary_exact(transition_matrix(G))[0] if classify_pure(G) == "ok" else None
    rows = []
    for kind, u, v in single_link_changes(G):
        H = apply_change(G, kind, u, v)
        pi1, _ = stationary_exact(damped_matrix(H, d))
        delta = pi1 - pi0
        k = int(np.argmax(np.abs(delta)))
        status = classify_pure(H)
        if base_pure is not None and status == "ok":
            pure1 = stationary_exact(transition_matrix(H))[0]
            max_pure = float(np.abs(pure1 - base_pure).max())
            top_pure = _top_changed(base_pure, pure1)
        else:
            max_pure, top_pure = None, None
        rows.append({
            "kind": kind,
            "u": u,
            "v": v,
            "status_pure": status,
            "max_abs_change": float(np.abs(delta).max()),
            "node_most_changed": nodes[k],
            "top_changed": _top_changed(pi0, pi1),
            "kendall": kendall_tau_distance(pi0, pi1),
            "src_rank": float(pi0[nodes.index(u)]),
            "src_outdeg_before": G.out_degree(u),
            "src_outdeg": H.out_degree(u),
            "max_change_untouched": float(max(
                (abs(delta[i]) for i, node in enumerate(nodes) if node not in (u, v)),
                default=0.0)),
            "max_abs_change_pure": max_pure,
            "top_changed_pure": top_pure,
            "delta": delta,
        })
    return rows


def linear_prediction(G, kind, u, v, d: float = DEFAULT_D):
    """First-order prediction of the change in pi from a single-link change.

    Setup: M is column-stochastic and pi is a column vector with M pi = pi.
    After the change, M' = M + E, pi' = pi + Delta, and (M + E)(pi + Delta) = pi + Delta.
    Dropping the second-order term E Delta gives (I - M) Delta ~= E pi.
    Since sum(Delta) = 0, adding pi 1^T Delta = 0 gives the invertible system
        (I - M + pi 1^T) Delta ~= E pi,
    so  Delta ~= (I - M + pi 1^T)^{-1} E pi.
    Returns the predicted Delta, aligned with G.nodes().
    """
    M = damped_matrix(G, d)
    H = apply_change(G, kind, u, v)
    E = damped_matrix(H, d) - M
    pi, _ = stationary_exact(M)
    n = M.shape[0]
    Z = np.linalg.inv(np.eye(n) - M + np.outer(pi, np.ones(n)))
    return Z @ (E @ pi)
