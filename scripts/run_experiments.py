"""Run the full single-link sensitivity study and write results/ and figures/.

Usage (from the repo root):
    python scripts/run_experiments.py                # default settings (~1-3 min)
    python scripts/run_experiments.py --quick        # small sanity run

Outputs:
    results/small_networks_sweep.csv     every single-link change on the 3- and 6-page networks
    results/large_networks_sweep.csv     every single-link change on random 30-page networks
    results/summary.json                 headline numbers quoted in the report
    figures/*.png                        plots used in the report
Random seed is fixed, so the numbers in the report are reproducible.
"""
import argparse, csv, json, pathlib, sys
import numpy as np
import networkx as nx

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rwsens import (build_graph, sensitivity_table, damped_matrix, stationary_exact,
                    apply_change, linear_prediction, transition_matrix)
from rwsens.core import single_link_changes

RES = ROOT / "results"; FIG = ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)


def spearman(x, y):
    """Spearman rank correlation without scipy."""
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = np.sqrt((rx @ rx) * (ry @ ry))
    return float((rx @ ry) / denom) if denom else float("nan")


def hop_distance(H, src, target):
    try:
        return nx.shortest_path_length(H.to_undirected(), src, target)
    except nx.NetworkXNoPath:
        return None


def small_networks():
    nets = {
        "net1_3page": build_graph(["A", "B", "C"],
                                  [("A", "B"), ("A", "C"), ("B", "C"), ("C", "A")]),
        "net_6page": build_graph(list("ABCDEF"),
                                 [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"),
                                  ("D", "E"), ("E", "F"), ("F", "A"), ("C", "E")]),
    }
    return nets


def random_large(seed, n=30, p=0.12):
    rng = np.random.default_rng(seed)
    while True:
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1e9)), directed=True)
        if nx.is_strongly_connected(G):
            return nx.relabel_nodes(G, {i: f"p{i:02d}" for i in range(n)})


def sweep_rows(name, G, kinds_extra=None):
    rows = sensitivity_table(G)
    out = []
    for r in rows:
        H = apply_change(G, r["kind"], r["u"], r["v"])
        hop = hop_distance(H, r["u"], r["node_most_changed"])
        out.append({
            "network": name, "kind": r["kind"], "u": r["u"], "v": r["v"],
            "status_pure": r["status_pure"],
            "max_abs_change": round(r["max_abs_change"], 6),
            "node_most_changed": r["node_most_changed"],
            "hops_from_source_to_most_changed": hop,
            "top_changed": int(r["top_changed"]),
            "kendall_distance": round(r["kendall"], 6),
            "src_rank": round(r["src_rank"], 6),
            "src_outdeg_before": r["src_outdeg_before"],
            "max_change_untouched": round(r["max_change_untouched"], 6),
            "max_abs_change_pure": None if r["max_abs_change_pure"] is None else round(r["max_abs_change_pure"], 6),
            "top_changed_pure": "" if r["top_changed_pure"] is None else int(r["top_changed_pure"]),
        })
    return out


def main(quick=False):
    summary = {}
    # ---------- 1. Small networks: full sweep, also check linear prediction
    small_rows = []
    for name, G in small_networks().items():
        small_rows += sweep_rows(name, G)
    write_csv(RES / "small_networks_sweep.csv", small_rows)
    summary["small"] = {
        name: {
            "n_changes": sum(1 for r in small_rows if r["network"] == name),
            "pure_ok": sum(1 for r in small_rows if r["network"] == name and r["status_pure"] == "ok"),
            "pure_dead_end": sum(1 for r in small_rows if r["network"] == name and r["status_pure"] == "dead_end"),
            "pure_not_strongly_connected": sum(1 for r in small_rows if r["network"] == name and r["status_pure"] == "not_strongly_connected"),
            "max_change_overall_damped": max(r["max_abs_change"] for r in small_rows if r["network"] == name),
            "max_change_overall_pure": max(r["max_abs_change_pure"] for r in small_rows if r["network"] == name and r["max_abs_change_pure"] is not None),
            "top_changed_pure": sum(int(r["top_changed_pure"]) for r in small_rows if r["network"] == name and r["top_changed_pure"] != ""),
            "top_changed_damped": sum(r["top_changed"] for r in small_rows if r["network"] == name),
        } for name in small_networks()
    }

    # ---------- 2. Large random networks
    n_graphs = 3 if quick else 40
    large_rows = []
    for s in range(n_graphs):
        G = random_large(seed=1000 + s)
        large_rows += sweep_rows(f"rand30_{s:02d}", G)
    write_csv(RES / "large_networks_sweep.csv", large_rows)

    adds = [r for r in large_rows if r["kind"] == "add"]
    removes = [r for r in large_rows if r["kind"] == "remove"]
    x_rank = np.array([r["src_rank"] for r in adds])
    y_eff = np.array([r["max_abs_change"] for r in adds])
    # Hypothesis 2: few outgoing links -> bigger effect (use 1/outdeg of source before the add)
    inv_out = np.array([1.0 / r["src_outdeg_before"] for r in adds if r["src_outdeg_before"] > 0])
    y_adds_eff = np.array([r["max_abs_change"] for r in adds if r["src_outdeg_before"] > 0])

    def bin_table(xs, ys, nbins=4):
        qs = np.quantile(xs, np.linspace(0, 1, nbins + 1))
        table = []
        for i in range(nbins):
            lo, hi = qs[i], qs[i + 1]
            mask = (xs >= lo) & (xs <= hi if i == nbins - 1 else xs < hi)
            table.append({"bin": i + 1, "x_low": float(lo), "x_high": float(hi),
                          "n": int(mask.sum()), "mean_effect": float(ys[mask].mean()),
                          "median_effect": float(np.median(ys[mask]))})
        return table

    summary["large"] = {
        "n_graphs": n_graphs,
        "n_nodes": 30,
        "n_changes": len(large_rows),
        "adds": len(adds), "removes": len(removes),
        "median_max_change": float(np.median([r["max_abs_change"] for r in large_rows])),
        "mean_max_change": float(np.mean([r["max_abs_change"] for r in large_rows])),
        "frac_top_changed": float(np.mean([r["top_changed"] for r in large_rows])),
        "frac_top_changed_adds": float(np.mean([r["top_changed"] for r in adds])),
        "frac_top_changed_removes": float(np.mean([r["top_changed"] for r in removes])),
        "median_kendall": float(np.median([r["kendall_distance"] for r in large_rows])),
        "frac_pure_breaks_reachability": float(np.mean([r["status_pure"] != "ok" for r in large_rows])),
        "frac_pure_dead_end": float(np.mean([r["status_pure"] == "dead_end" for r in large_rows])),
        "frac_pure_not_sc": float(np.mean([r["status_pure"] == "not_strongly_connected" for r in large_rows])),
        "spearman_source_rank_vs_effect_adds": spearman(x_rank, y_eff),
        "spearman_inv_outdeg_vs_effect_adds": spearman(inv_out, y_adds_eff),
        "bins_source_rank": bin_table(x_rank, y_eff),
        "bins_outdeg": bin_table(np.array([r["src_outdeg_before"] for r in adds if r["src_outdeg_before"] > 0], float), y_adds_eff),
        "median_hops_to_most_changed": float(np.median([r["hops_from_source_to_most_changed"] for r in large_rows if r["hops_from_source_to_most_changed"] is not None])),
        "frac_most_changed_not_endpoint": float(np.mean([
            r["node_most_changed"] not in (r["u"], r["v"]) for r in large_rows])),
        "median_max_change_untouched": float(np.median([r["max_change_untouched"] for r in large_rows])),
        "frac_untouched_exceeds_0.001": float(np.mean([r["max_change_untouched"] > 1e-3 for r in large_rows])),
        "ripple_ratio_median": float(np.median([
            r["max_change_untouched"] / r["max_abs_change"] for r in large_rows if r["max_abs_change"] > 0])),
    }
    # Rank flow: rank that a new link u->v carries, pi_u / (outdeg_u + 1)
    flow = np.array([r["src_rank"] / (r["src_outdeg_before"] + 1) for r in adds])
    summary_flow = {
        "spearman_flow_vs_effect_adds": spearman(flow, y_eff),
        "corr_src_rank_vs_inv_outdeg": float(np.corrcoef(x_rank, inv_out[:len(x_rank)] if len(inv_out)==len(x_rank) else np.ones(len(x_rank)))[0, 1]) if len(inv_out)==len(x_rank) else None,
    }
    Xf = np.column_stack([np.ones(len(flow)), flow])
    bf, *_ = np.linalg.lstsq(Xf, y_eff, rcond=None)
    summary_flow["ols_flow_coef"] = float(bf[1])
    summary_flow["ols_flow_r_squared"] = float(1 - ((y_eff - Xf @ bf) ** 2).sum() / ((y_eff - y_eff.mean()) ** 2).sum())
    # Two-predictor OLS for adds: effect ~ 1 + src_rank + 1/outdeg (separates the hypotheses)
    adds_ok = [r for r in adds if r["src_outdeg_before"] > 0]
    X = np.column_stack([np.ones(len(adds_ok)),
                         [r["src_rank"] for r in adds_ok],
                         [1.0 / r["src_outdeg_before"] for r in adds_ok]])
    Y = np.array([r["max_abs_change"] for r in adds_ok])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    r2 = 1 - resid.var() / Y.var()
    summary["large"]["rank_flow"] = summary_flow
    summary["large"]["ols_adds"] = {"intercept": float(beta[0]), "coef_source_rank": float(beta[1]),
                                    "coef_inv_outdeg": float(beta[2]), "r_squared": float(r2), "n": int(len(Y))}

    # ---------- 3. Linear approximation accuracy
    rel = []
    for s in range(3 if quick else 10):
        G = random_large(seed=2000 + s, n=20, p=0.2)
        base, _ = stationary_exact(damped_matrix(G))
        for kind, u, v in single_link_changes(G):
            H = apply_change(G, kind, u, v)
            pi1, _ = stationary_exact(damped_matrix(H))
            d = pi1 - base
            if np.abs(d).max() < 1e-12:
                continue
            p = linear_prediction(G, kind, u, v)
            rel.append(np.abs(d - p).max() / np.abs(d).max())
    summary["linear_approx"] = {"median_rel_error": float(np.median(rel)),
                                "p90_rel_error": float(np.quantile(rel, 0.9)),
                                "max_rel_error": float(np.max(rel)), "n": len(rel)}

    # ---------- 4. Robustness to the damping parameter d (5 networks each)
    rob = {}
    for d in (0.5, 0.85, 0.95):
        ef, rk, fl, tp = [], [], [], []
        for s_ in range(5):
            G = random_large(seed=1000 + s_)
            for r in sensitivity_table(G, d=d):
                if r["kind"] != "add" or r["src_outdeg_before"] == 0:
                    continue
                ef.append(r["max_abs_change"]); rk.append(r["src_rank"])
                fl.append(r["src_rank"] / (r["src_outdeg_before"] + 1)); tp.append(r["top_changed"])
        ef = np.array(ef)
        rob[str(d)] = {"n": len(ef), "spearman_source_rank": spearman(np.array(rk), ef),
                       "spearman_rank_flow": spearman(np.array(fl), ef),
                       "frac_top_changed": float(np.mean(tp)), "median_effect": float(np.median(ef))}
    summary["robustness_d"] = rob

    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    make_figures(large_rows, adds)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def make_figures(large_rows, adds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.array([r["src_rank"] for r in adds]); y = np.array([r["max_abs_change"] for r in adds])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, s=6, alpha=0.4)
    ax.set_xlabel("rank of source page before the link is added")
    ax.set_ylabel("largest change in any page's rank")
    ax.set_title("Adding one link, 40 random 30-page networks")
    fig.tight_layout(); fig.savefig(FIG / "fig_source_rank_vs_effect.png", dpi=160); plt.close(fig)

    od = np.array([r["src_outdeg_before"] for r in adds if r["src_outdeg_before"] > 0], float)
    ye = np.array([r["max_abs_change"] for r in adds if r["src_outdeg_before"] > 0])
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in sorted(set(od.astype(int))):
        m = od == k
        if m.sum() > 5:
            ax.scatter([k] * m.sum(), ye[m], s=6, alpha=0.4)
    ax.set_xlabel("outgoing links of source page before the add")
    ax.set_ylabel("largest change in any page's rank")
    ax.set_title("Effect vs. source out-degree (adds only)")
    fig.tight_layout(); fig.savefig(FIG / "fig_outdeg_vs_effect.png", dpi=160); plt.close(fig)

    flow = np.array([r["src_rank"] / (r["src_outdeg_before"] + 1) for r in adds])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(flow, y, s=6, alpha=0.4)
    ax.set_xlabel("rank flow through the new link  pi_u / (outdeg_u + 1)")
    ax.set_ylabel("largest change in any page's rank")
    ax.set_title("Rank flow predicts effect size (adds, 40 networks)")
    fig.tight_layout(); fig.savefig(FIG / "fig_rank_flow_vs_effect.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
