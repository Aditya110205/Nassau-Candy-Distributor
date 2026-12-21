from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import erfc

from routes import prepare, summarise

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05
SEED = 42

FAIR = "fair_excess_days"
FASTER = "Faster than expected"
SLOWER = "Slower than expected"
SMALL = "Detectable but small"
SAME = "Not distinguishable from expected"
FEW = "Too few shipments to rank"


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    scaled = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def benchmark(us: pd.DataFrame, keys: list[str], min_shipments: int, min_effect: float = 0.25) -> pd.DataFrame:
    """Route table with ranks, mode-adjusted ranks, significance and a plain-English verdict."""
    t = summarise(us, keys, min_shipments).drop(columns=["rank"])
    fair = us.groupby(keys, observed=True)["excess_vs_mode_year_days"].agg(["mean", "std"])
    fair.columns = [FAIR, "fair_excess_sd"]
    t = t.merge(fair.reset_index(), on=keys, how="left")
    se = t["fair_excess_sd"] / np.sqrt(t["order_lines"])
    t["fair_excess_ci95_days"] = 1.96 * se
    z = t[FAIR] / se
    t["p_value"] = np.where(t["ranked"], erfc(np.abs(z) / np.sqrt(2)), np.nan)

    q = pd.Series(np.nan, index=t.index)
    testable = t["ranked"] & t["p_value"].notna()
    q[testable] = bh_adjust(t.loc[testable, "p_value"].to_numpy())
    t["q_value"] = q

    # A route is called faster or slower only if the difference is statistically reliable
    # (q < 0.05) AND big enough to matter operationally (at least min_effect days).
    sig = t["ranked"] & (t["q_value"] < ALPHA)
    big = t[FAIR].abs() >= min_effect
    t["verdict"] = FEW
    t.loc[t["ranked"], "verdict"] = SAME
    t.loc[sig & ~big, "verdict"] = SMALL
    t.loc[sig & big & (t[FAIR] < 0), "verdict"] = FASTER
    t.loc[sig & big & (t[FAIR] > 0), "verdict"] = SLOWER

    t["rank_fastest_to_slowest"] = t["avg_lead_days"].where(t["ranked"]).rank(method="min")
    t["rank_fair"] = t[FAIR].where(t["ranked"]).rank(method="min")
    return t.sort_values(["ranked", "avg_lead_days"], ascending=[False, True]).reset_index(drop=True)


def top_bottom(t: pd.DataFrame, col: str, n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = t[t["ranked"]].sort_values(col)
    return ranked.head(n), ranked.tail(n).iloc[::-1]


def heterogeneity(us: pd.DataFrame, keys: list[str], min_shipments: int) -> pd.DataFrame:
    """Within each ship mode: do routes differ more than chance allows?

    Lead time is first adjusted for source year, so a route's order-year mix cannot create
    a difference. eta2 is the share of lead-time variation that sits between routes. Even
    with no real route effect it is about (routes - 1) / (orders - 1), so both are reported.
    """
    us = us.assign(_y=us["lead_time_adj_days"] - us.groupby(["ship_mode", "source_year"])["lead_time_adj_days"].transform("mean")
                   + us.groupby("ship_mode")["lead_time_adj_days"].transform("mean"))
    rows = []
    for mode, g in us.groupby("ship_mode"):
        t = g.groupby(keys, observed=True).agg(n=("order_id", "nunique"), lines=("row_id", "count"),
                                               m=("_y", "mean")).reset_index()
        t = t[t["n"] >= min_shipments]
        k = len(t)
        if k < 3:
            rows.append({"ship_mode": mode, "routes_compared": k})
            continue
        g = g.merge(t[keys + ["m"]].rename(columns={"m": "route_mean"}), on=keys)
        x, rm = g["_y"], g["route_mean"]
        grand = x.mean()
        ssw, ssb, sst = ((x - rm) ** 2).sum(), (t["lines"] * (t["m"] - grand) ** 2).sum(), ((x - grand) ** 2).sum()
        q = ssb / (ssw / (len(g) - k))
        rows.append({
            "ship_mode": mode, "routes_compared": k, "order_lines": len(g),
            "share_of_variation_between_routes": ssb / sst,
            "share_expected_by_chance": (k - 1) / (len(g) - 1),
            "q_statistic": q, "p_value": stats.chi2.sf(q, k - 1),
        })
    return pd.DataFrame(rows)


def mode_comparison(us: pd.DataFrame, threshold: float) -> pd.DataFrame:
    g = us.groupby("ship_mode")
    out = g.agg(
        shipments=("order_id", "nunique"), order_lines=("row_id", "count"),
        sales=("sales", "sum"), gross_profit=("gross_profit", "sum"),
        avg_lead_days=("lead_time_adj_days", "mean"), std_lead_days=("lead_time_adj_days", "std"),
        median_lead_days=("lead_time_adj_days", "median"),
        p25_lead_days=("lead_time_adj_days", lambda s: s.quantile(0.25)),
        p75_lead_days=("lead_time_adj_days", lambda s: s.quantile(0.75)),
        max_lead_days=("lead_time_adj_days", "max"),
        delay_rate=("delayed", "mean"),
    ).reset_index()
    out["avg_lead_ci95_days"] = 1.96 * out["std_lead_days"] / np.sqrt(out["order_lines"])
    out["sales_share"] = out["sales"] / out["sales"].sum()
    out["gross_margin"] = out["gross_profit"] / out["sales"]
    out["avg_sales_per_unit"] = (g["sales"].sum() / g["units"].sum()).values
    return out.sort_values("avg_lead_days").reset_index(drop=True)


def grid(us: pd.DataFrame, by: str) -> pd.DataFrame:
    out = us.groupby(["ship_mode", by], observed=True).agg(
        shipments=("order_id", "nunique"), order_lines=("row_id", "count"),
        avg_lead_days=("lead_time_adj_days", "mean"), std_lead_days=("lead_time_adj_days", "std"),
    ).reset_index()
    out["avg_lead_ci95_days"] = 1.96 * out["std_lead_days"] / np.sqrt(out["order_lines"])
    return out


def routes_within_mode(us: pd.DataFrame, min_shipments: int) -> pd.DataFrame:
    """State routes ranked separately inside each ship mode (fair like-for-like comparison)."""
    t = summarise(us, ["factory", "state", "state_code", "region", "ship_mode"], min_shipments)
    t = t[t["ranked"]].drop(columns=["efficiency_score", "rank", "ranked"]).copy()
    t["rank_in_mode"] = t.groupby("ship_mode")["avg_lead_days"].rank(method="min")
    t["routes_in_mode"] = t.groupby("ship_mode")["avg_lead_days"].transform("size")
    lo, hi = t.groupby("ship_mode")["avg_lead_days"].transform("min"), t.groupby("ship_mode")["avg_lead_days"].transform("max")
    t["efficiency_score_in_mode"] = np.where(hi > lo, 100 * (hi - t["avg_lead_days"]) / (hi - lo), 100.0)
    return t.sort_values(["ship_mode", "rank_in_mode"]).reset_index(drop=True)


def reliability(us: pd.DataFrame, route_table: pd.DataFrame, repeats: int) -> pd.DataFrame:
    """Do route rankings reflect something stable, or mostly noise?"""
    keys = ["factory", "state"]
    ranked = route_table[route_table["ranked"]][keys]
    d = us.merge(ranked, on=keys)
    d["route"] = d["factory"] + " > " + d["state"]
    rng = np.random.default_rng(SEED)
    rows = []

    for label, col in [("average lead time", "lead_time_adj_days"),
                       ("fair measure (ship mode and order year removed)", "excess_vs_mode_year_days")]:
        rhos = []
        for _ in range(repeats):
            half = rng.integers(0, 2, len(d))
            m = d.assign(h=half).groupby(["route", "h"])[col].mean().unstack().dropna()
            rhos.append(stats.spearmanr(m[0], m[1])[0])
        lo, hi = np.percentile(rhos, [5, 95])
        rows.append({"test": f"Split-half agreement of route ranking: {label}", "value": np.mean(rhos),
                     "low_5pct": lo, "high_95pct": hi, "n": len(ranked),
                     "reading": "1 = ranking stable, 0 = ranking is noise"})

    std = d[d["ship_mode"] == "Standard Class"].groupby("route")["excess_vs_mode_year_days"].agg(["mean", "count"])
    fast = d[d["ship_mode"].isin(["First Class", "Second Class"])].groupby("route")["excess_vs_mode_year_days"].agg(["mean", "count"])
    j = std.join(fast, lsuffix="_std", rsuffix="_fast", how="inner")
    j = j[(j["count_std"] >= 15) & (j["count_fast"] >= 8)]
    rho, p = stats.spearmanr(j["mean_std"], j["mean_fast"])
    rows.append({"test": "Is a route slow in Standard Class also slow in First/Second Class?", "value": rho,
                 "n": len(j), "p_value": p,
                 "reading": "positive = effect carries across ship modes, near 0 = it does not"})

    r = route_table[route_table["ranked"]]
    name = lambda x: x[keys].agg(" > ".join, axis=1)
    for side, pick in [("Top", r.nsmallest), ("Bottom", r.nlargest)]:
        a, b = set(name(pick(10, "rank_fastest_to_slowest"))), set(name(pick(10, "rank_fair")))
        rows.append({"test": f"{side} 10 overlap: average lead time vs fair measure", "value": len(a & b), "n": 10,
                     "reading": "routes in both lists, out of 10"})
    rows.append({"test": "Spearman correlation of the two rankings",
                 "value": stats.spearmanr(r["rank_fastest_to_slowest"], r["rank_fair"])[0], "n": len(r),
                 "reading": "1 = same order"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data/clean/orders_clean.csv"))
    parser.add_argument("--tables", default=str(ROOT / "reports/tables"))
    parser.add_argument("--min-shipments", type=int, default=30)
    parser.add_argument("--min-shipments-mode", type=int, default=15)
    parser.add_argument("--threshold", type=float, default=5)
    parser.add_argument("--min-effect", type=float, default=0.25)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()

    df, _ = prepare(args.input, args.threshold)
    us = df[~df["is_canada"]].copy()
    cell = us.groupby(["ship_mode", "source_year"])["lead_time_adj_days"].transform("mean")
    us["excess_vs_mode_year_days"] = us["lead_time_adj_days"] - cell
    out = Path(args.tables)
    out.mkdir(parents=True, exist_ok=True)

    route_state = benchmark(us, ["factory", "state", "state_code", "region"], args.min_shipments, args.min_effect)
    route_region = benchmark(us, ["factory", "region"], args.min_shipments, args.min_effect)
    states = benchmark(us, ["state", "state_code", "region"], args.min_shipments, args.min_effect)
    regions = benchmark(us, ["region"], args.min_shipments, args.min_effect)
    factories = benchmark(us, ["factory"], args.min_shipments, args.min_effect)

    save = {
        "benchmark_state_routes": route_state, "benchmark_region_routes": route_region,
        "benchmark_states": states, "benchmark_regions": regions, "benchmark_factories": factories,
    }
    for label, t in [("state_routes", route_state), ("region_routes", route_region)]:
        fast, slow = top_bottom(t, "avg_lead_days")
        save[f"top10_{label}"], save[f"bottom10_{label}"] = fast, slow
    fast_a, slow_a = top_bottom(route_state, FAIR)
    save["top10_state_routes_fair"], save["bottom10_state_routes_fair"] = fast_a, slow_a

    modes = mode_comparison(us, args.threshold)
    save["mode_comparison"] = modes
    save["mode_by_region"] = grid(us, "region")
    save["mode_by_factory"] = grid(us, "factory")
    save["routes_within_mode"] = routes_within_mode(us, args.min_shipments_mode)
    het = pd.concat([heterogeneity(us, ["factory", "state"], args.min_shipments_mode).assign(level="factory to state"),
                     heterogeneity(us, ["factory", "region"], args.min_shipments_mode).assign(level="factory to region")])
    save["route_differences_within_mode"] = het
    rel = reliability(us, route_state, args.repeats)
    save["reliability"] = rel

    for name, t in save.items():
        t.to_csv(out / f"{name}.csv", index=False)

    # ---- console summary -------------------------------------------------
    cols = ["factory", "state", "shipments", "avg_lead_days", FAIR, "q_value", "verdict"]
    r = route_state[route_state["ranked"]]
    print(f"Factory-to-state routes (US): {len(route_state)}; ranked (>= {args.min_shipments} shipments): {len(r)}")
    print("\nTop 10 most efficient routes (average lead time):")
    print(save["top10_state_routes"][cols].round(3).to_string(index=False))
    print("\nBottom 10 least efficient routes (average lead time):")
    print(save["bottom10_state_routes"][cols].round(3).to_string(index=False))
    print("\nVerdicts on the ranked state routes:")
    print(r["verdict"].value_counts().to_string())
    print("\nFactory-to-region routes:", len(route_region), "| ranked:", int(route_region["ranked"].sum()),
          "| distinguishable:", int(route_region["verdict"].isin([FASTER, SLOWER]).sum()))
    print("\nCustomer states with a distinguishable result:")
    print(states[states["verdict"].isin([FASTER, SLOWER, SMALL])][["state", "shipments", "avg_lead_days", FAIR, "q_value", "verdict"]].round(3).to_string(index=False))
    print("\nShip modes:")
    print(modes[["ship_mode", "shipments", "sales_share", "avg_lead_days", "median_lead_days", "delay_rate"]].round(3).to_string(index=False))
    print("\nDo routes differ within a ship mode? (factory to state)")
    print(het[het["level"] == "factory to state"].round(4).to_string(index=False))
    print("\nReliability:")
    print(rel[["test", "value", "low_5pct", "high_95pct", "n"]].round(3).to_string(index=False))
    print(f"\nTables saved in {out}")


if __name__ == "__main__":
    main()