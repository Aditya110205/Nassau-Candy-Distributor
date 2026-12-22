from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from charts import BLUE, GRAY, GRID, INK, LIGHT_GRAY, MUTED, RED, footer, header
from routes import prepare

ROOT = Path(__file__).resolve().parents[1]

MODE_ORDER = ["Same Day", "First Class", "Second Class", "Standard Class"]
EXPEDITED = ["Same Day", "First Class", "Second Class"]
FEES = [0.50, 1.00, 2.00]          # hypothetical extra fee per order for a faster mode, in the data's currency
UPGRADE_SHARES = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
TARGETS = ["Second Class", "First Class"]


def orders_frame(us: pd.DataFrame) -> pd.DataFrame:
    """One row per order. Lead time, mode, state, region and factory are constant within an order."""
    g = us.groupby("order_id", observed=True)
    o = g.agg(
        ship_mode=("ship_mode", "first"),
        region=("region", "first"),
        state=("state", "first"),
        factory=("factory", "first"),
        source_year=("source_year", "first"),
        order_date=("order_date", "first"),
        lead=("lead_time_adj_days", "first"),
        lines=("order_id", "size"),
        units=("units", "sum"),
        sales=("sales", "sum"),
        gross_profit=("gross_profit", "sum"),
    ).reset_index()
    return o


def summarise_mode(o: pd.DataFrame, threshold: float) -> dict:
    n = len(o)
    sales, gp = o["sales"].sum(), o["gross_profit"].sum()
    return {
        "orders": n,
        "avg_lead_days": o["lead"].mean(),
        "median_lead_days": o["lead"].median(),
        "sd_lead_days": o["lead"].std(),
        "p90_lead_days": o["lead"].quantile(0.9),
        "delay_rate": (o["lead"] > threshold).mean(),
        "sales": sales,
        "gross_profit": gp,
        "sales_per_order": sales / n,
        "gross_profit_per_order": gp / n,
        "gross_margin": gp / sales,
        "sales_per_unit": sales / o["units"].sum(),
    }


def mode_economics(o: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    for mode in MODE_ORDER:
        rows.append({"group": mode, "kind": "ship mode", **summarise_mode(o[o["ship_mode"] == mode], threshold)})
    rows.append({"group": "Standard Class", "kind": "Standard vs Expedited", **summarise_mode(o[o["ship_mode"] == "Standard Class"], threshold)})
    rows.append({"group": "Expedited (Same Day + First + Second)", "kind": "Standard vs Expedited", **summarise_mode(o[o["ship_mode"].isin(EXPEDITED)], threshold)})
    t = pd.DataFrame(rows)
    t["order_share"] = t["orders"] / len(o)
    return t


def mode_share(o: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for dim in ["region", "factory", "source_year"]:
        ct = pd.crosstab(o[dim], o["ship_mode"])
        share = ct.div(ct.sum(axis=1), axis=0)
        share = share.reindex(columns=MODE_ORDER)
        share.insert(0, "orders", ct.sum(axis=1))
        share["expedited_share"] = share[EXPEDITED].sum(axis=1)
        share = share.reset_index().rename(columns={dim: "value"})
        share.insert(0, "dimension", "order year (from Order ID)" if dim == "source_year" else dim)
        parts.append(share)
    out = pd.concat(parts, ignore_index=True)
    out["value"] = out["value"].astype(str)
    return out


def mode_tests(o: pd.DataFrame) -> pd.DataFrame:
    groups = [o.loc[o["ship_mode"] == m, "sales"] for m in MODE_ORDER]
    h, p = stats.kruskal(*groups)
    groups_gp = [o.loc[o["ship_mode"] == m, "gross_profit"] for m in MODE_ORDER]
    h2, p2 = stats.kruskal(*groups_gp)
    return pd.DataFrame([
        {"test": "Kruskal-Wallis: order sales by ship mode", "statistic": h, "p_value": p,
         "reading": "No evidence that bigger orders pick faster modes" if p >= 0.05 else "Order value differs by mode"},
        {"test": "Kruskal-Wallis: order gross profit by ship mode", "statistic": h2, "p_value": p2,
         "reading": "No evidence that profit per order differs by mode" if p2 >= 0.05 else "Profit per order differs by mode"},
    ])


def cost_time(o: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Compare each faster mode with Standard. Fees are hypothetical (the data has no shipping cost)."""
    std = o.loc[o["ship_mode"] == "Standard Class"]
    avg_gp = o["gross_profit"].mean()
    rows = []
    for mode in ["Second Class", "First Class", "Same Day"]:
        fast = o.loc[o["ship_mode"] == mode]
        saved = std["lead"].mean() - fast["lead"].mean()
        se = np.sqrt(std["lead"].var() / len(std) + fast["lead"].var() / len(fast))
        row = {
            "faster_mode": mode,
            "standard_avg_lead_days": std["lead"].mean(),
            "faster_avg_lead_days": fast["lead"].mean(),
            "days_saved_per_order": saved,
            "days_saved_ci95": 1.96 * se,
            "standard_delay_rate": (std["lead"] > threshold).mean(),
            "faster_delay_rate": (fast["lead"] > threshold).mean(),
            "delay_rate_drop_pts": ((std["lead"] > threshold).mean() - (fast["lead"] > threshold).mean()) * 100,
            "avg_gross_profit_per_order": avg_gp,
        }
        for fee in FEES:
            row[f"fee_{fee:.2f}_pct_of_gp_per_order"] = fee / avg_gp
            row[f"fee_{fee:.2f}_cost_per_day_saved"] = fee / saved
        rows.append(row)
    return pd.DataFrame(rows)


def mix_shift(o: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Expected result if a share of Standard orders were moved to Second or First Class.

    The moved orders are assumed to behave like today's orders in the target mode.
    """
    std = o.loc[o["ship_mode"] == "Standard Class"]
    n, n_std = len(o), len(std)
    total_lead = o["lead"].sum()
    total_delay = (o["lead"] > threshold).sum()
    std_lead, std_delay = std["lead"].sum(), (std["lead"] > threshold).sum()
    rows = []
    for target in TARGETS:
        tgt = o.loc[o["ship_mode"] == target]
        t_avg, t_delay = tgt["lead"].mean(), (tgt["lead"] > threshold).mean()
        for s in UPGRADE_SHARES:
            moved = s * n_std
            new_lead = total_lead - s * std_lead + moved * t_avg
            new_delay = total_delay - s * std_delay + moved * t_delay
            row = {
                "move_to": target,
                "share_of_standard_moved": s,
                "orders_moved": moved,
                "avg_lead_days": new_lead / n,
                "pct_orders_over_threshold": new_delay / n,
                "days_saved_vs_today": (total_lead - new_lead) / n,
                "delayed_orders_avoided": total_delay - new_delay,
            }
            for fee in FEES:
                row[f"extra_cost_at_{fee:.2f}_per_order"] = moved * fee
            row["extra_cost_per_delayed_order_avoided_at_1.00"] = (moved * 1.0 / (total_delay - new_delay)) if s > 0 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ---- figures ---------------------------------------------------------------------------


def fig_distribution(o: pd.DataFrame, threshold: float, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.17, wspace=0.08)
    bins = np.arange(0, 12) - 0.5
    for ax, mode in zip(axes, MODE_ORDER):
        d = o.loc[o["ship_mode"] == mode, "lead"].clip(upper=11)
        counts, _ = np.histogram(d, bins=bins)
        share = counts / counts.sum() * 100
        x = np.arange(0, 11)
        colors = [RED if v > threshold else BLUE for v in x]
        ax.bar(x, share, width=0.8, color=colors, zorder=2)
        ax.axvline(threshold + 0.5, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
        mean = o.loc[o["ship_mode"] == mode, "lead"].mean()
        dr = (o.loc[o["ship_mode"] == mode, "lead"] > threshold).mean()
        ax.set_title(mode.replace(" Class", ""), loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.text(0.98, 0.95, f"average {mean:.1f} days\n{dr:.0%} over {threshold:g} days\n{len(d):,} orders", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color=INK)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xticklabels(["0", "2", "4", "6", "8", "10+"])
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.7, 10.7)
    axes[0].set_ylabel("Share of the mode's orders (%)")
    fig.text(0.53, 0.075, "Days from order to ship (adjusted lead time)", ha="center", fontsize=10, color=MUTED)
    std = o.loc[o["ship_mode"] == "Standard Class", "lead"]
    rest = o.loc[o["ship_mode"] != "Standard Class", "lead"]
    header(fig, f"Late orders are a Standard problem: {(std > threshold).mean():.0%} are over {threshold:g} days vs {(rest > threshold).mean():.0%} for the other modes",
           f"Distribution of lead time by ship mode. Red bars are beyond the {threshold:g}-day delay threshold (dashed line).")
    footer(fig)
    fig.savefig(out / "fig8_lead_time_by_mode.png", dpi=200)
    plt.close(fig)


def fig_scenarios(sc: pd.DataFrame, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.8, bottom=0.14, wspace=0.22)
    colors = {"Second Class": BLUE, "First Class": GRAY}
    for ax, col, ylab, scale in [(a1, "avg_lead_days", "Average lead time (days)", 1),
                                 (a2, "pct_orders_over_threshold", "Orders over the delay threshold (%)", 100)]:
        for tgt, g in sc.groupby("move_to"):
            x = g["share_of_standard_moved"] * 100
            y = g[col] * scale
            ax.plot(x, y, color=colors[tgt], linewidth=2, marker="o", markersize=5, zorder=3)
            ax.annotate(f"to {tgt.replace(' Class', '')}", (x.iloc[-1], y.iloc[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=9, color=INK)
        ax.set_xlabel("Share of Standard orders moved to the faster mode (%)")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, None)
        ax.set_xlim(-2, 62)
        ax.grid(color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
    base = sc.loc[(sc["share_of_standard_moved"] == 0), "pct_orders_over_threshold"].iloc[0]
    row = sc[(sc["move_to"] == "Second Class") & (np.isclose(sc["share_of_standard_moved"], 0.2))].iloc[0]
    cut = 1 - row["pct_orders_over_threshold"] / base
    header(fig, f"Moving a fifth of Standard orders to Second Class cuts late orders by about {cut:.0%}",
           "Expected effect if orders moved to a faster mode behave like today's orders in that mode. A sizing aid, not a forecast.")
    footer(fig, "Delay threshold 5 days.")
    fig.savefig(out / "fig9_mix_shift_scenarios.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data/clean/orders_clean.csv"))
    parser.add_argument("--tables", default=str(ROOT / "reports/tables"))
    parser.add_argument("--figures", default=str(ROOT / "reports/figures"))
    parser.add_argument("--threshold", type=float, default=5)
    args = parser.parse_args()

    df, _ = prepare(args.input, args.threshold)
    us = df[~df["is_canada"]]
    o = orders_frame(us)
    tables, figures = Path(args.tables), Path(args.figures)
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    econ = mode_economics(o, args.threshold)
    share = mode_share(o)
    tests = mode_tests(o)
    ct = cost_time(o, args.threshold)
    sc = mix_shift(o, args.threshold)

    econ.to_csv(tables / "mode_economics.csv", index=False)
    share.to_csv(tables / "mode_share_by_group.csv", index=False)
    tests.to_csv(tables / "mode_tests.csv", index=False)
    ct.to_csv(tables / "cost_time_tradeoff.csv", index=False)
    sc.to_csv(tables / "mix_shift_scenarios.csv", index=False)

    fig_distribution(o, args.threshold, figures)
    fig_scenarios(sc, figures)

    pd.set_option("display.width", 220)
    print(f"US orders: {len(o):,}\n")
    cols = ["group", "orders", "order_share", "avg_lead_days", "median_lead_days", "p90_lead_days", "delay_rate",
            "gross_profit_per_order", "gross_margin"]
    print(econ[cols].round(3).to_string(index=False))
    print("\nTests:\n" + tests.round(3).to_string(index=False))
    print("\nCost-time (fees are hypothetical):")
    print(ct[["faster_mode", "days_saved_per_order", "days_saved_ci95", "delay_rate_drop_pts",
              "fee_1.00_pct_of_gp_per_order", "fee_1.00_cost_per_day_saved"]].round(3).to_string(index=False))
    print("\nMix-shift scenarios:")
    print(sc[["move_to", "share_of_standard_moved", "orders_moved", "avg_lead_days", "pct_orders_over_threshold",
              "delayed_orders_avoided", "extra_cost_at_1.00_per_order"]].round(3).to_string(index=False))
    print(f"\nTables saved in {tables}\nFigures saved in {figures}")


if __name__ == "__main__":
    main()