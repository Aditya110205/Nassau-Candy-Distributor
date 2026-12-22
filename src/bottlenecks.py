
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, Normalize
from matplotlib.patches import Rectangle
from scipy import stats

from benchmark import FAIR, FASTER, SAME, SLOWER, SMALL, benchmark
from charts import BLUE, GRAY, GRID, INK, LIGHT_GRAY, MUTED, RAMP, RED, STYLE, VERDICT_KEY, footer, header
from routes import prepare

ROOT = Path(__file__).resolve().parents[1]

# Tile-grid map: (column, row) for each state. Not geographic, but every state is the same
# size, so small eastern states are as readable as large western ones.
TILE = {
    "AK": (0, 0), "ME": (11, 0), "VT": (10, 1), "NH": (11, 1),
    "WA": (0, 2), "ID": (1, 2), "MT": (2, 2), "ND": (3, 2), "MN": (4, 2), "IL": (5, 2), "WI": (6, 2),
    "MI": (7, 2), "NY": (8, 2), "RI": (9, 2), "MA": (10, 2),
    "OR": (0, 3), "NV": (1, 3), "WY": (2, 3), "SD": (3, 3), "IA": (4, 3), "IN": (5, 3), "OH": (6, 3),
    "PA": (7, 3), "NJ": (8, 3), "CT": (9, 3),
    "CA": (0, 4), "UT": (1, 4), "CO": (2, 4), "NE": (3, 4), "MO": (4, 4), "KY": (5, 4), "WV": (6, 4),
    "VA": (7, 4), "MD": (8, 4), "DE": (9, 4),
    "AZ": (1, 5), "NM": (2, 5), "KS": (3, 5), "AR": (4, 5), "TN": (5, 5), "NC": (6, 5), "SC": (7, 5), "DC": (8, 5),
    "OK": (3, 6), "LA": (4, 6), "MS": (5, 6), "AL": (6, 6), "GA": (7, 6),
    "HI": (0, 7), "TX": (3, 7), "FL": (8, 7),
}
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f2f2", RED])


def add_fair(us: pd.DataFrame) -> pd.DataFrame:
    """Lead time minus what the order's ship mode and source year would predict."""
    us = us.copy()
    cell = us.groupby(["ship_mode", "source_year"])["lead_time_adj_days"].transform("mean")
    us["excess_vs_mode_year_days"] = us["lead_time_adj_days"] - cell
    return us


def status(row: pd.Series, high_volume_cut: float) -> str:
    if not row["ranked"]:
        return "Too few shipments to judge"
    high = row["shipments"] >= high_volume_cut
    if row["verdict"] == SLOWER:
        return "Bottleneck: high volume, slower than expected" if high else "Slower than expected, low volume"
    if row["verdict"] == SMALL and row[FAIR] > 0 and high:
        return "Watch: high volume, slightly slower"
    if row["verdict"] == FASTER or (row["verdict"] == SMALL and row[FAIR] < 0):
        return "Faster than expected"
    return "As expected"


def state_table(us: pd.DataFrame, min_shipments: int, min_effect: float) -> tuple[pd.DataFrame, float]:
    t = benchmark(us, ["state", "state_code", "region"], min_shipments, min_effect)
    delayed = us[us["delayed"]].groupby("state")["order_id"].nunique().rename("delayed_shipments")
    t = t.merge(delayed, on="state", how="left").fillna({"delayed_shipments": 0})
    t["shipment_share"] = t["shipments"] / us["order_id"].nunique()
    t["delayed_share"] = t["delayed_shipments"] / us.loc[us["delayed"], "order_id"].nunique()
    # Above 1 means the state has more than its share of delayed shipments.
    t["delay_concentration_index"] = t["delayed_share"] / t["shipment_share"]
    # Total days by which the state's shipments ran slower (+) or faster (-) than expected.
    t["excess_shipment_days"] = t["shipments"] * t[FAIR]
    cut = t.loc[t["ranked"], "shipments"].quantile(0.75)
    t["high_volume"] = t["ranked"] & (t["shipments"] >= cut)
    t["bottleneck_status"] = t.apply(status, axis=1, high_volume_cut=cut)
    return t.sort_values("shipments", ascending=False).reset_index(drop=True), float(cut)


def region_table(us: pd.DataFrame, min_shipments: int, min_effect: float) -> pd.DataFrame:
    t = benchmark(us, ["region"], min_shipments, min_effect)
    delayed = us[us["delayed"]].groupby("region")["order_id"].nunique().rename("delayed_shipments")
    t = t.merge(delayed, on="region", how="left")
    t["shipment_share"] = t["shipments"] / us["order_id"].nunique()
    t["delayed_share"] = t["delayed_shipments"] / us.loc[us["delayed"], "order_id"].nunique()
    t["avg_lead_rank"] = t["avg_lead_days"].rank(ascending=False, method="min")
    return t.sort_values("avg_lead_days", ascending=False).reset_index(drop=True)


def monthly(us: pd.DataFrame) -> pd.DataFrame:
    m = us.groupby(us["order_date"].dt.to_period("M")).agg(
        shipments=("order_id", "nunique"), order_lines=("row_id", "count"),
        avg_lead_days=("lead_time_adj_days", "mean"), fair_excess_days=("excess_vs_mode_year_days", "mean"),
        fair_sd=("excess_vs_mode_year_days", "std"), delay_rate=("delayed", "mean"),
    ).reset_index().rename(columns={"order_date": "month"})
    m["fair_ci95_days"] = 1.96 * m["fair_sd"] / np.sqrt(m["order_lines"])
    m["month"] = m["month"].astype(str)
    return m


def congestion_tests(us: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Are busier periods slower? A congestion effect would show up as a positive link."""
    rows = []
    rho, p = stats.spearmanr(m["shipments"], m["fair_excess_days"])
    rows.append({"test": "Monthly shipments vs lead time relative to expected (all US)", "n": len(m),
                 "value": rho, "p_value": p, "reading": "positive = busier months are slower"})

    busy = m["shipments"] >= m["shipments"].quantile(0.75)
    busy_months = set(m.loc[busy, "month"])
    flag = us["order_date"].dt.to_period("M").astype(str).isin(busy_months)
    a, b = us.loc[flag, "excess_vs_mode_year_days"], us.loc[~flag, "excess_vs_mode_year_days"]
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    rows.append({"test": f"Busiest quarter of months ({int(busy.sum())} months) minus other months, in days",
                 "n": len(a) + len(b), "value": diff, "ci95_low": diff - 1.96 * se, "ci95_high": diff + 1.96 * se,
                 "p_value": 2 * stats.norm.sf(abs(diff / se)), "reading": "positive = busy months slower"})

    fm = us.groupby(["factory", us["order_date"].dt.to_period("M")]).agg(
        s=("order_id", "nunique"), f=("excess_vs_mode_year_days", "mean")).reset_index()
    fm = fm[fm["s"] >= 20]
    rho, p = stats.spearmanr(fm["s"], fm["f"])
    rows.append({"test": "Factory-month shipments vs lead time relative to expected (months with 20+ shipments)",
                 "n": len(fm), "value": rho, "p_value": p, "reading": "positive = busier factory-months are slower"})

    top = us.groupby("state")["order_id"].nunique().nlargest(8).index
    sm = us[us["state"].isin(top)].groupby(["state", us["order_date"].dt.to_period("M")]).agg(
        s=("order_id", "nunique"), f=("excess_vs_mode_year_days", "mean")).reset_index()
    sm["s"] = sm["s"] - sm.groupby("state")["s"].transform("mean")
    rho, p = stats.spearmanr(sm["s"], sm["f"])
    rows.append({"test": "Within-state: busier-than-usual months vs lead time (8 biggest states)",
                 "n": len(sm), "value": rho, "p_value": p, "reading": "positive = a state is slower when it is busier"})
    return pd.DataFrame(rows)


def robustness(us: pd.DataFrame, states: pd.DataFrame, min_shipments: int, min_effect: float) -> pd.DataFrame:
    """Repeat the state verdicts without January and February orders.

    Those months behave differently from the rest of the data (January-February 2024 orders
    run about 1 day slower than their group, January-February 2025 orders faster). The cause
    is unknown, so the results should not depend on them.
    """
    sub = add_fair(us[us["order_date"].dt.month > 2])
    alt = benchmark(sub, ["state", "state_code", "region"], min_shipments, min_effect)
    both = states[["state", "shipments", FAIR, "verdict"]].merge(
        alt[["state", "shipments", FAIR, "verdict"]], on="state", suffixes=("_all_months", "_without_jan_feb"))
    keep = (both["verdict_all_months"].isin([FASTER, SLOWER, SMALL])) | (both["verdict_without_jan_feb"].isin([FASTER, SLOWER, SMALL]))
    out = both[keep].copy()
    out["same_direction_in_both"] = np.sign(out[f"{FAIR}_all_months"]) == np.sign(out[f"{FAIR}_without_jan_feb"])
    return out.sort_values(f"{FAIR}_all_months", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- figures
def draw_tiles(ax, t: pd.DataFrame, value: str, cmap, norm, label_fmt, outline_reliable: bool) -> None:
    by_code = t.set_index("state_code")
    for code, (c, r) in TILE.items():
        x, y = c, 7 - r
        if code not in by_code.index:
            ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor="white", edgecolor=GRID, linewidth=0.8))
            ax.text(x + 0.5, y + 0.5, code, ha="center", va="center", fontsize=8, color=LIGHT_GRAY)
            continue
        row = by_code.loc[code]
        few = not row["ranked"] if "ranked" in row else False
        if value == FAIR and few:
            face, hatch = "white", "////"
        else:
            face, hatch = cmap(norm(row[value])), None
        lw = 2.4 if (outline_reliable and row["verdict"] in (FASTER, SLOWER)) else 0.6
        ec = INK if lw > 1 else "white"
        ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=face, edgecolor=ec if not (value == FAIR and few) else LIGHT_GRAY,
                               linewidth=lw, hatch=hatch))
        rgb = np.array(face if isinstance(face, tuple) else (1, 1, 1))[:3]
        dark = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) < 0.55
        col = "white" if dark else INK
        ax.text(x + 0.5, y + 0.62, code, ha="center", va="center", fontsize=9, fontweight="bold", color=col)
        ax.text(x + 0.5, y + 0.3, label_fmt(row), ha="center", va="center", fontsize=7, color=col)
    ax.set_xlim(-0.1, 12.1)
    ax.set_ylim(-0.1, 8.1)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_map(t: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.1, wspace=0.04)
    ax1, ax2 = axes
    vol = PowerNorm(0.45, vmin=0, vmax=t["shipments"].max())
    draw_tiles(ax1, t, "shipments", RAMP, vol, lambda r: f"{int(r['shipments']):,}", False)
    ax1.set_title("Where the orders are (shipments)", loc="left", fontsize=11, fontweight="bold", color=INK)
    draw_tiles(ax2, t, FAIR, DIVERGING, Normalize(-0.5, 0.5), lambda r: f"{r[FAIR]:+.2f}", True)
    ax2.set_title("How each state performs (days vs expected)", loc="left", fontsize=11, fontweight="bold", color=INK)
    # color bar for the right panel
    cax = fig.add_axes([0.62, 0.075, 0.25, 0.022])
    grad = np.linspace(-0.5, 0.5, 256)[None, :]
    cax.imshow(grad, aspect="auto", cmap=DIVERGING, extent=[-0.5, 0.5, 0, 1])
    cax.set_yticks([])
    cax.set_xticks([-0.5, 0, 0.5])
    cax.set_xticklabels(["0.5 days faster", "as expected", "0.5 days slower"], fontsize=8, color=MUTED)
    for s in cax.spines.values():
        s.set_visible(False)
    n_real = int(t["verdict"].isin([FASTER, SLOWER]).sum())
    fig.text(0.52, 0.025, f"Heavy outline = reliably different and 0.25+ days ({n_real} states). Hatched = under 30 shipments. White = no orders.",
             fontsize=8, color=MUTED, ha="left")
    header(fig, "No state or region is a bottleneck: delays follow the orders, not the map",
           "US tile map, one tile per state. Performance compares each state with what its own ship-mode and order-year mix predicts.")
    footer(fig)
    fig.savefig(out / "fig5_us_tile_map.png", dpi=200)
    plt.close(fig)


NUDGE: dict = {"Oklahoma": (8, 7), "Missouri": (8, -14), "Utah": (-12, 11), "Minnesota": (8, 5), "Nevada": (-8, 9), "Illinois": (8, 9), "Washington": (8, -13)}  # label offsets (points) where labels would collide


def fig_scatter(t: pd.DataFrame, cut: float, min_effect: float, out: Path) -> None:
    r = t[t["ranked"]].copy()
    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.11)
    ax.set_xscale("log")
    ax.set_xlim(26, r["shipments"].max() * 1.5)
    ymin, ymax = min(-0.55, (r[FAIR] - r["fair_excess_ci95_days"]).min() - 0.05), max(0.8, (r[FAIR] + r["fair_excess_ci95_days"]).max() + 0.05)
    ax.set_ylim(ymin, ymax)
    ax.add_patch(Rectangle((cut, min_effect), r["shipments"].max() * 1.5 - cut, ymax - min_effect, facecolor="#fdeeee", edgecolor="none", zorder=0))
    ax.text(r["shipments"].max() * 1.4, ymax - 0.03, "Bottleneck zone: busy and 0.25+ days slower (empty)", ha="right", va="top", fontsize=9, color=RED)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.axvline(cut, color=GRID, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(cut * 1.03, ymin + 0.03, f"busiest quarter of states ({cut:.0f}+ shipments)", fontsize=8, color=MUTED, va="bottom")
    for _, s in r.iterrows():
        label, face, edge, _ = STYLE[VERDICT_KEY[s["verdict"]]]
        ax.errorbar(s["shipments"], s[FAIR], yerr=s["fair_excess_ci95_days"], fmt="none", ecolor=LIGHT_GRAY, elinewidth=1, zorder=1)
        ax.scatter(s["shipments"], s[FAIR], s=52, facecolor=face, edgecolor=edge, linewidth=1.5, zorder=5 if s["verdict"] in (FASTER, SLOWER) else 3)
        if s["shipments"] >= 300 or s["verdict"] in (FASTER, SLOWER) or abs(s[FAIR]) > 0.3:
            ax.annotate(s["state"], (s["shipments"], s[FAIR]), xytext=NUDGE.get(s["state"], (6, 5)), textcoords="offset points", fontsize=8.5, color=INK, zorder=4)
    ax.set_xlabel("Shipments (log scale)")
    ax.set_ylabel("Days slower (+) or faster (-) than expected")
    ax.set_xticks([30, 100, 300, 1000])
    ax.set_xticklabels(["30", "100", "300", "1,000"])
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=8, markerfacecolor=f, markeredgecolor=e, markeredgewidth=1.5, label=l)
               for l, f, e, _ in STYLE.values()]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5)
    header(fig, "The busiest states are not the slowest ones",
           "Each dot is a state with 30+ shipments, with its 95% interval. The shaded corner (high volume and clearly slower) has no state in it.")
    footer(fig)
    fig.savefig(out / "fig6_volume_vs_performance.png", dpi=200)
    plt.close(fig)


def fig_monthly(m: pd.DataFrame, rho: float, p: float, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.12, hspace=0.12)
    x = np.arange(len(m))
    a1.bar(x, m["shipments"], width=0.7, color=BLUE, zorder=2)
    a1.set_ylabel("Shipments")
    a1.grid(axis="y", color=GRID, linewidth=0.7)
    a1.set_axisbelow(True)
    a2.axhline(0, color=MUTED, linewidth=1)
    a2.fill_between(x, m["fair_excess_days"] - m["fair_ci95_days"], m["fair_excess_days"] + m["fair_ci95_days"], color="#e3e3e3", zorder=1)
    a2.plot(x, m["fair_excess_days"], color=INK, linewidth=1.8, marker="o", markersize=4, zorder=3)
    odd = m["month"].str[5:7].isin(["01", "02"])
    a2.scatter(x[odd], m.loc[odd, "fair_excess_days"], s=60, facecolor="white", edgecolor=RED, linewidth=1.6, zorder=4)
    a2.set_ylabel("Days vs expected")
    a2.grid(axis="y", color=GRID, linewidth=0.7)
    a2.set_axisbelow(True)
    a2.set_xticks(x)
    a2.set_xticklabels([pd.Period(s).strftime("%b %y") for s in m["month"]], rotation=60, ha="right", fontsize=8)
    a2.text(0.995, 0.95, "Red rings: Jan-Feb months, which behave differently for an unknown reason", transform=a2.transAxes,
            ha="right", va="top", fontsize=8, color=RED)
    header(fig, "Busy months are not slower months",
           f"Monthly shipments (top) against lead time relative to expected (bottom). Rank correlation {rho:+.2f} (p = {p:.2f}): no congestion effect.")
    footer(fig)
    fig.savefig(out / "fig7_monthly_volume_vs_lead_time.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data/clean/orders_clean.csv"))
    parser.add_argument("--tables", default=str(ROOT / "reports/tables"))
    parser.add_argument("--figures", default=str(ROOT / "reports/figures"))
    parser.add_argument("--min-shipments", type=int, default=30)
    parser.add_argument("--min-effect", type=float, default=0.25)
    parser.add_argument("--threshold", type=float, default=5)
    args = parser.parse_args()

    df, _ = prepare(args.input, args.threshold)
    us = add_fair(df[~df["is_canada"]])
    tables, figures = Path(args.tables), Path(args.figures)
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    states, cut = state_table(us, args.min_shipments, args.min_effect)
    regions = region_table(us, args.min_shipments, args.min_effect)
    m = monthly(us)
    tests = congestion_tests(us, m)
    robust = robustness(us, states, args.min_shipments, args.min_effect)

    states.to_csv(tables / "bottleneck_states.csv", index=False)
    regions.to_csv(tables / "bottleneck_regions.csv", index=False)
    m.to_csv(tables / "monthly_volume_and_lead_time.csv", index=False)
    tests.to_csv(tables / "congestion_tests.csv", index=False)
    robust.to_csv(tables / "robustness_excluding_jan_feb.csv", index=False)

    fig_map(states, figures)
    fig_scatter(states, cut, args.min_effect, figures)
    rho, p = tests.iloc[0]["value"], tests.iloc[0]["p_value"]
    fig_monthly(m, rho, p, figures)

    # ---- console summary ---------------------------------------------------
    total_days = us["lead_time_adj_days"].sum()
    over = states.loc[states["excess_shipment_days"] > 0, "excess_shipment_days"].sum()
    print("Regions (highest average lead time first):")
    print(regions[["region", "shipments", "avg_lead_days", FAIR, "fair_excess_ci95_days", "delay_rate", "verdict"]].round(3).to_string(index=False))
    print(f"\nHigh-volume cut: {cut:.0f}+ shipments. Bottleneck status of ranked states:")
    print(states[states["ranked"]]["bottleneck_status"].value_counts().to_string())
    print("\nStates that are not 'As expected':")
    show = states[states["bottleneck_status"].isin(["Bottleneck: high volume, slower than expected", "Watch: high volume, slightly slower", "Slower than expected, low volume"])]
    print(show[["state", "shipments", "avg_lead_days", FAIR, "fair_excess_ci95_days", "q_value", "excess_shipment_days", "bottleneck_status"]].round(3).to_string(index=False))
    print(f"\nAll states slower than expected added together: {over:,.0f} shipment-days, {over / total_days:.2%} of all {total_days:,.0f} shipment-days.")
    print("\nWhere delayed shipments concentrate (top 6 states):")
    print(states.head(6)[["state", "shipment_share", "delayed_share", "delay_concentration_index"]].round(3).to_string(index=False))
    print("\nCongestion tests:")
    print(tests.round(3).to_string(index=False))
    print("\nRobustness without January-February orders:")
    print(robust.round(3).to_string(index=False))
    print(f"\nTables saved in {tables}\nFigures saved in {figures}")


if __name__ == "__main__":
    main()