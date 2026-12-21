from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, RED, GRAY, LIGHT_GRAY = "#257de0", "#ec4647", "#8c8c8c", "#c9c9c9"
RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SOURCE = "Source: Nassau Candy order data. US customers. Lead time is the inferred adjusted lead time."

STYLE = {
    "FASTER": ("Faster than expected", BLUE, BLUE, "o"),
    "SLOWER": ("Slower than expected", RED, RED, "o"),
    "SMALL": ("Detectable but small", GRAY, GRAY, "o"),
    "SAME": ("Not distinguishable", "white", LIGHT_GRAY, "o"),
}
VERDICT_KEY = {
    "Faster than expected": "FASTER", "Slower than expected": "SLOWER",
    "Detectable but small": "SMALL", "Not distinguishable from expected": "SAME",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def header(fig, title: str, subtitle: str) -> None:
    h = fig.get_figheight()  # keep the same physical spacing on tall and short figures
    fig.text(0.015, 1 - 0.14 / h, title, fontsize=14, fontweight="bold", va="top", ha="left", color=INK)
    fig.text(0.015, 1 - 0.62 / h, subtitle, fontsize=10, va="top", ha="left", color=MUTED)


def footer(fig, extra: str = "") -> None:
    fig.text(0.015, 0.012, (extra + " " + SOURCE).strip(), fontsize=8, color=MUTED, ha="left", va="bottom")


def verdict_legend(ax, loc: str = "lower right") -> None:
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=8, markerfacecolor=face,
                      markeredgecolor=edge, markeredgewidth=1.5, label=label)
               for label, face, edge, _ in STYLE.values()]
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=9, labelcolor=INK)


def route_name(row: pd.Series) -> str:
    return f"{row['factory']} → {row['state']} (n={int(row['shipments'])})"


def fig_top_bottom(tables: Path, out: Path) -> None:
    top = pd.read_csv(tables / "top10_state_routes.csv")
    bottom = pd.read_csv(tables / "bottom10_state_routes.csv").iloc[::-1]
    allr = pd.read_csv(tables / "benchmark_state_routes.csv")
    allr = allr[allr["ranked"]]
    mean = np.average(allr["avg_lead_days"], weights=allr["order_lines"])

    rows = pd.concat([top, bottom]).reset_index(drop=True)
    n, gap = len(rows), 1.2
    ypos = [n - i + (0 if i < len(top) else -gap) for i in range(n)]
    fig, ax = plt.subplots(figsize=(10, 7.4))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.85, bottom=0.11)
    lo = (rows["avg_lead_days"] - rows["avg_lead_ci95_days"]).min() - 0.25
    hi = (rows["avg_lead_days"] + rows["avg_lead_ci95_days"]).max() + 0.45
    ax.set_xlim(lo, hi)
    ax.set_ylim(min(ypos) - 0.9, max(ypos) + 1.9)
    for y, (_, r) in zip(ypos, rows.iterrows()):
        label, face, edge, marker = STYLE[VERDICT_KEY[r["verdict"]]]
        ax.errorbar(r["avg_lead_days"], y, xerr=r["avg_lead_ci95_days"], fmt="none", ecolor=LIGHT_GRAY, elinewidth=1.4, capsize=0, zorder=1)
        ax.scatter(r["avg_lead_days"], y, s=70, facecolor=face, edgecolor=edge, linewidth=1.6, zorder=3)
        ax.text(r["avg_lead_days"] + r["avg_lead_ci95_days"] + 0.04, y, f"{r['avg_lead_days']:.2f}", va="center", fontsize=8.5, color=MUTED,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"), zorder=4)
    ax.set_yticks(ypos)
    ax.set_yticklabels([route_name(r) for _, r in rows.iterrows()], fontsize=9)
    ax.axvline(mean, color=MUTED, linestyle=(0, (4, 3)), linewidth=1, zorder=0)
    ax.text(mean, max(ypos) + 1.55, f"Average of ranked routes: {mean:.2f} days", ha="center", va="bottom", fontsize=8.5, color=MUTED,
            bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="none"), zorder=4)
    split = (ypos[len(top) - 1] + ypos[len(top)]) / 2
    ax.axhline(split, color=GRID, linewidth=1)
    ax.text(hi, ypos[0] + 0.75, "10 fastest ", ha="right", va="center", fontsize=9, color=INK, fontweight="bold")
    ax.text(hi, ypos[len(top)] + 0.75, "10 slowest ", ha="right", va="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_xlabel("Average lead time (days), with 95% interval")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    verdict_legend(ax, "lower left")
    n_real = int(allr["verdict"].isin(["Faster than expected", "Slower than expected"]).sum())
    header(fig, "Most of the fastest and slowest routes are not truly different",
           f"Routes with 30+ shipments. Colour shows if a route differs from what its ship mode and order year predict ({n_real} of {len(allr)} do).")
    footer(fig, "Gaps between routes are small (about 1 day) next to the intervals.")
    fig.savefig(out / "fig1_top_bottom_routes.png", dpi=200)
    plt.close(fig)


def fig_forest(tables: Path, out: Path) -> None:
    r = pd.read_csv(tables / "benchmark_state_routes.csv")
    r = r[r["ranked"]].sort_values("fair_excess_days").reset_index(drop=True)
    min_effect = 0.25
    fig, ax = plt.subplots(figsize=(10, 11.5))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.92, bottom=0.07)
    ypos = np.arange(len(r))[::-1]
    ax.axvspan(-min_effect, min_effect, color="#f4f4f4", zorder=0)
    ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
    for y, (_, row) in zip(ypos, r.iterrows()):
        label, face, edge, _ = STYLE[VERDICT_KEY[row["verdict"]]]
        ax.errorbar(row["fair_excess_days"], y, xerr=row["fair_excess_ci95_days"], fmt="none", ecolor=LIGHT_GRAY if edge == LIGHT_GRAY else edge, elinewidth=1.2, capsize=0, zorder=2)
        ax.scatter(row["fair_excess_days"], y, s=34, facecolor=face, edgecolor=edge, linewidth=1.4, zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([route_name(row) for _, row in r.iterrows()], fontsize=7.5)
    ax.set_xlabel("Days faster (left) or slower (right) than expected, with 95% interval")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(0, len(r) + 0.2, "Shaded: under 0.25 days either way (too small to matter)", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    verdict_legend(ax, "upper right")
    n_real = int(r["verdict"].isin(["Faster than expected", "Slower than expected"]).sum())
    header(fig, f"Only {n_real} of {len(r)} routes differ meaningfully from expected",
           "Every ranked route. Expected = what its own mix of ship modes and order years predicts. Most intervals cross zero.")
    footer(fig, "Significance uses a false-discovery adjustment across all routes.")
    fig.savefig(out / "fig2_route_forest.png", dpi=200)
    plt.close(fig)


def fig_modes(tables: Path, out: Path) -> None:
    m = pd.read_csv(tables / "mode_comparison.csv").sort_values("avg_lead_days", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.16, right=0.62, top=0.78, bottom=0.17)
    y = np.arange(len(m))
    ax.barh(y, m["avg_lead_days"], height=0.55, color=BLUE, zorder=2)
    ax.errorbar(m["avg_lead_days"], y, xerr=m["avg_lead_ci95_days"], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    for yi, (_, r) in zip(y, m.iterrows()):
        ax.text(r["avg_lead_days"] + r["avg_lead_ci95_days"] + 0.1, yi, f"{r['avg_lead_days']:.2f} days", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(m["ship_mode"], fontsize=10.5)
    ax.set_xlabel("Average lead time (days), with 95% interval")
    ax.set_xlim(0, m["avg_lead_days"].max() + 1.4)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    # Side table, aligned with the bars
    ax2 = fig.add_axes([0.64, 0.17, 0.35, 0.61])
    ax2.set_ylim(ax.get_ylim())
    ax2.axis("off")
    ax2.text(0.0, len(m) - 0.35, "Share of sales", fontsize=9, color=MUTED, fontweight="bold", ha="left")
    ax2.text(0.55, len(m) - 0.35, "Over 5 days", fontsize=9, color=MUTED, fontweight="bold", ha="left")
    for yi, (_, r) in zip(y, m.iterrows()):
        ax2.text(0.0, yi, f"{r['sales_share']:.0%}", va="center", fontsize=10.5, color=INK)
        ax2.text(0.55, yi, f"{r['delay_rate']:.0%}", va="center", fontsize=10.5, color=INK)
    ax2.set_xlim(0, 1)
    std = m[m["ship_mode"] == "Standard Class"].iloc[0]
    header(fig, "Ship mode, not route, sets how long an order takes",
           f"Standard Class carries {std['sales_share']:.0%} of sales and {std['delay_rate']:.0%} of its shipments take more than 5 days.")
    footer(fig)
    fig.savefig(out / "fig3_ship_mode_lead_time.png", dpi=200)
    plt.close(fig)


def fig_heatmap(tables: Path, out: Path) -> None:
    g = pd.read_csv(tables / "mode_by_region.csv")
    order = ["Same Day", "First Class", "Second Class", "Standard Class"]
    piv = g.pivot(index="ship_mode", columns="region", values="avg_lead_days").loc[order]
    cnt = g.pivot(index="ship_mode", columns="region", values="shipments").loc[order]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.77, bottom=0.14)
    ax.imshow(piv.values, cmap=RAMP, vmin=0, vmax=piv.values.max() * 1.05, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            dark = v > piv.values.max() * 0.55
            ax.text(j, i - 0.08, f"{v:.2f}", ha="center", va="center", fontsize=12, fontweight="bold", color="white" if dark else INK)
            ax.text(j, i + 0.28, f"n={int(cnt.values[i, j]):,}", ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, fontsize=10.5)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=10.5)
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    header(fig, "Within each ship mode, regions look almost identical",
           "Average lead time in days (darker = longer). Read across a row: the differences are small.")
    footer(fig)
    fig.savefig(out / "fig4_mode_by_region.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", default=str(ROOT / "reports/tables"))
    parser.add_argument("--figures", default=str(ROOT / "reports/figures"))
    args = parser.parse_args()
    tables, out = Path(args.tables), Path(args.figures)
    out.mkdir(parents=True, exist_ok=True)
    for fn in (fig_top_bottom, fig_forest, fig_modes, fig_heatmap):
        fn(tables, out)
    print("Saved figures in", out)
    for f in sorted(out.glob("*.png")):
        print(" ", f.name)


if __name__ == "__main__":
    main()