from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from routes import prepare, summarise

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["shipments", "avg_lead_days", "median_lead_days", "delay_rate", "efficiency_score", "ranked", "rank"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data/clean/orders_clean.csv"))
    parser.add_argument("--tables", default=str(ROOT / "reports/tables"))
    parser.add_argument("--min-shipments", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=5)
    args = parser.parse_args()

    df, _ = prepare(args.input, args.threshold)
    us = df[~df["is_canada"]]
    tables = Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)

    us = us.assign(all_us="All US orders")
    parts = []
    for level, key in [("Overall", "all_us"), ("Ship mode", "ship_mode"), ("Region", "region"), ("Factory", "factory")]:
        t = summarise(us, [key], args.min_shipments)[[key] + KEEP + ["lead_std_days", "avg_lead_ci95_days"]]
        t.insert(0, "level", level)
        parts.append(t.rename(columns={key: "group"}))
    overall = pd.concat(parts, ignore_index=True)
    overall["group"] = overall["group"].astype(str)
    overall = overall.rename(columns={"shipments": "route_volume_orders", "avg_lead_days": "avg_lead_time_days",
                                      "delay_rate": "delay_frequency"})
    overall.to_csv(tables / "kpi_overall.csv", index=False)

    routes = summarise(us, ["factory", "state", "state_code", "region"], args.min_shipments)
    routes = routes[["factory", "state", "state_code", "region"] + KEEP + ["avg_lead_ci95_days"]]
    routes = routes.rename(columns={"shipments": "route_volume_orders", "avg_lead_days": "avg_lead_time_days",
                                    "delay_rate": "delay_frequency", "efficiency_score": "route_efficiency_score"})
    routes.to_csv(tables / "kpi_routes.csv", index=False)

    pd.set_option("display.width", 200)
    print(overall.round(3).to_string(index=False))
    r = routes[routes["ranked"]]
    print(f"\nRoutes: {len(routes)} factory-to-state routes, {len(r)} with 30+ shipments (ranked).")
    print(r.sort_values("route_efficiency_score", ascending=False).head(5)[["factory", "state", "route_volume_orders", "avg_lead_time_days", "delay_frequency", "route_efficiency_score"]].round(3).to_string(index=False))
    print(f"\nTables saved in {tables}")


if __name__ == "__main__":
    main()