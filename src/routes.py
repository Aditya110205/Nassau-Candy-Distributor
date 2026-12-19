
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Factory coordinates, from the project brief (latitude, longitude).
FACTORIES = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}

# Product to factory, from the project brief. Names match the cleaned product names.
PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar - Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory",
}


def load_clean(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"postal_code": str}, parse_dates=["order_date", "ship_date"])
    return df


def add_factory(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["factory"] = df["product_name"].map(PRODUCT_FACTORY)
    unmapped = df.loc[df["factory"].isna(), "product_name"].unique()
    if len(unmapped):
        raise ValueError(f"Products without a factory: {list(unmapped)}")
    df["factory_lat"] = df["factory"].map(lambda f: FACTORIES[f][0])
    df["factory_lon"] = df["factory"].map(lambda f: FACTORIES[f][1])
    return df


def add_adjusted_lead_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Add the INFERRED lead_time_adj_days column. Returns the data and the offsets used."""
    df = df.copy()
    df["source_year"] = df["order_id"].str.extract(r"^[A-Z]{2}-(\d{4})-")[0].astype("Int64")
    offsets = (df[df["ship_mode"] == "Same Day"].groupby("source_year")["lead_time_days"].min())
    missing = sorted(set(df["source_year"].dropna().unique()) - set(offsets.index))
    if missing:
        raise ValueError(f"No Same Day orders to estimate the offset for source years {missing}")
    df["lead_time_offset"] = df["source_year"].map(offsets)
    df["lead_time_adj_days"] = df["lead_time_days"] - df["lead_time_offset"]
    return df, offsets


def add_delay_flags(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    df = df.copy()
    df["delayed"] = df["lead_time_adj_days"] > threshold
    # "Late for its mode": above the 75th percentile of its own ship mode.
    p75 = df.groupby("ship_mode")["lead_time_adj_days"].transform(lambda s: s.quantile(0.75))
    df["late_for_mode"] = df["lead_time_adj_days"] > p75
    mode_mean = df.groupby("ship_mode")["lead_time_adj_days"].transform("mean")
    df["excess_vs_mode_days"] = df["lead_time_adj_days"] - mode_mean
    return df


def summarise(df: pd.DataFrame, keys: list[str], min_shipments: int) -> pd.DataFrame:
    """One row per route. Shipments are counted as unique Order IDs."""
    out = df.groupby(keys, observed=True).agg(
        shipments=("order_id", "nunique"),
        order_lines=("row_id", "count"),
        units=("units", "sum"),
        sales=("sales", "sum"),
        gross_profit=("gross_profit", "sum"),
        avg_lead_days=("lead_time_adj_days", "mean"),
        median_lead_days=("lead_time_adj_days", "median"),
        lead_std_days=("lead_time_adj_days", "std"),
        delay_rate=("delayed", "mean"),
        late_for_mode_rate=("late_for_mode", "mean"),
        excess_vs_mode_days=("excess_vs_mode_days", "mean"),
        raw_avg_lead_days=("lead_time_days", "mean"),
    ).reset_index()
    # Half-width of an approximate 95% confidence interval for the average lead time.
    # Routes whose averages differ by less than this should not be called different.
    out["avg_lead_ci95_days"] = 1.96 * out["lead_std_days"] / np.sqrt(out["order_lines"])
    out["gross_margin"] = out["gross_profit"] / out["sales"]
    out["sales_share"] = out["sales"] / out["sales"].sum()
    out["ranked"] = out["shipments"] >= min_shipments

    # Route Efficiency Score: 0 (slowest ranked route) to 100 (fastest ranked route).
    ranked = out.loc[out["ranked"], "avg_lead_days"]
    lo, hi = ranked.min(), ranked.max()
    out["efficiency_score"] = np.where(
        out["ranked"], 100 * (hi - out["avg_lead_days"]) / (hi - lo) if hi > lo else 100.0, np.nan)
    out["rank"] = out["avg_lead_days"].where(out["ranked"]).rank(method="min")
    return out.sort_values(["ranked", "avg_lead_days"], ascending=[False, True]).reset_index(drop=True)


def build_tables(df: pd.DataFrame, min_shipments: int) -> dict[str, pd.DataFrame]:
    us = df[~df["is_canada"]]  # the brief and the map are US-focused
    tables = {
        "route_state": summarise(us, ["factory", "state", "state_code", "region"], min_shipments),
        "route_region": summarise(us, ["factory", "region"], min_shipments),
        "route_state_by_mode": summarise(us, ["factory", "state", "state_code", "region", "ship_mode"], min_shipments),
        "state_summary": summarise(us, ["state", "state_code", "region"], min_shipments),
        "region_summary": summarise(us, ["region"], min_shipments),
        "ship_mode_summary": summarise(us, ["ship_mode"], min_shipments),
        "factory_summary": summarise(us, ["factory"], min_shipments),
    }
    return tables


def prepare(path: str | Path, threshold: float) -> tuple[pd.DataFrame, pd.Series]:
    df = add_factory(load_clean(path))
    df, offsets = add_adjusted_lead_time(df)
    return add_delay_flags(df, threshold), offsets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data/clean/orders_clean.csv"))
    parser.add_argument("--tables", default=str(ROOT / "reports/tables"))
    parser.add_argument("--min-shipments", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=5)
    args = parser.parse_args()

    df, offsets = prepare(args.input, args.threshold)
    out_dir = Path(args.tables)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_dir = Path(args.input).parent
    df.to_csv(clean_dir / "orders_enriched.csv", index=False)

    tables = build_tables(df, args.min_shipments)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)

    print("Offsets estimated per source year (days):", offsets.to_dict())
    print("\nAdjusted lead time by ship mode (days):")
    print(df.groupby("ship_mode")["lead_time_adj_days"].agg(["count", "mean", "min", "max"]).round(2).to_string())

    rs = tables["route_state"]
    print(f"\nFactory-to-state routes (US): {len(rs)}; ranked (>= {args.min_shipments} shipments): {int(rs['ranked'].sum())}")
    cols = ["factory", "state", "shipments", "avg_lead_days", "avg_lead_ci95_days", "delay_rate", "efficiency_score"]
    ranked = rs[rs["ranked"]]
    print("\nTop 10 most efficient routes:")
    print(ranked.head(10)[cols].round(2).to_string(index=False))
    print("\nBottom 10 least efficient routes:")
    print(ranked.tail(10).iloc[::-1][cols].round(2).to_string(index=False))
    print(f"\nTables saved in {out_dir}")


if __name__ == "__main__":
    main()