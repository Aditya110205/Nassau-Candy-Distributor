
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# A shipping lead time above this is flagged as suspect (not removed).
SUSPECT_LEAD_TIME_DAYS = 365

US_STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}
CA_PROVINCES = {
    "Alberta": "AB", "British Columbia": "BC", "Manitoba": "MB",
    "New Brunswick": "NB", "Newfoundland and Labrador": "NL",
    "Nova Scotia": "NS", "Ontario": "ON", "Prince Edward Island": "PE",
    "Quebec": "QC", "Saskatchewan": "SK",
}
STATE_CODES = {**US_STATES, **CA_PROVINCES}
STATE_LOOKUP = {name.lower(): name for name in STATE_CODES}

COUNTRY_LOOKUP = {
    "united states": "United States", "united states of america": "United States",
    "usa": "United States", "us": "United States", "canada": "Canada",
}

RENAME = {
    "Row ID": "row_id", "Order ID": "order_id", "Order Date": "order_date",
    "Ship Date": "ship_date", "Ship Mode": "ship_mode", "Customer ID": "customer_id",
    "Country/Region": "country", "City": "city", "State/Province": "state",
    "Postal Code": "postal_code", "Division": "division", "Region": "region",
    "Product ID": "product_id", "Product Name": "product_name", "Sales": "sales",
    "Units": "units", "Gross Profit": "gross_profit", "Cost": "cost",
}


def clean_text(series: pd.Series) -> pd.Series:
    """Trim and collapse repeated spaces."""
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data/raw/Nassau Candy Distributor.csv"))
    parser.add_argument("--out", default=str(ROOT / "data/clean"))
    parser.add_argument("--report", default=str(ROOT / "reports/data_quality_log.md"))
    args = parser.parse_args()

    out_dir, report_path = Path(args.out), Path(args.report)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Read everything as text first so nothing is silently converted
    # (for example postal codes losing their leading zero).
    raw = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    raw.columns = [c.strip() for c in raw.columns]
    missing_cols = set(RENAME) - set(raw.columns)
    if missing_cols:
        raise SystemExit(f"Missing expected columns: {sorted(missing_cols)}")
    df = raw[list(RENAME)].rename(columns=RENAME).copy()

    log: list[tuple[str, str, str]] = []  # (area, check, result)
    log.append(("Load", "Rows read", f"{len(df):,}"))
    log.append(("Load", "Unique orders", f"{df['order_id'].nunique():,}"))

    # ---- text fields ----------------------------------------------------
    for col in df.columns:
        df[col] = clean_text(df[col])
    df = df.replace({"": pd.NA})

    # ---- missing values per column -------------------------------------
    missing = df.isna().sum()
    missing = missing[missing > 0]
    log.append(("Missing", "Columns with missing values",
                ", ".join(f"{c} ({n})" for c, n in missing.items()) or "none"))

    # ---- dates ----------------------------------------------------------
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y", errors="coerce")
    df["ship_date"] = pd.to_datetime(df["ship_date"], format="%d-%m-%Y", errors="coerce")
    bad_order = df["order_date"].isna()
    bad_ship = df["ship_date"].isna()
    log.append(("Dates", "Order dates invalid or missing", f"{bad_order.sum():,}"))
    log.append(("Dates", "Ship dates invalid or missing (missing shipment records)", f"{bad_ship.sum():,}"))

    df["lead_time_days"] = (df["ship_date"] - df["order_date"]).dt.days
    negative = df["lead_time_days"] < 0
    log.append(("Dates", "Negative lead times", f"{negative.sum():,}"))

    removed_parts = []
    for mask, reason in [(bad_order, "invalid or missing order date"),
                         (bad_ship, "invalid or missing ship date"),
                         (negative, "negative lead time")]:
        part = df[mask].copy()
        part["removal_reason"] = reason
        removed_parts.append(part)
    drop_mask = bad_order | bad_ship | negative
    removed = pd.concat(removed_parts).drop_duplicates(subset="row_id") if drop_mask.any() else df.iloc[0:0].assign(removal_reason=pd.Series(dtype="string"))
    df = df[~drop_mask].copy()
    log.append(("Dates", "Rows removed for date problems", f"{int(drop_mask.sum()):,}"))

    # ---- lead-time reality check (flag only) ---------------------------
    df["lead_time_suspect"] = df["lead_time_days"] > SUSPECT_LEAD_TIME_DAYS
    lt = df["lead_time_days"]
    log.append(("Dates", "Order date range", f"{df['order_date'].min():%d %b %Y} to {df['order_date'].max():%d %b %Y}"))
    log.append(("Dates", "Ship date range", f"{df['ship_date'].min():%d %b %Y} to {df['ship_date'].max():%d %b %Y}"))
    log.append(("Dates", "Lead time min / median / mean / max (days)",
                f"{lt.min():.0f} / {lt.median():.0f} / {lt.mean():.0f} / {lt.max():.0f}"))
    log.append(("Dates", f"Rows with lead time over {SUSPECT_LEAD_TIME_DAYS} days (flagged, kept)",
                f"{int(df['lead_time_suspect'].sum()):,} of {len(df):,}"))

    # ---- geography ------------------------------------------------------
    df["country"] = df["country"].str.lower().map(COUNTRY_LOOKUP).fillna(df["country"])
    df["state"] = df["state"].str.lower().map(STATE_LOOKUP).fillna(df["state"])
    df["state_code"] = df["state"].map(STATE_CODES)
    unknown_state = df["state_code"].isna()
    log.append(("Geography", "Rows with unrecognised state/province", f"{int(unknown_state.sum()):,}"))

    df["city"] = df["city"].str.title()

    us = df["country"] == "United States"
    digits = df["postal_code"].str.replace(r"\D", "", regex=True)
    short_us = us & (digits.str.len() < 5) & digits.notna() & (digits != "")
    df.loc[us, "postal_code"] = digits[us].str.zfill(5)
    df.loc[~us, "postal_code"] = df.loc[~us, "postal_code"].str.upper()
    log.append(("Geography", "US postal codes restored to 5 digits (leading zero lost)", f"{int(short_us.sum()):,}"))

    df["is_canada"] = df["country"] == "Canada"
    log.append(("Geography", "Rows with country = Canada (flagged, kept)", f"{int(df['is_canada'].sum()):,}"))
    log.append(("Geography", "Distinct states/provinces", f"{df['state'].nunique()}"))

    regions_per_state = df.groupby("state")["region"].nunique()
    inconsistent = regions_per_state[regions_per_state > 1]
    log.append(("Geography", "States mapped to more than one Region",
                ", ".join(inconsistent.index) if len(inconsistent) else "none"))

    # ---- products -------------------------------------------------------
    before = df["product_name"].copy()
    # "Wonka Bar -Scrumdiddlyumptious" -> "Wonka Bar - Scrumdiddlyumptious"
    df["product_name"] = df["product_name"].str.replace(r"\s*-\s*", " - ", regex=True)
    log.append(("Products", "Product names with spacing fixed", f"{int((before != df['product_name']).sum()):,}"))
    log.append(("Products", "Distinct products", f"{df['product_name'].nunique()}"))
    log.append(("Products", "Product IDs with more than one name",
                f"{int((df.groupby('product_id')['product_name'].nunique() > 1).sum())}"))

    # ---- numbers --------------------------------------------------------
    for col in ["sales", "units", "gross_profit", "cost"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["row_id"] = pd.to_numeric(df["row_id"], errors="coerce").astype("Int64")
    df["customer_id"] = df["customer_id"].astype("string")

    non_numeric = df[["sales", "units", "gross_profit", "cost"]].isna().any(axis=1)
    log.append(("Numbers", "Rows with non-numeric Sales/Units/Profit/Cost (flagged, kept)", f"{int(non_numeric.sum()):,}"))
    df["profit_mismatch"] = ((df["sales"] - df["cost"] - df["gross_profit"]).abs() > 0.011)
    log.append(("Numbers", "Rows where Sales - Cost differs from Gross Profit", f"{int(df['profit_mismatch'].sum()):,}"))
    log.append(("Numbers", "Rows with Sales <= 0", f"{int((df['sales'] <= 0).sum()):,}"))
    log.append(("Numbers", "Rows with Units <= 0", f"{int((df['units'] <= 0).sum()):,}"))

    # ---- duplicates -----------------------------------------------------
    log.append(("Duplicates", "Row ID not unique", f"{int(df['row_id'].duplicated().sum()):,}"))
    content_cols = [c for c in df.columns if c not in {"row_id", "lead_time_days", "lead_time_suspect",
                                                         "state_code", "is_canada", "profit_mismatch"}]
    df["possible_duplicate"] = df.duplicated(subset=content_cols, keep="first")
    log.append(("Duplicates", "Rows identical to an earlier row apart from Row ID (flagged, kept)",
                f"{int(df['possible_duplicate'].sum()):,}"))
    log.append(("Duplicates", "Extra rows sharing the same Order ID and Product ID",
                f"{int(df.duplicated(subset=['order_id', 'product_id']).sum()):,}"))

    # ---- save -----------------------------------------------------------
    df = df.sort_values("row_id").reset_index(drop=True)
    df.to_csv(out_dir / "orders_clean.csv", index=False)
    removed.to_csv(out_dir / "removed_rows.csv", index=False)
    log.append(("Output", "Rows in clean file", f"{len(df):,}"))
    log.append(("Output", "Rows removed", f"{len(removed):,}"))

    lines = ["# Data quality log", "", "Generated by `src/clean.py`.", "",
             "| Area | Check | Result |", "|---|---|---|"]
    lines += [f"| {a} | {c} | {r} |" for a, c, r in log]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(f"[{a}] {c}: {r}" for a, c, r in log))
    print(f"\nSaved: {out_dir / 'orders_clean.csv'}")
    print(f"Saved: {out_dir / 'removed_rows.csv'}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()