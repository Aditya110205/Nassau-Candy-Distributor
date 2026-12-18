# Day 1: Data Cleaning, Validation and First Business Snapshot

**Project:** Factory-to-Customer Shipping Route Efficiency Analysis, Nassau Candy Distributor
**Date:** 18 Dec 2026
**Scope today:** Data Cleaning & Validation (first step of the brief), plus a first look at the business.

## 1. What was done

| Date | Task | Output | Status | Signature |
|---|---|---|---|---|
| 18 Dec 2026 | Loaded the raw dataset (10,194 rows, 18 columns) | `data/raw/` (not tracked in Git) | Done | |
| 18 Dec 2026 | Validated date formats | `reports/data_quality_log.md` | Done | |
| 18 Dec 2026 | Checked for negative lead times and missing shipment records | `data/clean/removed_rows.csv` (0 rows) | Done | |
| 18 Dec 2026 | Standardised geographic fields | `data/clean/orders_clean.csv` | Done | |
| 18 Dec 2026 | Checked numbers, duplicates and product names | Flags in the clean file | Done | |
| 18 Dec 2026 | Calculated the first business snapshot | Section 3 below | Done | |
| 18 Dec 2026 | Raised the lead-time issue with the data owner | Message to Unified Mentor | To send | |

## 2. Data quality findings

| Check | Result |
|---|---|
| Rows / unique orders | 10,194 / 8,549 |
| Missing values | None |
| Invalid dates, negative lead times | 0 |
| US postal codes with a lost leading zero | 449, restored to 5 digits |
| Product names with spacing fixed | 2,064 rows (Scrumdiddlyumptious) |
| Canadian rows | 200, flagged and kept (the brief focuses on the US) |
| Rows identical apart from Row ID | 313, flagged and kept (could be real repeated lines) |
| Sales - Cost = Gross Profit | Holds on every row |

**Open issue (important):** lead time (Ship Date minus Order Date) ranges from 904 to 1,642 days, with a mean of about 1,321. Order dates are Jan 2024 to Dec 2025, but ship dates run Jun 2026 to Jun 2030. This is not realistic shipping time, and ship mode shows almost no difference (Same Day about 1,333 days, Standard about 1,314). All rows are flagged `lead_time_suspect`. No values were changed. Waiting for guidance from the data owner. Until then, any lead-time result is relative only.

## 3. First business snapshot

Computed from `orders_clean.csv`. Factories are assigned from the product table in the brief. Currency is assumed to be USD, as the dataset doesn't state it. Gross profit is Sales - manufacturing cost, so it does not include shipping cost.

| Metric | Value |
|---|---|
| Total sales | $141,784 |
| Gross profit / gross margin | $93,443 / 65.9% |
| Units / orders / customers | 38,654 / 8,549 / 5,044 |
| Average order value | $16.58 |
| Sales by order year | 2024: $57,956, 2025: $83,827 (about +45%) |

**Where the business is concentrated**

| View | Finding |
|---|---|
| Division | Chocolate is 93% of sales |
| Factory | Lot's O' Nuts is 54% and Wicked Choccy's is 39%, so two factories make about 93% of sales |
| Region | Pacific 33%, Atlantic 29%, Interior 23%, Gulf 16% |
| State | California 20%, New York 11%, Texas 10%; top 5 states are 52% |
| Customers | The top 10% of customers account for about 32% of sales |
| Ship mode | Standard Class is 60% of sales, Same Day 5% |

**Things to look into next**

- Kazookles (The Other Factory) has a gross margin of only about 8%, against about 66% overall.
- Lickable Wallpaper and the Other division have lower margins (about 45% for Other).
- Margin is about 66% in every region and ship mode, so route and shipping decisions won't change product margin. The value will come from speed, reliability and volume.
- Almost all sales come from two factories, so how well those two routes perform matters most.

## 4. How to describe this work (resume and stakeholders)

Use only what is true at the time. Examples that are already supported by Day 1:

- "Audited a 10,194-row order dataset; found and documented a data-integrity issue in shipping dates before analysis, and flagged it to the data owner."
- "Cleaned and standardised geographic and product fields (449 postal codes restored, 59 states and provinces mapped) with a reproducible Python script and an automatic quality log."
- "Built a first business snapshot: 93% of sales from chocolate, two factories supplying about 93% of sales, and a low-margin product line (about 8%) flagged for review."

Add route-efficiency results after the analysis is complete. Don't claim revenue gains, since this project analyses data and has not changed any business outcome.

## 5. Next (Day 2)

1. Move the snapshot calculation into `src/metrics.py` so every figure is reproducible.
2. Assign factories and define routes (Factory → State, Factory → Region).
3. Build the route table: shipments, sales, profit, and lead time (relative, pending the data owner's reply).

Signed off by:Aditya_Chaudhari  Date:18/12/2026
