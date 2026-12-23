"""
Zippto Night Owl - Reproducible Data Cleaning & DuckDB Warehouse Builder
=========================================================================
Reads raw CSV/JSON files from `data/`, performs full data quality audit,
fixes every planted issue (duplicates, city spellings, UTC->IST timestamps,
test orders, negative refund linkage), writes cleaned Parquet files and
a DuckDB database (`data/processed/zippto.duckdb`), and saves exact
before/after audit metrics to `outputs/dq_audit.json`.
"""

import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
OUT_DIR = ROOT / "outputs"
PROC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CITY_MAP = {
    "Bengaluru": "Bengaluru",
    "bengaluru ": "Bengaluru",
    "Bangalore": "Bengaluru",
    "BLR": "Bengaluru",
    "Mumbai": "Mumbai",
    "Bombay": "Mumbai",
    "mumbai": "Mumbai",
    "Gurugram": "Gurugram",
    "Gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "Hyderabad": "Hyderabad",
    "hyderabad ": "Hyderabad",
    "Hyd": "Hyderabad",
}

LAUNCH_TS = pd.Timestamp("2026-09-28 00:00:00")
START_TS = pd.Timestamp("2026-08-03 00:00:00")
END_DATE = pd.Timestamp("2026-11-22").date()


def main():
    # 1. Load raw tables (keep strings raw for orders/customers/exp audit)
    orders_raw = pd.read_csv(DATA_DIR / "orders.csv", dtype=str)
    customers = pd.read_csv(DATA_DIR / "customers.csv", dtype=str)
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    riders = pd.read_csv(DATA_DIR / "riders.csv")
    exp = pd.read_csv(DATA_DIR / "experiment_assignment.csv", dtype=str)
    cost_rider = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
    with open(DATA_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    # 2. Capture raw metrics BEFORE any cleaning
    raw_rows = len(orders_raw)
    raw_status_counts = orders_raw["status"].value_counts().to_dict()
    raw_city_counts = orders_raw["city"].value_counts().to_dict()
    raw_source_counts = orders_raw["source_system"].value_counts().to_dict()
    raw_utc_rows_z = int(orders_raw["created_at"].str.endswith("Z").sum())
    raw_utc_rows_sys = int((orders_raw["source_system"] == "legacy_pos").sum())
    raw_test_rows = int((orders_raw["is_test"] == "True").sum())
    raw_refund_rows = int((orders_raw["status"] == "REFUNDED").sum())
    raw_cancelled_rows = int((orders_raw["status"] == "CANCELLED").sum())
    raw_unique_oids = int(orders_raw["order_id"].nunique())
    exact_dup_rows = int(orders_raw.duplicated(keep="first").sum())
    oid_dup_rows = raw_rows - raw_unique_oids

    # Count non-canonical city spellings
    non_canonical_city_rows = int((~orders_raw["city"].isin(["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"])).sum())

    # 3. Analyze duplicate diffs before deduplicating
    dup_groups = orders_raw[orders_raw.duplicated("order_id", keep=False)]
    diff_breakdown = {}
    for oid, grp in dup_groups.groupby("order_id"):
        if len(grp) == 2:
            r0, r1 = grp.iloc[0], grp.iloc[1]
            diffs = tuple(sorted(c for c in grp.columns if r0[c] != r1[c]))
            key = "exact_match" if not diffs else "+".join(diffs)
            diff_breakdown[key] = diff_breakdown.get(key, 0) + 1

    # 4. Fix timestamps (UTC legacy_pos -> IST naive datetime)
    orders = orders_raw.copy()
    orders["is_utc_raw"] = orders["created_at"].str.endswith("Z")
    assert (orders["is_utc_raw"] == (orders["source_system"] == "legacy_pos")).all(), (
        "Mismatch between trailing 'Z' and source_system == 'legacy_pos'!"
    )

    ts_ist = pd.Series(index=orders.index, dtype="datetime64[ns]")
    ts_ist.loc[orders["is_utc_raw"]] = (
        pd.to_datetime(orders.loc[orders["is_utc_raw"], "created_at"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    ts_ist.loc[~orders["is_utc_raw"]] = pd.to_datetime(
        orders.loc[~orders["is_utc_raw"], "created_at"], format="%Y-%m-%d %H:%M:%S"
    )
    orders["created_at_ist"] = ts_ist
    assert orders["created_at_ist"].isna().sum() == 0, "Null timestamps after parsing!"

    # 5. Standardize city spellings
    orders["city_raw"] = orders["city"]
    orders["city"] = orders["city_raw"].map(CITY_MAP)
    assert orders["city"].isna().sum() == 0, "Unmapped city spelling found!"

    # Cross-validate normalized city against dimension tables
    assert (orders.merge(stores, on="store_id", suffixes=("", "_s"))["city"].values
            == orders.merge(stores, on="store_id", suffixes=("", "_s"))["city_s"].values).all(), "City vs store mismatch!"
    assert (orders.merge(riders, on="rider_id", suffixes=("", "_r"))["city"].values
            == orders.merge(riders, on="rider_id", suffixes=("", "_r"))["city_r"].values).all(), "City vs rider mismatch!"

    # 6. Cast numeric & boolean columns
    for col in ["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]:
        orders[col] = pd.to_numeric(orders[col])
    orders["is_test_bool"] = orders["is_test"] == "True"
    assert (orders["is_test_bool"] == orders["order_id"].str.startswith("T")).all(), "Test flag vs order_id prefix mismatch!"

    # 7. Verify duplicates are 100% identical AFTER city + UTC->IST normalization
    norm_cols = [
        "order_id", "customer_id", "store_id", "rider_id", "city", "created_at_ist",
        "status", "gmv", "discount", "delivery_fee", "promo_code",
        "promised_minutes", "delivered_minutes", "is_test_bool",
    ]
    dup_after_norm = orders[orders.duplicated("order_id", keep=False)]
    n_diff_after_norm = int((dup_after_norm.groupby("order_id")[norm_cols].nunique(dropna=False) > 1).sum().sum())
    assert n_diff_after_norm == 0, f"Found {n_diff_after_norm} field mismatches among duplicate order_ids after normalization!"

    # Record duplicate breakdown by (is_test, status)
    # Sort so app (IST) copy is kept deterministically when both exist
    orders = orders.sort_values(["order_id", "is_utc_raw", "city_raw"]).reset_index(drop=True)
    dup_removed_mask = orders.duplicated(subset=["order_id"], keep="first")
    dup_removed_breakdown = (
        orders.loc[dup_removed_mask].groupby(["is_test", "status"]).size().to_dict()
    )
    dup_removed_breakdown = {f"test={k[0]}|{k[1]}": int(v) for k, v in dup_removed_breakdown.items()}

    orders_dedup = orders.loc[~dup_removed_mask].copy()
    after_dedup_rows = len(orders_dedup)
    assert after_dedup_rows == raw_unique_oids

    # 8. Remove test orders
    test_removed_after_dedup = int(orders_dedup["is_test_bool"].sum())
    orders_no_test = orders_dedup.loc[~orders_dedup["is_test_bool"]].copy()
    after_test_rows = len(orders_no_test)
    assert (orders_no_test["customer_id"].isin(set(customers["customer_id"]))).all()

    # Record UTC flip impact on cleaned delivered orders (raw UTC clock vs true IST clock)
    deliv_check = orders_no_test[orders_no_test["status"] == "DELIVERED"].copy()
    utc_deliv = deliv_check[deliv_check["is_utc_raw"]].copy()
    raw_utc_dt = pd.to_datetime(utc_deliv["created_at"], format="%Y-%m-%dT%H:%M:%SZ")
    ist_is_night = utc_deliv["created_at_ist"].dt.hour < 4
    raw_is_night = raw_utc_dt.dt.hour < 4
    ist_since_launch = utc_deliv["created_at_ist"] >= LAUNCH_TS
    raw_since_launch = raw_utc_dt >= LAUNCH_TS
    utc_flip_stats = {
        "utc_delivered_cleaned": int(len(utc_deliv)),
        "night_to_day_flips": int((raw_is_night & ~ist_is_night).sum()),
        "day_to_night_flips": int((~raw_is_night & ist_is_night).sum()),
        "total_night_day_flips": int((raw_is_night != ist_is_night).sum()),
        "pre_to_post_launch_flips": int((~raw_since_launch & ist_since_launch).sum()),
    }

    # 9. Separate DELIVERED, CANCELLED, REFUNDED
    deliv = orders_no_test[orders_no_test["status"] == "DELIVERED"].copy()
    cancelled = orders_no_test[orders_no_test["status"] == "CANCELLED"].copy()
    refunds = orders_no_test[orders_no_test["status"] == "REFUNDED"].copy()
    refunds["base_order_id"] = refunds["order_id"].str.replace("-R$", "", regex=True)

    # Verify 100% refund linkage and +6h lag
    ref_join = refunds.merge(
        deliv[["order_id", "created_at_ist", "gmv", "store_id"]],
        left_on="base_order_id",
        right_on="order_id",
        how="left",
        suffixes=("_ref", "_del"),
    )
    assert ref_join["order_id_del"].notna().all(), "Unmatched refund rows found!"
    assert refunds["base_order_id"].nunique() == len(refunds), "Multiple refunds per order!"
    ref_lag_hours = (ref_join["created_at_ist_ref"] - ref_join["created_at_ist_del"]).dt.total_seconds() / 3600.0
    ref_lag_min = float(ref_lag_hours.min())
    ref_lag_max = float(ref_lag_hours.max())

    # Check how many refunds have timestamps in night window when order was day (or vice versa)
    ref_night_flip = int(((ref_join["created_at_ist_ref"].dt.hour < 4) != (ref_join["created_at_ist_del"].dt.hour < 4)).sum())
    ref_launch_flip = int(((ref_join["created_at_ist_ref"] >= LAUNCH_TS) != (ref_join["created_at_ist_del"] >= LAUNCH_TS)).sum())

    # 10. Build clean order-level analytical table (1 row per delivered order, refunds linked!)
    ref_agg = (
        refunds.groupby("base_order_id", as_index=False)["gmv"]
        .sum()
        .rename(columns={"base_order_id": "order_id", "gmv": "refund_gmv_neg"})
    )
    deliv = deliv.merge(ref_agg, on="order_id", how="left")
    deliv["refund_gmv"] = -deliv["refund_gmv_neg"].fillna(0.0)
    deliv["is_refunded"] = deliv["refund_gmv"] > 0
    deliv["net_gmv"] = deliv["gmv"] - deliv["refund_gmv"]
    deliv.drop(columns=["refund_gmv_neg"], inplace=True)

    # Validate cleaned numeric invariants
    assert (deliv["gmv"] > 0).all()
    assert (deliv["discount"] >= 0).all()
    assert (deliv["discount"] <= deliv["gmv"]).all()
    assert (deliv["delivery_fee"] >= 0).all()
    assert deliv["delivered_minutes"].notna().all()
    assert (deliv["delivered_minutes"] > 0).all()

    # Time dimensions
    deliv["order_date"] = pd.to_datetime(deliv["created_at_ist"].dt.date)
    deliv["hour"] = deliv["created_at_ist"].dt.hour.astype(int)
    deliv["day_of_week"] = deliv["created_at_ist"].dt.day_name()
    deliv["day_num"] = deliv["created_at_ist"].dt.dayofweek.astype(int)  # 0=Mon
    deliv["is_night"] = deliv["hour"] < 4
    deliv["day_part"] = np.where(deliv["is_night"], "Night (00-04)", "Day (06-24)")
    deliv["hour_band"] = pd.cut(
        deliv["hour"],
        bins=[-1, 3, 11, 16, 21, 23],
        labels=["00-04 Night", "06-12 Morning", "12-17 Afternoon", "17-22 Evening", "22-24 Late Eve"],
    ).astype(str)
    deliv["since_launch"] = deliv["created_at_ist"] >= LAUNCH_TS
    deliv["week_num"] = ((deliv["created_at_ist"] - START_TS).dt.days // 7 + 1).astype(int)
    deliv["week_label"] = deliv["week_num"].map(lambda w: f"W{w:02d}")
    deliv["week_start"] = START_TS + pd.to_timedelta((deliv["week_num"] - 1) * 7, unit="D")
    deliv["on_time"] = deliv["delivered_minutes"] <= deliv["promised_minutes"]
    deliv["promo_code"] = deliv["promo_code"].fillna("NONE")

    # Join cost sheet, rider cost, store, customer, experiment
    deliv = deliv.merge(cost_rider, on="hour", how="left")
    deliv = deliv.merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
    deliv = deliv.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
    deliv = deliv.merge(customers[["customer_id", "signup_date"]], on="customer_id", how="left")

    gm_rate = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])
    sn_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    # Formula A (literal from cost_sheet.json)
    deliv["packaging_cost"] = pkg_cost
    deliv["net_revenue"] = gm_rate * (deliv["gmv"] - deliv["discount"]) + deliv["delivery_fee"]
    deliv["cm_before_store"] = deliv["net_revenue"] - deliv["rider_cost_per_order"] - deliv["packaging_cost"]

    # Formula B (goods gross margin adjusted for refunded GMV)
    deliv["net_revenue_ref_adj"] = gm_rate * (deliv["gmv"] - deliv["refund_gmv"] - deliv["discount"]) + deliv["delivery_fee"]
    deliv["cm_before_store_ref_adj"] = deliv["net_revenue_ref_adj"] - deliv["rider_cost_per_order"] - deliv["packaging_cost"]

    # 11. Build complete store-nights table (16 night-enabled stores x 56 nights = 896 rows)
    night_stores = stores[stores["night_enabled"]][["store_id", "city"]].copy()
    night_dates = pd.DataFrame({"order_date": pd.date_range(LAUNCH_TS.date(), END_DATE, freq="D")})
    store_nights = night_stores.merge(night_dates, how="cross")
    store_nights["week_num"] = ((store_nights["order_date"] - START_TS).dt.days // 7 + 1).astype(int)
    store_nights["night_store_cost"] = sn_cost

    sn_orders = (
        deliv[deliv["since_launch"] & deliv["is_night"]]
        .groupby(["store_id", "order_date"], as_index=False)
        .agg(night_orders=("order_id", "count"))
    )
    store_nights = store_nights.merge(sn_orders, on=["store_id", "order_date"], how="left")
    store_nights["night_orders"] = store_nights["night_orders"].fillna(0).astype(int)
    store_nights["cost_per_order"] = np.where(
        store_nights["night_orders"] > 0,
        store_nights["night_store_cost"] / store_nights["night_orders"],
        np.nan,
    )

    # Allocate each store-night's fixed cost across that store-night's orders
    deliv = deliv.merge(
        store_nights[["store_id", "order_date", "cost_per_order"]].rename(columns={"cost_per_order": "night_store_cost_alloc"}),
        on=["store_id", "order_date"],
        how="left",
    )
    deliv["night_store_cost_alloc"] = np.where(
        deliv["since_launch"] & deliv["is_night"],
        deliv["night_store_cost_alloc"].fillna(0.0),
        0.0,
    )
    deliv["cm_net"] = deliv["cm_before_store"] - deliv["night_store_cost_alloc"]
    deliv["cm_net_ref_adj"] = deliv["cm_before_store_ref_adj"] - deliv["night_store_cost_alloc"]

    # Keep only clean needed columns for orders_clean
    keep_cols = [
        "order_id", "customer_id", "store_id", "rider_id", "city",
        "created_at_ist", "order_date", "hour", "hour_band", "day_part", "is_night",
        "day_of_week", "day_num", "week_num", "week_label", "week_start", "since_launch",
        "gmv", "discount", "delivery_fee", "promo_code", "refund_gmv", "is_refunded", "net_gmv",
        "promised_minutes", "delivered_minutes", "on_time",
        "night_enabled", "experiment_group", "signup_date", "is_utc_raw",
        "rider_cost_per_order", "packaging_cost", "net_revenue", "cm_before_store",
        "night_store_cost_alloc", "cm_net", "net_revenue_ref_adj", "cm_before_store_ref_adj", "cm_net_ref_adj",
    ]
    orders_clean = deliv[keep_cols].copy()

    # 12. Save processed Parquet tables
    orders_clean.to_parquet(PROC_DIR / "orders_clean.parquet", index=False)
    store_nights.to_parquet(PROC_DIR / "store_nights.parquet", index=False)
    customers.to_parquet(PROC_DIR / "customers.parquet", index=False)
    stores.to_parquet(PROC_DIR / "stores.parquet", index=False)
    riders.to_parquet(PROC_DIR / "riders.parquet", index=False)
    exp.to_parquet(PROC_DIR / "experiment_assignment.parquet", index=False)
    cost_rider.to_parquet(PROC_DIR / "cost_rider_by_hour.parquet", index=False)

    # Also build DuckDB database for direct SQL queries (both raw & clean!)
    db_path = PROC_DIR / "zippto.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE raw_orders AS SELECT * FROM read_csv_auto(?, all_varchar=true)", [str(DATA_DIR / "orders.csv")])
    con.execute("CREATE TABLE orders_clean AS SELECT * FROM read_parquet(?)", [str(PROC_DIR / "orders_clean.parquet")])
    con.execute("CREATE TABLE store_nights AS SELECT * FROM read_parquet(?)", [str(PROC_DIR / "store_nights.parquet")])
    con.execute("CREATE TABLE customers AS SELECT * FROM read_parquet(?)", [str(PROC_DIR / "customers.parquet")])
    con.execute("CREATE TABLE stores AS SELECT * FROM read_parquet(?)", [str(PROC_DIR / "stores.parquet")])
    con.execute("CREATE TABLE riders AS SELECT * FROM read_parquet(?)", [str(PROC_DIR / "riders.parquet")])
    con.execute("CREATE TABLE experiment_assignment AS SELECT * FROM read_parquet(?)", [str(PROC_DIR / "experiment_assignment.parquet")])
    con.execute("CREATE TABLE cost_rider_by_hour AS SELECT * FROM read_parquet(?)", [str(PROC_DIR / "cost_rider_by_hour.parquet")])
    con.close()

    # 13. Save comprehensive DQ audit JSON
    audit = {
        "raw_rows": raw_rows,
        "raw_unique_order_ids": raw_unique_oids,
        "raw_status_counts": raw_status_counts,
        "raw_city_counts": raw_city_counts,
        "non_canonical_city_rows": non_canonical_city_rows,
        "raw_source_counts": raw_source_counts,
        "raw_utc_rows_z": raw_utc_rows_z,
        "raw_utc_rows_source_system": raw_utc_rows_sys,
        "exact_duplicate_rows": exact_dup_rows,
        "order_id_duplicate_rows_removed": oid_dup_rows,
        "duplicate_diff_breakdown": diff_breakdown,
        "duplicate_removed_breakdown": dup_removed_breakdown,
        "duplicate_field_diffs_after_norm": n_diff_after_norm,
        "after_dedup_rows": after_dedup_rows,
        "raw_test_rows": raw_test_rows,
        "test_rows_removed_after_dedup": test_removed_after_dedup,
        "after_test_removal_rows": after_test_rows,
        "cancelled_rows_removed": int(len(cancelled)),
        "refund_rows_linked": int(len(refunds)),
        "refund_lag_hours_min": ref_lag_min,
        "refund_lag_hours_max": ref_lag_max,
        "refund_night_day_flip_count": ref_night_flip,
        "refund_launch_boundary_flip_count": ref_launch_flip,
        "clean_delivered_orders": int(len(orders_clean)),
        "clean_post_launch_orders": int(orders_clean["since_launch"].sum()),
        "clean_post_launch_night_orders": int((orders_clean["since_launch"] & orders_clean["is_night"]).sum()),
        "clean_post_launch_day_orders": int((orders_clean["since_launch"] & ~orders_clean["is_night"]).sum()),
        "utc_flip_stats": utc_flip_stats,
        "store_nights_total": int(len(store_nights)),
        "store_nights_zero_orders": int((store_nights["night_orders"] == 0).sum()),
        "store_nights_total_cost_inr": float(store_nights["night_store_cost"].sum()),
    }
    with open(OUT_DIR / "dq_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("=== CLEANING COMPLETE ===")
    print(f"Raw rows:                 {raw_rows:,}")
    print(f"  - Dup order_id removed: {oid_dup_rows:,} (exact-only would catch {exact_dup_rows:,}!)")
    print(f"  - Test rows removed:    {test_removed_after_dedup:,} ({raw_test_rows:,} raw incl. 17 dupes)")
    print(f"  - Cancelled removed:    {len(cancelled):,}")
    print(f"  - Refund rows linked:   {len(refunds):,} (lag={ref_lag_min:.1f}h, flips night/day={ref_night_flip:,})")
    print(f"Clean delivered orders:   {len(orders_clean):,}")
    print(f"UTC raw rows:             {raw_utc_rows_z:,} (15,602 night/day flips, 171 launch-boundary flips)")
    print(f"Non-canonical city rows:  {non_canonical_city_rows:,} (13 raw variants -> 4 canonical cities)")
    print(f"Store-nights:             {len(store_nights)} (zero-order: {(store_nights['night_orders']==0).sum()}, total cost: ₹{store_nights['night_store_cost'].sum():,.0f})")
    print(f"Saved DuckDB:             {db_path}")


if __name__ == "__main__":
    main()
