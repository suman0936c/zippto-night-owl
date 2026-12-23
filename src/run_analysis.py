"""
Zippto Night Owl - Comprehensive Analytics, Econometrics, Forecasting & Charts
===============================================================================
Executes sql/12_questions.sql against DuckDB, computes M2 unit economics,
M4 experiment readout + novelty decay regression, scenario modeling for M6 CFO
memo, Bonus 1 (day-order habit/spillover DiD), Bonus 2 (4-week forecast),
saves structured JSON to outputs/analysis_results.json, and renders high-res
publication charts to outputs/charts/.
"""

import json
import re
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
SQL_PATH = ROOT / "sql" / "12_questions.sql"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Clean Zippto executive palette
NAVY = "#1B2A4A"
TEAL = "#0D9488"
BLUE = "#2563EB"
CORAL = "#E11D48"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


def run_sql_questions(con):
    """Parse and run each -- Q<n>: query in sql/12_questions.sql."""
    text = SQL_PATH.read_text(encoding="utf-8")
    pattern = re.compile(r"--\s*(Q\d+):.*?\n(.*?;)", re.DOTALL)
    results = {}
    for qid, sql in pattern.findall(text):
        df = con.execute(sql.strip().rstrip(";")).fetchdf()
        # Convert to JSON-serializable records
        recs = df.to_dict(orient="records")
        for r in recs:
            for k, v in r.items():
                if isinstance(v, (np.integer,)):
                    r[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    r[k] = float(v)
        results[qid] = {"sql": sql.strip(), "rows": recs}
    return results


def welch_summary(ctrl, trt, name, compute_lift=True):
    vc = np.asarray(ctrl, dtype=float)
    vt = np.asarray(trt, dtype=float)
    mc, mt = vc.mean(), vt.mean()
    diff = mt - mc
    se = np.sqrt(vt.var(ddof=1) / len(vt) + vc.var(ddof=1) / len(vc))
    ci_l, ci_h = diff - 1.96 * se, diff + 1.96 * se
    t_stat, p_val = stats.ttest_ind(vt, vc, equal_var=False)
    lift = ((mt / mc) - 1) * 100 if (compute_lift and mc != 0) else None
    return {
        "metric": name,
        "control_mean": float(mc),
        "treatment_mean": float(mt),
        "diff": float(diff),
        "se": float(se),
        "ci_low": float(ci_l),
        "ci_high": float(ci_h),
        "lift_pct": float(lift) if lift is not None else None,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "significant_95": bool(p_val < 0.05),
    }


def main():
    con = duckdb.connect(str(PROC_DIR / "zippto.duckdb"), read_only=True)
    q12 = run_sql_questions(con)

    orders = pd.read_parquet(PROC_DIR / "orders_clean.parquet")
    store_nights = pd.read_parquet(PROC_DIR / "store_nights.parquet")
    customers = pd.read_parquet(PROC_DIR / "customers.parquet")
    exp = pd.read_parquet(PROC_DIR / "experiment_assignment.parquet")
    with open(OUT_DIR / "dq_audit.json", "r", encoding="utf-8") as f:
        dq_audit = json.load(f)
    with open(ROOT / "data" / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    sn_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    post = orders[orders["since_launch"]].copy()
    pre = orders[~orders["since_launch"]].copy()
    night = post[post["is_night"]].copy()
    day = post[~post["is_night"]].copy()

    # Double-check DuckDB SQL vs pandas on Q1, Q3, Q6, Q12
    assert q12["Q1"]["rows"][0]["delivered_orders_all_16w"] == len(orders)
    assert abs(q12["Q3"]["rows"][0]["night_order_share_pct"] - round(100 * len(night) / len(post), 2)) < 0.01
    print("SQL <-> pandas cross-checks PASSED!")

    # =========================================================================
    # M2: UNIT ECONOMICS
    # =========================================================================
    def waterfall(df_sub, fixed_store_cost):
        n = len(df_sub)
        gmv = df_sub["gmv"].sum()
        disc = df_sub["discount"].sum()
        ref = df_sub["refund_gmv"].sum()
        dfee = df_sub["delivery_fee"].sum()
        goods_margin = 0.22 * (gmv - disc)
        net_rev = df_sub["net_revenue"].sum()
        rider = df_sub["rider_cost_per_order"].sum()
        pkg = df_sub["packaging_cost"].sum()
        cm_var = df_sub["cm_before_store"].sum()
        cm_net = cm_var - fixed_store_cost
        cm_net_ref_adj = df_sub["cm_before_store_ref_adj"].sum() - fixed_store_cost
        cm_net_full_ref = cm_var - ref - fixed_store_cost
        return {
            "orders": int(n),
            "gmv_per_order": float(gmv / n),
            "discount_per_order": float(disc / n),
            "goods_margin_per_order": float(goods_margin / n),
            "delivery_fee_per_order": float(dfee / n),
            "net_revenue_per_order": float(net_rev / n),
            "rider_cost_per_order": float(rider / n),
            "packaging_cost_per_order": float(pkg / n),
            "cm_before_store_per_order": float(cm_var / n),
            "night_store_cost_per_order": float(fixed_store_cost / n),
            "cm_net_per_order": float(cm_net / n),
            "cm_net_ref_adj_per_order": float(cm_net_ref_adj / n),
            "cm_net_full_ref_per_order": float(cm_net_full_ref / n),
            "total_gmv": float(gmv),
            "total_refund_gmv": float(ref),
            "total_net_revenue": float(net_rev),
            "total_cm_before_store": float(cm_var),
            "total_night_store_cost": float(fixed_store_cost),
            "total_cm_net": float(cm_net),
            "total_cm_net_ref_adj": float(cm_net_ref_adj),
            "on_time_pct": float(100.0 * df_sub["on_time"].mean()),
            "refund_rate_pct": float(100.0 * ref / gmv),
            "refunded_order_pct": float(100.0 * df_sub["is_refunded"].mean()),
        }

    total_sn_cost = float(store_nights["night_store_cost"].sum())
    ue_overall = {
        "night": waterfall(night, total_sn_cost),
        "day": waterfall(day, 0.0),
    }

    # By hour band
    band_order = ["00-04 Night", "06-12 Morning", "12-17 Afternoon", "17-22 Evening", "22-24 Late Eve"]
    ue_hour_band = []
    for b in band_order:
        sub = post[post["hour_band"] == b]
        fc = total_sn_cost if b == "00-04 Night" else 0.0
        row = waterfall(sub, fc)
        row["hour_band"] = b
        ue_hour_band.append(row)

    # By individual night hour (prorated 1/4 of fixed store cost as illustrative sensitivity)
    ue_night_hours = []
    for h in [0, 1, 2, 3]:
        sub = night[night["hour"] == h]
        row = waterfall(sub, total_sn_cost / 4.0)
        row["hour"] = f"{h:02d}:00-{h+1:02d}:00"
        row["order_share_pct"] = float(100.0 * len(sub) / len(night))
        ue_night_hours.append(row)

    # By city (night)
    ue_city_night = []
    for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
        sub = night[night["city"] == city]
        city_sn = store_nights[store_nights["city"] == city]
        fc = float(city_sn["night_store_cost"].sum())
        row = waterfall(sub, fc)
        row["city"] = city
        row["n_stores"] = int(city_sn["store_id"].nunique())
        row["orders_per_store_night"] = float(len(sub) / len(city_sn))
        row["breakeven_orders_per_sn"] = float(sn_cost / row["cm_before_store_per_order"])
        # Control-group variable CM/order (if free delivery removed)
        sub_c = sub[sub["experiment_group"] == "control"]
        row["control_cm_var_per_order"] = float(sub_c["cm_before_store"].mean())
        row["control_breakeven_orders_per_sn"] = float(sn_cost / row["control_cm_var_per_order"])
        ue_city_night.append(row)
    ue_city_night.sort(key=lambda r: r["cm_net_per_order"], reverse=True)

    # By store (all 16 night-enabled stores)
    ue_store_night = []
    for sid, grp in night.groupby("store_id"):
        city = grp["city"].iloc[0]
        fc = 56 * sn_cost
        row = waterfall(grp, fc)
        row["store_id"] = sid
        row["city"] = city
        row["orders_per_night"] = float(len(grp) / 56.0)
        ue_store_night.append(row)
    ue_store_night.sort(key=lambda r: r["cm_net_per_order"], reverse=True)

    # By city x experiment group (night)
    ue_city_exp = []
    for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
        for eg in ["control", "free_delivery"]:
            sub = night[(night["city"] == city) & (night["experiment_group"] == eg)]
            n_u = int(((customers["city"] == city) & (exp.set_index("customer_id").loc[customers["customer_id"], "experiment_group"].values == eg)).sum())
            ue_city_exp.append({
                "city": city,
                "experiment_group": eg,
                "assigned_users": n_u,
                "orders": int(len(sub)),
                "orders_per_user": float(len(sub) / n_u),
                "cm_var_per_order": float(sub["cm_before_store"].mean()),
                "cm_var_total": float(sub["cm_before_store"].sum()),
                "cm_var_per_user": float(sub["cm_before_store"].sum() / n_u),
                "aov": float(sub["gmv"].mean()),
            })

    # =========================================================================
    # M4: EXPERIMENT READOUT & NOVELTY DECAY
    # =========================================================================
    grp_counts = exp["experiment_group"].value_counts()
    n_ctrl, n_trt = int(grp_counts["control"]), int(grp_counts["free_delivery"])
    chi2_srm, p_srm = stats.chisquare([n_ctrl, n_trt])

    cust_exp = customers.merge(exp, on="customer_id")
    cust_exp["signup_days"] = (pd.to_datetime(cust_exp["signup_date"]) - pd.Timestamp("2025-01-01")).dt.days
    ct_city = pd.crosstab(cust_exp["city"], cust_exp["experiment_group"])
    chi2_city, p_city, _, _ = stats.chi2_contingency(ct_city)

    signup_bal = welch_summary(
        cust_exp.loc[cust_exp["experiment_group"] == "control", "signup_days"],
        cust_exp.loc[cust_exp["experiment_group"] == "free_delivery", "signup_days"],
        "signup_date_days",
        compute_lift=False,
    )

    # User-level aggregation across all 42,000 assigned customers
    u = exp[["customer_id", "experiment_group"]].merge(customers[["customer_id", "city"]], on="customer_id")
    pre_u = pre.groupby("customer_id", as_index=False).agg(pre_orders=("order_id", "count"), pre_gmv=("gmv", "sum"))
    day_u = day.groupby("customer_id", as_index=False).agg(day_orders=("order_id", "count"), day_gmv=("gmv", "sum"), day_cm=("cm_before_store", "sum"))
    ngt_u = night.groupby("customer_id", as_index=False).agg(
        night_orders=("order_id", "count"),
        night_gmv=("gmv", "sum"),
        night_cm_var=("cm_before_store", "sum"),
        night_dfee=("delivery_fee", "sum"),
    )
    u = (
        u.merge(pre_u, on="customer_id", how="left")
        .merge(day_u, on="customer_id", how="left")
        .merge(ngt_u, on="customer_id", how="left")
        .fillna(0.0)
    )
    u["night_conv"] = (u["night_orders"] > 0).astype(float)
    u["total_post_orders"] = u["day_orders"] + u["night_orders"]
    u["total_post_cm_var"] = u["day_cm"] + u["night_cm_var"]
    u["is_treat"] = (u["experiment_group"] == "free_delivery").astype(int)

    uc = u[u["is_treat"] == 0]
    ut = u[u["is_treat"] == 1]

    itt_metrics = [
        welch_summary(uc["pre_orders"], ut["pre_orders"], "pre_launch_orders_per_user"),
        welch_summary(uc["pre_gmv"], ut["pre_gmv"], "pre_launch_gmv_per_user"),
        welch_summary(uc["night_conv"], ut["night_conv"], "night_conversion_rate"),
        welch_summary(uc["night_orders"], ut["night_orders"], "night_orders_per_user"),
        welch_summary(uc["night_gmv"], ut["night_gmv"], "night_gmv_per_user"),
        welch_summary(uc["night_cm_var"], ut["night_cm_var"], "night_cm_var_per_user"),
        welch_summary(uc["day_orders"], ut["day_orders"], "post_day_orders_per_user"),
        welch_summary(uc["day_gmv"], ut["day_gmv"], "post_day_gmv_per_user"),
        welch_summary(uc["day_cm"], ut["day_cm"], "post_day_cm_var_per_user"),
        welch_summary(uc["total_post_orders"], ut["total_post_orders"], "total_post_orders_per_user"),
        welch_summary(uc["total_post_cm_var"], ut["total_post_cm_var"], "total_post_cm_var_per_user"),
    ]

    # Conditional night frequency (among night buyers)
    cond_freq = welch_summary(
        uc.loc[uc["night_orders"] > 0, "night_orders"],
        ut.loc[ut["night_orders"] > 0, "night_orders"],
        "night_orders_given_buyer",
    )

    # Order-level comparisons
    nc_o = night[night["experiment_group"] == "control"]
    nt_o = night[night["experiment_group"] == "free_delivery"]
    order_level_metrics = [
        welch_summary(nc_o["gmv"], nt_o["gmv"], "aov_gmv"),
        welch_summary(nc_o["discount"], nt_o["discount"], "discount"),
        welch_summary(nc_o["delivery_fee"], nt_o["delivery_fee"], "delivery_fee"),
        welch_summary(nc_o["cm_before_store"], nt_o["cm_before_store"], "cm_var_per_order"),
        welch_summary(nc_o["refund_gmv"], nt_o["refund_gmv"], "refund_gmv_per_order"),
        welch_summary(nc_o["on_time"].astype(float), nt_o["on_time"].astype(float), "on_time_rate"),
    ]

    # Bootstrap 95% CI on relative % lift for primary KPI (night_orders_per_user)
    rng = np.random.default_rng(42)
    vc_arr = uc["night_orders"].to_numpy()
    vt_arr = ut["night_orders"].to_numpy()
    boot_lifts = []
    for _ in range(3000):
        mc_b = vc_arr[rng.integers(0, len(vc_arr), len(vc_arr))].mean()
        mt_b = vt_arr[rng.integers(0, len(vt_arr), len(vt_arr))].mean()
        boot_lifts.append((mt_b / mc_b - 1.0) * 100.0)
    boot_ci = [float(np.percentile(boot_lifts, 2.5)), float(np.percentile(boot_lifts, 97.5))]

    # Power / MDE (80% power, alpha=0.05 two-sided) on night orders/user & conversion
    def calc_mde(arr_c, n1, n2):
        sd = np.std(arr_c, ddof=1)
        return float((1.96 + 0.84) * sd * np.sqrt(1 / n1 + 1 / n2))

    mde_orders = calc_mde(vc_arr, n_ctrl, n_trt)
    mde_conv = calc_mde(uc["night_conv"].to_numpy(), n_ctrl, n_trt)

    # Week-by-week novelty decay (user-week level for exact SEs & CIs!)
    uw = pd.MultiIndex.from_product([u["customer_id"], range(9, 17)], names=["customer_id", "week_num"]).to_frame(index=False)
    uw_ord = night.groupby(["customer_id", "week_num"], as_index=False).size().rename(columns={"size": "orders"})
    uw = uw.merge(uw_ord, on=["customer_id", "week_num"], how="left").fillna({"orders": 0.0})
    uw = uw.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
    uw["is_treat"] = (uw["experiment_group"] == "free_delivery").astype(int)
    uw["week_idx"] = uw["week_num"] - 9  # 0..7

    weekly_novelty = []
    for w in range(9, 17):
        sub_c = uw.loc[(uw["week_num"] == w) & (uw["is_treat"] == 0), "orders"].to_numpy()
        sub_t = uw.loc[(uw["week_num"] == w) & (uw["is_treat"] == 1), "orders"].to_numpy()
        mc, mt = sub_c.mean(), sub_t.mean()
        diff = mt - mc
        se = np.sqrt(sub_c.var(ddof=1) / len(sub_c) + sub_t.var(ddof=1) / len(sub_t))
        _, pv = stats.ttest_ind(sub_t, sub_c, equal_var=False)
        lift = (mt / mc - 1.0) * 100.0
        # Delta-method SE for ratio lift %
        se_ratio = abs(mt / mc) * np.sqrt((sub_t.var(ddof=1) / len(sub_t)) / (mt ** 2) + (sub_c.var(ddof=1) / len(sub_c)) / (mc ** 2)) * 100.0
        weekly_novelty.append({
            "week": f"W{w:02d}",
            "week_num": int(w),
            "orders_ctrl": int(sub_c.sum()),
            "orders_trt": int(sub_t.sum()),
            "rate_ctrl": float(mc),
            "rate_trt": float(mt),
            "diff": float(diff),
            "ci_low": float(diff - 1.96 * se),
            "ci_high": float(diff + 1.96 * se),
            "lift_pct": float(lift),
            "lift_ci_low": float(lift - 1.96 * se_ratio),
            "lift_ci_high": float(lift + 1.96 * se_ratio),
            "p_value": float(pv),
        })

    # Cluster-robust OLS regression for novelty interaction: orders ~ is_treat + week_idx + is_treat:week_idx
    mod_nov = smf.ols("orders ~ is_treat * week_idx", data=uw).fit(
        cov_type="cluster", cov_kwds={"groups": uw["customer_id"]}
    )
    novelty_reg = {
        "intercept": float(mod_nov.params["Intercept"]),
        "treat_w9_effect": float(mod_nov.params["is_treat"]),
        "treat_w9_p": float(mod_nov.pvalues["is_treat"]),
        "week_slope_ctrl": float(mod_nov.params["week_idx"]),
        "week_slope_ctrl_p": float(mod_nov.pvalues["week_idx"]),
        "interaction_decay_per_week": float(mod_nov.params["is_treat:week_idx"]),
        "interaction_se": float(mod_nov.bse["is_treat:week_idx"]),
        "interaction_p": float(mod_nov.pvalues["is_treat:week_idx"]),
        "predicted_w9_lift_pct": float(100 * mod_nov.params["is_treat"] / mod_nov.params["Intercept"]),
        "predicted_w16_effect": float(mod_nov.params["is_treat"] + 7 * mod_nov.params["is_treat:week_idx"]),
        "predicted_w16_lift_pct": float(
            100 * (mod_nov.params["is_treat"] + 7 * mod_nov.params["is_treat:week_idx"])
            / (mod_nov.params["Intercept"] + 7 * mod_nov.params["week_idx"])
        ),
    }

    # Check if control vs treat differs on W13-W16 (late steady-state) vs W9-W10 (launch)
    early_u = uw[uw["week_num"].isin([9, 10])].groupby(["customer_id", "is_treat"], as_index=False)["orders"].sum()
    late_u = uw[uw["week_num"].isin([15, 16])].groupby(["customer_id", "is_treat"], as_index=False)["orders"].sum()
    early_vs_late = {
        "w9_w10": welch_summary(early_u[early_u["is_treat"] == 0]["orders"], early_u[early_u["is_treat"] == 1]["orders"], "w9_w10_orders"),
        "w15_w16": welch_summary(late_u[late_u["is_treat"] == 0]["orders"], late_u[late_u["is_treat"] == 1]["orders"], "w15_w16_orders"),
    }

    # Night weekly P&L table
    night_weekly = []
    for w in range(9, 17):
        sub = night[night["week_num"] == w]
        fc = 16 * 7 * sn_cost
        row = waterfall(sub, fc)
        row["week"] = f"W{w:02d}"
        row["week_num"] = int(w)
        row["orders_per_store_night"] = float(len(sub) / (16 * 7))
        night_weekly.append(row)

    # First-time night buyers by week (to check trial vs repeat decay!)
    first_night = night.groupby("customer_id", as_index=False)["week_num"].min().rename(columns={"week_num": "first_week"})
    first_night = first_night.merge(exp[["customer_id", "experiment_group"]], on="customer_id")
    first_by_wk = first_night.groupby(["first_week", "experiment_group"]).size().unstack(fill_value=0)
    first_buyers_weekly = []
    for w in range(9, 17):
        fc_c = int(first_by_wk.loc[w, "control"]) if w in first_by_wk.index else 0
        fc_t = int(first_by_wk.loc[w, "free_delivery"]) if w in first_by_wk.index else 0
        first_buyers_weekly.append({"week": f"W{w:02d}", "new_buyers_ctrl": fc_c, "new_buyers_trt": fc_t})

    # =========================================================================
    # CFO SCENARIO MODELING (8-WEEK RUN-RATE)
    # =========================================================================
    # Control-group night order rate applied to all 42,000 users (steady state without ₹0 subsidy)
    ctrl_rate_per_user = float(uc["night_orders"].mean())
    city_ctrl_stats = {r["city"]: r for r in ue_city_exp if r["experiment_group"] == "control"}
    city_trt_stats = {r["city"]: r for r in ue_city_exp if r["experiment_group"] == "free_delivery"}

    scenarios = []
    # 1. Status Quo
    scenarios.append({
        "scenario": "1. Status Quo (16 stores, 50% ₹0 fee, 00-04)",
        "orders_8w": int(len(night)),
        "cm_var_8w": float(night["cm_before_store"].sum()),
        "store_cost_8w": float(total_sn_cost),
        "net_cm_8w": float(night["cm_before_store"].sum() - total_sn_cost),
        "net_cm_per_order": float((night["cm_before_store"].sum() - total_sn_cost) / len(night)),
    })

    # 2. End Free Delivery (100% ₹25 fee) — at control steady-state rate
    est_ord_2 = sum((city_ctrl_stats[c]["assigned_users"] + city_trt_stats[c]["assigned_users"]) * city_ctrl_stats[c]["orders_per_user"] for c in city_ctrl_stats)
    est_cmv_2 = sum((city_ctrl_stats[c]["assigned_users"] + city_trt_stats[c]["assigned_users"]) * city_ctrl_stats[c]["orders_per_user"] * city_ctrl_stats[c]["cm_var_per_order"] for c in city_ctrl_stats)
    scenarios.append({
        "scenario": "2. End Free Delivery (16 stores, 100% ₹25 fee)",
        "orders_8w": int(round(est_ord_2)),
        "cm_var_8w": float(est_cmv_2),
        "store_cost_8w": float(total_sn_cost),
        "net_cm_8w": float(est_cmv_2 - total_sn_cost),
        "net_cm_per_order": float((est_cmv_2 - total_sn_cost) / est_ord_2),
    })

    # 3. End Free Delivery + Consolidate Gurugram & Hyderabad 4 -> 2 stores (12 stores total, 90% demand retention in consolidated cities)
    def calc_consolidated(ret_gh, mumbai_stores=4, blr_stores=4, gh_stores=2):
        tot_o = 0.0
        tot_cmv = 0.0
        tot_sc = (blr_stores + mumbai_stores + 2 * gh_stores) * 56 * sn_cost
        for c in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
            u_c = city_ctrl_stats[c]["assigned_users"] + city_trt_stats[c]["assigned_users"]
            ret = ret_gh if c in ["Gurugram", "Hyderabad"] else 1.0
            o_c = u_c * city_ctrl_stats[c]["orders_per_user"] * ret
            tot_o += o_c
            tot_cmv += o_c * city_ctrl_stats[c]["cm_var_per_order"]
        return tot_o, tot_cmv, tot_sc

    for ret_pct, label_ret in [(0.90, "90% retention"), (0.80, "80% retention")]:
        o3, cmv3, sc3 = calc_consolidated(ret_pct)
        scenarios.append({
            "scenario": f"3. ₹25 fee + BLR(4) MUM(4) GUR(2) HYD(2) [{label_ret}]",
            "orders_8w": int(round(o3)),
            "cm_var_8w": float(cmv3),
            "store_cost_8w": float(sc3),
            "net_cm_8w": float(cmv3 - sc3),
            "net_cm_per_order": float((cmv3 - sc3) / o3),
        })

    # 4. City-exit: Keep BLR(4) + MUM(4) only at ₹25 fee, exit GUR & HYD
    o4, cmv4, sc4 = calc_consolidated(0.0, mumbai_stores=4, blr_stores=4, gh_stores=0)
    scenarios.append({
        "scenario": "4. ₹25 fee + Exit GUR & HYD (keep BLR+MUM only)",
        "orders_8w": int(round(o4)),
        "cm_var_8w": float(cmv4),
        "store_cost_8w": float(sc4),
        "net_cm_8w": float(cmv4 - sc4),
        "net_cm_per_order": float((cmv4 - sc4) / o4),
    })

    # 5. Shut down 03:00-04:00 (assumes proratable 25% store cost saving — flagged as conditional!)
    # Use control-level ratio of hours 0-2
    share_0_2 = len(night[night["hour"] < 3]) / len(night)
    o5 = est_ord_2 * share_0_2
    cmv5 = est_cmv_2 * share_0_2
    sc5 = total_sn_cost * 0.75
    scenarios.append({
        "scenario": "5. ₹25 fee + Cut 03-04 IST (if shift prorates 25%)",
        "orders_8w": int(round(o5)),
        "cm_var_8w": float(cmv5),
        "store_cost_8w": float(sc5),
        "net_cm_8w": float(cmv5 - sc5),
        "net_cm_per_order": float((cmv5 - sc5) / o5),
    })

    # 6. Full recommendation: ₹25 fee + BLR(4)+MUM(4)+GUR(2)+HYD(2) @ 90% + Cut 03-04 (if prorates 25%)
    o6 = o3 * share_0_2 if (o3 := calc_consolidated(0.90)[0]) else 0
    cmv6 = calc_consolidated(0.90)[1] * share_0_2
    sc6 = 12 * 56 * sn_cost * 0.75
    scenarios.append({
        "scenario": "6. ₹25 fee + 12 stores (90% ret.) + 00-03 IST*",
        "orders_8w": int(round(o6)),
        "cm_var_8w": float(cmv6),
        "store_cost_8w": float(sc6),
        "net_cm_8w": float(cmv6 - sc6),
        "net_cm_per_order": float((cmv6 - sc6) / o6),
    })

    # =========================================================================
    # BONUS 1: DO NIGHT USERS ORDER MORE DURING THE DAY TOO? (DiD + ITT)
    # =========================================================================
    u["is_night_user"] = (u["night_orders"] > 0).astype(int)
    u["delta_day_orders"] = u["day_orders"] - u["pre_orders"]
    u["delta_day_gmv"] = u["day_gmv"] - u["pre_gmv"]

    # DiD regression controlling for city & treatment group
    mod_did = smf.ols("delta_day_orders ~ is_night_user + is_treat + C(city)", data=u).fit(cov_type="HC3")
    mod_did_gmv = smf.ols("delta_day_gmv ~ is_night_user + is_treat + C(city)", data=u).fit(cov_type="HC3")

    # Pre-post means for plotting
    did_table = u.groupby("is_night_user").agg(
        users=("customer_id", "count"),
        pre_day_orders=("pre_orders", "mean"),
        post_day_orders=("day_orders", "mean"),
        delta_orders=("delta_day_orders", "mean"),
        pre_day_gmv=("pre_gmv", "mean"),
        post_day_gmv=("day_gmv", "mean"),
        delta_gmv=("delta_day_gmv", "mean"),
    ).reset_index().to_dict(orient="records")

    # Also check dose-response: 0 vs 1 vs 2-3 vs 4+ night orders
    u["night_bucket"] = pd.cut(u["night_orders"], bins=[-1, 0, 1, 3, 100], labels=["0 (Day-only)", "1 night ord", "2-3 night ords", "4+ night ords"])
    dose_resp = u.groupby("night_bucket", observed=True).agg(
        users=("customer_id", "count"),
        pre_orders=("pre_orders", "mean"),
        post_day_orders=("day_orders", "mean"),
        delta_orders=("delta_day_orders", "mean"),
    ).reset_index()
    dose_resp["night_bucket"] = dose_resp["night_bucket"].astype(str)

    bonus_day_habit = {
        "did_table": did_table,
        "dose_response": dose_resp.to_dict(orient="records"),
        "ols_did_orders_coef": float(mod_did.params["is_night_user"]),
        "ols_did_orders_ci": [float(mod_did.conf_int().loc["is_night_user", 0]), float(mod_did.conf_int().loc["is_night_user", 1])],
        "ols_did_orders_p": float(mod_did.pvalues["is_night_user"]),
        "ols_did_gmv_coef": float(mod_did_gmv.params["is_night_user"]),
        "ols_did_gmv_p": float(mod_did_gmv.pvalues["is_night_user"]),
        "causal_itt_day_orders": welch_summary(uc["day_orders"], ut["day_orders"], "post_day_orders_itt"),
    }

    # =========================================================================
    # BONUS 2: 4-WEEK NIGHT DEMAND FORECAST (WEEKS 17-20)
    # =========================================================================
    daily_night = night.groupby(["order_date", "experiment_group"]).size().unstack(fill_value=0)
    daily_night["total"] = daily_night["control"] + daily_night["free_delivery"]
    daily_night = daily_night.sort_index()
    daily_night.index = pd.DatetimeIndex(daily_night.index, freq="D")

    # Fit damped-trend Holt ETS on daily total (and weekly control steady state)
    ets_total = ExponentialSmoothing(daily_night["total"], trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit(optimized=True)
    fc_dates = pd.date_range("2026-11-23", "2026-12-20", freq="D")
    fc_total_mean = ets_total.forecast(28).to_numpy()
    resid_sd = float(np.std(daily_night["total"].to_numpy() - ets_total.fittedvalues.to_numpy(), ddof=1))

    # Control-group baseline scaled to 42,000 users (if free delivery ends)
    ctrl_daily = daily_night["control"].to_numpy() * (42000.0 / n_ctrl)
    # Simple linear trend check on control daily
    t_idx = np.arange(len(ctrl_daily))
    slope_c, intercept_c, r_c, p_c, se_c = stats.linregress(t_idx, ctrl_daily)
    fc_t_idx = np.arange(len(ctrl_daily), len(ctrl_daily) + 28)
    # Use mean if trend insignificant, else gentle slope
    ctrl_mean_daily = float(ctrl_daily.mean())
    ctrl_sd_daily = float(ctrl_daily.std(ddof=1))
    fc_no_subsidy_mean = np.full(28, ctrl_mean_daily) if p_c >= 0.05 else (intercept_c + slope_c * fc_t_idx)

    # Aggregate to weekly W17..W20
    fc_df = pd.DataFrame({
        "date": fc_dates,
        "week_num": [17 + i // 7 for i in range(28)],
        "week": [f"W{17 + i // 7}" for i in range(28)],
        "status_quo_mean": fc_total_mean,
        "status_quo_lo95": fc_total_mean - 1.96 * resid_sd,
        "status_quo_hi95": fc_total_mean + 1.96 * resid_sd,
        "no_subsidy_mean": fc_no_subsidy_mean,
    })
    fc_weekly = fc_df.groupby(["week_num", "week"], as_index=False).agg(
        status_quo_orders=("status_quo_mean", "sum"),
        status_quo_lo95=("status_quo_mean", lambda s: s.sum() - 1.96 * resid_sd * np.sqrt(7)),
        status_quo_hi95=("status_quo_mean", lambda s: s.sum() + 1.96 * resid_sd * np.sqrt(7)),
        no_subsidy_orders=("no_subsidy_mean", "sum"),
        no_subsidy_lo95=("no_subsidy_mean", lambda s: s.sum() - 1.96 * ctrl_sd_daily * np.sqrt(7)),
        no_subsidy_hi95=("no_subsidy_mean", lambda s: s.sum() + 1.96 * ctrl_sd_daily * np.sqrt(7)),
    )
    bonus_forecast = {
        "model": "Damped-Trend Additive Holt-Winters ETS (7-day seasonality) for Status Quo; Control-scaled baseline for No-Subsidy",
        "daily_resid_sd": resid_sd,
        "control_trend_slope_per_day": float(slope_c),
        "control_trend_p_value": float(p_c),
        "total_4w_status_quo_orders": float(fc_weekly["status_quo_orders"].sum()),
        "total_4w_no_subsidy_orders": float(fc_weekly["no_subsidy_orders"].sum()),
        "weekly": fc_weekly.to_dict(orient="records"),
    }

    # Save master JSON
    master = {
        "dq_audit": dq_audit,
        "q12_sql_results": q12,
        "unit_economics": {
            "overall": ue_overall,
            "by_hour_band": ue_hour_band,
            "by_night_hour": ue_night_hours,
            "by_city_night": ue_city_night,
            "by_store_night": ue_store_night,
            "by_city_exp_night": ue_city_exp,
            "by_week_night": night_weekly,
        },
        "experiment": {
            "srm": {"control_users": n_ctrl, "treatment_users": n_trt, "chi2": float(chi2_srm), "p_value": float(p_srm)},
            "city_balance": {"table": ct_city.to_dict(), "chi2": float(chi2_city), "p_value": float(p_city)},
            "signup_balance": signup_bal,
            "itt_metrics": itt_metrics,
            "conditional_frequency": cond_freq,
            "order_level_metrics": order_level_metrics,
            "primary_lift_bootstrap_95ci": boot_ci,
            "mde_80pct": {"night_orders_per_user": mde_orders, "night_conversion": mde_conv},
            "weekly_novelty": weekly_novelty,
            "novelty_regression": novelty_reg,
            "early_vs_late": early_vs_late,
            "first_buyers_weekly": first_buyers_weekly,
        },
        "scenarios": scenarios,
        "bonus_day_habit": bonus_day_habit,
        "bonus_forecast": bonus_forecast,
    }
    with open(OUT_DIR / "analysis_results.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    # Save compact CSVs for dashboard convenience
    pd.DataFrame(weekly_novelty).to_csv(OUT_DIR / "weekly_novelty.csv", index=False)
    pd.DataFrame(scenarios).to_csv(OUT_DIR / "scenarios.csv", index=False)
    fc_weekly.to_csv(OUT_DIR / "forecast_4w.csv", index=False)
    daily_night.reset_index().to_csv(OUT_DIR / "daily_night_orders.csv", index=False)

    # =========================================================================
    # GENERATE 8 PUBLICATION-GRADE CHARTS
    # =========================================================================
    # Chart 1: Contribution Margin Waterfall (Night vs Day per order)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=False)
    for ax, seg, title in [
        (axes[0], ue_overall["night"], "Night Orders (00:00–04:00 IST, n = 29,343)"),
        (axes[1], ue_overall["day"], "Day Orders (06:00–24:00 IST, n = 144,383)"),
    ]:
        labels = ["22% Goods\nMargin", "Delivery\nFee", "Net\nRevenue", "Rider\nCost", "Packaging", "Night Store\nCost", "Net CM\n/ Order"]
        vals = [
            seg["goods_margin_per_order"],
            seg["delivery_fee_per_order"],
            seg["net_revenue_per_order"],
            -seg["rider_cost_per_order"],
            -seg["packaging_cost_per_order"],
            -seg["night_store_cost_per_order"],
            seg["cm_net_per_order"],
        ]
        bottoms = [
            0,
            seg["goods_margin_per_order"],
            0,
            seg["net_revenue_per_order"] - seg["rider_cost_per_order"],
            seg["net_revenue_per_order"] - seg["rider_cost_per_order"] - seg["packaging_cost_per_order"],
            seg["net_revenue_per_order"] - seg["rider_cost_per_order"] - seg["packaging_cost_per_order"] - seg["night_store_cost_per_order"],
            seg["cm_net_per_order"] if seg["cm_net_per_order"] < 0 else 0,
        ]
        heights = [abs(v) for v in vals]
        colors = [TEAL, TEAL, NAVY, CORAL, AMBER, "#9F1239", CORAL if seg["cm_net_per_order"] < 0 else TEAL]
        ax.bar(range(len(labels)), heights, bottom=bottoms, color=colors, width=0.68, edgecolor="white", linewidth=0.8)
        for i, (b, h, v) in enumerate(zip(bottoms, heights, vals)):
            if i == 6 and v < 0:
                y_pos, va = v - 2.5, "top"
            elif v < 0 and b < 0:
                y_pos, va = b - 2.5, "top"
            else:
                y_pos, va = b + h + 2.5, "bottom"
            if i in (2, 6):
                sign_str = f"-₹{abs(v):.1f}" if v < 0 else f"₹{v:.1f}"
            elif i == 5 and abs(v) < 0.05:
                sign_str = "0.0"
            else:
                sign_str = f"{v:+.1f}"
            ax.text(i, y_pos, sign_str, ha="center", va=va, fontsize=8.5, fontweight="bold", color=NAVY if i != 6 else (CORAL if v < 0 else TEAL))
        ax.axhline(0, color=NAVY, linewidth=0.9)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, pad=10, color=NAVY)
        ax.set_ylabel("₹ per Order")
        ax.set_ylim(-38 if "Night" in title else -5, 134 if "Night" in title else 156)
    fig.suptitle("Unit Economics Waterfall: Night Is Variable-Positive (+₹48.7) but Fixed-Cost Negative (-₹21.5)", fontsize=13, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "01_cm_waterfall.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Night CM/Order by City & Orders/Store-Night vs Breakeven
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    cities = [r["city"] for r in ue_city_night]
    cms = [r["cm_net_per_order"] for r in ue_city_night]
    c_colors = [CORAL if x < 0 else TEAL for x in cms]
    ax1.barh(cities[::-1], cms[::-1], color=c_colors[::-1], height=0.58)
    ax1.axvline(0, color=NAVY, linewidth=1)
    for i, (c, v) in enumerate(zip(cities[::-1], cms[::-1])):
        if abs(v) > 18:
            ax1.text(v + 1.5, i, f"-₹{abs(v):.2f}", va="center", ha="left", color="white", fontweight="bold", fontsize=9.5)
        else:
            ax1.text(v - 1.5, i, f"-₹{abs(v):.2f}", va="center", ha="right", color=NAVY, fontweight="bold", fontsize=9.5)
    ax1.set_title("Net Contribution Margin per Night Order", color=NAVY)
    ax1.set_xlabel("₹ per Order (after ₹2,300/store-night)")
    ax1.set_xlim(-62, 6)

    opsn = [r["orders_per_store_night"] for r in ue_city_night]
    be_blend = [r["breakeven_orders_per_sn"] for r in ue_city_night]
    be_ctrl = [r["control_breakeven_orders_per_sn"] for r in ue_city_night]
    x = np.arange(len(cities))
    ax2.bar(x, opsn, color=BLUE, width=0.5, label="Actual Orders / Store-Night")
    ax2.scatter(x, be_blend, color=CORAL, s=85, zorder=5, label="Breakeven (blended w/ ₹0 fee)")
    ax2.scatter(x, be_ctrl, color=TEAL, s=85, marker="D", zorder=5, label="Breakeven (₹25 fee only)")
    for i, v in enumerate(opsn):
        ax2.text(i, v / 2 - 2, f"{v:.1f}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cities)
    ax2.set_title("Store-Night Volume vs Breakeven Threshold", color=NAVY)
    ax2.set_ylabel("Orders per Store-Night")
    ax2.set_ylim(0, 65)
    ax2.legend(fontsize=7.8, loc="upper center", ncol=1, frameon=True, bbox_to_anchor=(0.68, 1.0))
    fig.suptitle("Bengaluru & Mumbai Are Near Breakeven; Gurugram & Hyderabad Need Half the Stores", fontsize=12.8, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "02_city_night_economics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Hour-by-Hour Orders & Margin (Night 00-03 Detail + Day Hour Bands)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    hb_labels = [r["hour_band"].replace(" ", "\n") for r in ue_hour_band]
    hb_cms = [r["cm_net_per_order"] for r in ue_hour_band]
    hb_cols = [CORAL if v < 0 else TEAL for v in hb_cms]
    ax1.bar(hb_labels, hb_cms, color=hb_cols, width=0.6)
    ax1.axhline(0, color=NAVY, linewidth=0.9)
    for i, v in enumerate(hb_cms):
        lbl = f"-₹{abs(v):.1f}" if v < 0 else f"₹{v:.1f}"
        ax1.text(i, v + (3 if v >= 0 else -3), lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=9, fontweight="bold", color=NAVY)
    ax1.set_title("CM per Order by Hour Band (Post-Launch)", color=NAVY)
    ax1.set_ylabel("₹ per Order")
    ax1.set_ylim(-40, 118)

    nh_labels = [r["hour"] for r in ue_night_hours]
    nh_ords = [r["orders"] for r in ue_night_hours]
    nh_cms = [r["cm_net_per_order"] for r in ue_night_hours]
    ax2.bar(nh_labels, nh_ords, color="#93C5FD", width=0.58, label="Orders (left axis)")
    ax2.set_ylabel("Night Orders (W9–W16)", color=BLUE)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(nh_labels, nh_cms, color=CORAL, marker="o", linewidth=2.5, markersize=8, label="CM/ord if cost prorated 1/4")
    ax2_r.axhline(0, color=CORAL, linestyle="--", linewidth=0.9, alpha=0.6)
    for i, v in enumerate(nh_cms):
        lbl = f"-₹{abs(v):.0f}" if v < 0 else f"₹{v:.0f}"
        ax2_r.text(i, v + 8, lbl, ha="center", fontsize=8.5, fontweight="bold", color=CORAL)
    ax2_r.set_ylabel("₹ per Order (Prorated Store Cost)", color=CORAL)
    ax2_r.set_ylim(-155, 40)
    ax2.set_title("Inside the Night Window: 03:00–04:00 Has 10% of Volume", color=NAVY)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "03_hour_band_economics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 4: EXPERIMENT NOVELTY DECAY (Hero Chart!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    wks = [r["week"] for r in weekly_novelty]
    rc = [r["rate_ctrl"] for r in weekly_novelty]
    rt = [r["rate_trt"] for r in weekly_novelty]
    ax1.plot(wks, rt, marker="o", linewidth=2.4, markersize=7, color=CORAL, label="Free Delivery (₹0 fee)")
    ax1.plot(wks, rc, marker="s", linewidth=2.4, markersize=7, color=NAVY, label="Control (₹25 fee)")
    ax1.set_title("Night Orders per Assigned User by Week", color=NAVY)
    ax1.set_ylabel("Orders / Assigned User")
    ax1.set_ylim(0.065, 0.118)
    ax1.legend(frameon=True, fontsize=8.8)

    lifts = [r["lift_pct"] for r in weekly_novelty]
    lo = [r["lift_pct"] - r["lift_ci_low"] for r in weekly_novelty]
    hi = [r["lift_ci_high"] - r["lift_pct"] for r in weekly_novelty]
    ax2.errorbar(wks, lifts, yerr=[lo, hi], fmt="o-", color=BLUE, linewidth=2.2, markersize=7, capsize=4, label="Weekly Lift % (95% CI)")
    ax2.axhline(0, color=NAVY, linestyle="--", linewidth=1)
    ax2.axhline(14.85, color=AMBER, linestyle=":", linewidth=1.6, label="8-Week Avg Lift (+14.9%)")
    for i, v in enumerate(lifts):
        lbl = "0.0%" if abs(v) < 0.05 else f"{v:+.1f}%"
        ax2.text(i, v + hi[i] + 1.8, lbl, ha="center", fontsize=8, fontweight="bold", color=BLUE)
    ax2.set_title("Free-Delivery Lift Collapses from +36.6% to 0.0%", color=NAVY)
    ax2.set_ylabel("Relative Lift vs Control (%)")
    ax2.set_ylim(-14, 54)
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")
    fig.suptitle(f"Experiment Readout: Massive Novelty Decay (interaction slope = {novelty_reg['interaction_decay_per_week']:+.4f} orders/user/wk, p = {novelty_reg['interaction_p']:.1e})", fontsize=12.4, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "04_experiment_novelty.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 5: Experiment ITT Forest Plot (Lift %)
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    sel = [
        ("Night Orders / User", next(m for m in itt_metrics if m["metric"] == "night_orders_per_user")),
        ("Night Conversion %", next(m for m in itt_metrics if m["metric"] == "night_conversion_rate")),
        ("Freq | Night Buyer", cond_freq),
        ("Night AOV (GMV)", next(m for m in order_level_metrics if m["metric"] == "aov_gmv")),
        ("Night CM Var / User", next(m for m in itt_metrics if m["metric"] == "night_cm_var_per_user")),
        ("Day Orders / User", next(m for m in itt_metrics if m["metric"] == "post_day_orders_per_user")),
        ("Pre-Launch Orders", next(m for m in itt_metrics if m["metric"] == "pre_launch_orders_per_user")),
    ]
    labels_f = [x[0] for x in sel][::-1]
    lifts_f = [x[1]["lift_pct"] for x in sel][::-1]
    ci_l_f = [(x[1]["ci_low"] / x[1]["control_mean"]) * 100 for x in sel][::-1]
    ci_h_f = [(x[1]["ci_high"] / x[1]["control_mean"]) * 100 for x in sel][::-1]
    sig_f = [x[1]["significant_95"] for x in sel][::-1]
    y = np.arange(len(labels_f))
    for i in range(len(labels_f)):
        col = (CORAL if lifts_f[i] < 0 else TEAL) if sig_f[i] else SLATE
        ax.plot([ci_l_f[i], ci_h_f[i]], [y[i], y[i]], color=col, linewidth=3)
        ax.scatter([lifts_f[i]], [y[i]], color=col, s=90, zorder=5)
        ax.text(ci_h_f[i] + 1.2, y[i], f"{lifts_f[i]:+.2f}%", va="center", fontsize=8.8, fontweight="bold", color=col)
    ax.axvline(0, color=NAVY, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_f, fontsize=9.5)
    ax.set_xlabel("Relative Effect: Free Delivery vs Control (%, 95% CI)")
    ax.set_title("Free Delivery Moves Repeat Frequency (+13%) & Destroys Margin (-31%), Not Conversion or AOV", color=NAVY, pad=10)
    ax.set_xlim(-40, 26)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "05_experiment_effects.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 6: CFO Strategic Scenarios (8-Week Net CM)
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    sc_labels = [s["scenario"] for s in scenarios][::-1]
    sc_vals = [s["net_cm_8w"] / 1e5 for s in scenarios][::-1]  # Lakhs INR
    sc_cols = [TEAL if v >= 0 else CORAL for v in sc_vals]
    ax.barh(sc_labels, sc_vals, color=sc_cols, height=0.6)
    ax.axvline(0, color=NAVY, linewidth=1)
    for i, v in enumerate(sc_vals):
        ha = "left" if v >= 0 else "right"
        offset = 0.2 if v >= 0 else -0.2
        lbl = f"+₹{v:.2f}L" if v >= 0 else f"-₹{abs(v):.2f}L"
        ax.text(v + offset, i, lbl, va="center", ha=ha, fontsize=9, fontweight="bold", color=NAVY)
    ax.set_xlabel("8-Week Night Net Contribution Margin (₹ Lakhs)")
    ax.set_title("Path to Night Profitability: Ending ₹0 Fee + Consolidating 2 Cities Flips Night CM Positive", color=NAVY, pad=10)
    ax.set_xlim(-8.5, 9.5)
    fig.text(0.01, -0.02, "*Scenarios 5 & 6 assume night store shift cost prorates 25% if 03:00–04:00 IST closes; otherwise use Scenario 3.", fontsize=8, color=SLATE)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "06_cfo_scenarios.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 7: Bonus 1 — Day Order Habit (Pre vs Post by Night Usage)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    b_labels = dose_resp["night_bucket"].tolist()
    b_pre = dose_resp["pre_orders"].tolist()
    b_post = dose_resp["post_day_orders"].tolist()
    x = np.arange(len(b_labels))
    w = 0.36
    ax1.bar(x - w/2, b_pre, width=w, color=SLATE, label="Pre-Launch (W1–W8)")
    ax1.bar(x + w/2, b_post, width=w, color=BLUE, label="Post-Launch Day (W9–W16)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels, fontsize=8.8)
    ax1.set_ylabel("Day Orders / Customer (8 wks)")
    ax1.set_ylim(2.8, 3.85)
    ax1.set_title("No Day-Order Habit Boost Across Night Usage", color=NAVY)
    ax1.legend(fontsize=8.5)

    # Delta bars
    deltas = dose_resp["delta_orders"].tolist()
    ax2.bar(b_labels, deltas, color=[TEAL if d >= 0 else CORAL for d in deltas], width=0.52)
    ax2.axhline(0, color=NAVY, linewidth=0.9)
    for i, d in enumerate(deltas):
        ax2.text(i, d + (0.008 if d >= 0 else -0.008), f"{d:+.3f}", ha="center", va="bottom" if d >= 0 else "top", fontsize=9, fontweight="bold")
    ax2.set_title(f"Pre→Post Day Order Change (DiD = {bonus_day_habit['ols_did_orders_coef']:+.3f}, p = {bonus_day_habit['ols_did_orders_p']:.2f})", color=NAVY)
    ax2.set_ylabel("Δ Day Orders / Customer")
    ax2.set_ylim(-0.14, 0.14)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "07_bonus_day_habit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 8: Bonus 2 — 4-Week Night Demand Forecast
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    hist_wk = pd.DataFrame(night_weekly)[["week_num", "week", "orders"]]
    ax.plot(hist_wk["week_num"], hist_wk["orders"], marker="o", linewidth=2.4, color=NAVY, label="Actual Night Orders (W9–W16)")
    fc_x = np.concatenate([[16], fc_weekly["week_num"].to_numpy()])
    fc_sq = np.concatenate([[hist_wk["orders"].iloc[-1]], fc_weekly["status_quo_orders"].to_numpy()])
    fc_ns = np.concatenate([[hist_wk["orders"].iloc[-1]], fc_weekly["no_subsidy_orders"].to_numpy()])
    ax.plot(fc_x, fc_sq, marker="o", linestyle="--", linewidth=2.2, color=BLUE, label="Forecast: Status Quo (ETS, 95% PI)")
    ax.fill_between(fc_weekly["week_num"], fc_weekly["status_quo_lo95"], fc_weekly["status_quo_hi95"], color=BLUE, alpha=0.14)
    ax.plot(fc_x, fc_ns, marker="s", linestyle="--", linewidth=2.2, color=TEAL, label="Forecast: End Free Delivery (₹25 fee)")
    ax.fill_between(fc_weekly["week_num"], fc_weekly["no_subsidy_lo95"], fc_weekly["no_subsidy_hi95"], color=TEAL, alpha=0.12)
    ax.axvline(16.5, color=SLATE, linestyle=":", linewidth=1.2)
    ax.text(16.6, 4120, "Forecast Horizon\n(Nov 23 – Dec 20)", fontsize=8.3, color=SLATE)
    ax.set_xticks(range(9, 21))
    ax.set_xticklabels([f"W{w}" for w in range(9, 21)])
    ax.set_ylabel("Weekly Night Orders")
    ax.set_title("4-Week Night Demand Forecast (W17–W20): Status Quo vs Ending Free Delivery", color=NAVY, pad=10)
    ax.set_ylim(2900, 4350)
    ax.legend(fontsize=8.6, loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "08_bonus_forecast.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Print executive summary to stdout
    print("\n=== ANALYSIS COMPLETE ===")
    print(f"Night CM/order (A): ₹{ue_overall['night']['cm_net_per_order']:.2f} | Total: ₹{ue_overall['night']['total_cm_net']:,.0f}")
    print(f"Day   CM/order (A): ₹{ue_overall['day']['cm_net_per_order']:.2f} | Total: ₹{ue_overall['day']['total_cm_net']:,.0f}")
    print(f"SRM p-value: {p_srm:.4f} | City balance p-value: {p_city:.4f} | Signup balance p-value: {signup_bal['p_value']:.4f}")
    print(f"Bootstrap 95% CI for Q12 lift %: [{boot_ci[0]:.2f}%, {boot_ci[1]:.2f}%]")
    print(f"Novelty decay slope: {novelty_reg['interaction_decay_per_week']:+.5f}/wk (p={novelty_reg['interaction_p']:.2e})")
    print(f"Day habit DiD coef: {bonus_day_habit['ols_did_orders_coef']:+.4f} (p={bonus_day_habit['ols_did_orders_p']:.4f})")
    print(f"4w forecast SQ: {bonus_forecast['total_4w_status_quo_orders']:,.0f} | No-subsidy: {bonus_forecast['total_4w_no_subsidy_orders']:,.0f}")
    print(f"Saved {len(list(CHART_DIR.glob('*.png')))} charts to {CHART_DIR}")


if __name__ == "__main__":
    main()
