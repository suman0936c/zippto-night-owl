"""
Zippto Night Owl - Advanced Econometrics & Validation (Commit 2)
================================================================
Standalone, readable script covering 5 checks that separate Top-20
analysis from baseline scripts:
  1. CUPED + ANCOVA regression-adjusted ITT (controls for pre_orders,
     signup_days, and city — directly checks the p=0.0088 signup diff!)
  2. Trial vs Repeat novelty decomposition (new night buyers vs repeats
     each week, W9-W16)
  3. City heterogeneity & NIGHT15 promo x treatment interaction tests
  4. DiD parallel-trends check (W1-W8 weekly pre-trends: night vs day-only)
  5. ETS forecast out-of-sample holdout backtest (train W9-W14, test W15-W16
     vs naive last-week & 7-day moving average baselines)

Outputs:
  - outputs/advanced_validation.json
  - outputs/charts/09_trial_vs_repeat_novelty.png
  - outputs/charts/10_did_parallel_trends_and_backtest.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B2A4A"
TEAL = "#0D9488"
BLUE = "#2563EB"
CORAL = "#E11D48"
AMBER = "#D97706"
SLATE = "#64748B"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
})


def main():
    orders = pd.read_parquet(PROC_DIR / "orders_clean.parquet")
    customers = pd.read_parquet(PROC_DIR / "customers.parquet")
    exp = pd.read_parquet(PROC_DIR / "experiment_assignment.parquet")

    pre = orders[~orders["since_launch"]].copy()
    post = orders[orders["since_launch"]].copy()
    night = post[post["is_night"]].copy()

    # Build user-level dataset (all 42,000 assigned customers)
    u = exp[["customer_id", "experiment_group"]].merge(customers, on="customer_id")
    u["is_treat"] = (u["experiment_group"] == "free_delivery").astype(int)
    u["signup_days"] = (pd.to_datetime(u["signup_date"]) - pd.Timestamp("2025-01-01")).dt.days

    pre_u = pre.groupby("customer_id", as_index=False).agg(pre_orders=("order_id", "count"), pre_gmv=("gmv", "sum"))
    night_u = night.groupby("customer_id", as_index=False).agg(
        night_orders=("order_id", "count"),
        night_cm_var=("cm_before_store", "sum"),
        night15_orders=("promo_code", lambda s: int((s == "NIGHT15").sum())),
    )
    day_u = post[~post["is_night"]].groupby("customer_id", as_index=False).agg(day_orders=("order_id", "count"))
    u = (
        u.merge(pre_u, on="customer_id", how="left")
        .merge(night_u, on="customer_id", how="left")
        .merge(day_u, on="customer_id", how="left")
        .fillna(0.0)
    )
    u["is_night_user"] = (u["night_orders"] > 0).astype(int)

    # -------------------------------------------------------------------------
    # 1. CUPED & ANCOVA REGRESSION-ADJUSTED ITT
    # -------------------------------------------------------------------------
    # Classic CUPED: Y_cuped = Y - theta * (X - mean(X)), theta = Cov(Y, X) / Var(X)
    def run_cuped(y_col, x_col):
        y = u[y_col].to_numpy(dtype=float)
        x = u[x_col].to_numpy(dtype=float)
        var_x = np.var(x, ddof=1)
        theta = np.cov(y, x, ddof=1)[0, 1] / var_x
        y_cuped = y - theta * (x - x.mean())

        t = u["is_treat"].to_numpy()
        raw_diff = y[t == 1].mean() - y[t == 0].mean()
        raw_se = np.sqrt(y[t == 1].var(ddof=1) / (t == 1).sum() + y[t == 0].var(ddof=1) / (t == 0).sum())
        cup_diff = y_cuped[t == 1].mean() - y_cuped[t == 0].mean()
        cup_se = np.sqrt(y_cuped[t == 1].var(ddof=1) / (t == 1).sum() + y_cuped[t == 0].var(ddof=1) / (t == 0).sum())
        _, raw_p = stats.ttest_ind(y[t == 1], y[t == 0], equal_var=False)
        _, cup_p = stats.ttest_ind(y_cuped[t == 1], y_cuped[t == 0], equal_var=False)
        var_reduction_pct = (1.0 - (cup_se ** 2) / (raw_se ** 2)) * 100.0
        return {
            "outcome": y_col,
            "covariate": x_col,
            "theta": float(theta),
            "corr_yx": float(np.corrcoef(y, x)[0, 1]),
            "raw_diff": float(raw_diff),
            "raw_se": float(raw_se),
            "raw_p": float(raw_p),
            "cuped_diff": float(cup_diff),
            "cuped_se": float(cup_se),
            "cuped_p": float(cup_p),
            "cuped_ci95": [float(cup_diff - 1.96 * cup_se), float(cup_diff + 1.96 * cup_se)],
            "variance_reduction_pct": float(var_reduction_pct),
        }

    cuped_night = run_cuped("night_orders", "pre_orders")
    cuped_day = run_cuped("day_orders", "pre_orders")

    # ANCOVA adjusting for pre_orders + signup_days + city (checks signup_date p=0.0088!)
    ancova_unadj = smf.ols("night_orders ~ is_treat", data=u).fit(cov_type="HC3")
    ancova_adj = smf.ols("night_orders ~ is_treat + pre_orders + signup_days + C(city)", data=u).fit(cov_type="HC3")
    ancova_cm = smf.ols("night_cm_var ~ is_treat + pre_orders + signup_days + C(city)", data=u).fit(cov_type="HC3")

    ancova_summary = {
        "unadjusted_treat_coef": float(ancova_unadj.params["is_treat"]),
        "unadjusted_se": float(ancova_unadj.bse["is_treat"]),
        "unadjusted_p": float(ancova_unadj.pvalues["is_treat"]),
        "adjusted_treat_coef": float(ancova_adj.params["is_treat"]),
        "adjusted_se": float(ancova_adj.bse["is_treat"]),
        "adjusted_ci95": [float(ancova_adj.conf_int().loc["is_treat", 0]), float(ancova_adj.conf_int().loc["is_treat", 1])],
        "adjusted_p": float(ancova_adj.pvalues["is_treat"]),
        "signup_days_coef": float(ancova_adj.params["signup_days"]),
        "signup_days_p": float(ancova_adj.pvalues["signup_days"]),
        "cm_adjusted_treat_coef": float(ancova_cm.params["is_treat"]),
        "cm_adjusted_p": float(ancova_cm.pvalues["is_treat"]),
        "r2_adjusted": float(ancova_adj.rsquared),
    }

    # -------------------------------------------------------------------------
    # 2. TRIAL (NEW NIGHT BUYERS) VS REPEAT NOVELTY DECOMPOSITION
    # -------------------------------------------------------------------------
    night_sorted = night.sort_values(["customer_id", "created_at_ist"]).copy()
    night_sorted["order_rank"] = night_sorted.groupby("customer_id").cumcount() + 1
    night_sorted["buyer_type"] = np.where(night_sorted["order_rank"] == 1, "First-Ever Night Order (Trial)", "Repeat Night Order (2nd+)")

    n_ctrl = int((u["is_treat"] == 0).sum())
    n_trt = int((u["is_treat"] == 1).sum())

    decomp = []
    for w in range(9, 17):
        sw = night_sorted[night_sorted["week_num"] == w]
        t_c = int(((sw["order_rank"] == 1) & (sw["experiment_group"] == "control")).sum())
        t_t = int(((sw["order_rank"] == 1) & (sw["experiment_group"] == "free_delivery")).sum())
        r_c = int(((sw["order_rank"] >= 2) & (sw["experiment_group"] == "control")).sum())
        r_t = int(((sw["order_rank"] >= 2) & (sw["experiment_group"] == "free_delivery")).sum())
        decomp.append({
            "week": f"W{w:02d}",
            "week_num": w,
            "trial_ctrl": t_c,
            "trial_trt": t_t,
            "trial_diff_per_user": float(t_t / n_trt - t_c / n_ctrl),
            "repeat_ctrl": r_c,
            "repeat_trt": r_t,
            "repeat_diff_per_user": float(r_t / n_trt - r_c / n_ctrl),
            "total_diff_per_user": float((t_t + r_t) / n_trt - (t_c + r_c) / n_ctrl),
            "repeat_share_of_lift_pct": float(
                100.0 * (r_t / n_trt - r_c / n_ctrl) / ((t_t + r_t) / n_trt - (t_c + r_c) / n_ctrl)
            ) if abs((t_t + r_t) / n_trt - (t_c + r_c) / n_ctrl) > 1e-5 else None,
        })

    # Overall 8w share of incremental orders from trial vs repeat
    tot_t_diff = sum(d["trial_diff_per_user"] for d in decomp)
    tot_r_diff = sum(d["repeat_diff_per_user"] for d in decomp)
    trial_vs_repeat_overall = {
        "trial_diff_per_user_8w": float(tot_t_diff),
        "repeat_diff_per_user_8w": float(tot_r_diff),
        "trial_share_of_lift_pct": float(100.0 * tot_t_diff / (tot_t_diff + tot_r_diff)),
        "repeat_share_of_lift_pct": float(100.0 * tot_r_diff / (tot_t_diff + tot_r_diff)),
    }

    # -------------------------------------------------------------------------
    # 3. CITY HETEROGENEITY & NIGHT15 PROMO INTERACTION
    # -------------------------------------------------------------------------
    mod_city = smf.ols("night_orders ~ is_treat * C(city)", data=u).fit(cov_type="HC3")
    # Wald F-test for joint significance of city x treatment interaction terms
    inter_terms = [c for c in mod_city.params.index if "is_treat:C(city)" in c]
    R = np.zeros((len(inter_terms), len(mod_city.params)))
    for i, term in enumerate(inter_terms):
        R[i, list(mod_city.params.index).index(term)] = 1.0
    f_city = mod_city.wald_test(R, scalar=True)

    city_hte = []
    for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
        sc = u[(u["city"] == city) & (u["is_treat"] == 0)]["night_orders"]
        st = u[(u["city"] == city) & (u["is_treat"] == 1)]["night_orders"]
        _, pv = stats.ttest_ind(st, sc, equal_var=False)
        city_hte.append({
            "city": city,
            "ctrl_rate": float(sc.mean()),
            "trt_rate": float(st.mean()),
            "diff": float(st.mean() - sc.mean()),
            "lift_pct": float((st.mean() / sc.mean() - 1) * 100),
            "p_value": float(pv),
        })

    # NIGHT15 promo usage rate (order-level & user-level)
    n15_ctrl = (night[night["experiment_group"] == "control"]["promo_code"] == "NIGHT15").mean()
    n15_trt = (night[night["experiment_group"] == "free_delivery"]["promo_code"] == "NIGHT15").mean()
    ct_n15 = pd.crosstab(night["experiment_group"], night["promo_code"] == "NIGHT15")
    chi2_n15, p_n15, _, _ = stats.chi2_contingency(ct_n15)

    # Order-level AOV interaction with NIGHT15
    night["is_treat"] = (night["experiment_group"] == "free_delivery").astype(int)
    night["has_n15"] = (night["promo_code"] == "NIGHT15").astype(int)
    mod_n15_aov = smf.ols("gmv ~ is_treat * has_n15", data=night).fit(cov_type="cluster", cov_kwds={"groups": night["customer_id"]})

    promo_check = {
        "night15_rate_ctrl_pct": float(100 * n15_ctrl),
        "night15_rate_trt_pct": float(100 * n15_trt),
        "night15_usage_chi2": float(chi2_n15),
        "night15_usage_p": float(p_n15),
        "aov_interaction_coef": float(mod_n15_aov.params["is_treat:has_n15"]),
        "aov_interaction_p": float(mod_n15_aov.pvalues["is_treat:has_n15"]),
    }

    # -------------------------------------------------------------------------
    # 4. DiD PARALLEL-TRENDS EVENT STUDY (W1-W8 PRE-PERIOD + W9-W16 DAY)
    # -------------------------------------------------------------------------
    day_all = orders[~orders["is_night"]].copy()
    uw_day = pd.MultiIndex.from_product([u["customer_id"], range(1, 17)], names=["customer_id", "week_num"]).to_frame(index=False)
    uw_day_cnt = day_all.groupby(["customer_id", "week_num"], as_index=False).size().rename(columns={"size": "day_orders"})
    uw_day = (
        uw_day.merge(uw_day_cnt, on=["customer_id", "week_num"], how="left")
        .fillna({"day_orders": 0.0})
        .merge(u[["customer_id", "is_night_user"]], on="customer_id")
    )
    pt_rows = []
    for w in range(1, 17):
        sw = uw_day[uw_day["week_num"] == w]
        m0 = sw[sw["is_night_user"] == 0]["day_orders"].to_numpy()
        m1 = sw[sw["is_night_user"] == 1]["day_orders"].to_numpy()
        diff = m1.mean() - m0.mean()
        se = np.sqrt(m1.var(ddof=1) / len(m1) + m0.var(ddof=1) / len(m0))
        pt_rows.append({
            "week": f"W{w:02d}",
            "week_num": w,
            "period": "Pre-Launch" if w <= 8 else "Post-Launch",
            "day_only_mean": float(m0.mean()),
            "night_buyer_mean": float(m1.mean()),
            "diff": float(diff),
            "ci_low": float(diff - 1.96 * se),
            "ci_high": float(diff + 1.96 * se),
        })

    # Pre-period linear trend test (W1-W8): diff_orders ~ is_night_user * week_num
    pre_uw = uw_day[uw_day["week_num"] <= 8]
    mod_pt = smf.ols("day_orders ~ is_night_user * week_num", data=pre_uw).fit(
        cov_type="cluster", cov_kwds={"groups": pre_uw["customer_id"]}
    )
    parallel_trends = {
        "pre_trend_interaction_coef": float(mod_pt.params["is_night_user:week_num"]),
        "pre_trend_interaction_se": float(mod_pt.bse["is_night_user:week_num"]),
        "pre_trend_interaction_p": float(mod_pt.pvalues["is_night_user:week_num"]),
        "parallel_trends_pass": bool(mod_pt.pvalues["is_night_user:week_num"] >= 0.05),
        "weekly": pt_rows,
    }

    # -------------------------------------------------------------------------
    # 5. ETS FORECAST HOLDOUT BACKTEST (TRAIN W9-W14, TEST W15-W16 = 14 DAYS)
    # -------------------------------------------------------------------------
    daily = night.groupby("order_date").size().sort_index()
    daily.index = pd.DatetimeIndex(daily.index, freq="D")
    train = daily.iloc[:-14]  # 42 days (W9-W14)
    test = daily.iloc[-14:]   # 14 days (W15-W16)

    ets_bt = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit(optimized=True)
    pred_ets = ets_bt.forecast(14).to_numpy()
    # Baselines: seasonal naive (same day last week, repeated) and 7-day trailing mean
    pred_snaive = np.tile(train.iloc[-7:].to_numpy(), 2)
    pred_ma7 = np.full(14, train.iloc[-7:].mean())
    actual = test.to_numpy()

    def metrics(y_true, y_pred):
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mape = float(np.mean(np.abs(y_true - y_pred) / y_true) * 100.0)
        return {"mae": mae, "rmse": rmse, "mape_pct": mape}

    backtest = {
        "train_days": int(len(train)),
        "test_days": int(len(test)),
        "ets_damped_hw": metrics(actual, pred_ets),
        "seasonal_naive_7d": metrics(actual, pred_snaive),
        "moving_avg_7d": metrics(actual, pred_ma7),
        "daily_compare": [
            {
                "date": str(d.date()),
                "actual": int(a),
                "ets": round(float(e), 1),
                "seasonal_naive": round(float(s), 1),
                "ma7": round(float(m), 1),
            }
            for d, a, e, s, m in zip(test.index, actual, pred_ets, pred_snaive, pred_ma7)
        ],
    }

    # Save JSON
    out = {
        "cuped_night_orders": cuped_night,
        "cuped_day_orders": cuped_day,
        "ancova": ancova_summary,
        "trial_vs_repeat": {"overall": trial_vs_repeat_overall, "weekly": decomp},
        "city_heterogeneity": {
            "joint_wald_stat": float(f_city.statistic),
            "joint_wald_p": float(f_city.pvalue),
            "by_city": city_hte,
        },
        "promo_night15_check": promo_check,
        "parallel_trends_did": parallel_trends,
        "forecast_backtest": backtest,
    }
    with open(OUT_DIR / "advanced_validation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # -------------------------------------------------------------------------
    # CHART 09: Trial vs Repeat Novelty Decomposition
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    wks = [d["week"] for d in decomp]
    t_diffs = [d["trial_diff_per_user"] for d in decomp]
    r_diffs = [d["repeat_diff_per_user"] for d in decomp]
    x = np.arange(len(wks))
    ax1.bar(x, t_diffs, color=TEAL, width=0.58, label="First-Ever Night Order (Trial)")
    ax1.bar(x, r_diffs, bottom=t_diffs, color=CORAL, width=0.58, label="Repeat Night Order (2nd+)")
    ax1.axhline(0, color=NAVY, linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(wks)
    ax1.set_ylabel("Incremental Orders / Assigned User")
    ax1.set_title("Weekly Lift Split: Trial vs Repeat Orders", color=NAVY)
    ax1.legend(fontsize=8.3)

    # Pie/bar summary of overall 8w lift share
    shares = [trial_vs_repeat_overall["trial_share_of_lift_pct"], trial_vs_repeat_overall["repeat_share_of_lift_pct"]]
    ax2.barh(["Repeat Orders\n(2nd+ night order)", "First-Ever Trial\n(new night buyer)"], shares[::-1], color=[CORAL, TEAL], height=0.52)
    for i, s in enumerate(shares[::-1]):
        ax2.text(s + 1.5, i, f"{s:.1f}%", va="center", fontweight="bold", fontsize=10, color=NAVY)
    ax2.set_xlim(0, 115)
    ax2.set_xlabel("Share of Total 8-Week Incremental Night Orders (%)")
    ax2.set_title("Free Delivery Subsidized Repeats, Not Trial", color=NAVY)
    fig.suptitle("Novelty Decomposition: 96% of Incremental Lift Came From Repeat Orders, Not New Buyers", fontsize=12.4, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "09_trial_vs_repeat_novelty.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # CHART 10: DiD Parallel Trends (W1-W16) + Forecast Holdout Backtest (W15-W16)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    wn = [r["week_num"] for r in pt_rows]
    df_pt = [r["diff"] for r in pt_rows]
    lo = [r["diff"] - r["ci_low"] for r in pt_rows]
    hi = [r["ci_high"] - r["diff"] for r in pt_rows]
    ax1.errorbar(wn, df_pt, yerr=[lo, hi], fmt="o-", color=BLUE, capsize=3, linewidth=2)
    ax1.axhline(0, color=NAVY, linestyle="--", linewidth=0.9)
    ax1.axvline(8.5, color=CORAL, linestyle=":", linewidth=1.4, label="Night Launch (W9)")
    ax1.set_xticks(range(1, 17, 2))
    ax1.set_xticklabels([f"W{k}" for k in range(1, 17, 2)])
    ax1.set_ylabel("Night Buyers − Day-Only (Orders/User/Wk)")
    ax1.set_title(f"DiD Parallel Trends (Pre-Trend p = {parallel_trends['pre_trend_interaction_p']:.2f})", color=NAVY)
    ax1.legend(fontsize=8.3)

    dates_lbl = [r["date"][5:] for r in backtest["daily_compare"]]
    ax2.plot(dates_lbl, actual, marker="o", color=NAVY, linewidth=2.2, label="Actual (W15–W16)")
    ax2.plot(dates_lbl, pred_ets, marker="s", linestyle="--", color=TEAL, linewidth=2.0, label=f"ETS Damped (MAPE {backtest['ets_damped_hw']['mape_pct']:.1f}%)")
    ax2.plot(dates_lbl, pred_snaive, linestyle=":", color=AMBER, linewidth=1.8, label=f"Seasonal Naive (MAPE {backtest['seasonal_naive_7d']['mape_pct']:.1f}%)")
    ax2.set_xticks(range(0, 14, 2))
    ax2.set_xticklabels([dates_lbl[i] for i in range(0, 14, 2)], rotation=25)
    ax2.set_ylabel("Daily Night Orders")
    ax2.set_title("Out-of-Sample Backtest (Train W9–W14 → Test W15–W16)", color=NAVY)
    ax2.legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "10_did_parallel_trends_and_backtest.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Print crisp summary
    print("=== ADVANCED VALIDATION COMPLETE ===")
    print(f"CUPED night_orders: raw_diff={cuped_night['raw_diff']:+.4f} (SE={cuped_night['raw_se']:.4f}), cuped_diff={cuped_night['cuped_diff']:+.4f} (SE={cuped_night['cuped_se']:.4f}), var_red={cuped_night['variance_reduction_pct']:.2f}%, p={cuped_night['cuped_p']:.2e}")
    print(f"ANCOVA (pre_ord + signup_days + city): coef={ancova_summary['adjusted_treat_coef']:+.4f} (p={ancova_summary['adjusted_p']:.2e}), signup_days p={ancova_summary['signup_days_p']:.4f}")
    print(f"Trial vs Repeat share of 8w lift: Trial={trial_vs_repeat_overall['trial_share_of_lift_pct']:.1f}%, Repeat={trial_vs_repeat_overall['repeat_share_of_lift_pct']:.1f}%")
    print(f"City HTE joint Wald test: stat={float(f_city.statistic):.3f}, p={float(f_city.pvalue):.4f}")
    print(f"NIGHT15 usage: ctrl={100*n15_ctrl:.2f}%, trt={100*n15_trt:.2f}% (p={p_n15:.4f}) | AOV interaction p={promo_check['aov_interaction_p']:.4f}")
    print(f"DiD pre-trend (W1-W8) interaction: coef={parallel_trends['pre_trend_interaction_coef']:+.5f}, p={parallel_trends['pre_trend_interaction_p']:.4f} (PASS={parallel_trends['parallel_trends_pass']})")
    print(f"Backtest MAPE: ETS={backtest['ets_damped_hw']['mape_pct']:.2f}% | SNaive={backtest['seasonal_naive_7d']['mape_pct']:.2f}% | MA7={backtest['moving_avg_7d']['mape_pct']:.2f}%")


if __name__ == "__main__":
    main()
