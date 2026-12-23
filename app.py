"""
Zippto Night Owl - Interactive Executive Dashboard & "Ask the Data" Chat
========================================================================
Run locally:  streamlit run app.py
"""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"

st.set_page_config(
    page_title="Zippto Night Owl · Unit Economics & Experiment",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean executive CSS
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
      }
      div[data-testid="stMetricLabel"] p { font-size: 0.82rem; font-weight: 600; color: #475569; }
      div[data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 700; color: #0F172A; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data():
    orders = pd.read_parquet(PROC_DIR / "orders_clean.parquet")
    store_nights = pd.read_parquet(PROC_DIR / "store_nights.parquet")
    exp = pd.read_parquet(PROC_DIR / "experiment_assignment.parquet")
    with open(OUT_DIR / "analysis_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    return orders, store_nights, exp, results


@st.cache_resource(show_spinner=False)
def get_duckdb():
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE VIEW orders_clean AS SELECT * FROM read_parquet('{(PROC_DIR / 'orders_clean.parquet').as_posix()}')")
    con.execute(f"CREATE VIEW store_nights AS SELECT * FROM read_parquet('{(PROC_DIR / 'store_nights.parquet').as_posix()}')")
    con.execute(f"CREATE VIEW experiment_assignment AS SELECT * FROM read_parquet('{(PROC_DIR / 'experiment_assignment.parquet').as_posix()}')")
    return con


orders, store_nights, exp, results = load_data()
con = get_duckdb()

# ============================================================================
# SIDEBAR FILTERS
# ============================================================================
st.sidebar.title("🦉 Zippto Night Owl")
st.sidebar.caption("India AI Open · Data Analyst (Build)")

since_launch_only = st.sidebar.toggle("Since Launch only (W9–W16)", value=True)
week_min, week_max = (9, 16) if since_launch_only else (1, 16)
week_range = st.sidebar.slider("Week Range", min_value=1, max_value=16, value=(week_min, week_max))

all_cities = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities)

all_bands = ["00-04 Night", "06-12 Morning", "12-17 Afternoon", "17-22 Evening", "22-24 Late Eve"]
sel_bands = st.sidebar.multiselect("Hour Band (IST)", all_bands, default=all_bands)

all_groups = ["control", "free_delivery"]
sel_groups = st.sidebar.multiselect("Experiment Group", all_groups, default=all_groups)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Definitions**\n"
    "- **Night**: 00:00–03:59 IST\n"
    "- **Launch**: 28 Sep 2026 (W9)\n"
    "- **Net Rev**: `22%×(GMV−disc)+fee`\n"
    "- **Night Store**: ₹2,300/store-night"
)

if not sel_cities or not sel_bands or not sel_groups:
    st.warning("Select at least one city, hour band, and experiment group in the sidebar.")
    st.stop()

# Filter orders
df = orders[
    (orders["week_num"].between(week_range[0], week_range[1]))
    & (orders["city"].isin(sel_cities))
    & (orders["hour_band"].isin(sel_bands))
    & (orders["experiment_group"].isin(sel_groups))
].copy()

# Filter store-nights (applies ONLY when Night band is included and post-launch weeks selected)
include_night = "00-04 Night" in sel_bands
is_full_exp_slice = set(sel_groups) == set(all_groups)
if include_night and week_range[1] >= 9:
    sn_sub = store_nights[
        (store_nights["week_num"].between(max(9, week_range[0]), week_range[1]))
        & (store_nights["city"].isin(sel_cities))
    ]
    fixed_store_cost = float(sn_sub["night_store_cost"].sum())
else:
    fixed_store_cost = 0.0

# Header
st.title("Zippto Night Owl: Are Late-Night Orders Making or Losing Money?")
st.caption(
    "Bottom line: **Night orders lose -₹21.52/order (-₹6.32L over 8 weeks)** due to fixed store-night costs (₹70.23/order) "
    "and the ₹0 free-delivery subsidy whose lift **collapsed from +36.6% (W9) to 0.0% (W16)**. "
    "Ending free delivery + consolidating Gurugram & Hyderabad (4→2 night stores) flips nights **profitable (+₹0.88L to +₹3.09L / 8 weeks)**."
)

# ============================================================================
# KPI ROW
# ============================================================================
n_orders = len(df)
if n_orders == 0:
    st.warning("No orders match the current filters.")
    st.stop()

net_gmv = df["net_gmv"].sum()
aov = df["gmv"].mean()
on_time_pct = 100.0 * df["on_time"].mean()
refund_rate = 100.0 * df["refund_gmv"].sum() / df["gmv"].sum()

cust_counts = df.groupby("customer_id").size()
repeat_rate = 100.0 * (cust_counts >= 2).mean() if len(cust_counts) > 0 else 0.0

cm_var_total = df["cm_before_store"].sum()
if is_full_exp_slice:
    cm_per_order = (cm_var_total - fixed_store_cost) / n_orders
    cm_label = "Net CM / Order"
    cm_help = "Includes ₹2,300/store-night fixed cost across all selected cities & post-launch weeks (incl. zero-order store-nights)."
else:
    cm_per_order = cm_var_total / n_orders
    cm_label = "Variable CM / Order*"
    cm_help = "Filtered to a single experiment group — fixed night store cost is shared across both groups, so variable CM (before store cost) is shown."

k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
k1.metric("Orders", f"{n_orders:,}")
k2.metric("Net GMV", f"₹{net_gmv/1e6:.2f}M")
k3.metric("AOV (GMV)", f"₹{aov:,.0f}")
k4.metric(cm_label, f"₹{cm_per_order:,.2f}", help=cm_help)
k5.metric("Repeat Rate", f"{repeat_rate:.1f}%")
k6.metric("On-Time %", f"{on_time_pct:.1f}%")
k7.metric("Refund Rate", f"{refund_rate:.2f}%")

if not is_full_exp_slice and include_night:
    st.info("*Single experiment group selected: fixed store-night costs are shared across control & treatment users, so CM shown above is **variable CM before fixed store cost**.")

# ============================================================================
# TABS
# ============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview & Drill-Down",
    "💰 Unit Economics",
    "🧪 Experiment & Novelty",
    "🧹 Data Quality & 12 Qs",
    "🚀 Bonus: Habit & Forecast",
    "💬 Ask the Data",
])

# ----------------------------------------------------------------------------
# TAB 1: EXECUTIVE OVERVIEW & DRILL-DOWN
# ----------------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        wk_agg = (
            df.groupby(["week_num", "week_label", "day_part"], as_index=False)
            .agg(orders=("order_id", "count"), gmv=("net_gmv", "sum"))
            .sort_values("week_num")
        )
        fig_wk = px.bar(
            wk_agg,
            x="week_label",
            y="orders",
            color="day_part",
            title="Weekly Delivered Orders (Day vs Night)",
            color_discrete_map={"Night (00-04)": "#E11D48", "Day (06-24)": "#1B2A4A"},
            labels={"week_label": "Week", "orders": "Orders", "day_part": "Segment"},
        )
        fig_wk.update_layout(height=360, legend_title_text="")
        st.plotly_chart(fig_wk, use_container_width=True)

    with c2:
        city_agg = df.groupby("city", as_index=False).agg(
            orders=("order_id", "count"),
            net_gmv=("net_gmv", "sum"),
            aov=("gmv", "mean"),
            cm_var=("cm_before_store", "sum"),
            on_time=("on_time", "mean"),
        )
        if is_full_exp_slice and include_night and week_range[1] >= 9:
            sn_c = store_nights[
                (store_nights["week_num"].between(max(9, week_range[0]), week_range[1]))
                & (store_nights["city"].isin(sel_cities))
            ].groupby("city", as_index=False)["night_store_cost"].sum()
            city_agg = city_agg.merge(sn_c, on="city", how="left").fillna({"night_store_cost": 0.0})
            city_agg["cm_per_order"] = (city_agg["cm_var"] - city_agg["night_store_cost"]) / city_agg["orders"]
        else:
            city_agg["cm_per_order"] = city_agg["cm_var"] / city_agg["orders"]
        city_agg = city_agg.sort_values("cm_per_order")
        fig_city = px.bar(
            city_agg,
            x="cm_per_order",
            y="city",
            orientation="h",
            title=f"{cm_label} by City",
            color="cm_per_order",
            color_continuous_scale=["#E11D48", "#FDE68A", "#0D9488"],
            color_continuous_midpoint=0,
            text_auto=".2f",
            labels={"cm_per_order": "₹ per Order", "city": ""},
        )
        fig_city.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig_city, use_container_width=True)

    st.subheader("Interactive Drill-Down: City → Store → Hour → Order Sample")
    dd_c1, dd_c2, dd_c3 = st.columns(3)
    dd_city = dd_c1.selectbox("Drill-down City", ["All Selected"] + sorted(df["city"].unique().tolist()))
    df_dd = df if dd_city == "All Selected" else df[df["city"] == dd_city]
    dd_store = dd_c2.selectbox("Drill-down Store", ["All Stores"] + sorted(df_dd["store_id"].unique().tolist()))
    df_dd = df_dd if dd_store == "All Stores" else df_dd[df_dd["store_id"] == dd_store]
    dd_hour = dd_c3.selectbox("Drill-down Hour (IST)", ["All Hours"] + [int(h) for h in sorted(df_dd["hour"].unique())])
    df_dd = df_dd if dd_hour == "All Hours" else df_dd[df_dd["hour"] == dd_hour]

    store_tbl = (
        df_dd.groupby(["city", "store_id", "night_enabled"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            net_gmv=("net_gmv", "sum"),
            aov=("gmv", "mean"),
            cm_var_per_ord=("cm_before_store", "mean"),
            on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
            refund_pct=("refund_gmv", lambda s: 100.0 * s.sum()),
        )
    )
    gmv_by_s = df_dd.groupby("store_id")["gmv"].sum().to_dict()
    store_tbl["refund_pct"] = store_tbl.apply(lambda r: r["refund_pct"] / gmv_by_s[r["store_id"]], axis=1)
    st.dataframe(store_tbl.sort_values("orders", ascending=False), use_container_width=True, hide_index=True)

    with st.expander(f"Inspect Sample Order Rows (showing up to 200 of {len(df_dd):,} matching orders)"):
        sample_cols = [
            "order_id", "created_at_ist", "city", "store_id", "hour_band",
            "experiment_group", "gmv", "discount", "delivery_fee", "refund_gmv",
            "rider_cost_per_order", "cm_before_store", "promised_minutes", "delivered_minutes", "on_time",
        ]
        st.dataframe(df_dd[sample_cols].head(200), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# TAB 2: UNIT ECONOMICS
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Contribution Margin Waterfall (Post-Launch W9–W16)")
    ue = results["unit_economics"]
    col_n, col_d = st.columns(2)
    for col, key, title in [(col_n, "night", "Night Orders (00:00–04:00 IST)"), (col_d, "day", "Day Orders (06:00–24:00 IST)")]:
        seg = ue["overall"][key]
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["relative", "relative", "total", "relative", "relative", "relative", "total"],
                x=["22% Goods Margin", "Delivery Fee", "Net Revenue", "Rider Cost", "Packaging", "Night Store Cost", "Net CM / Order"],
                y=[
                    seg["goods_margin_per_order"],
                    seg["delivery_fee_per_order"],
                    0,
                    -seg["rider_cost_per_order"],
                    -seg["packaging_cost_per_order"],
                    -seg["night_store_cost_per_order"],
                    0,
                ],
                text=[
                    f"+₹{seg['goods_margin_per_order']:.1f}",
                    f"+₹{seg['delivery_fee_per_order']:.1f}",
                    f"₹{seg['net_revenue_per_order']:.1f}",
                    f"-₹{seg['rider_cost_per_order']:.1f}",
                    f"-₹{seg['packaging_cost_per_order']:.1f}",
                    f"-₹{seg['night_store_cost_per_order']:.1f}",
                    f"₹{seg['cm_net_per_order']:.2f}",
                ],
                textposition="outside",
                increasing={"marker": {"color": "#0D9488"}},
                decreasing={"marker": {"color": "#E11D48"}},
                totals={"marker": {"color": "#1B2A4A" if seg["cm_net_per_order"] >= 0 else "#BE123C"}},
            )
        )
        fig_wf.update_layout(title=title, height=390, yaxis_title="₹ per Order")
        col.plotly_chart(fig_wf, use_container_width=True)

    c_hb, c_nh = st.columns(2)
    with c_hb:
        hb_df = pd.DataFrame(ue["by_hour_band"])
        fig_hb = px.bar(
            hb_df, x="hour_band", y="cm_net_per_order", text_auto=".2f",
            title="Net CM per Order by Hour Band",
            color="cm_net_per_order", color_continuous_scale=["#E11D48", "#0D9488"], color_continuous_midpoint=0,
            labels={"hour_band": "", "cm_net_per_order": "₹ per Order"},
        )
        fig_hb.update_layout(height=340, coloraxis_showscale=False)
        st.plotly_chart(fig_hb, use_container_width=True)

    with c_nh:
        nh_df = pd.DataFrame(ue["by_night_hour"])
        fig_nh = go.Figure()
        fig_nh.add_bar(x=nh_df["hour"], y=nh_df["orders"], name="Orders", marker_color="#93C5FD")
        fig_nh.add_scatter(x=nh_df["hour"], y=nh_df["cm_net_per_order"], name="CM/ord (1/4 cost prorated)", yaxis="y2", mode="lines+markers+text", text=[f"₹{v:.0f}" for v in nh_df["cm_net_per_order"]], textposition="top center", line=dict(color="#E11D48", width=3))
        fig_nh.update_layout(
            title="Inside Night Window (00:00–04:00 IST)",
            height=340,
            yaxis=dict(title="Orders"),
            yaxis2=dict(title="₹/Order (prorated)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_nh, use_container_width=True)

    st.subheader("Night City Economics & Refund Sensitivity")
    cn_df = pd.DataFrame(ue["by_city_night"])[[
        "city", "orders", "orders_per_store_night", "cm_before_store_per_order",
        "night_store_cost_per_order", "cm_net_per_order", "cm_net_ref_adj_per_order",
        "total_cm_net", "control_cm_var_per_order", "control_breakeven_orders_per_sn",
    ]].rename(columns={
        "orders_per_store_night": "Ord / Store-Night",
        "cm_before_store_per_order": "Var CM / Ord (₹)",
        "night_store_cost_per_order": "Store Cost / Ord (₹)",
        "cm_net_per_order": "Net CM / Ord [A]",
        "cm_net_ref_adj_per_order": "Net CM / Ord [B: ref-adj]",
        "total_cm_net": "Total 8w CM (₹)",
        "control_cm_var_per_order": "Var CM @ ₹25 Fee",
        "control_breakeven_orders_per_sn": "Breakeven Ord/SN (@ ₹25)",
    })
    st.dataframe(cn_df, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# TAB 3: EXPERIMENT & NOVELTY
# ----------------------------------------------------------------------------
with tab3:
    ex = results["experiment"]
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("SRM Check (p-value)", f"{ex['srm']['p_value']:.4f}", delta="Balanced (PASS)")
    e2.metric("8w Avg Night Lift", "+14.85%", delta="95% boot CI: [+10.0%, +19.5%]")
    e3.metric("W16 Lift (Steady State)", "0.00%", delta="Novelty faded!", delta_color="inverse")
    e4.metric("Var CM / User Impact", "-30.96%", delta="-₹12.48 / user (p=5.5e-48)", delta_color="inverse")

    nov_df = pd.DataFrame(ex["weekly_novelty"])
    nc1, nc2 = st.columns(2)
    with nc1:
        fig_nr = go.Figure()
        fig_nr.add_scatter(x=nov_df["week"], y=nov_df["rate_trt"], name="Free Delivery (₹0)", mode="lines+markers", line=dict(color="#E11D48", width=3))
        fig_nr.add_scatter(x=nov_df["week"], y=nov_df["rate_ctrl"], name="Control (₹25)", mode="lines+markers", line=dict(color="#1B2A4A", width=3))
        fig_nr.update_layout(title="Night Orders per Assigned User by Week", height=360, yaxis_title="Orders / User")
        st.plotly_chart(fig_nr, use_container_width=True)

    with nc2:
        fig_nl = go.Figure()
        fig_nl.add_scatter(
            x=nov_df["week"], y=nov_df["lift_pct"],
            error_y=dict(type="data", symmetric=False, array=nov_df["lift_ci_high"] - nov_df["lift_pct"], arrayminus=nov_df["lift_pct"] - nov_df["lift_ci_low"]),
            mode="lines+markers", name="Weekly Lift % (95% CI)", line=dict(color="#2563EB", width=3),
        )
        fig_nl.add_hline(y=0, line_dash="dash", line_color="#1B2A4A")
        fig_nl.add_hline(y=14.85, line_dash="dot", line_color="#D97706", annotation_text="8w avg (+14.9%)")
        fig_nl.update_layout(title="Relative Lift Collapses from +36.6% to 0.0%", height=360, yaxis_title="Lift vs Control (%)")
        st.plotly_chart(fig_nl, use_container_width=True)

    st.subheader("Interactive Scenario Simulator (8-Week Night P&L)")
    sc1, sc2, sc3 = st.columns(3)
    fee_end = sc1.checkbox("End Free Delivery (charge ₹25 to all)", value=True)
    gh_stores = sc2.slider("Night Stores in Gurugram & Hyderabad (each)", 0, 4, 2)
    ret_gh = sc3.slider("Demand retention in GUR/HYD (%)", 50, 100, 90, step=5) / 100.0
    cut_3am = st.checkbox("Close 03:00–04:00 IST (only if shift cost prorates 25%)", value=False)

    city_exp_df = pd.DataFrame(results["unit_economics"]["by_city_exp_night"])
    sim_rows = []
    for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
        sub_c = city_exp_df[(city_exp_df["city"] == city) & (city_exp_df["experiment_group"] == "control")].iloc[0]
        sub_t = city_exp_df[(city_exp_df["city"] == city) & (city_exp_df["experiment_group"] == "free_delivery")].iloc[0]
        tot_u = sub_c["assigned_users"] + sub_t["assigned_users"]
        if fee_end:
            ords = tot_u * sub_c["orders_per_user"]
            cm_v = ords * sub_c["cm_var_per_order"]
        else:
            ords = sub_c["orders"] + sub_t["orders"]
            cm_v = sub_c["cm_var_total"] + sub_t["cm_var_total"]
        n_st = 4 if city in ["Bengaluru", "Mumbai"] else gh_stores
        if city in ["Gurugram", "Hyderabad"]:
            ret = 0.0 if n_st == 0 else (1.0 if n_st == 4 else ret_gh)
            ords *= ret
            cm_v *= ret
        sc_cost = n_st * 56 * 2300.0
        if cut_3am:
            ords *= 0.899
            cm_v *= 0.899
            sc_cost *= 0.75
        sim_rows.append({"City": city, "Stores": n_st, "Orders (8w)": round(ords), "Var CM (₹)": cm_v, "Store Cost (₹)": sc_cost, "Net CM (₹)": cm_v - sc_cost})
    sim_df = pd.DataFrame(sim_rows)
    tot_net_cm = sim_df["Net CM (₹)"].sum()
    tot_ord_sim = sim_df["Orders (8w)"].sum()
    st.metric(
        "Simulated 8-Week Night Net CM",
        f"₹{tot_net_cm/1e5:+.2f}L  (₹{tot_net_cm/max(1,tot_ord_sim):+.2f}/order)",
        delta=f"₹{(tot_net_cm - (-631513))/1e5:+.2f}L vs Status Quo (-₹6.32L)",
    )
    st.dataframe(sim_df, use_container_width=True, hide_index=True)

    st.subheader("Full ITT & Order-Level Experiment Table")
    itt_df = pd.DataFrame(ex["itt_metrics"] + [ex["conditional_frequency"]] + ex["order_level_metrics"])
    st.dataframe(itt_df, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# TAB 4: DATA QUALITY & 12 QUESTIONS
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("M1 · Data Quality Audit Funnel")
    dq = results["dq_audit"]
    funnel_df = pd.DataFrame([
        ("Raw orders.csv rows", dq["raw_rows"], "Includes duplicates, test orders, cancelled & refund rows"),
        ("After order_id deduplication", dq["after_dedup_rows"], f"Removed {dq['order_id_duplicate_rows_removed']:,} duplicates (exact drop_duplicates catches only {dq['exact_duplicate_rows']:,}!)"),
        ("After test order removal", dq["after_test_removal_rows"], f"Removed {dq['test_rows_removed_after_dedup']:,} QA test orders (is_test=True, C_TEST_QA, ₹1 GMV)"),
        ("After removing CANCELLED", dq["after_test_removal_rows"] - dq["cancelled_rows_removed"], f"Removed {dq['cancelled_rows_removed']:,} cancelled orders"),
        ("Clean DELIVERED orders (Q1)", dq["clean_delivered_orders"], f"Linked {dq['refund_rows_linked']:,} REFUNDED (-R) rows via base_order_id (exact +6h lag; {dq['refund_night_day_flip_count']:,} flip night/day!)"),
    ], columns=["Step", "Rows", "Issue & Fix"])
    st.dataframe(funnel_df, use_container_width=True, hide_index=True)

    st.subheader("M3 · The 12 Business Questions (DuckDB SQL + Verified Answers)")
    for qid, qobj in results["q12_sql_results"].items():
        with st.expander(f"{qid} · Answer Preview"):
            st.dataframe(pd.DataFrame(qobj["rows"]), use_container_width=True, hide_index=True)
            st.code(qobj["sql"], language="sql")

# ----------------------------------------------------------------------------
# TAB 5: BONUS — HABIT & FORECAST
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("Bonus 1 · Do Night Users Order More During the Day Too?")
    bh = results["bonus_day_habit"]
    b1, b2 = st.columns(2)
    b1.metric("Causal ITT (Day Orders / User)", f"{bh['causal_itt_day_orders']['lift_pct']:+.2f}%", delta=f"p = {bh['causal_itt_day_orders']['p_value']:.3f} (not sig.)")
    b2.metric("DiD Estimate (Night vs Day-only)", f"{bh['ols_did_orders_coef']:+.4f} ords", delta=f"p = {bh['ols_did_orders_p']:.3f} (not sig.)")

    dr_df = pd.DataFrame(bh["dose_response"])
    fig_dr = px.bar(dr_df, x="night_bucket", y="delta_orders", text_auto=".3f", title="Pre→Post Day Order Change by Night Usage", color="delta_orders", color_continuous_scale=["#E11D48", "#0D9488"], color_continuous_midpoint=0)
    fig_dr.update_layout(height=340, coloraxis_showscale=False, xaxis_title="", yaxis_title="Δ Day Orders / Customer")
    st.plotly_chart(fig_dr, use_container_width=True)

    st.subheader("Bonus 2 · 4-Week Night Demand Forecast (W17–W20)")
    bf = results["bonus_forecast"]
    fc_df = pd.DataFrame(bf["weekly"])
    hist_wk = pd.DataFrame(results["unit_economics"]["by_week_night"])[["week_num", "week", "orders"]]
    fig_fc = go.Figure()
    fig_fc.add_scatter(x=hist_wk["week"], y=hist_wk["orders"], name="Actual (W9–W16)", mode="lines+markers", line=dict(color="#1B2A4A", width=3))
    fig_fc.add_scatter(x=fc_df["week"], y=fc_df["status_quo_orders"], name="Forecast: Status Quo (ETS)", mode="lines+markers", line=dict(color="#2563EB", dash="dash", width=2.5))
    fig_fc.add_scatter(x=fc_df["week"], y=fc_df["no_subsidy_orders"], name="Forecast: End Free Delivery", mode="lines+markers", line=dict(color="#0D9488", dash="dash", width=2.5))
    fig_fc.update_layout(title=f"4w Total — Status Quo: {bf['total_4w_status_quo_orders']:,.0f} orders | No-Subsidy: {bf['total_4w_no_subsidy_orders']:,.0f} orders", height=360, yaxis_title="Weekly Night Orders")
    st.plotly_chart(fig_fc, use_container_width=True)
    st.dataframe(fc_df, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# TAB 6: BONUS — "ASK THE DATA" CHAT (DUCKDB SQL)
# ----------------------------------------------------------------------------
with tab6:
    st.subheader("Bonus 3 · Ask the Data (Live DuckDB SQL Assistant)")
    st.caption("Ask a natural-language question about Zippto Night Owl — runs deterministic, verifiable DuckDB SQL directly on the cleaned dataset (zero API key needed).")

    PRESETS = {
        "Which city loses the most per night order?": """
            SELECT o.city, COUNT(*) AS night_orders,
                   ROUND((SUM(o.cm_before_store) - c.sc)/COUNT(*), 2) AS cm_per_order,
                   ROUND(SUM(o.cm_before_store) - c.sc, 2) AS total_cm
            FROM orders_clean o
            JOIN (SELECT city, SUM(night_store_cost) AS sc FROM store_nights GROUP BY city) c ON o.city = c.city
            WHERE o.since_launch AND o.is_night
            GROUP BY o.city, c.sc ORDER BY cm_per_order ASC;""",
        "How does free delivery lift change by week?": """
            SELECT week_label,
                   ROUND(SUM(CASE WHEN experiment_group='control' THEN 1 ELSE 0 END)/20902.0, 4) AS ctrl_ord_per_user,
                   ROUND(SUM(CASE WHEN experiment_group='free_delivery' THEN 1 ELSE 0 END)/21098.0, 4) AS trt_ord_per_user,
                   ROUND(100.0*((SUM(CASE WHEN experiment_group='free_delivery' THEN 1 ELSE 0 END)/21098.0)
                     /(SUM(CASE WHEN experiment_group='control' THEN 1 ELSE 0 END)/20902.0)-1), 2) AS lift_pct
            FROM orders_clean WHERE since_launch AND is_night
            GROUP BY week_num, week_label ORDER BY week_num;""",
        "Which stores are closest to night breakeven?": """
            SELECT city, store_id, COUNT(*) AS night_orders,
                   ROUND(COUNT(*)/56.0, 1) AS ord_per_night,
                   ROUND(SUM(cm_before_store) - 56*2300, 2) AS net_cm_8w,
                   ROUND((SUM(cm_before_store) - 56*2300)/COUNT(*), 2) AS net_cm_per_ord
            FROM orders_clean WHERE since_launch AND is_night
            GROUP BY city, store_id ORDER BY net_cm_per_ord DESC;""",
        "Compare night vs day refund rate and on-time %": """
            SELECT day_part, COUNT(*) AS orders,
                   ROUND(AVG(gmv), 2) AS aov,
                   ROUND(100.0*AVG(CASE WHEN on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct,
                   ROUND(100.0*SUM(refund_gmv)/SUM(gmv), 2) AS refund_rate_gmv_pct
            FROM orders_clean WHERE since_launch
            GROUP BY day_part;""",
        "Show night orders and margin by hour (00-03 IST)": """
            SELECT hour, COUNT(*) AS orders, ROUND(AVG(gmv), 2) AS aov,
                   ROUND(AVG(cm_before_store), 2) AS var_cm_per_ord,
                   ROUND((SUM(cm_before_store) - 515200)/COUNT(*), 2) AS cm_per_ord_prorated_quarter
            FROM orders_clean WHERE since_launch AND is_night
            GROUP BY hour ORDER BY hour;""",
    }

    def nl_to_sql(q: str):
        ql = q.lower()
        if any(k in ql for k in ["week", "novelty", "trend", "decay", "lift"]):
            return PRESETS["How does free delivery lift change by week?"]
        if any(k in ql for k in ["store", "breakeven", "break-even"]):
            return PRESETS["Which stores are closest to night breakeven?"]
        if any(k in ql for k in ["refund", "on-time", "ontime", "sla", "late"]):
            return PRESETS["Compare night vs day refund rate and on-time %"]
        if any(k in ql for k in ["hour", "3am", "03", "midnight", "1am", "2am"]):
            return PRESETS["Show night orders and margin by hour (00-03 IST)"]
        if any(k in ql for k in ["promo", "discount", "night15", "save15"]):
            return """SELECT day_part, promo_code, COUNT(*) AS orders, ROUND(AVG(discount), 2) AS avg_disc, ROUND(AVG(gmv), 2) AS aov
                      FROM orders_clean WHERE since_launch GROUP BY day_part, promo_code ORDER BY day_part, orders DESC;"""
        if any(k in ql for k in ["day of week", "weekend", "friday", "saturday", "monday"]):
            return """SELECT day_of_week, COUNT(*) AS night_orders, ROUND(AVG(gmv), 2) AS aov, ROUND(AVG(cm_before_store), 2) AS var_cm
                      FROM orders_clean WHERE since_launch AND is_night GROUP BY day_of_week, day_num ORDER BY day_num;"""
        return PRESETS["Which city loses the most per night order?"]

    preset_pick = st.selectbox("Quick questions", ["-- Type your own below --"] + list(PRESETS.keys()))
    user_q = st.text_input("Ask a question about the data:", value="" if preset_pick.startswith("--") else preset_pick)

    if user_q.strip():
        sql_to_run = PRESETS.get(user_q, nl_to_sql(user_q)).strip()
        st.markdown("**Generated DuckDB SQL:**")
        edited_sql = st.text_area("Edit SQL if you'd like:", value=sql_to_run, height=130)
        if edited_sql.strip().lower().startswith("select"):
            try:
                res_df = con.execute(edited_sql.strip().rstrip(";")).fetchdf()
                st.dataframe(res_df, use_container_width=True, hide_index=True)
                num_cols = res_df.select_dtypes(include=[np.number]).columns.tolist()
                cat_cols = [c for c in res_df.columns if c not in num_cols]
                if cat_cols and num_cols and len(res_df) <= 30:
                    st.plotly_chart(px.bar(res_df, x=cat_cols[0], y=num_cols[-1], text_auto=".2f", color_discrete_sequence=["#0D9488"]), use_container_width=True)
            except Exception as e:
                st.error(f"SQL error: {e}")
        else:
            st.error("Only read-only SELECT queries are permitted.")
