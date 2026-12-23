from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from m5_forecasting.simulation.simulate import (
    aggregate_hierarchy,
    attach_baseline_features,
    attach_economics_and_newsvendor,
    compute_critical_ratio,
    load_config,
    select_review_cycles,
    simulate_periodic_review,
)

POLICY_ORDER = [
    "newsvendor",
    "pred_p95",
    "pred_p90",
    "pred_p80",
    "pred_p50",
    "pred_mean",
]


def filter_hierarchy_scope(
    hier_df: pl.DataFrame,
    *,
    level: str,
    store_id: str,
    cat_id: str = "ALL",
    dept_id: str = "ALL",
) -> pl.DataFrame:
    """Filter hierarchical simulation table to the selected drilldown scope."""
    cond = (pl.col("level") == level) & (pl.col("store_id") == store_id)
    if level in ("category", "department") and cat_id != "ALL":
        cond = cond & (pl.col("cat_id") == cat_id)
    if level == "department" and dept_id != "ALL":
        cond = cond & (pl.col("dept_id") == dept_id)
    return hier_df.filter(cond).sort("total_cost")


def run_live_scenario(
    cycles_df: pl.DataFrame,
    policies: list[str],
    category_economics: dict[str, dict[str, float]],
    default_economics: dict[str, float],
) -> pl.DataFrame:
    """Re-run all stocking policies with custom margin and holding cost sliders."""
    sim_cfg = {
        "category_economics": category_economics,
        "default_economics": default_economics,
    }
    enriched = attach_economics_and_newsvendor(cycles_df, sim_cfg)
    frames = [
        simulate_periodic_review(enriched, policy_col=p, policy_name=p)
        for p in policies
    ]
    return aggregate_hierarchy(pl.concat(frames, how="vertical"))


@st.cache_data
def load_artifacts(
    config_path: str,
) -> tuple[dict, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load config, baseline hierarchy, lockbox predictions, and weekly cycles."""
    cfg = load_config(Path(config_path))
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])

    hier_path = artifacts_dir / "sim_hierarchy.parquet"
    preds_path = artifacts_dir / "lockbox_predictions.parquet"
    if not hier_path.exists() or not preds_path.exists():
        raise FileNotFoundError(
            "Missing simulation or prediction artifacts. Run train.py and simulate.py first."
        )

    hier_df = pl.read_parquet(hier_path)
    preds_df = pl.read_parquet(preds_path).with_columns(
        pl.col("store_id").cast(pl.String),
        pl.col("cat_id").cast(pl.String),
        pl.col("dept_id").cast(pl.String),
        pl.col("item_id").cast(pl.String),
    )
    processed_dir = Path(cfg["paths"]["processed_dir"])
    preds_df = attach_baseline_features(preds_df, processed_dir / "features.parquet")

    cycles_df = select_review_cycles(
        preds_df, review_period_days=cfg["simulation"]["review_period_days"]
    )
    return cfg, hier_df, preds_df, cycles_df


def build_frontier_chart(scope_df: pl.DataFrame, scope_label: str) -> go.Figure:
    """Plot Fill Rate (%) vs Holding Cost ($) efficient frontier across policies."""
    pdf = scope_df.to_pandas()
    pdf["fill_rate_pct"] = pdf["fill_rate"] * 100.0

    # Shift/normalize bubble sizes so negative net_profit policies render safely
    p_min = float(pdf["net_profit"].min())
    p_span = float(pdf["net_profit"].max()) - p_min
    if p_span > 0:
        pdf["bubble_size"] = 8.0 + 28.0 * (pdf["net_profit"] - p_min) / p_span
    else:
        pdf["bubble_size"] = 18.0

    fig = px.scatter(
        pdf,
        x="holding_cost",
        y="fill_rate_pct",
        size="bubble_size",
        color="policy",
        text="policy",
        hover_data={
            "net_profit": ":$,.2f",
            "holding_cost": ":$,.2f",
            "fill_rate_pct": ":.2f",
            "bubble_size": False,
        },
        title=f"Efficient Frontier: Fill Rate vs. Holding Cost ({scope_label})",
        labels={
            "holding_cost": "4-Week Holding Cost ($)",
            "fill_rate_pct": "Volume Fill Rate (%)",
            "net_profit": "Net Profit",
            "policy": "Policy",
        },
        height=420,
    )

    y_min = float(pdf["fill_rate_pct"].min())
    y_max = float(pdf["fill_rate_pct"].max())
    fig.update_yaxes(range=[max(0.0, y_min - 2.0), min(101.0, y_max + 2.5)])
    fig.update_traces(textposition="top center")
    fig.update_layout(showlegend=False)
    return fig


def build_cost_breakdown_chart(scope_df: pl.DataFrame, scope_label: str) -> go.Figure:
    """Plot stacked Holding Cost vs Stockout Cost per policy sorted by Total Cost."""
    pdf = scope_df.sort("total_cost").to_pandas()
    fig = go.Figure(
        data=[
            go.Bar(name="Holding Cost ($)", x=pdf["policy"], y=pdf["holding_cost"]),
            go.Bar(name="Stockout Cost ($)", x=pdf["policy"], y=pdf["stockout_cost"]),
        ]
    )
    fig.update_layout(
        barmode="stack",
        title=f"Total Inventory Cost Breakdown ({scope_label})",
        xaxis_title="Stocking Policy",
        yaxis_title="4-Week Cost ($)",
        height=420,
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def build_sku_fan_chart(sku_df: pl.DataFrame, item_id: str) -> go.Figure:
    """Plot 7-day cumulative demand quantile fan (P50-P95) vs actuals for one SKU."""
    pdf = sku_df.sort("date").to_pandas()
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=pdf["date"],
            y=pdf["pred_p95"],
            mode="lines",
            line=dict(width=0),
            name="P95",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pdf["date"],
            y=pdf["pred_p50"],
            mode="lines",
            line=dict(width=1, color="rgba(31, 119, 180, 0.5)"),
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            name="P50–P95 Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pdf["date"],
            y=pdf["pred_p90"],
            mode="lines",
            line=dict(color="#1f77b4", dash="dot"),
            name="P90 Forecast",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pdf["date"],
            y=pdf["pred_mean"],
            mode="lines",
            line=dict(color="#ff7f0e", dash="dash"),
            name="Tweedie Mean",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pdf["date"],
            y=pdf["target_sales"],
            mode="lines+markers",
            line=dict(color="#111111", width=2.5),
            name="Actual 7-Day Demand",
        )
    )
    fig.update_layout(
        title=f"7-Day Cumulative Demand Forecast vs. Actuals — {item_id} (n={len(pdf)} days)",
        xaxis_title="Forecast Origin Date",
        yaxis_title="7-Day Cumulative Units",
        height=440,
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def main() -> None:
    """Render the Streamlit hierarchical inventory decision dashboard."""
    st.set_page_config(
        page_title="M5 Probabilistic Inventory Simulator",
        layout="wide",
    )
    st.title("M5 Probabilistic Demand & Inventory Decision Dashboard")
    st.caption(
        "7-day cumulative lead-time quantile forecasts (LightGBM) evaluated on an "
        "untouched 4-week lockbox with periodic-review (R, S) carryover simulation."
    )

    # --- Sidebar: Run Profile ---
    st.sidebar.header("0. Run Profile")
    config_files = sorted(Path("configs").glob("*.yaml"))
    selected_cfg = st.sidebar.selectbox(
        "Config Profile",
        options=config_files,
        format_func=lambda p: p.stem,
        key="profile_selector",
    )

    try:
        cfg, base_hier_df, preds_df, cycles_df = load_artifacts(str(selected_cfg))
    except FileNotFoundError:
        st.warning(
            f"Profile `{selected_cfg.name}` hasn't been run yet. "
            f"Run train.py and simulate.py with `--config {selected_cfg}` first."
        )
        st.stop()

    sim_cfg = cfg["simulation"]
    policies: list[str] = sim_cfg["policies"]
    default_cat_econ: dict = sim_cfg["category_economics"]

    # --- Sidebar: Hierarchy Drilldown ---
    st.sidebar.header("1. Hierarchy Scope")
    stores = sorted(
        base_hier_df["store_id"].unique().to_list(),
        key=lambda s: (s != "ALL_STORES", s),
    )
    selected_store = st.sidebar.selectbox("Store", stores, key="store_selector")
    selected_level = st.sidebar.radio(
        "Aggregation Level",
        options=["store", "category", "department"],
        format_func=str.title,
        key="level_selector",
    )

    store_cats = sorted(
        base_hier_df.filter(
            (pl.col("level") == "category") & (pl.col("store_id") == selected_store)
        )["cat_id"]
        .unique()
        .to_list()
    )
    selected_cat = "ALL"
    selected_dept = "ALL"
    if selected_level in ("category", "department"):
        selected_cat = st.sidebar.selectbox(
            "Category",
            store_cats,
            key="category_selector",
        )
    if selected_level == "department":
        depts = sorted(
            base_hier_df.filter(
                (pl.col("level") == "department")
                & (pl.col("store_id") == selected_store)
                & (pl.col("cat_id") == selected_cat)
            )["dept_id"]
            .unique()
            .to_list()
        )
        selected_dept = st.sidebar.selectbox(
            "Department",
            depts,
            key="dept_selector",
        )

    # --- Sidebar: Live Margin & Holding Cost Sliders ---
    st.sidebar.divider()
    st.sidebar.header("2. Live Newsvendor Economics")
    use_custom = st.sidebar.toggle("Enable live what-if sliders", value=False)

    custom_cat_econ: dict[str, dict[str, float]] = {}
    for cat in store_cats:
        defaults = default_cat_econ.get(cat, sim_cfg["default_economics"])
        with st.sidebar.expander(f"{cat} Economics", expanded=use_custom):
            margin_pct = st.slider(
                f"{cat} Gross Margin (%)",
                min_value=10.0,
                max_value=60.0,
                value=float(defaults["gross_margin_rate"]) * 100.0,
                step=1.0,
                disabled=not use_custom,
                key=f"margin_{cat}",
            )
            holding_pct = st.slider(
                f"{cat} Weekly Holding (%)",
                min_value=1.0,
                max_value=15.0,
                value=float(defaults["weekly_holding_rate"]) * 100.0,
                step=0.5,
                disabled=not use_custom,
                key=f"holding_{cat}",
            )
            cr = compute_critical_ratio(margin_pct / 100.0, holding_pct / 100.0)
            st.caption(f"Optimal Target Quantile (CR): **P{cr * 100:.1f}**")
            custom_cat_econ[cat] = {
                "gross_margin_rate": margin_pct / 100.0,
                "weekly_holding_rate": holding_pct / 100.0,
            }

    if use_custom:
        active_hier_df = run_live_scenario(
            cycles_df,
            policies=policies,
            category_economics=custom_cat_econ,
            default_economics=sim_cfg["default_economics"],
        )
    else:
        active_hier_df = base_hier_df

    scope_df = filter_hierarchy_scope(
        active_hier_df,
        level=selected_level,
        store_id=selected_store,
        cat_id=selected_cat,
        dept_id=selected_dept,
    )

    scope_parts = [selected_store]
    if selected_cat != "ALL":
        scope_parts.append(selected_cat)
    if selected_dept != "ALL":
        scope_parts.append(selected_dept)
    scope_label = " / ".join(scope_parts)

    # --- Executive KPI Strip ---
    best_row = scope_df.sort("total_cost").row(0, named=True)
    mean_row = scope_df.filter(pl.col("policy") == "pred_mean").row(0, named=True)

    profit_lift = best_row["net_profit"] - mean_row["net_profit"]
    cost_savings = mean_row["total_cost"] - best_row["total_cost"]
    mean_cost = mean_row["total_cost"]
    cost_pct = (cost_savings / mean_cost) * 100.0 if mean_cost > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Policy", best_row["policy"], f"Scope: {scope_label}")
    k2.metric(
        "4-Week Net Profit",
        f"${best_row['net_profit']:,.2f}",
        f"+${profit_lift:,.2f} vs. Tweedie Mean",
    )
    k3.metric(
        "Total Inventory Cost",
        f"${best_row['total_cost']:,.2f}",
        f"-{cost_pct:.1f}% vs. Tweedie Mean",
        delta_color="inverse",
    )
    k4.metric(
        "Volume Fill Rate / CSL",
        f"{best_row['fill_rate']:.2%}",
        f"CSL: {best_row['cycle_service_level']:.1%}",
    )

    tab1, tab2, tab3 = st.tabs(
        ["Policy Tradeoffs", "Hierarchy Breakdown", "SKU Forecast Inspector"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                build_frontier_chart(scope_df, scope_label),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                build_cost_breakdown_chart(scope_df, scope_label),
                width="stretch",
            )

        st.subheader(f"Policy Scorecard — {scope_label}")
        display_df = scope_df.select(
            [
                "policy",
                "total_demand",
                "units_sold",
                "lost_sales",
                "fill_rate",
                "cycle_service_level",
                "holding_cost",
                "stockout_cost",
                "total_cost",
                "net_profit",
            ]
        ).to_pandas()
        st.dataframe(
            display_df.style.format(
                {
                    "total_demand": "{:,.0f}",
                    "units_sold": "{:,.0f}",
                    "lost_sales": "{:,.0f}",
                    "fill_rate": "{:.2%}",
                    "cycle_service_level": "{:.1%}",
                    "holding_cost": "${:,.2f}",
                    "stockout_cost": "${:,.2f}",
                    "total_cost": "${:,.2f}",
                    "net_profit": "${:,.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with tab2:
        compare_policies = [
            "baseline_snaive",
            "baseline_erp_normal",
            "pred_mean",
            "newsvendor",
        ]
        if selected_store == "ALL_STORES" and selected_level == "store":
            child_level = "store"
            child_col = "store_id"
            hier_slice = active_hier_df.filter(
                (pl.col("level") == "store")
                & (pl.col("store_id") != "ALL_STORES")
                & pl.col("policy").is_in(compare_policies)
            )
        else:
            child_level = "category" if selected_level == "store" else "department"
            child_col = "cat_id" if child_level == "category" else "dept_id"
            hier_slice = active_hier_df.filter(
                (pl.col("level") == child_level)
                & (pl.col("store_id") == selected_store)
                & pl.col("policy").is_in(compare_policies)
            )
            if selected_cat != "ALL" and child_level == "department":
                hier_slice = hier_slice.filter(pl.col("cat_id") == selected_cat)

        fig_hier = px.bar(
            hier_slice.to_pandas(),
            x=child_col,
            y="total_cost",
            color="policy",
            barmode="group",
            title=f"Total Cost by {child_level.title()} — Baselines vs. Newsvendor",
            labels={
                child_col: child_level.title(),
                "total_cost": "4-Week Total Cost ($)",
                "policy": "Policy",
            },
            height=430,
        )
        st.plotly_chart(fig_hier, width="stretch")
        st.dataframe(hier_slice.to_pandas(), width="stretch", hide_index=True)

    with tab3:
        sku_pool = (
            preds_df
            if selected_store == "ALL_STORES"
            else preds_df.filter(pl.col("store_id") == selected_store)
        )
        if selected_cat != "ALL":
            sku_pool = sku_pool.filter(pl.col("cat_id") == selected_cat)
        if selected_dept != "ALL":
            sku_pool = sku_pool.filter(pl.col("dept_id") == selected_dept)

        top_series = (
            sku_pool.group_by(["store_id", "item_id"])
            .agg(pl.col("target_sales").sum().alias("vol"))
            .sort("vol", descending=True)
            .head(50)
        )
        series_options = [
            (r["store_id"], r["item_id"]) for r in top_series.iter_rows(named=True)
        ]
        sel_store_sku, sel_item = st.selectbox(
            "Select SKU (Top 50 by lockbox volume in current scope)",
            options=series_options,
            format_func=lambda pair: (
                f"{pair[1]} ({pair[0]})" if selected_store == "ALL_STORES" else pair[1]
            ),
            key="sku_selector",
        )
        sku_df = sku_pool.filter(
            (pl.col("store_id") == sel_store_sku) & (pl.col("item_id") == sel_item)
        )

        p90_cov = float((sku_df["target_sales"] <= sku_df["pred_p90"]).mean())
        avg_price = sku_df["sell_price"].mean()
        st.caption(
            f"SKU `{sel_item}` ({sel_store_sku}) | Avg Price: **${avg_price:.2f}** | "
            f"Lockbox P90 Coverage: **{p90_cov:.1%}**"
        )

        st.plotly_chart(
            build_sku_fan_chart(sku_df, f"{sel_item} ({sel_store_sku})"),
            width="stretch",
        )


if __name__ == "__main__":
    main()