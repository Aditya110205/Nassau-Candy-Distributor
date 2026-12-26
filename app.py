"""Nassau Candy shipping route dashboard. Run: streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from routes import FACTORIES, add_adjusted_lead_time, add_factory, load_clean, summarise  # noqa: E402

st.set_page_config(page_title="Nassau Candy | Shipping Dashboard", page_icon="🚚", layout="wide")

BLUE, GREY, RED = "#1F4E79", "#B8C0CC", "#C0392B"
MODES = ["Same Day", "First Class", "Second Class", "Standard Class"]


@st.cache_data
def load() -> pd.DataFrame:
    df = add_factory(load_clean(ROOT / "data/clean/orders_clean.csv"))
    df, _ = add_adjusted_lead_time(df)
    return df[~df["is_canada"]].copy()


def add_flags(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Columns that summarise() needs, based on the chosen late limit."""
    df = df.copy()
    df["delayed"] = df["lead_time_adj_days"] > limit
    by_mode = df.groupby("ship_mode")["lead_time_adj_days"]
    df["late_for_mode"] = df["lead_time_adj_days"] > by_mode.transform(lambda s: s.quantile(0.75))
    df["excess_vs_mode_days"] = df["lead_time_adj_days"] - by_mode.transform("mean")
    return df


def show(fig: go.Figure, height: int = 420) -> None:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), font=dict(size=13))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


data = load()

# ---------- filters ----------
with st.sidebar:
    st.header("Filters")
    st.button("↺ Reset all filters", width="stretch", on_click=lambda: [
        st.session_state.pop(key, None) for key in ("dates", "regions", "modes", "limit", "min_orders")])
    first, last = data["order_date"].min().date(), data["order_date"].max().date()
    dates = st.date_input("Order date range", (first, last), min_value=first, max_value=last, format="DD/MM/YYYY", key="dates")
    regions = st.multiselect("Region", sorted(data["region"].unique()), placeholder="All regions", key="regions")
    modes = st.multiselect("Ship mode", MODES, placeholder="All ship modes", key="modes")
    limit = st.slider("Late if delivery takes more than (days)", 0, int(data["lead_time_adj_days"].max()), 5, key="limit")
    min_orders = st.slider("Minimum orders to rank a route or state", 1, 100, 30, key="min_orders",
                           help="Averages based on very few orders are unreliable.")

start, end = (dates[0], dates[-1]) if dates else (first, last)
df = data[data["order_date"].dt.date.between(start, end)]
for column, chosen in (("region", regions), ("ship_mode", modes)):
    if chosen:
        df = df[df[column].isin(chosen)]

# ---------- headline ----------
st.title("🚚 Nassau Candy Shipping Dashboard")
st.caption("How quickly do orders leave our factories and reach US customers, and where are they late?")

if df.empty:
    st.warning("No orders match these filters. Widen the date range or remove a filter.")
    st.stop()

df = add_flags(df, limit)
per_order = df.drop_duplicates("order_id")
k = st.columns(4)
k[0].metric("Orders", f"{per_order.shape[0]:,}")
k[1].metric("Average delivery time", f"{df['lead_time_adj_days'].mean():.1f} days")
k[2].metric(f"Late (over {limit} days)", f"{df['delayed'].mean():.0%}")
k[3].metric("Sales", f"${df['sales'].sum():,.0f}")

from ai_summary import summary_panel
summary_panel(df, limit)

with st.expander("ℹ️ How to read these numbers"):
    st.markdown(
        "- **Route** = one factory shipping to one state.\n"
        "- **Delivery time is an estimate.** The ship dates in the source file are years after the order dates, "
        "so we removed a fixed gap for each order-number year. Use the numbers to **compare**, not as exact days.\n"
        "- **Efficiency score**: 100 is the fastest ranked route in your selection, 0 the slowest.\n"
        "- Differences between routes are small and often due to chance. **Ship mode matters far more.**\n"
        "- Canada orders are not included."
    )

overview, geo, ship, drill = st.tabs(["📊 Route Overview", "🗺️ Map", "📦 Ship Modes", "🔍 Drill-Down"])

routes = summarise(df, ["factory", "state", "state_code", "region"], min_orders)
routes["route"] = routes["factory"] + " → " + routes["state"]
states_t = summarise(df, ["state", "state_code", "region"], min_orders)

# ---------- 1. overview ----------
with overview:
    ranked = routes[routes["ranked"]]
    if ranked.empty:
        st.info("No route has enough orders. Lower the minimum in the sidebar.")
    else:
        n = min(10, max(1, len(ranked) // 2))
        left, right = st.columns(2)
        for box, title, part, colour in ((left, f"✅ {n} fastest routes", ranked.head(n), BLUE),
                                         (right, f"⚠️ {n} slowest routes", ranked.tail(n).iloc[::-1], RED)):
            with box:
                st.subheader(title)
                fig = px.bar(part, x="avg_lead_days", y="route", orientation="h", text_auto=".1f",
                             labels={"avg_lead_days": "Average days", "route": ""},
                             color_discrete_sequence=[colour])
                fig.update_yaxes(autorange="reversed")
                fig.update_xaxes(range=[0, ranked["avg_lead_days"].max() * 1.1])
                show(fig, 390)

    st.subheader("Trend over time")
    measure = st.radio("Show by month", ["Orders", "Average delivery days", "Late orders (%)"], horizontal=True)
    monthly = df.groupby(df["order_date"].dt.to_period("M").dt.to_timestamp()).agg(
        orders=("order_id", "nunique"), days=("lead_time_adj_days", "mean"), late=("delayed", "mean"))
    monthly["late"] *= 100
    fig = px.line(monthly, y={"Orders": "orders", "Average delivery days": "days", "Late orders (%)": "late"}[measure],
                  markers=True, labels={"order_date": "", "value": measure, "orders": measure,
                                        "days": measure, "late": measure}, color_discrete_sequence=[BLUE])
    fig.update_xaxes(rangeslider_visible=True)
    show(fig, 360)

    st.subheader("Route leaderboard")
    st.caption("Every route in your selection. Click a column heading to sort. "
               "Routes below the minimum order count have no rank.")
    board = routes[["rank", "route", "region", "shipments", "avg_lead_days", "delay_rate", "efficiency_score", "sales"]]
    board = board.assign(delay_rate=board["delay_rate"] * 100)
    board.columns = ["Rank", "Route", "Region", "Orders", "Avg days", "Late %", "Efficiency score", "Sales"]
    st.dataframe(board, hide_index=True, width="stretch", column_config={
        "Rank": st.column_config.NumberColumn(format="%d"),
        "Avg days": st.column_config.NumberColumn(format="%.1f"),
        "Late %": st.column_config.NumberColumn(format="%.0f%%"),
        "Efficiency score": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
        "Sales": st.column_config.NumberColumn(format="$%.0f"),
    })
    st.download_button("Download leaderboard (CSV)", board.to_csv(index=False), "route_leaderboard.csv", "text/csv")

# ---------- 2. map ----------
with geo:
    st.subheader("Shipping efficiency by state")
    choice = st.radio("Colour states by", ["Late orders (%)", "Average delivery days"], horizontal=True)
    col = "delay_pct" if choice.startswith("Late") else "avg_lead_days"
    m = states_t.assign(delay_pct=states_t["delay_rate"] * 100)
    enough = m[m["ranked"]]
    fig = go.Figure()
    fig.add_trace(go.Choropleth(locations=m.loc[~m["ranked"], "state_code"], locationmode="USA-states",
                                z=[0] * int((~m["ranked"]).sum()), colorscale=[[0, GREY], [1, GREY]],
                                showscale=False, text=m.loc[~m["ranked"], "state"],
                                hovertemplate="%{text}: too few orders<extra></extra>"))
    fig.add_trace(go.Choropleth(
        locations=enough["state_code"], locationmode="USA-states", z=enough[col], colorscale="OrRd",
        colorbar_title="Late %" if col == "delay_pct" else "Days", marker_line_color="white",
        customdata=enough[["state", "shipments", "avg_lead_days", "delay_pct"]],
        hovertemplate="<b>%{customdata[0]}</b><br>Orders: %{customdata[1]:,}<br>"
                      "Average days: %{customdata[2]:.1f}<br>Late: %{customdata[3]:.0f}%<extra></extra>"))
    fig.add_trace(go.Scattergeo(
        lat=[v[0] for v in FACTORIES.values()], lon=[v[1] for v in FACTORIES.values()],
        text=list(FACTORIES), mode="markers", showlegend=False,
        marker=dict(symbol="star", size=14, color=BLUE, line=dict(width=1, color="white")),
        hovertemplate="Factory: %{text}<extra></extra>"))
    fig.update_geos(scope="usa")
    fig.update_layout(height=500, margin=dict(l=10, r=10, t=30, b=10), clickmode="event+select")
    event = st.plotly_chart(fig, width="stretch", key="map", on_select="rerun", selection_mode="points")
    st.caption("Darker = worse. Grey = too few orders to judge. ★ = factory. **Click a state** for details.")
    points = event.selection.points if event else []
    code = points[0].get("location") if points else None
    hit = m[m["state_code"] == code]
    if not hit.empty:
        row = hit.iloc[0]
        if st.session_state.get("clicked") != code:
            st.session_state["drill_state"] = row["state"]
        c = st.columns(3)
        c[0].metric(f"{row['state']}: orders", f"{int(row['shipments']):,}")
        c[1].metric("Average days", f"{row['avg_lead_days']:.1f}")
        c[2].metric("Late", f"{row['delay_pct']:.0f}%")
        st.info(f"Open the **Drill-Down** tab to see every order for {row['state']}.")
    st.session_state["clicked"] = code

    st.subheader("Where are the bottlenecks?")
    st.caption("A bottleneck is a state with **many orders** and **many late ones**: the top-right box.")
    if enough.empty:
        st.info("No state has enough orders. Lower the minimum in the sidebar.")
    else:
        cut_x, cut_y = enough["shipments"].median(), df["delayed"].mean() * 100
        hot = (enough["shipments"] > cut_x) & (enough["delay_pct"] > cut_y)
        fig = px.scatter(enough.assign(Group=hot.map({True: "Watch", False: "Other"})),
                         x="shipments", y="delay_pct", color="Group", hover_name="state", text="state_code",
                         color_discrete_map={"Watch": RED, "Other": BLUE},
                         labels={"shipments": "Orders", "delay_pct": "Late orders (%)"})
        fig.update_traces(textposition="top center", marker_size=10)
        fig.add_vline(x=cut_x, line_dash="dot", line_color=GREY)
        fig.add_hline(y=cut_y, line_dash="dot", line_color=GREY)
        fig.update_layout(showlegend=False)
        show(fig)
        watch = enough[hot].sort_values("delay_pct", ascending=False)["state"]
        st.markdown("**States to watch:** " + (", ".join(watch) if len(watch) else "none in this selection."))

    st.subheader("Regions")
    reg = summarise(df, ["region"], min_orders)
    reg = reg[["region", "shipments", "avg_lead_days", "delay_rate"]].assign(delay_rate=reg["delay_rate"] * 100)
    reg.columns = ["Region", "Orders", "Avg days", "Late %"]
    st.dataframe(reg.sort_values("Late %", ascending=False), hide_index=True, width="stretch", column_config={
        "Avg days": st.column_config.NumberColumn(format="%.1f"),
        "Late %": st.column_config.NumberColumn(format="%.0f%%")})

# ---------- 3. ship modes ----------
with ship:
    mode_t = summarise(df, ["ship_mode"], 1).set_index("ship_mode").reindex(MODES).dropna(subset=["shipments"])
    mode_t = mode_t.reset_index().assign(delay_pct=lambda t: t["delay_rate"] * 100)
    left, right = st.columns(2)
    for box, title, col, label, fmt, colour in (
            (left, "Average delivery time", "avg_lead_days", "Days", ".1f", BLUE),
            (right, f"Orders late (over {limit} days)", "delay_pct", "Late %", ".0f", RED)):
        with box:
            st.subheader(title)
            fig = px.bar(mode_t, x="ship_mode", y=col, text_auto=fmt, color_discrete_sequence=[colour],
                         labels={"ship_mode": "", col: label})
            show(fig, 350)
    st.subheader("How much delivery time varies")
    st.caption("Each box holds the middle half of orders; the line inside is the typical order.")
    fig = px.box(df, x="ship_mode", y="lead_time_adj_days", category_orders={"ship_mode": MODES},
                 color_discrete_sequence=[BLUE], labels={"ship_mode": "", "lead_time_adj_days": "Days"})
    show(fig, 380)
    table = mode_t[["ship_mode", "shipments", "avg_lead_days", "delay_pct", "sales"]]
    table.columns = ["Ship mode", "Orders", "Avg days", "Late %", "Sales"]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Avg days": st.column_config.NumberColumn(format="%.1f"),
        "Late %": st.column_config.NumberColumn(format="%.0f%%"),
        "Sales": st.column_config.NumberColumn(format="$%.0f")})
    st.caption("Shipping fees are not in the data, so faster modes cannot be priced here.")

    st.subheader("🎛️ What if we shipped faster?")
    avg = df.groupby("ship_mode").agg(days=("lead_time_adj_days", "mean"), late=("delayed", "mean"))
    faster = [x for x in MODES[:3] if x in avg.index]
    if "Standard Class" not in avg.index or not faster:
        st.info("Include Standard Class and at least one faster ship mode to try this.")
    else:
        a, b = st.columns(2)
        move = a.slider("Share of Standard Class orders to upgrade (%)", 0, 100, 20, 5)
        target = b.selectbox("Upgrade them to", faster, index=len(faster) - 1)
        share = (df["ship_mode"] == "Standard Class").mean() * move / 100
        now_days, now_late = df["lead_time_adj_days"].mean(), df["delayed"].mean()
        new_days = now_days + share * (avg.loc[target, "days"] - avg.loc["Standard Class", "days"])
        new_late = now_late + share * (avg.loc[target, "late"] - avg.loc["Standard Class", "late"])
        a.metric("Average delivery days", f"{new_days:.2f}", f"{new_days - now_days:+.2f}", delta_color="inverse")
        b.metric("Late orders", f"{new_late:.1%}", f"{100 * (new_late - now_late):+.1f} points", delta_color="inverse")
        st.caption("An estimate: assumes upgraded orders behave like today's orders in that mode. Extra cost is not included.")

# ---------- 4. drill-down ----------
with drill:
    order = states_t.sort_values("shipments", ascending=False)["state"].tolist()
    if st.session_state.get("drill_state") not in order:
        st.session_state.pop("drill_state", None)
    state = st.selectbox("Choose a state", order, key="drill_state")
    one = df[df["state"] == state]
    c = st.columns(3)
    c[0].metric("Orders", f"{one['order_id'].nunique():,}")
    c[1].metric("Average days", f"{one['lead_time_adj_days'].mean():.1f}",
                f"{one['lead_time_adj_days'].mean() - df['lead_time_adj_days'].mean():+.1f} vs selection",
                delta_color="inverse")
    c[2].metric("Late", f"{one['delayed'].mean():.0%}",
                f"{100 * (one['delayed'].mean() - df['delayed'].mean()):+.0f} points vs selection",
                delta_color="inverse")

    st.subheader(f"Factories serving {state}")
    f = summarise(one, ["factory"], 1)[["factory", "shipments", "avg_lead_days", "delay_rate"]]
    f = f.assign(delay_rate=f["delay_rate"] * 100)
    f.columns = ["Factory", "Orders", "Avg days", "Late %"]
    st.dataframe(f, hide_index=True, width="stretch", column_config={
        "Avg days": st.column_config.NumberColumn(format="%.1f"),
        "Late %": st.column_config.NumberColumn(format="%.0f%%")})

    st.subheader("Compare with other states")
    others = st.multiselect("Add states", [x for x in order if x != state], max_selections=4,
                            placeholder="Pick up to 4 states")
    if others:
        cmp = states_t[states_t["state"].isin([state, *others])]
        cmp = cmp.assign(late=cmp["delay_rate"] * 100)
        a, b = st.columns(2)
        for box, col, label in ((a, "avg_lead_days", "Average days"), (b, "late", "Late orders (%)")):
            with box:
                show(px.bar(cmp, x="state", y=col, text_auto=".1f", color="state",
                            labels={"state": "", col: label}).update_layout(showlegend=False), 320)

    st.subheader("Order timelines")
    pick = st.radio("Show", ["Most recent 25 orders", "Slowest 25 orders"], horizontal=True)
    orders = one.groupby("order_id", as_index=False).agg(
        order_date=("order_date", "first"), days=("lead_time_adj_days", "max"),
        mode=("ship_mode", "first"), late=("delayed", "max"), sales=("sales", "sum"))
    orders["shipped"] = orders["order_date"] + pd.to_timedelta(orders["days"].astype(int), unit="D")
    top = orders.sort_values("order_date" if pick.startswith("Most") else "days", ascending=False).head(25)
    fig = go.Figure()
    for late, name, colour in ((False, "On time", BLUE), (True, "Late", RED)):
        part = top[top["late"] == late]
        x, y = [], []
        for r in part.itertuples():
            x += [r.order_date, r.shipped, None]
            y += [r.order_id, r.order_id, None]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=name,
                                 line=dict(color=colour, width=5), marker=dict(size=8)))
    fig.update_yaxes(categoryorder="array", categoryarray=top["order_id"].tolist()[::-1])
    fig.update_xaxes(title="Order date → estimated delivery")
    show(fig, 160 + 24 * len(top))

    listing = orders.sort_values("order_date", ascending=False)[
        ["order_id", "order_date", "shipped", "days", "mode", "late", "sales"]]
    listing.columns = ["Order", "Ordered", "Delivered (est.)", "Days", "Ship mode", "Late?", "Sales"]
    st.markdown(f"**All {len(listing):,} orders in {state}**")
    st.dataframe(listing, hide_index=True, width="stretch", column_config={
        "Ordered": st.column_config.DateColumn(format="DD MMM YYYY"),
        "Delivered (est.)": st.column_config.DateColumn(format="DD MMM YYYY"),
        "Days": st.column_config.NumberColumn(format="%d"),
        "Sales": st.column_config.NumberColumn(format="$%.2f")})