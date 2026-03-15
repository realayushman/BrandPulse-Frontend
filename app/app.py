import streamlit as st
import plotly.express as px
from db import get_brands, get_brand_metrics

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="BrandPulse",
    layout="wide"
)

st.title("BrandPulse")
st.caption(
    "Perception = yesterday_perception × 0.97 + (sentiment × mentions)"
)

# ---------------- Cached Data ----------------
@st.cache_data(ttl=300)
def load_brands():
    return get_brands()

@st.cache_data(ttl=120)
def load_metrics(brand_id, days):
    return get_brand_metrics(brand_id, days)

# ---------------- Sidebar ----------------
st.sidebar.header("Controls")

brands_df = load_brands()
brand_map = dict(zip(brands_df["brand_name"], brands_df["brand_id"]))

selected_brand_name = st.sidebar.selectbox(
    "Select Brand",
    brands_df["brand_name"]
)

days = st.sidebar.slider(
    "Days",
    min_value=7,
    max_value=60,
    value=30
)

brand_id = brand_map[selected_brand_name]

# ---------------- Data ----------------
df = load_metrics(brand_id, days)

if df.empty:
    st.warning("No data available for selected range")
    st.stop()

df = df.sort_values("date")

latest_perception = df["perception"].iloc[-1]

weighted_sentiment = (
    (df["sentiment"] * df["mentions"]).sum()
    / df["mentions"].sum()
)

# ---------------- KPIs ----------------
col1, col2, col3 = st.columns(3)

col1.metric(
    "Current Perception",
    f"{latest_perception:.1f}"
)

col2.metric(
    "Avg Daily Mentions",
    int(df["mentions"].mean())
)

col3.metric(
    "Weighted Sentiment",
    round(weighted_sentiment, 2)
)

# ---------------- Charts ----------------

# Perception Trend
fig_perception = px.line(
    df,
    x="date",
    y="perception",
    title="Perception Over Time"
)
st.plotly_chart(fig_perception, use_container_width=True)

# Shock (diverging)
fig_shock = px.bar(
    df,
    x="date",
    y="shock",
    title="Daily Shock (Sentiment × Mentions)",
    color="shock",
    color_continuous_scale="RdBu"
)
st.plotly_chart(fig_shock, use_container_width=True)

# Mentions
fig_mentions = px.bar(
    df,
    x="date",
    y="mentions",
    title="Daily Mentions Volume"
)
st.plotly_chart(fig_mentions, use_container_width=True)
