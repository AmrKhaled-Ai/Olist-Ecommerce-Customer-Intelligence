import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Olist | Ecommerce Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "Row"
PROCESSED_DATA = ROOT / "Processed"

# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data
def load_raw_data():
    """Load the original Olist CSV files from the Row folder."""
    if not RAW_DATA.exists():
        raise FileNotFoundError(
            f"Raw data folder was not found: {RAW_DATA}"
        )

    files = list(RAW_DATA.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files were found inside: {RAW_DATA}"
        )

    data = {}
    for file in files:
        name = file.stem.replace("olist_", "").replace("_dataset", "")
        data[name] = pd.read_csv(file)

    return data


@st.cache_data
def load_processed_file(file_name):
    """Load a prepared analysis file when it exists."""
    file_path = PROCESSED_DATA / file_name
    if file_path.exists():
        return pd.read_csv(file_path)
    return None


def prepare_analysis(data):
    """Reproduce the analysis and calculations from the notebook."""

    orders = data["orders"].copy()
    order_items = data["order_items"].copy()
    customers = data["customers"].copy()
    payments = data["order_payments"].copy()
    reviews = data["order_reviews"].copy()

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    orders["order_delivered_customer_date"] = pd.to_datetime(
        orders["order_delivered_customer_date"], errors="coerce"
    )

    # Monthly orders
    monthly_orders = (
        orders.dropna(subset=["order_purchase_timestamp"])
        .assign(
            order_month=lambda df:
                df["order_purchase_timestamp"].dt.to_period("M").astype(str)
        )
        .groupby("order_month")["order_id"]
        .nunique()
        .rename("orders")
        .reset_index()
    )

    # Sales table and monthly revenue / AOV
    sales = order_items.merge(
        orders[["order_id", "order_purchase_timestamp"]],
        on="order_id",
        how="inner"
    )
    sales["order_month"] = (
        sales["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )

    monthly_analysis = sales.groupby("order_month").agg(
        revenue=("price", "sum"),
        orders=("order_id", "nunique")
    ).reset_index()
    monthly_analysis["AOV"] = (
        monthly_analysis["revenue"] / monthly_analysis["orders"]
    )

    # Order status
    order_status = (
        orders["order_status"].value_counts()
        .rename_axis("order_status")
        .reset_index(name="orders")
    )
    order_status["percentage"] = (
        order_status["orders"] / order_status["orders"].sum() * 100
    )

    # Payment methods
    payment_methods = (
        payments["payment_type"].value_counts()
        .rename_axis("payment_type")
        .reset_index(name="payments")
    )
    payment_methods["percentage"] = (
        payment_methods["payments"] / payment_methods["payments"].sum() * 100
    )

    # Reviews
    review_scores = (
        reviews["review_score"].value_counts()
        .sort_index(ascending=False)
        .rename_axis("review_score")
        .reset_index(name="reviews")
    )
    average_review = reviews["review_score"].mean()

    # Delivery duration vs review score
    delivery_reviews = orders.merge(
        reviews[["order_id", "review_score"]],
        on="order_id",
        how="inner"
    )
    delivery_reviews["delivery_days"] = (
        delivery_reviews["order_delivered_customer_date"]
        - delivery_reviews["order_purchase_timestamp"]
    ).dt.days

    delivery_reviews["delivery_category"] = pd.cut(
        delivery_reviews["delivery_days"],
        bins=[0, 7, 14, 21, 30, 100],
        labels=["0-7 Days", "8-14 Days", "15-21 Days", "22-30 Days", "30+ Days"]
    )

    delivery_analysis = (
        delivery_reviews.dropna(subset=["delivery_category"])
        .groupby("delivery_category", observed=False)["review_score"]
        .mean()
        .reset_index()
    )

    # Delivered customer sales (same filter used in the notebook)
    customer_sales = (
        sales.merge(
            orders[["order_id", "customer_id", "order_status"]],
            on="order_id",
            how="inner"
        )
        .merge(
            customers[["customer_id", "customer_unique_id"]],
            on="customer_id",
            how="inner"
        )
    )
    customer_sales = customer_sales[
        customer_sales["order_status"] == "delivered"
    ].copy()

    # One-time and repeat customers
    customer_analysis = customer_sales.groupby("customer_unique_id").agg(
        total_orders=("order_id", "nunique"),
        total_spent=("price", "sum")
    ).reset_index()

    repeat_customers_count = int(
        (customer_analysis["total_orders"] > 1).sum()
    )
    one_time_customers_count = int(
        (customer_analysis["total_orders"] == 1).sum()
    )
    total_delivered_customers = len(customer_analysis)

    repeat_purchase_rate = (
        repeat_customers_count / total_delivered_customers * 100
        if total_delivered_customers else 0
    )
    one_time_purchase_rate = (
        one_time_customers_count / total_delivered_customers * 100
        if total_delivered_customers else 0
    )
    average_orders_per_customer = (
        customer_analysis["total_orders"].mean()
        if total_delivered_customers else 0
    )

    customer_types = pd.DataFrame({
        "Customer Type": ["One-Time Customers", "Repeat Customers"],
        "Customers": [one_time_customers_count, repeat_customers_count]
    })

    # RFM analysis
    if not customer_sales.empty:
        reference_date = (
            customer_sales["order_purchase_timestamp"].max()
            + pd.Timedelta(days=1)
        )

        rfm = customer_sales.groupby("customer_unique_id").agg(
            Recency=(
                "order_purchase_timestamp",
                lambda x: (reference_date - x.max()).days
            ),
            Frequency=("order_id", "nunique"),
            Monetary=("price", "sum")
        )

        rfm["R_Score"] = pd.qcut(
            rfm["Recency"].rank(method="first"),
            5,
            labels=[5, 4, 3, 2, 1]
        ).astype(int)

        rfm["F_Score"] = pd.qcut(
            rfm["Frequency"].rank(method="first"),
            5,
            labels=[1, 2, 3, 4, 5]
        ).astype(int)

        rfm["M_Score"] = pd.qcut(
            rfm["Monetary"].rank(method="first"),
            5,
            labels=[1, 2, 3, 4, 5]
        ).astype(int)

        rfm["RFM_Score"] = (
            rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
        )

        def segment_customer(row):
            # The notebook checked for the string '555' although RFM_Score
            # is a numeric sum. Use the equivalent numeric condition here.
            if row["R_Score"] == 5 and row["F_Score"] == 5 and row["M_Score"] == 5:
                return "Champions"
            elif row["R_Score"] >= 4 and row["F_Score"] >= 4:
                return "Loyal Customers"
            elif row["R_Score"] >= 4:
                return "Recent Customers"
            elif row["R_Score"] <= 2 and row["F_Score"] >= 3:
                return "At Risk"
            elif row["R_Score"] == 1 and row["F_Score"] == 1:
                return "Lost Customers"
            else:
                return "Potential Customers"

        rfm["Customer_Segment"] = rfm.apply(segment_customer, axis=1)

        customer_segments = rfm.groupby("Customer_Segment").agg(
            Customers=("Customer_Segment", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean")
        ).round(2).reset_index()

        customer_segments["Customer_Percentage"] = (
            customer_segments["Customers"] / len(rfm) * 100
        ).round(2)

        customer_revenue = (
            customer_sales.groupby("customer_unique_id")["price"]
            .sum()
            .reset_index()
            .merge(
                rfm[["Customer_Segment"]],
                on="customer_unique_id",
                how="inner"
            )
        )

        segment_revenue = customer_revenue.groupby("Customer_Segment").agg(
            Total_Revenue=("price", "sum"),
            Customers=("customer_unique_id", "nunique"),
            Avg_Revenue_Per_Customer=("price", "mean")
        ).round(2).reset_index()

        segment_revenue["Revenue_Percentage"] = (
            segment_revenue["Total_Revenue"]
            / segment_revenue["Total_Revenue"].sum() * 100
        ).round(2)

        segment_revenue = segment_revenue.sort_values(
            "Total_Revenue", ascending=False
        )

    else:
        rfm = pd.DataFrame()
        customer_segments = pd.DataFrame()
        segment_revenue = pd.DataFrame()

    return {
        "orders": orders,
        "sales": sales,
        "monthly_orders": monthly_orders,
        "monthly_analysis": monthly_analysis,
        "order_status": order_status,
        "payment_methods": payment_methods,
        "review_scores": review_scores,
        "average_review": average_review,
        "delivery_analysis": delivery_analysis,
        "customer_analysis": customer_analysis,
        "customer_types": customer_types,
        "repeat_customers_count": repeat_customers_count,
        "one_time_customers_count": one_time_customers_count,
        "total_delivered_customers": total_delivered_customers,
        "repeat_purchase_rate": repeat_purchase_rate,
        "one_time_purchase_rate": one_time_purchase_rate,
        "average_orders_per_customer": average_orders_per_customer,
        "rfm": rfm.reset_index() if not rfm.empty else rfm,
        "customer_segments": customer_segments,
        "segment_revenue": segment_revenue
    }


# ---------------------------------------------------------
# LOAD AND PREPARE
# ---------------------------------------------------------
try:
    data = load_raw_data()
except Exception as error:
    st.error(f"Could not load the data: {error}")
    st.info(
        "Make sure the Row folder is next to app.py and contains the "
        "original Olist CSV files."
    )
    st.stop()

# ---------------------------------------------------------
# GLOBAL FILTERS
# ---------------------------------------------------------
orders_for_filter = data["orders"].copy()
orders_for_filter["order_purchase_timestamp"] = pd.to_datetime(
    orders_for_filter["order_purchase_timestamp"], errors="coerce"
)
min_date = orders_for_filter["order_purchase_timestamp"].min().date()
max_date = orders_for_filter["order_purchase_timestamp"].max().date()

st.sidebar.subheader("Dashboard Filters")
date_selection = st.sidebar.date_input(
    "Order date range", value=(min_date, max_date), min_value=min_date, max_value=max_date
)

state_options = sorted(data["customers"]["customer_state"].dropna().unique().tolist())
selected_states = st.sidebar.multiselect(
    "Customer State", options=state_options, placeholder="All states"
)
status_options = sorted(orders_for_filter["order_status"].dropna().unique().tolist())
selected_statuses = st.sidebar.multiselect(
    "Order Status", options=status_options, placeholder="All statuses"
)

start_date, end_date = min_date, max_date
if isinstance(date_selection, (tuple, list)) and len(date_selection) == 2:
    start_date, end_date = date_selection
elif isinstance(date_selection, (tuple, list)) and len(date_selection) == 1:
    start_date = end_date = date_selection[0]

mask = orders_for_filter["order_purchase_timestamp"].dt.date.between(start_date, end_date)
if selected_statuses:
    mask &= orders_for_filter["order_status"].isin(selected_statuses)
if selected_states:
    customer_states = data["customers"][["customer_id", "customer_state"]]
    state_by_order = orders_for_filter[["order_id", "customer_id"]].merge(
        customer_states, on="customer_id", how="left"
    )
    allowed_order_ids = state_by_order.loc[
        state_by_order["customer_state"].isin(selected_states), "order_id"
    ]
    mask &= orders_for_filter["order_id"].isin(allowed_order_ids)

filtered_orders = orders_for_filter.loc[mask].copy()
filtered_order_ids = set(filtered_orders["order_id"])
filtered_data = {key: value.copy() for key, value in data.items()}
filtered_data["orders"] = filtered_orders
for table_name in ("order_items", "order_payments", "order_reviews"):
    if table_name in filtered_data and "order_id" in filtered_data[table_name].columns:
        filtered_data[table_name] = filtered_data[table_name][
            filtered_data[table_name]["order_id"].isin(filtered_order_ids)
        ].copy()

try:
    analysis = prepare_analysis(filtered_data)
except Exception as error:
    st.error(f"Could not prepare the filtered data: {error}")
    st.stop()

# Use prepared CSV outputs only when no global filters are active.
filters_active = bool(selected_states or selected_statuses or start_date != min_date or end_date != max_date)
if not filters_active:
    saved_monthly = load_processed_file("monthly_analysis.csv")
    saved_segments = load_processed_file("customer_segments.csv")
    saved_revenue = load_processed_file("segment_revenue.csv")
    saved_rfm = load_processed_file("customer_rfm.csv")

    if saved_monthly is not None and {"order_month", "revenue", "orders", "AOV"}.issubset(saved_monthly.columns):
        analysis["monthly_analysis"] = saved_monthly
    if saved_segments is not None and "Customer_Segment" in saved_segments.columns:
        analysis["customer_segments"] = saved_segments
    if saved_revenue is not None and "Customer_Segment" in saved_revenue.columns:
        analysis["segment_revenue"] = saved_revenue
    if saved_rfm is not None and {"Recency", "Frequency", "Monetary", "Customer_Segment"}.issubset(saved_rfm.columns):
        analysis["rfm"] = saved_rfm


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
st.sidebar.title("Olist Analytics")
st.sidebar.caption("Ecommerce Performance & Customer Intelligence")

page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Overview",
        "Sales Analysis",
        "Orders & Operations",
        "Customer Intelligence"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Data source: Olist | Row + Processed")


# ---------------------------------------------------------
# SHARED CHART STYLE
# ---------------------------------------------------------
CHART_TEMPLATE = "plotly_dark"


# ---------------------------------------------------------
# PAGE 1: EXECUTIVE OVERVIEW
# ---------------------------------------------------------
if page == "Executive Overview":
    st.title("Executive Overview")
    st.caption("A high-level view of Olist ecommerce performance")
    st.divider()

    total_orders = analysis["orders"]["order_id"].nunique()
    total_revenue = analysis["sales"]["price"].sum()
    total_customers = filtered_data["customers"].merge(filtered_data["orders"]["customer_id"].drop_duplicates(), on="customer_id", how="inner")["customer_unique_id"].nunique()
    average_order_value = (
        analysis["sales"].groupby("order_id")["price"].sum().mean()
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Revenue", f"R$ {total_revenue:,.0f}")
    k2.metric("Total Orders", f"{total_orders:,.0f}")
    k3.metric("Total Customers", f"{total_customers:,.0f}")
    k4.metric("Average Order Value", f"R$ {average_order_value:,.2f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        monthly = analysis["monthly_analysis"]
        fig = px.line(
            monthly, x="order_month", y="revenue",
            markers=True, title="Monthly Revenue"
        )
        fig.update_layout(template=CHART_TEMPLATE, xaxis_title="Month", yaxis_title="Revenue (R$)")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        monthly_orders = analysis["monthly_orders"]
        fig = px.line(
            monthly_orders, x="order_month", y="orders",
            markers=True, title="Number of Orders by Month"
        )
        fig.update_layout(template=CHART_TEMPLATE, xaxis_title="Month", yaxis_title="Orders")
        st.plotly_chart(fig, use_container_width=True)

    if not analysis["segment_revenue"].empty:
        fig = px.bar(
            analysis["segment_revenue"],
            x="Customer_Segment", y="Total_Revenue",
            color="Customer_Segment", text_auto=".2s",
            title="Revenue by Customer Segment"
        )
        fig.update_layout(template=CHART_TEMPLATE, showlegend=False, xaxis_title="Customer Segment", yaxis_title="Revenue (R$)")
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------
# PAGE 2: SALES ANALYSIS
# ---------------------------------------------------------
elif page == "Sales Analysis":
    st.title("Sales & Revenue Analysis")
    st.caption("Monthly sales performance and customer segment contribution")
    st.divider()

    monthly = analysis["monthly_analysis"]
    total_revenue = monthly["revenue"].sum()
    total_orders = monthly["orders"].sum()
    overall_aov = total_revenue / total_orders if total_orders else 0

    k1, k2, k3 = st.columns(3)
    k1.metric("Revenue", f"R$ {total_revenue:,.0f}")
    k2.metric("Orders", f"{total_orders:,.0f}")
    k3.metric("Average Order Value", f"R$ {overall_aov:,.2f}")

    fig = px.line(
        monthly, x="order_month", y="revenue",
        markers=True, title="Monthly Revenue"
    )
    fig.update_layout(template=CHART_TEMPLATE, xaxis_title="Month", yaxis_title="Revenue (R$)")
    st.plotly_chart(fig, use_container_width=True)

    fig = px.line(
        monthly, x="order_month", y="AOV",
        markers=True, title="Monthly Average Order Value"
    )
    fig.update_layout(template=CHART_TEMPLATE, xaxis_title="Month", yaxis_title="Average Order Value (R$)")
    st.plotly_chart(fig, use_container_width=True)

    if not analysis["segment_revenue"].empty:
        left, right = st.columns(2)

        with left:
            fig = px.bar(
                analysis["segment_revenue"],
                x="Customer_Segment", y="Total_Revenue",
                color="Customer_Segment", text_auto=".2s",
                title="Revenue by Customer Segment"
            )
            fig.update_layout(template=CHART_TEMPLATE, showlegend=False, xaxis_title="Customer Segment", yaxis_title="Revenue (R$)")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            fig = px.pie(
                analysis["segment_revenue"],
                names="Customer_Segment", values="Revenue_Percentage",
                hole=0.45, title="Revenue Contribution by Segment"
            )
            fig.update_layout(template=CHART_TEMPLATE)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Analysis Data")
    st.dataframe(monthly, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# PAGE 3: ORDERS & OPERATIONS
# ---------------------------------------------------------
elif page == "Orders & Operations":
    st.title("Orders & Operations")
    st.caption("Order status, payment behavior, reviews and delivery performance")
    st.divider()

    status = analysis["order_status"]
    payments = analysis["payment_methods"]
    reviews = analysis["review_scores"]

    a, b = st.columns(2)
    with a:
        fig = px.bar(
            status, x="orders", y="order_status",
            orientation="h", text="orders",
            title="Orders by Status"
        )
        fig.update_layout(template=CHART_TEMPLATE, xaxis_title="Number of Orders", yaxis_title="Order Status")
        st.plotly_chart(fig, use_container_width=True)

    with b:
        fig = px.bar(
            payments, x="payment_type", y="payments",
            text="payments", title="Payment Methods Distribution"
        )
        fig.update_layout(template=CHART_TEMPLATE, xaxis_title="Payment Method", yaxis_title="Number of Payments")
        st.plotly_chart(fig, use_container_width=True)

    c, d = st.columns(2)
    with c:
        fig = px.pie(
            payments, names="payment_type", values="percentage",
            hole=0.45, title="Payment Method Percentage"
        )
        fig.update_layout(template=CHART_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

    with d:
        fig = px.bar(
            reviews, x="review_score", y="reviews",
            text="reviews", title="Customer Review Distribution"
        )
        fig.update_layout(template=CHART_TEMPLATE, xaxis_title="Review Score", yaxis_title="Number of Reviews")
        st.plotly_chart(fig, use_container_width=True)

    st.metric("Average Review Score", f'{analysis["average_review"]:.2f} / 5')

    fig = px.bar(
        analysis["delivery_analysis"],
        x="delivery_category", y="review_score",
        text_auto=".2f",
        title="Delivery Time vs Customer Satisfaction"
    )
    fig.update_layout(
        template=CHART_TEMPLATE,
        xaxis_title="Delivery Duration",
        yaxis_title="Average Review Score",
        yaxis_range=[0, 5]
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------
# PAGE 4: CUSTOMER INTELLIGENCE
# ---------------------------------------------------------
elif page == "Customer Intelligence":
    st.title("Customer Intelligence")
    st.caption("Customer retention, repeat purchases and RFM segmentation")
    st.divider()

    total_customers = analysis["total_delivered_customers"]
    repeat_count = analysis["repeat_customers_count"]
    one_time_count = analysis["one_time_customers_count"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Delivered Customers", f"{total_customers:,.0f}")
    k2.metric("Repeat Customers", f"{repeat_count:,.0f}")
    k3.metric("Repeat Purchase Rate", f'{analysis["repeat_purchase_rate"]:.2f}%')
    k4.metric("Avg Orders per Customer", f'{analysis["average_orders_per_customer"]:.2f}')

    left, right = st.columns(2)
    with left:
        fig = px.pie(
            analysis["customer_types"],
            names="Customer Type", values="Customers",
            hole=0.45, title="One-Time vs Repeat Customers"
        )
        fig.update_layout(template=CHART_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        if not analysis["customer_segments"].empty:
            fig = px.bar(
                analysis["customer_segments"],
                x="Customer_Segment", y="Customer_Percentage",
                color="Customer_Segment", text_auto=".2f",
                title="Customer Segmentation"
            )
            fig.update_layout(template=CHART_TEMPLATE, showlegend=False, xaxis_title="Customer Segment", yaxis_title="Customers (%)")
            st.plotly_chart(fig, use_container_width=True)

    segments = analysis["customer_segments"]
    if not segments.empty:
        st.subheader("Customer Segment Metrics")
        st.dataframe(segments, use_container_width=True, hide_index=True)

        metric_options = {
            "Avg_Recency": "Average Recency",
            "Avg_Frequency": "Average Frequency",
            "Avg_Monetary": "Average Monetary"
        }
        selected_metric = st.selectbox(
            "Compare customer segments by",
            options=list(metric_options.keys()),
            format_func=lambda value: metric_options[value]
        )

        fig = px.bar(
            segments,
            x="Customer_Segment", y=selected_metric,
            color="Customer_Segment", text_auto=".2f",
            title=metric_options[selected_metric]
        )
        fig.update_layout(template=CHART_TEMPLATE, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    rfm = analysis["rfm"]
    if not rfm.empty:
        st.subheader("RFM Analysis")

        r1, r2, r3 = st.columns(3)
        r1.metric("Average Recency", f'{rfm["Recency"].mean():.1f} days')
        r2.metric("Average Frequency", f'{rfm["Frequency"].mean():.2f}')
        r3.metric("Average Monetary", f'R$ {rfm["Monetary"].mean():,.2f}')

        st.subheader("Customer RFM Details")
        st.dataframe(rfm, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.sidebar.divider()
st.sidebar.caption("Olist Ecommerce Customer Intelligence")
st.sidebar.markdown(
    "<div style='position:relative; padding-top:8px;'>"
    "<a href='https://www.linkedin.com/in/amrkhaledelmohamady/' target='_blank' "
    "style='display:flex;align-items:center;gap:9px;color:#0A66C2;"
    "text-decoration:none;font-weight:600;font-size:14px;'>"
    "<svg xmlns='http://www.w3.org/2000/svg' width='22' height='22' "
    "viewBox='0 0 24 24' fill='#0A66C2' aria-label='LinkedIn'>"
    "<path d='M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.13 1.44-2.13 2.94v5.67H9.35V9h3.42v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.26 2.37 4.26 5.46v6.28ZM5.34 7.43a2.06 2.06 0 1 1 0-4.12 2.06 2.06 0 0 1 0 4.12ZM7.12 20.45H3.56V9h3.56v11.45ZM22.22 0H1.77C.79 0 0 .77 0 1.72v20.56C0 23.23.79 24 1.77 24h20.44c.98 0 1.79-.77 1.79-1.72V1.72C24 .77 23.2 0 22.22 0Z'/>"
    "</svg><span>LinkedIn Profile</span></a></div>",
    unsafe_allow_html=True
)
