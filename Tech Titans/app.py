from flask import Flask, render_template
import pandas as pd
import numpy as np
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "merged_full_dataset.csv"
ORDERS_PATH = BASE_DIR / "cleaned_orders.csv"
SESSIONS_PATH = BASE_DIR / "cleaned_website_sessions.csv"


def load_data():
    try:
        print("📊 Loading merged dataset...")
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"❌ ERROR: File not found: {DATA_PATH}\nPlease make sure 'merged_full_dataset.csv' exists in the project folder.")
        
        print(f"   File size: {DATA_PATH.stat().st_size / (1024*1024):.2f} MB")
        print("   Reading CSV (this may take 10-30 seconds for large files)...")
        
        df = pd.read_csv(DATA_PATH)
        print(f"✅ Loaded {len(df):,} rows from merged dataset")

        # Standardize datetime columns
        print("🔄 Processing datetime columns...")
        for col in df.columns:
            if "created_at" in col:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        print("✅ Datetime processing complete")

        return df
    except KeyboardInterrupt:
        print("\n\n⚠️  WARNING: You pressed Ctrl+C and stopped the loading process!")
        print("   Please wait for the data to finish loading - it may take 10-30 seconds.")
        print("   Do NOT press Ctrl+C while loading. Let it complete.\n")
        raise
    except Exception as e:
        print(f"\n❌ ERROR loading data: {e}")
        raise


print("=" * 60)
print("🚀 Starting BearCart Analytics Dashboard")
print("=" * 60)
print("\n📦 Loading data files...")
print("   ⏳ Please WAIT - this may take 10-30 seconds for large files")
print("   ⚠️  DO NOT press Ctrl+C while loading!\n")

try:
    df = load_data()
    
    print(f"\n📦 Loading orders data...")
    if not ORDERS_PATH.exists():
        raise FileNotFoundError(f"❌ ERROR: File not found: {ORDERS_PATH}")
    orders_source = pd.read_csv(ORDERS_PATH)
    print(f"✅ Loaded {len(orders_source):,} orders")

    print(f"\n📦 Loading sessions data...")
    if not SESSIONS_PATH.exists():
        raise FileNotFoundError(f"❌ ERROR: File not found: {SESSIONS_PATH}")
    sessions_source = pd.read_csv(SESSIONS_PATH)
    print(f"✅ Loaded {len(sessions_source):,} sessions")

    print("\n" + "=" * 60)
    print("✅ All data loaded successfully!")
    print("=" * 60)
    
except KeyboardInterrupt:
    print("\n\n" + "=" * 60)
    print("⚠️  PROCESS STOPPED BY USER (Ctrl+C)")
    print("=" * 60)
    print("\n💡 SOLUTION:")
    print("   1. Run the command again: python app.py")
    print("   2. WAIT for all loading messages to complete")
    print("   3. DO NOT press Ctrl+C while you see loading messages")
    print("   4. Only press Ctrl+C AFTER you see 'Server is running!'\n")
    exit(1)
except FileNotFoundError as e:
    print(f"\n{e}")
    print("\n💡 SOLUTION: Make sure all CSV files exist in the project folder.")
    exit(1)
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    print("\n💡 Please check your CSV files and try again.")
    exit(1)


def sessions_orders_over_time(freq="M"):
    sessions = (
        df.drop_duplicates("website_session_id")
        .set_index("created_at_session")
        .resample(freq)["website_session_id"]
        .count()
    )
    orders = (
        df.drop_duplicates("order_id")
        .set_index("created_at")
        .resample(freq)["order_id"]
        .count()
    )
    idx = sessions.index.union(orders.index)
    sessions = sessions.reindex(idx, fill_value=0)
    orders = orders.reindex(idx, fill_value=0)
    return {
        "labels": [d.strftime("%Y-%m") for d in idx],
        "sessions": sessions.tolist(),
        "orders": orders.tolist(),
    }


def channel_performance():
    sessions = (
        df.drop_duplicates("website_session_id")
        .groupby("utm_source")["website_session_id"]
        .count()
        .rename("sessions")
    )
    orders = (
        df.drop_duplicates("order_id")
        .groupby("utm_source")["order_id"]
        .count()
        .rename("orders")
    )
    combined = pd.concat([sessions, orders], axis=1).fillna(0)
    combined["conversion_rate"] = np.where(
        combined["sessions"] > 0,
        combined["orders"] / combined["sessions"],
        0,
    )
    combined = combined.sort_values("sessions", ascending=False)
    return {
        "channels": combined.index.tolist(),
        "sessions": combined["sessions"].tolist(),
        "orders": combined["orders"].tolist(),
        "conversion_rate": (combined["conversion_rate"] * 100).round(2).tolist(),
    }


def revenue_orders_aov_over_time(freq="M"):
    orders = df.drop_duplicates("order_id")
    series = (
        orders.set_index("created_at")
        .resample(freq)
        .agg(
            revenue=("price_usd", "sum"),
            order_count=("order_id", "count"),
        )
    )
    series["aov"] = np.where(
        series["order_count"] > 0,
        series["revenue"] / series["order_count"],
        0,
    )
    return {
        "labels": [d.strftime("%Y-%m") for d in series.index],
        "revenue": series["revenue"].round(2).tolist(),
        "orders": series["order_count"].tolist(),
        "aov": series["aov"].round(2).tolist(),
    }


def channel_aov_roi():
    orders = df.drop_duplicates("order_id")
    rev = orders.groupby("utm_source")["price_usd"].sum().rename("revenue")
    order_count = orders.groupby("utm_source")["order_id"].count().rename("orders")
    sessions = (
        df.drop_duplicates("website_session_id")
        .groupby("utm_source")["website_session_id"]
        .count()
        .rename("sessions")
    )
    combined = pd.concat([rev, order_count, sessions], axis=1).fillna(0)
    combined["aov"] = np.where(
        combined["orders"] > 0,
        combined["revenue"] / combined["orders"],
        0,
    )
    combined["roi_proxy"] = np.where(
        combined["sessions"] > 0,
        combined["revenue"] / combined["sessions"],
        0,
    )
    combined = combined.replace([np.inf, -np.inf], 0)
    return {
        "channels": combined.index.tolist(),
        "aov": combined["aov"].round(2).tolist(),
        "roi": combined["roi_proxy"].round(2).tolist(),
        "sessions": combined["sessions"].tolist(),
        "orders": combined["orders"].tolist(),
        "revenue": combined["revenue"].round(2).tolist(),
    }


def refund_kpis():
    refunds = df[~df["order_item_refund_id"].isna()]
    refunded_orders = refunds["order_item_id"].nunique()

    product_refunds = (
        refunds.groupby("product_name")["order_item_refund_id"].nunique().sort_values(ascending=False)
    )
    top_product_name = product_refunds.index[0] if not product_refunds.empty else None
    top_product_count = int(product_refunds.iloc[0]) if not product_refunds.empty else 0

    return {
        "refunded_orders": int(refunded_orders),
        "top_refunded_product": top_product_name,
        "top_refunded_product_count": top_product_count,
        "refunds_by_product_labels": product_refunds.index.tolist()[:10],
        "refunds_by_product_values": product_refunds.values.tolist()[:10],
    }


def refund_overview():
    """Aggregate refund KPIs for dashboard 2 top cards."""
    rk = refund_kpis()
    total_refunds = rk["refunded_orders"]
    total_orders = int(len(orders_source))
    refund_rate = (total_refunds / total_orders * 100) if total_orders > 0 else 0.0

    return {
        "total_refunds": int(total_refunds),
        "refund_rate": round(refund_rate, 2),
        "high_refund_product": rk["top_refunded_product"],
        "high_refund_count": int(rk["top_refunded_product_count"]),
    }

def channel_refund_analysis():
    """Calculate refund amounts and refund rates by marketing channel (utm_source).
    
    Uses:
    - utm_source for channel grouping
    - order_item_id to identify refunded items
    - refund_amount_usd for refund amounts
    """
    # Get refunds with their channel information
    refunds = df[~df["order_item_refund_id"].isna()].copy()
    
    # Get all orders with their channel information for calculating refund rates
    orders = df.drop_duplicates("order_id")
    
    # Calculate refund amounts by channel
    refund_amounts_by_channel = (
        refunds.groupby("utm_source")["refund_amount_usd"]
        .sum()
        .rename("refund_amount")
    )
    
    # Calculate total revenue by channel (for refund rate calculation)
    revenue_by_channel = (
        orders.groupby("utm_source")["price_usd"]
        .sum()
        .rename("revenue")
    )
    
    # Calculate refund count by channel
    refund_count_by_channel = (
        refunds.groupby("utm_source")["order_item_refund_id"]
        .nunique()
        .rename("refund_count")
    )
    
    # Calculate order count by channel
    order_count_by_channel = (
        orders.groupby("utm_source")["order_id"]
        .count()
        .rename("order_count")
    )
    
    # Combine all metrics
    combined = pd.concat([
        refund_amounts_by_channel,
        revenue_by_channel,
        refund_count_by_channel,
        order_count_by_channel
    ], axis=1).fillna(0)
    
    # Calculate refund rate as: (Refund Amount / Revenue) * 100
    combined["refund_rate"] = np.where(
        combined["revenue"] > 0,
        (combined["refund_amount"] / combined["revenue"]) * 100,
        0,
    )
    
    # Sort by refund amount (descending) for better visualization
    combined = combined.sort_values("refund_amount", ascending=False)
    
    return {
        "channels": combined.index.tolist(),
        "refund_amounts": combined["refund_amount"].round(2).tolist(),
        "refund_rates": combined["refund_rate"].round(2).tolist(),
        "refund_counts": combined["refund_count"].astype(int).tolist(),
        "revenues": combined["revenue"].round(2).tolist(),
    }


def channel_refund_heatmap(freq="M"):
    """Build channel x month refund rate heatmap.
    
    Uses:
    - utm_source for channel grouping
    - order_item_id to identify refunded items
    - refund_amount_usd for refund amounts
    - created_at for time grouping
    """
    # Get refunds with their channel and time information
    refunds = df[~df["order_item_refund_id"].isna()].copy()
    
    # Get all orders with their channel and time information
    orders = df.drop_duplicates("order_id")
    
    # Ensure datetime columns are set
    if "created_at" not in refunds.columns or refunds["created_at"].dtype != "datetime64[ns]":
        refunds["created_at"] = pd.to_datetime(refunds["created_at"], errors="coerce")
    if "created_at" not in orders.columns or orders["created_at"].dtype != "datetime64[ns]":
        orders["created_at"] = pd.to_datetime(orders["created_at"], errors="coerce")
    
    # Group refunds by channel and time period
    refunds["period"] = refunds["created_at"].dt.to_period(freq).astype(str)
    orders["period"] = orders["created_at"].dt.to_period(freq).astype(str)
    
    # Calculate refund amounts by channel and period
    refund_amounts = (
        refunds.groupby(["utm_source", "period"])["refund_amount_usd"]
        .sum()
        .rename("refund_amount")
    )
    
    # Calculate revenue by channel and period
    revenue = (
        orders.groupby(["utm_source", "period"])["price_usd"]
        .sum()
        .rename("revenue")
    )
    
    # Combine and calculate refund rate
    combined = pd.concat([refund_amounts, revenue], axis=1).fillna(0)
    combined["refund_rate"] = np.where(
        combined["revenue"] > 0,
        (combined["refund_amount"] / combined["revenue"]) * 100,
        0,
    )
    
    # Get unique channels and periods
    channels = sorted(combined.index.get_level_values("utm_source").unique())
    periods = sorted(combined.index.get_level_values("period").unique())
    
    # Build heatmap points
    points = []
    for x_idx, period in enumerate(periods):
        for y_idx, channel in enumerate(channels):
            if (channel, period) in combined.index:
                value = float(combined.loc[(channel, period), "refund_rate"])
            else:
                value = 0.0
            points.append({
                "x": x_idx,
                "y": y_idx,
                "v": round(value, 2),
            })
    
    return {
        "channels": channels,
        "periods": periods,
        "points": points,
    }


def refund_impact_over_time(freq="M"):
    """Calculate revenue and refund amounts over time using orders.created_at.
    
    Uses:
    - orders.price_usd for revenue
    - order_item_refunds.refund_amount_usd for refund amounts
    - orders.created_at for time grouping
    """
    # Get unique orders for revenue calculation
    orders = df.drop_duplicates("order_id")
    
    # Get refunds (using order_item_refund_id to identify unique refunds)
    refunds = df[~df["order_item_refund_id"].isna()].copy()
    
    # Revenue aggregated by order created_at
    revenue = (
        orders.set_index("created_at")["price_usd"]
        .resample(freq)
        .sum()
        .rename("revenue")
    )
    
    # Refund amounts aggregated by order created_at
    # Each refund should have the order's created_at from the merged dataset
    refund_amounts = (
        refunds.set_index("created_at")["refund_amount_usd"]
        .resample(freq)
        .sum()
        .rename("refunds")
    )
    
    # Combine and align on time index
    idx = revenue.index.union(refund_amounts.index)
    revenue = revenue.reindex(idx, fill_value=0)
    refund_amounts = refund_amounts.reindex(idx, fill_value=0)
    
    combined = pd.DataFrame({
        "revenue": revenue,
        "refunds": refund_amounts
    })
    
    # Calculate Refund Impact % = (Refund Amount / Revenue) * 100
    combined["impact_pct"] = np.where(
        combined["revenue"] > 0,
        (combined["refunds"] / combined["revenue"]) * 100,
        0,
    )
    
    return {
        "labels": [d.strftime("%Y-%m") for d in combined.index],
        "revenue": combined["revenue"].round(2).tolist(),
        "refunds": combined["refunds"].round(2).tolist(),
        "impact_pct": combined["impact_pct"].round(2).tolist(),
    }


def refund_rate_by_decision_time():
    """Calculate refund rate grouped by purchase decision time buckets.
    
    Uses:
    - created_at_session (session_start_time)
    - created_at (order_created_at)
    - order_item_id to identify refunded items
    
    Formula: Decision Time = Order Time - Session Start Time
    """
    # Get orders with session and order timestamps
    orders_with_sessions = df.drop_duplicates("order_item_id").copy()
    
    # Ensure datetime columns are set (created_at_session should already be datetime from load_data)
    if orders_with_sessions["created_at_session"].dtype != "datetime64[ns]":
        orders_with_sessions["created_at_session"] = pd.to_datetime(
            orders_with_sessions["created_at_session"], errors="coerce"
        )
    
    if orders_with_sessions["created_at"].dtype != "datetime64[ns]":
        orders_with_sessions["created_at"] = pd.to_datetime(
            orders_with_sessions["created_at"], errors="coerce"
        )
    
    # Calculate decision time in minutes
    orders_with_sessions["decision_time_minutes"] = (
        orders_with_sessions["created_at"] - orders_with_sessions["created_at_session"]
    ).dt.total_seconds() / 60
    
    # Remove invalid decision times (negative or extremely large)
    orders_with_sessions = orders_with_sessions[
        (orders_with_sessions["decision_time_minutes"] >= 0) &
        (orders_with_sessions["decision_time_minutes"] <= 7 * 24 * 60)  # Max 7 days
    ].copy()
    
    # Create decision time buckets with more granular categories
    def categorize_decision_time(minutes):
        if minutes < 30:  # Less than 30 minutes (very quick)
            return "< 30 min"
        elif minutes < 60:  # 30 minutes to 1 hour
            return "30 min - 1 hr"
        elif minutes < 180:  # 1-3 hours
            return "1-3 hours"
        elif minutes < 360:  # 3-6 hours
            return "3-6 hours"
        elif minutes < 720:  # 6-12 hours
            return "6-12 hours"
        elif minutes < 1440:  # 12-24 hours
            return "12-24 hours"
        elif minutes < 2880:  # 1-2 days
            return "1-2 days"
        elif minutes < 4320:  # 2-3 days
            return "2-3 days"
        else:  # More than 3 days
            return "> 3 days"
    
    orders_with_sessions["decision_time_bucket"] = orders_with_sessions["decision_time_minutes"].apply(
        categorize_decision_time
    )
    
    # Identify refunded items
    orders_with_sessions["is_refunded"] = ~orders_with_sessions["order_item_refund_id"].isna()
    
    # Calculate refund rate by decision time bucket
    bucket_stats = orders_with_sessions.groupby("decision_time_bucket").agg(
        total_items=("order_item_id", "count"),
        refunded_items=("is_refunded", "sum")
    )
    
    bucket_stats["refund_rate"] = (
        bucket_stats["refunded_items"] / bucket_stats["total_items"] * 100
    )
    
    # Define order for buckets (ensuring all are included even with 0 values)
    bucket_order = [
        "< 30 min",
        "30 min - 1 hr",
        "1-3 hours",
        "3-6 hours",
        "6-12 hours",
        "12-24 hours",
        "1-2 days",
        "2-3 days",
        "> 3 days"
    ]
    
    # Reindex to include all buckets, filling missing ones with 0
    bucket_stats = bucket_stats.reindex(bucket_order, fill_value=0)
    
    # Calculate additional insights
    total_all_items = bucket_stats["total_items"].sum()
    total_all_refunded = bucket_stats["refunded_items"].sum()
    overall_refund_rate = (total_all_refunded / total_all_items * 100) if total_all_items > 0 else 0
    
    # Find highest and lowest refund rate buckets
    non_zero_buckets = bucket_stats[bucket_stats["total_items"] > 0]
    if not non_zero_buckets.empty:
        highest_refund_bucket = non_zero_buckets["refund_rate"].idxmax()
        lowest_refund_bucket = non_zero_buckets["refund_rate"].idxmin()
        highest_refund_rate = non_zero_buckets["refund_rate"].max()
        lowest_refund_rate = non_zero_buckets["refund_rate"].min()
    else:
        highest_refund_bucket = None
        lowest_refund_bucket = None
        highest_refund_rate = 0
        lowest_refund_rate = 0
    
    return {
        "labels": bucket_stats.index.tolist(),
        "refund_rates": bucket_stats["refund_rate"].round(2).tolist(),
        "total_items": bucket_stats["total_items"].astype(int).tolist(),
        "refunded_items": bucket_stats["refunded_items"].astype(int).tolist(),
        "overall_refund_rate": round(overall_refund_rate, 2),
        "total_all_items": int(total_all_items),
        "total_all_refunded": int(total_all_refunded),
        "highest_refund_bucket": highest_refund_bucket,
        "lowest_refund_bucket": lowest_refund_bucket,
        "highest_refund_rate": round(highest_refund_rate, 2),
        "lowest_refund_rate": round(lowest_refund_rate, 2),
    }


def product_aov():
    orders = df.drop_duplicates("order_id")[["order_id", "price_usd"]]
    items = df.drop_duplicates("order_item_id")[["order_id", "product_name"]]

    merged = items.merge(orders, on="order_id", how="left")
    grouped = (
        merged.groupby("product_name")
        .agg(revenue=("price_usd", "sum"), orders=("order_id", "nunique"))
        .reset_index()
    )
    grouped["product_aov"] = np.where(
        grouped["orders"] > 0,
        grouped["revenue"] / grouped["orders"],
        0,
    )
    grouped = grouped.sort_values("product_aov", ascending=False)
    top = grouped.iloc[0] if not grouped.empty else None
    return {
        "labels": grouped["product_name"].tolist()[:10],
        "values": grouped["product_aov"].round(2).tolist()[:10],
        "top_product": top["product_name"] if top is not None else None,
        "top_product_aov": float(top["product_aov"]) if top is not None else 0.0,
    }


def _product_revenue_series():
    """Helper: compute total revenue per product from cleaned order_items/products."""
    order_items_path = BASE_DIR / "cleaned_order_items.csv"
    products_path = BASE_DIR / "cleaned_products.csv"

    items = pd.read_csv(order_items_path)
    products = pd.read_csv(products_path)

    merged = items.merge(products, on="product_id", how="left")
    series = (
        merged.groupby("product_name")["price_usd"]
        .sum()
        .sort_values(ascending=False)
    )
    return series


def product_revenue():
    grouped = _product_revenue_series()
    return {
        "labels": grouped.index.tolist()[:10],
        "values": grouped.values.tolist()[:10],
    }


def product_revenue_pareto(top_n: int = 10):
    """Prepare data for Pareto chart of product revenue."""
    grouped = _product_revenue_series()

    grouped = grouped.head(top_n)
    total = grouped.sum()
    cumulative = grouped.cumsum() / total * 100 if total > 0 else grouped * 0

    return {
        "labels": grouped.index.tolist(),
        "revenue": [float(v) for v in grouped.values.tolist()],
        "cumulative_pct": [float(v) for v in cumulative.round(2).tolist()],
    }



def sessions_vs_orders_by_channel():
    perf = channel_performance()
    return {
        "channels": perf["channels"],
        "sessions": perf["sessions"],
        "orders": perf["orders"],
    }


def buyer_behavior_overview():
    """Segment buyers into High AOV, Low AOV, Browsers, and Buyers.
    
    Uses:
    - order_id and price_usd for AOV calculation
    - website_session_id for browser vs buyer segmentation
    - pageview_url for browsing behavior (if available)
    """
    # Get unique orders with their total value
    orders = df.drop_duplicates("order_id").copy()
    
    # Calculate AOV per order
    orders["order_value"] = orders["price_usd"]
    
    # Calculate median AOV to segment High vs Low
    median_aov = orders["order_value"].median()
    
    # Segment orders into High AOV and Low AOV
    high_aov_orders = orders[orders["order_value"] >= median_aov]
    low_aov_orders = orders[orders["order_value"] < median_aov]
    
    # Get all sessions
    all_sessions = df.drop_duplicates("website_session_id").copy()
    
    # Identify sessions that resulted in orders (Buyers) vs those that didn't (Browsers)
    sessions_with_orders = df[~df["order_id"].isna()]["website_session_id"].unique()
    all_session_ids = df["website_session_id"].unique()
    browsers = set(all_session_ids) - set(sessions_with_orders)
    
    # Count pageviews per session for browsing behavior
    pageviews_per_session = df.groupby("website_session_id").size().rename("pageview_count")
    
    # Calculate statistics
    total_orders = len(orders)
    high_aov_count = len(high_aov_orders)
    low_aov_count = len(low_aov_orders)
    total_sessions = len(all_sessions)
    buyer_sessions_count = len(sessions_with_orders)
    browser_sessions_count = len(browsers)
    
    # Calculate average AOV for each segment
    high_aov_avg = high_aov_orders["order_value"].mean() if high_aov_count > 0 else 0
    low_aov_avg = low_aov_orders["order_value"].mean() if low_aov_count > 0 else 0
    
    # Calculate average pageviews for browsers vs buyers
    buyer_pageviews = pageviews_per_session[pageviews_per_session.index.isin(sessions_with_orders)]
    browser_pageviews = pageviews_per_session[pageviews_per_session.index.isin(browsers)]
    avg_buyer_pageviews = buyer_pageviews.mean() if len(buyer_pageviews) > 0 else 0
    avg_browser_pageviews = browser_pageviews.mean() if len(browser_pageviews) > 0 else 0
    
    # Calculate conversion rate
    conversion_rate = (buyer_sessions_count / total_sessions * 100) if total_sessions > 0 else 0
    
    return {
        # Bar chart data
        "segments": ["High AOV Buyers", "Low AOV Buyers", "Buyers", "Browsers"],
        "segment_counts": [
            high_aov_count,
            low_aov_count,
            buyer_sessions_count,
            browser_sessions_count,
        ],
        "segment_percentages": [
            (high_aov_count / total_orders * 100) if total_orders > 0 else 0,
            (low_aov_count / total_orders * 100) if total_orders > 0 else 0,
            (buyer_sessions_count / total_sessions * 100) if total_sessions > 0 else 0,
            (browser_sessions_count / total_sessions * 100) if total_sessions > 0 else 0,
        ],
        # Table data
        "table_data": {
            "high_aov": {
                "count": int(high_aov_count),
                "percentage": round((high_aov_count / total_orders * 100) if total_orders > 0 else 0, 2),
                "avg_aov": round(high_aov_avg, 2),
                "total_revenue": round(high_aov_orders["order_value"].sum() if high_aov_count > 0 else 0, 2),
            },
            "low_aov": {
                "count": int(low_aov_count),
                "percentage": round((low_aov_count / total_orders * 100) if total_orders > 0 else 0, 2),
                "avg_aov": round(low_aov_avg, 2),
                "total_revenue": round(low_aov_orders["order_value"].sum() if low_aov_count > 0 else 0, 2),
            },
            "buyers": {
                "count": int(buyer_sessions_count),
                "percentage": round((buyer_sessions_count / total_sessions * 100) if total_sessions > 0 else 0, 2),
                "avg_pageviews": round(avg_buyer_pageviews, 2),
                "conversion_rate": round(conversion_rate, 2),
            },
            "browsers": {
                "count": int(browser_sessions_count),
                "percentage": round((browser_sessions_count / total_sessions * 100) if total_sessions > 0 else 0, 2),
                "avg_pageviews": round(avg_browser_pageviews, 2),
                "conversion_rate": round(conversion_rate, 2),
            },
        },
        # Summary stats
        "total_orders": int(total_orders),
        "total_sessions": int(total_sessions),
        "median_aov": round(median_aov, 2),
        "overall_conversion_rate": round(conversion_rate, 2),
    }


def device_performance():
    sessions = (
        df.drop_duplicates("website_session_id")
        .groupby("device_type")["website_session_id"]
        .count()
        .rename("sessions")
    )
    orders = (
        df.drop_duplicates("order_id")
        .groupby("device_type")["order_id"]
        .count()
        .rename("orders")
    )
    revenue = (
        df.drop_duplicates("order_id")
        .groupby("device_type")["price_usd"]
        .sum()
        .rename("revenue")
    )
    combined = pd.concat([sessions, orders, revenue], axis=1).fillna(0)
    combined["conversion_rate"] = np.where(
        combined["sessions"] > 0,
        combined["orders"] / combined["sessions"],
        0,
    )
    combined["aov"] = np.where(
        combined["orders"] > 0,
        combined["revenue"] / combined["orders"],
        0,
    )
    return {
        "devices": combined.index.tolist(),
        "sessions": combined["sessions"].tolist(),
        "orders": combined["orders"].tolist(),
        "conversion_rate": (combined["conversion_rate"] * 100).round(2).tolist(),
        "aov": combined["aov"].round(2).tolist(),
    }


def conversion_heatmap():
    """Build month x day-of-week conversion rate heatmap from original tables."""
    sessions = sessions_source.copy()
    orders = orders_source.copy()

    sessions["created_at"] = pd.to_datetime(sessions["created_at"], errors="coerce")
    orders["created_at"] = pd.to_datetime(orders["created_at"], errors="coerce")

    sessions["month"] = sessions["created_at"].dt.to_period("M").astype(str)
    orders["month"] = orders["created_at"].dt.to_period("M").astype(str)

    sessions["dow"] = sessions["created_at"].dt.day_name()
    orders["dow"] = orders["created_at"].dt.day_name()

    s_counts = (
        sessions.groupby(["month", "dow"])["website_session_id"]
        .count()
        .rename("sessions")
    )
    o_counts = (
        orders.groupby(["month", "dow"])["order_id"].count().rename("orders")
    )
    combined = pd.concat([s_counts, o_counts], axis=1).fillna(0)
    combined["conversion"] = np.where(
        combined["sessions"] > 0,
        combined["orders"] / combined["sessions"],
        0,
    )

    months = sorted(combined.index.get_level_values("month").unique())
    dows_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    points = []
    for x_idx, month in enumerate(months):
        for y_idx, dow in enumerate(dows_order):
            if (month, dow) in combined.index:
                value = float(combined.loc[(month, dow), "conversion"] * 100)
            else:
                value = 0.0
            points.append(
                {
                    "x": x_idx,
                    "y": y_idx,
                    "v": round(value, 2),
                }
            )

    return {
        "months": months,
        "days": dows_order,
        "points": points,
    }

def overall_kpis():
    """Aggregate top-line KPI metrics for dashboard cards using original table totals (non-distinct)."""
    total_orders = int(len(orders_source))
    total_sessions = int(len(sessions_source))

    total_revenue = float(orders_source["price_usd"].sum())
    conversion_rate = (total_orders / total_sessions) * 100 if total_sessions > 0 else 0.0
    aov = total_revenue / total_orders if total_orders > 0 else 0.0

    return {
        "total_orders": total_orders,
        "total_sessions": total_sessions,
        "conversion_rate": round(conversion_rate, 2),
        "total_revenue": round(total_revenue, 2),
        "aov": round(aov, 2),
    }

@app.route("/")
def dashboard1():
    data_sessions_orders = sessions_orders_over_time()
    data_channel_perf = channel_performance()
    data_revenue_aov = revenue_orders_aov_over_time()
    data_channel_aov_roi = channel_aov_roi()
    data_refunds = refund_kpis()
    data_refund_impact = refund_impact_over_time()
    data_kpis = overall_kpis()
    data_conversion_heatmap = conversion_heatmap()
    data_product_pareto = product_revenue_pareto()

    return render_template(
        "dashboard1.html",
        palette={
            "bg": "#F8FAFC",
            "sidebar": "#0F766E",
            "accent": "#14B8A6",
            "accent2": "#22C55E",
            "warning": "#FACC15",
            "text": "#0F172A",
            "muted": "#64748B",
            "card": "#FFFFFF",
        },
        data_sessions_orders=data_sessions_orders,
        data_channel_perf=data_channel_perf,
        data_revenue_aov=data_revenue_aov,
        data_channel_aov_roi=data_channel_aov_roi,
        data_refunds=data_refunds,
        data_refund_impact=data_refund_impact,
        data_kpis=data_kpis,
        data_conversion_heatmap=data_conversion_heatmap,
        data_product_pareto=data_product_pareto,
    )


@app.route("/dashboard2")
def dashboard2():
    data_refund_impact = refund_impact_over_time()
    data_channel_refund_heatmap = channel_refund_heatmap()
    data_refund_by_decision_time = refund_rate_by_decision_time()
    data_buyer_behavior = buyer_behavior_overview()
    data_product_aov = product_aov()
    data_product_rev = product_revenue()
    data_channel_scatter = sessions_vs_orders_by_channel()
    data_device_perf = device_performance()
    data_refund_overview = refund_overview()

    return render_template(
        "dashboard2.html",
        palette={
            "bg": "#F8FAFC",
            "sidebar": "#0F766E",
            "accent": "#14B8A6",
            "accent2": "#22C55E",
            "warning": "#FACC15",
            "text": "#0F172A",
            "muted": "#64748B",
            "card": "#FFFFFF",
        },
        data_refund_impact=data_refund_impact,
        data_channel_refund_heatmap=data_channel_refund_heatmap,
        data_refund_by_decision_time=data_refund_by_decision_time,
        data_buyer_behavior=data_buyer_behavior,
        data_product_aov=data_product_aov,
        data_product_rev=data_product_rev,
        data_channel_scatter=data_channel_scatter,
        data_device_perf=data_device_perf,
        data_refund_overview=data_refund_overview,
    )


@app.route("/insights")
def insights():
    data_refunds = refund_kpis()
    data_product_aov = product_aov()
    data_channel_perf = channel_performance()

    return render_template(
        "insights.html",
        palette={
            "bg": "#F8FAFC",
            "sidebar": "#0F766E",
            "accent": "#14B8A6",
            "accent2": "#22C55E",
            "warning": "#FACC15",
            "text": "#0F172A",
            "muted": "#64748B",
            "card": "#FFFFFF",
        },
        data_refunds=data_refunds,
        data_product_aov=data_product_aov,
        data_channel_perf=data_channel_perf,
    )


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🌐 Starting Flask web server...")
    print("=" * 60)
    print("\n✅ Server is running!")
    print("📱 Open your browser and go to: http://127.0.0.1:5000")
    print("⏹️  Press Ctrl+C to stop the server\n")
    print("-" * 60 + "\n")
    app.run(debug=True)


