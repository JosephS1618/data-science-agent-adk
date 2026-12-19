"""Deterministic data generator for the ADK statistical analysis project.

Creates:
  1. A multi-table DuckDB warehouse at DATA_DB_PATH (default: ./data/warehouse.duckdb)
     with realistic e-commerce/SaaS data, planted seasonality, 3 deliberate anomalies,
     correlated marketing spend, learnable churn labels, and a legacy 2020-2021 table.
  2. Backwards-compatible CSVs in SANDBOX_DIR (default: ./_sandbox):
       - sample.csv (daily 2025 transactions)
       - customers-1000.csv (2020-2021 customer subscriptions)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_db_path, get_sandbox_dir

SEED = 42

FIRST_NAMES = [
    "Ava", "Liam", "Noah", "Emma", "Olivia", "Lucas", "Mia", "Ethan", "Sophia", "Mason",
    "Isabella", "Logan", "Charlotte", "James", "Amelia", "Benjamin", "Harper", "Elijah",
    "Evelyn", "Henry", "Abigail", "Alexander", "Emily", "Sebastian", "Ella", "Jack",
]
LAST_NAMES = [
    "Chen", "Patel", "Garcia", "Kim", "Nguyen", "Johnson", "Smith", "Williams", "Brown",
    "Jones", "Miller", "Davis", "Martinez", "Wilson", "Anderson", "Taylor", "Thomas",
    "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson", "White", "Harris", "Clark",
]
COMPANY_PREFIXES = [
    "Northstar", "Cobalt", "Apex", "Harbor", "Meridian", "Vertex", "Summit", "Crest",
    "Solstice", "Brightline", "Keystone", "Vanguard", "Redwood", "Granite", "Cascade",
]
COMPANY_SUFFIXES = [
    "Labs", "Analytics", "Systems", "Retail", "Logistics", "Commerce", "Cloud", "Partners",
    "Digital", "Group", "Works", "Technologies",
]
CITIES_COUNTRIES = [
    ("San Francisco", "United States"),
    ("New York", "United States"),
    ("Austin", "United States"),
    ("Seattle", "United States"),
    ("Chicago", "United States"),
    ("Toronto", "Canada"),
    ("Vancouver", "Canada"),
    ("London", "United Kingdom"),
    ("Manchester", "United Kingdom"),
    ("Berlin", "Germany"),
    ("Munich", "Germany"),
    ("Paris", "France"),
    ("Amsterdam", "Netherlands"),
    ("Sydney", "Australia"),
    ("Singapore", "Singapore"),
]
CATEGORIES = {
    "Electronics": ["Wireless Earbuds", "USB-C Hub", "Mechanical Keyboard", "4K Monitor",
                    "Webcam Pro", "Portable SSD", "Noise Canceling Headphones", "Smart Dock"],
    "Home Office": ["Ergonomic Chair", "Standing Desk", "LED Desk Lamp", "Monitor Arm",
                    "Acoustic Panel Set", "Cable Organizer", "Laptop Stand", "Desk Mat"],
    "Accessories": ["Travel Backpack", "Insulated Mug", "Phone Stand", "Screen Cleaner",
                    "Leather Sleeve", "Power Bank", "Wireless Charger", "Wrist Rest"],
    "Software": ["Analytics Pro Plan", "Team Backup Add-on", "API Gateway Tier",
                 "Security Shield", "BI Connector", "Priority Support Pack",
                 "Data Sync Plus", "Workflow Automation"],
    "Apparel": ["Merino Hoodie", "Tech Commuter Jacket", "Canvas Tote", "Everyday Tee",
                "Fleece Zip", "Structured Cap", "Performance Socks", "Weekender Bag"],
}
ACQUISITION_CHANNELS = ["Organic Search", "Paid Search", "Social", "Email", "Referral"]
ORDER_CHANNELS = ["Web", "Mobile App", "B2B Portal", "Marketplace"]
LEAD_SOURCES = ["Trade Show", "Cold Email", "Legacy Webinar", "Partner Referral", "Print Ad"]

REVIEW_TEMPLATES = {
    "shipping": [
        "Fast shipping delivery arrived ahead of schedule packaging intact.",
        "Shipping delay during transit package took extra days to arrive.",
        "Express delivery box damaged slightly product fine overall.",
        "Reliable courier tracking updates clear delivery right on time.",
    ],
    "quality": [
        "Build quality feels premium durable materials worth the price.",
        "Solid performance daily use battery life exceeds expectations.",
        "Material finish scratches easily expected better product quality.",
        "Excellent hardware design comfortable ergonomic fit works great.",
    ],
    "checkout": [
        "Checkout payment failed twice before order finally went through.",
        "Smooth checkout experience discount code applied instantly.",
        "Billing page timed out during payment gateway retry error.",
        "Easy mobile app checkout apple pay worked without any issue.",
    ],
    "support": [
        "Customer support resolved refund question quickly helpful agent.",
        "Waiting days for support ticket response frustrating return process.",
        "Live chat team replaced defective cable same day great service.",
        "Clear warranty instructions friendly support agent fixed account issue.",
    ],
    "value": [
        "Great value bundle discount flash sale deal saved significant money.",
        "Price feels slightly high compared to alternatives good warranty though.",
        "Black Friday promotion unbeatable pricing bought extras for the team.",
        "Subscription renewal pricing reasonable strong return on investment.",
    ],
}

ANOMALY_MULTIPLIERS = {
    pd.Timestamp("2025-03-14"): 0.45,  # Checkout outage (~55% drop)
    pd.Timestamp("2025-07-15"): 1.85,  # Mid-year flash sale (~85% spike)
    pd.Timestamp("2025-11-28"): 2.20,  # Black Friday (~120% spike)
}


def _build_customers(rng: np.random.Generator, n_customers: int = 1000) -> pd.DataFrame:
    first = rng.choice(FIRST_NAMES, size=n_customers)
    last = rng.choice(LAST_NAMES, size=n_customers)
    city_idx = rng.integers(0, len(CITIES_COUNTRIES), size=n_customers)
    cities = [CITIES_COUNTRIES[i][0] for i in city_idx]
    countries = [CITIES_COUNTRIES[i][1] for i in city_idx]
    companies = [
        f"{rng.choice(COMPANY_PREFIXES)} {rng.choice(COMPANY_SUFFIXES)}"
        for _ in range(n_customers)
    ]
    segments = rng.choice(["Consumer", "SMB", "Enterprise"], size=n_customers, p=[0.55, 0.30, 0.15])
    channels = rng.choice(
        ACQUISITION_CHANNELS, size=n_customers, p=[0.30, 0.25, 0.20, 0.15, 0.10]
    )

    # Signup dates across 2024-01-01 to 2025-06-30
    start = pd.Timestamp("2024-01-01")
    signup_offsets = rng.integers(0, 546, size=n_customers)
    signup_dates = [start + pd.Timedelta(days=int(d)) for d in signup_offsets]
    ref_date = pd.Timestamp("2025-12-31")
    tenure_days = np.array([(ref_date - d).days for d in signup_dates], dtype=float)

    # Segment-conditioned monthly spend and support tickets
    spend_base = {"Consumer": 110.0, "SMB": 380.0, "Enterprise": 1250.0}
    monthly_spend = np.array(
        [max(20.0, rng.normal(spend_base[s], spend_base[s] * 0.25)) for s in segments]
    ).round(2)
    support_tickets = rng.poisson(lam=2.4, size=n_customers)

    # True learnable churn logit so XGBoost gets strong held-out ROC-AUC
    seg_effect = np.array(
        [0.5 if s == "Consumer" else (0.0 if s == "SMB" else -0.9) for s in segments]
    )
    spend_z = (monthly_spend - monthly_spend.mean()) / monthly_spend.std()
    tenure_z = (tenure_days - tenure_days.mean()) / tenure_days.std()
    logit = (
        -0.8
        + 0.85 * (support_tickets - 2.4)
        - 0.75 * spend_z
        - 0.55 * tenure_z
        + seg_effect
        + rng.normal(0.0, 0.45, size=n_customers)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n_customers) < churn_prob).astype(int)

    emails = [
        f"{f.lower()}.{l.lower()}{i}@example.com" for i, (f, l) in enumerate(zip(first, last))
    ]
    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i + 1:04d}" for i in range(n_customers)],
            "first_name": first,
            "last_name": last,
            "email": emails,
            "company": companies,
            "city": cities,
            "country": countries,
            "signup_date": pd.to_datetime(signup_dates),
            "segment": segments,
            "acquisition_channel": channels,
            "support_tickets": support_tickets,
            "monthly_spend": monthly_spend,
            "churned": churned,
        }
    )


def _build_products(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    idx = 1
    price_ranges = {
        "Electronics": (45.0, 420.0),
        "Home Office": (35.0, 550.0),
        "Accessories": (18.0, 120.0),
        "Software": (29.0, 299.0),
        "Apparel": (25.0, 165.0),
    }
    margin_ranges = {
        "Electronics": (0.50, 0.68),
        "Home Office": (0.48, 0.64),
        "Accessories": (0.35, 0.52),
        "Software": (0.10, 0.22),
        "Apparel": (0.38, 0.55),
    }
    for category, names in CATEGORIES.items():
        lo, hi = price_ranges[category]
        mlo, mhi = margin_ranges[category]
        for name in names:
            unit_price = round(float(rng.uniform(lo, hi)), 2)
            cost_ratio = float(rng.uniform(mlo, mhi))
            unit_cost = round(unit_price * cost_ratio, 2)
            rows.append(
                {
                    "product_id": f"PROD-{idx:03d}",
                    "product_name": name,
                    "category": category,
                    "unit_price": unit_price,
                    "unit_cost": unit_cost,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def _build_orders_and_items(
    rng: np.random.Generator,
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    n_days = len(dates)

    # Planted weekly seasonality + modest upward trend + noise
    day_idx = np.arange(n_days)
    dow = dates.dayofweek.to_numpy()
    weekly_factor = np.array([1.00, 1.05, 1.08, 1.12, 1.22, 0.86, 0.78])[dow]
    trend_factor = 1.0 + 0.0007 * day_idx

    # Daily marketing spend (correlated with orders/revenue)
    paid_search = (
        1800.0 * weekly_factor * trend_factor + rng.normal(0.0, 220.0, size=n_days)
    ).clip(600.0)
    social = (
        1100.0 * weekly_factor * (1.0 + 0.0004 * day_idx) + rng.normal(0.0, 160.0, size=n_days)
    ).clip(350.0)
    email = (450.0 + rng.normal(0.0, 65.0, size=n_days)).clip(180.0)
    total_spend = paid_search + social + email
    impressions = (total_spend * rng.uniform(38.0, 52.0, size=n_days)).astype(int)
    clicks = (impressions * rng.uniform(0.022, 0.036, size=n_days)).astype(int)

    marketing_df = pd.DataFrame(
        {
            "date": dates,
            "paid_search_spend": np.round(paid_search, 2),
            "social_spend": np.round(social, 2),
            "email_spend": np.round(email, 2),
            "total_spend": np.round(total_spend, 2),
            "impressions": impressions,
            "clicks": clicks,
        }
    )

    cust_ids = customers["customer_id"].to_numpy()
    prod_ids = products["product_id"].to_numpy()
    prod_prices = products["unit_price"].to_numpy()
    prod_costs = products["unit_cost"].to_numpy()
    topic_keys = list(REVIEW_TEMPLATES.keys())

    order_rows: list[dict] = []
    item_rows: list[dict] = []
    order_seq = 1
    item_seq = 1

    for i, dt in enumerate(dates):
        anomaly_mult = ANOMALY_MULTIPLIERS.get(dt, 1.0)
        mkt_boost = 0.75 + 0.25 * (total_spend[i] / total_spend.mean())
        expected_orders = 19.0 * weekly_factor[i] * trend_factor[i] * mkt_boost * anomaly_mult
        n_orders_today = max(2, int(rng.poisson(expected_orders)))

        for _ in range(n_orders_today):
            order_id = f"ORD-{order_seq:05d}"
            order_seq += 1
            customer_id = str(rng.choice(cust_ids))
            channel = str(rng.choice(ORDER_CHANNELS, p=[0.48, 0.26, 0.14, 0.12]))
            is_outage = dt == pd.Timestamp("2025-03-14")
            is_flash = dt == pd.Timestamp("2025-07-15")
            is_bf = dt == pd.Timestamp("2025-11-28")

            if is_outage:
                status = str(rng.choice(["completed", "refunded", "cancelled"], p=[0.55, 0.25, 0.20]))
                topic = str(rng.choice(["checkout", "support"], p=[0.75, 0.25]))
            else:
                status = str(rng.choice(["completed", "refunded", "cancelled"], p=[0.90, 0.06, 0.04]))
                if is_flash or is_bf:
                    topic = str(rng.choice(["value", "shipping", "quality"], p=[0.6, 0.25, 0.15]))
                else:
                    topic = str(rng.choice(topic_keys, p=[0.24, 0.24, 0.16, 0.18, 0.18]))

            n_items = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
            chosen = rng.choice(len(prod_ids), size=n_items, replace=False)

            subtotal = 0.0
            cost_total = 0.0
            for p_idx in chosen:
                qty = int(rng.choice([1, 2, 3], p=[0.65, 0.25, 0.10]))
                u_price = float(prod_prices[p_idx])
                u_cost = float(prod_costs[p_idx])
                line_total = round(u_price * qty, 2)
                subtotal += line_total
                cost_total += u_cost * qty
                item_rows.append(
                    {
                        "order_item_id": f"ITEM-{item_seq:06d}",
                        "order_id": order_id,
                        "product_id": str(prod_ids[p_idx]),
                        "quantity": qty,
                        "unit_price": u_price,
                        "line_total": line_total,
                    }
                )
                item_seq += 1

            # Mild discount variation, elevated during flash sale / Black Friday
            if is_flash or is_bf:
                discount_rate = float(rng.uniform(0.10, 0.22))
            else:
                discount_rate = float(rng.choice([0.0, 0.05, 0.10], p=[0.65, 0.20, 0.15]))
            discount = round(subtotal * discount_rate, 2)
            net_sales = subtotal - discount
            tax = round(net_sales * 0.08, 2)
            shipping = round(0.0 if net_sales > 150.0 else float(rng.uniform(6.0, 16.0)), 2)
            revenue = round((net_sales + tax + shipping) * (0.85 if is_outage else 1.0), 2)
            cost = round(cost_total + (shipping * 0.7), 2)
            profit = round(revenue - cost, 2)
            review_text = str(rng.choice(REVIEW_TEMPLATES[topic]))

            order_rows.append(
                {
                    "order_id": order_id,
                    "customer_id": customer_id,
                    "order_date": dt,
                    "channel": channel,
                    "status": status,
                    "subtotal": round(subtotal, 2),
                    "discount": discount,
                    "tax": tax,
                    "shipping": shipping,
                    "revenue": revenue,
                    "cost": cost,
                    "profit": profit,
                    "review_text": review_text,
                }
            )

    return pd.DataFrame(order_rows), pd.DataFrame(item_rows), marketing_df


def _build_legacy_leads(rng: np.random.Generator, n_leads: int = 500) -> pd.DataFrame:
    start = pd.Timestamp("2020-01-01")
    offsets = rng.integers(0, 730, size=n_leads)
    dates = [start + pd.Timedelta(days=int(d)) for d in offsets]
    companies = [
        f"{rng.choice(COMPANY_PREFIXES)} {rng.choice(COMPANY_SUFFIXES)}" for _ in range(n_leads)
    ]
    countries = [CITIES_COUNTRIES[int(i)][1] for i in rng.integers(0, len(CITIES_COUNTRIES), n_leads)]
    sources = rng.choice(LEAD_SOURCES, size=n_leads)
    converted = rng.choice([0, 1], size=n_leads, p=[0.78, 0.22])
    return pd.DataFrame(
        {
            "lead_id": [f"LEAD-{i + 1:04d}" for i in range(n_leads)],
            "created_date": pd.to_datetime(dates),
            "company": companies,
            "country": countries,
            "source": sources,
            "converted": converted,
        }
    )


def _build_compat_sample_csv(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate orders into daily 2025 metrics matching legacy sample.csv schema."""
    daily = (
        orders.groupby("order_date", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            costs=("cost", "sum"),
            profit=("profit", "sum"),
            tax=("tax", "sum"),
            shipping=("shipping", "sum"),
            transactions=("order_id", "count"),
        )
        .rename(columns={"order_date": "date"})
        .sort_values("date")
    )
    for col in ["revenue", "costs", "profit", "tax", "shipping"]:
        daily[col] = daily[col].round(2)
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    return daily


def _build_compat_customers_csv(rng: np.random.Generator, n_customers: int = 1000) -> pd.DataFrame:
    """Generate customers-1000.csv with legacy schema and 2020-2021 subscription dates."""
    first = rng.choice(FIRST_NAMES, size=n_customers)
    last = rng.choice(LAST_NAMES, size=n_customers)
    city_idx = rng.integers(0, len(CITIES_COUNTRIES), size=n_customers)
    cities = [CITIES_COUNTRIES[i][0] for i in city_idx]
    countries = [CITIES_COUNTRIES[i][1] for i in city_idx]
    companies = [
        f"{rng.choice(COMPANY_PREFIXES)} {rng.choice(COMPANY_SUFFIXES)}"
        for _ in range(n_customers)
    ]
    start = pd.Timestamp("2020-01-01")
    offsets = rng.integers(0, 730, size=n_customers)
    sub_dates = [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in offsets]
    return pd.DataFrame(
        {
            "Index": np.arange(1, n_customers + 1),
            "Customer Id": [f"LEGACY-{i + 1:04d}" for i in range(n_customers)],
            "First Name": first,
            "Last Name": last,
            "Company": companies,
            "City": cities,
            "Country": countries,
            "Phone 1": [
                f"+1-555-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}"
                for _ in range(n_customers)
            ],
            "Phone 2": [
                f"+1-555-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}"
                for _ in range(n_customers)
            ],
            "Email": [
                f"{f.lower()}.{l.lower()}{i}@legacy.example.com"
                for i, (f, l) in enumerate(zip(first, last))
            ],
            "Subscription Date": sub_dates,
            "Website": [
                f"https://www.{c.lower().replace(' ', '')}.example.com" for c in companies
            ],
        }
    )


def seed_all(db_path: Path | None = None, sandbox_dir: Path | None = None) -> dict:
    """Generate the DuckDB warehouse and backwards-compatible sandbox CSVs."""
    rng = np.random.default_rng(SEED)
    resolved_db = Path(db_path).expanduser().resolve() if db_path else get_db_path()
    resolved_sandbox = (
        Path(sandbox_dir).expanduser().resolve() if sandbox_dir else get_sandbox_dir()
    )
    resolved_db.parent.mkdir(parents=True, exist_ok=True)
    resolved_sandbox.mkdir(parents=True, exist_ok=True)

    customers_df = _build_customers(rng)
    products_df = _build_products(rng)
    orders_df, order_items_df, marketing_df = _build_orders_and_items(rng, customers_df, products_df)
    legacy_leads_df = _build_legacy_leads(rng)

    # Write DuckDB warehouse cleanly
    if resolved_db.exists():
        resolved_db.unlink()
    conn = duckdb.connect(str(resolved_db))
    try:
        tables = {
            "customers": customers_df,
            "products": products_df,
            "orders": orders_df,
            "order_items": order_items_df,
            "marketing_spend": marketing_df,
            "legacy_leads_2020": legacy_leads_df,
        }
        for table_name, df in tables.items():
            conn.register("_seed_df", df)
            conn.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _seed_df")
            conn.unregister("_seed_df")
    finally:
        conn.close()

    # Write backwards-compatible sandbox CSVs
    sample_csv_df = _build_compat_sample_csv(orders_df)
    compat_customers_df = _build_compat_customers_csv(rng)
    sample_csv_path = resolved_sandbox / "sample.csv"
    customers_csv_path = resolved_sandbox / "customers-1000.csv"
    sample_csv_df.to_csv(sample_csv_path, index=False)
    compat_customers_df.to_csv(customers_csv_path, index=False)

    return {
        "db_path": str(resolved_db),
        "sandbox_dir": str(resolved_sandbox),
        "table_rows": {
            "customers": len(customers_df),
            "products": len(products_df),
            "orders": len(orders_df),
            "order_items": len(order_items_df),
            "marketing_spend": len(marketing_df),
            "legacy_leads_2020": len(legacy_leads_df),
        },
        "csv_files": {
            "sample.csv": len(sample_csv_df),
            "customers-1000.csv": len(compat_customers_df),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed local DuckDB warehouse and sandbox CSVs.")
    parser.add_argument("--db-path", type=Path, default=None, help="Output DuckDB path.")
    parser.add_argument("--sandbox-dir", type=Path, default=None, help="Output sandbox CSV dir.")
    args = parser.parse_args()

    summary = seed_all(db_path=args.db_path, sandbox_dir=args.sandbox_dir)
    print(f"Seeded DuckDB warehouse: {summary['db_path']}")
    for name, count in summary["table_rows"].items():
        print(f"  - {name}: {count:,} rows")
    print(f"Seeded sandbox CSVs in: {summary['sandbox_dir']}")
    for name, count in summary["csv_files"].items():
        print(f"  - {name}: {count:,} rows")


if __name__ == "__main__":
    main()
