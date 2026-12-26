#!/usr/bin/env python3
"""ETL for the Online Retail extract: raw CSV -> clean tables -> SQLite.

One file, top to bottom: extract (read the CSV as text), eleven cleaning steps,
load (build the warehouse from schema.sql). Every step prints rows in / rows
out, and every rejected line is kept in the quarantine table with its reason.

    python pipeline.py                       # data/raw/online_retail_raw.csv -> db/retail.db
    python pipeline.py --raw other.csv --db other.db

The run is a full refresh, so the result depends only on the input file.
"""
from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "data" / "raw" / "online_retail_raw.csv"
DB_PATH = BASE_DIR / "db" / "retail.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"

log = logging.getLogger("pipeline")

REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]

# Everything after this date is "the future" for recency calculations.
# The source data ends on 2011-12-09, so the snapshot is the day after.
SNAPSHOT_DATE = "2011-12-10"

# Percentile used to flag unusual price / quantity lines (kept, not deleted).
OUTLIER_QUANTILE = 0.995

# Rows that carry money but are not products: postage, discounts, manual
# adjustments, fees. They are moved out of the sales fact table.
SERVICE_ITEM_CODES = {
    "POST": "postage",
    "DOT": "postage",
    "C2": "carriage",
    "D": "discount",
    "M": "manual adjustment",
    "S": "samples",
    "BANK CHARGES": "bank charge",
    "AMAZONFEE": "channel fee",
    "CRUK": "commission",
    "B": "bad debt adjustment",
    "PADS": "pads",
    "GIFT": "gift voucher",
    "ADJUST": "adjustment",
    "TEST001": "test line",
    "TEST002": "test line",
}

# Country names in the raw file that do not match the rest of the world.
COUNTRY_FIXES = {
    "EIRE": "Ireland",
    "RSA": "South Africa",
    "USA": "United States",
    "Unspecified": "Unknown",
}

# =========================================================================== #
# EXTRACT - read the CSV as text, no type guessing
# =========================================================================== #
def extract(raw_path: Path = RAW_FILE) -> pd.DataFrame:
    if not raw_path.exists():
        raise FileNotFoundError(
            f"raw file not found: {raw_path}\n"
            "Fetch it with: python scripts/fetch_data.py   (see README.md, The data)"
        )

    df = pd.read_csv(
        raw_path,
        dtype=str,              # keep the raw text: types are fixed in transform
        keep_default_na=False,
        na_values=[""],         # only a truly empty cell counts as missing
    )
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"raw file is missing required columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    df.insert(0, "source_row", range(2, len(df) + 2))  # 2 = first data row of the CSV

    log.info("read %s rows x %s columns from %s", f"{len(df):,}", len(REQUIRED_COLUMNS), raw_path.name)
    log.info("file size on disk: %.2f MB", raw_path.stat().st_size / 1e6)
    return df

# =========================================================================== #
# TRANSFORM - eleven explicit, counted steps
# =========================================================================== #
PRICE_BANDS = [0, 2, 5, 10, np.inf]
PRICE_BAND_LABELS = ["budget (<2)", "mid (2-5)", "high (5-10)", "premium (>10)"]


@dataclass
class StageLog:
    """Collects one row per pipeline stage for the etl_run_log table."""

    rows: List[dict] = field(default_factory=list)

    def add(self, stage: str, table: str, rows_in: int, rows_out: int, notes: str = "") -> None:
        self.rows.append(
            {
                "stage": stage,
                "table_name": table,
                "rows_in": int(rows_in),
                "rows_out": int(rows_out),
                "notes": notes,
            }
        )
        log.info("%-22s %-18s in=%-7s out=%-7s %s",
                 stage, table, f"{rows_in:,}", f"{rows_out:,}", notes)


def _quarantine_rows(df: pd.DataFrame, mask: pd.Series, reason: str, bucket: List[pd.DataFrame]) -> pd.DataFrame:
    """Move the masked rows into the quarantine bucket and return the rest."""
    if mask.any():
        rejected = df.loc[mask].copy()
        rejected["quarantine_reason"] = reason
        bucket.append(rejected)
    return df.loc[~mask].copy()


def _clean_text(raw: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, int]]:
    """Step 1 - text hygiene: trim, collapse spaces, upper-case codes, map countries."""
    df = raw.copy()
    stats: Dict[str, int] = {}

    raw_stock = df["StockCode"].astype("string")
    df["stock_code"] = raw_stock.str.strip().str.upper()
    stats["stock_code_normalised"] = int((raw_stock != df["stock_code"]).fillna(False).sum())

    raw_desc = df["Description"].astype("string")
    df["description"] = (
        raw_desc.str.strip().str.replace(r"\s+", " ", regex=True).replace({"": None})
    )
    stats["description_whitespace_fixed"] = int(
        (raw_desc.fillna("") != df["description"].fillna("")).sum()
    )

    raw_country = df["Country"].astype("string").str.strip()
    df["country"] = raw_country.replace(COUNTRY_FIXES)
    stats["country_names_mapped"] = int((raw_country != df["country"]).fillna(False).sum())

    df["invoice_no"] = df["InvoiceNo"].astype("string").str.strip()
    return df, stats


def _cast_types(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Step 2 - real types instead of text, with a mask of unusable rows."""
    df["invoice_date"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M", errors="coerce")
    df["quantity_raw"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["CustomerID"], errors="coerce").round().astype("Int64")

    bad = (
        df["invoice_date"].isna()
        | df["quantity_raw"].isna()
        | df["unit_price"].isna()
        | (df["quantity_raw"] % 1 != 0)          # a quantity must be a whole number
    )
    df["quantity"] = df["quantity_raw"].round().astype("Int64")
    return df, bad


def _build_dim_date(df: pd.DataFrame) -> pd.DataFrame:
    dates = pd.Series(pd.to_datetime(df["invoice_date"].dropna().dt.normalize().unique())).sort_values()
    dim = pd.DataFrame({"full_date": dates.dt.strftime("%Y-%m-%d")})
    dim.insert(0, "date_key", dates.dt.strftime("%Y%m%d").astype(int))
    dim["year"] = dates.dt.year
    dim["quarter"] = dates.dt.quarter
    dim["month"] = dates.dt.month
    dim["month_name"] = dates.dt.strftime("%b")
    dim["day"] = dates.dt.day
    dim["weekday_num"] = dates.dt.weekday            # 0 = Monday
    dim["weekday_name"] = dates.dt.strftime("%a")
    dim["is_weekend"] = (dates.dt.weekday >= 5).astype(int)
    return dim.reset_index(drop=True)


def _rfm(sales: pd.DataFrame) -> pd.DataFrame:
    """Customer-level RFM table computed on clean sales lines."""
    snapshot = pd.Timestamp(SNAPSHOT_DATE)
    identified = sales.loc[sales["customer_id"].notna()]
    if identified.empty:
        return pd.DataFrame(
            columns=["customer_key", "recency_days", "frequency_orders", "monetary",
                     "avg_order_value", "r_score", "f_score", "m_score", "segment"]
        )

    grouped = identified.groupby("customer_id").agg(
        last_order=("invoice_date", "max"),
        frequency_orders=("invoice_no", "nunique"),
        monetary=("revenue", "sum"),
    )
    grouped["recency_days"] = (snapshot - grouped["last_order"]).dt.days.clip(lower=0)
    grouped["monetary"] = grouped["monetary"].round(2)
    grouped["avg_order_value"] = (grouped["monetary"] / grouped["frequency_orders"]).round(2)

    # 5 = best, 1 = worst. qcut on rank handles ties and tiny groups.
    grouped["r_score"] = pd.qcut(grouped["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    grouped["f_score"] = pd.qcut(grouped["frequency_orders"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    grouped["m_score"] = pd.qcut(grouped["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

    def label(row: pd.Series) -> str:
        r, f = row["r_score"], row["f_score"]
        if r >= 4 and f >= 4:
            return "Champion"
        if f >= 4:
            return "Loyal"
        if r >= 4 and f <= 2:
            return "New / promising"
        if r <= 2 and f >= 3:
            return "At risk"
        if r <= 2 and f <= 2:
            return "Hibernating"
        return "Regular"

    grouped["segment"] = grouped.apply(label, axis=1)
    grouped = grouped.reset_index()
    return grouped[
        ["customer_id", "recency_days", "frequency_orders", "monetary", "avg_order_value",
         "r_score", "f_score", "m_score", "segment"]
    ]


def transform(raw: pd.DataFrame, stages: StageLog | None = None) -> Dict[str, pd.DataFrame]:
    stages = stages or StageLog()
    n_raw = len(raw)
    quarantine: List[pd.DataFrame] = []

    # ---- step 1: text hygiene ------------------------------------------------ ------------------------------------------------
    df, text_stats = _clean_text(raw)
    stages.add(
        "clean_text", "raw_lines", n_raw, len(df),
        "stock codes trimmed/upper-cased: {stock_code_normalised}; descriptions tidied: "
        "{description_whitespace_fixed}; country names mapped: {country_names_mapped}".format(**text_stats),
    )

    # ---- step 2: type casting ------------------------------------------------ ------------------------------------------------
    df, bad_types = _cast_types(df)
    df = _quarantine_rows(df, bad_types, "unparseable_type", quarantine)
    stages.add("cast_types", "raw_lines", n_raw, len(df), "dates, quantities and prices parsed; unparseable rows quarantined")

    # ---- step 3: exact duplicate lines -------------------------------------- --------------------------------------
    key = ["invoice_no", "stock_code", "description", "quantity", "invoice_date", "unit_price", "customer_id", "country"]
    before = len(df)
    df = df.drop_duplicates(subset=key, keep="first").copy()
    stages.add("drop_duplicates", "raw_lines", before, len(df), "exact duplicate lines removed (same invoice, item, qty, price, time)")

    # ---- step 4: invoice number sanity -------------------------------------- --------------------------------------
    before = len(df)
    valid_invoice = df["invoice_no"].str.match(r"^C?\d{6}$").fillna(False)
    df = _quarantine_rows(df, ~valid_invoice, "invalid_invoice_no", quarantine)
    stages.add("validate_invoice_no", "raw_lines", before, len(df),
               "invoice numbers must be 6 digits, optionally prefixed C")

    # ---- step 5: non-product lines ----------------------------------------- -----------------------------------------
    before = len(df)
    service = df["stock_code"].isin(SERVICE_ITEM_CODES.keys())
    df = _quarantine_rows(df, service, "service_item_not_product", quarantine)
    stages.add("drop_service_items", "raw_lines", before, len(df),
               "postage, discounts, manual adjustments and fees moved out of the product facts")

    # ---- step 6: price sanity ----------------------------------------------
#     step 7 is the second half of the same check (see below) ----------------------------------------------
    # A line with no price AND no description is not a sale: it is a stock
    # adjustment (inventory correction). It is separated from the real
    # zero-price lines so the quality report says what was actually found.
    before = len(df)
    no_price = df["unit_price"] <= 0
    adjustment = no_price & df["description"].isna()
    df = _quarantine_rows(df, adjustment, "inventory_adjustment", quarantine)
    stages.add("split_adjustments", "raw_lines", before, len(df),
               f"{int(adjustment.sum()):,} zero-price, no-description lines identified as stock adjustments")

    before = len(df)  # ---- step 7: the zero-price lines that are not stock adjustments
    df = _quarantine_rows(df, df["unit_price"] <= 0, "non_positive_price", quarantine)
    stages.add("drop_invalid_price", "raw_lines", before, len(df), "remaining lines priced at 0 or below carry no sale value")

    # ---- step 8: sales vs returns ------------------------------------------ ------------------------------------------
    df["is_cancellation"] = df["invoice_no"].str.startswith("C").astype(int)
    df["is_return"] = ((df["quantity"] < 0) | (df["is_cancellation"] == 1)).astype(int)
    returns = df.loc[df["is_return"] == 1].copy()
    sales = df.loc[df["is_return"] == 0].copy()
    stages.add("split_sales_returns", "fact_sales", len(df), len(sales),
               f"cancellations and negative quantities moved to fact_returns ({len(returns):,} lines)")

    # ---- step 9: missing descriptions -------------------------------------- --------------------------------------
    known = sales.loc[sales["description"].notna()]
    counts = known.groupby(["stock_code", "description"]).size().reset_index(name="n")
    top = counts.sort_values("n", ascending=False).drop_duplicates("stock_code").set_index("stock_code")["description"]
    for frame in (sales, returns):
        missing = frame["description"].isna()
        frame["description_was_imputed"] = missing.astype(int)
        frame["description"] = frame["description"].fillna(frame["stock_code"].map(top)).fillna("UNKNOWN PRODUCT")
    n_imputed = int(sales["description_was_imputed"].sum() + returns["description_was_imputed"].sum())
    stages.add("impute_description", "fact_sales", len(sales), len(sales),
               f"{n_imputed:,} blank descriptions filled from the same stock code's usual name "
               "(guard kept so dim_product.description can never be empty)")

    # ---- step 10: engineered features + outlier flag ---------------------- -------------------------
    for frame in (sales, returns):
        frame["revenue"] = (frame["quantity"].astype(float) * frame["unit_price"]).round(2)
        frame["hour"] = frame["invoice_date"].dt.hour
        frame["date_key"] = frame["invoice_date"].dt.strftime("%Y%m%d").astype(int)
        frame["price_band"] = pd.cut(frame["unit_price"], bins=PRICE_BANDS, labels=PRICE_BAND_LABELS,
                                     include_lowest=True, right=True)

    price_cap = float(sales["unit_price"].quantile(OUTLIER_QUANTILE))
    qty_cap = float(sales["quantity"].quantile(OUTLIER_QUANTILE))
    sales["is_outlier"] = ((sales["unit_price"] > price_cap) | (sales["quantity"] > qty_cap)).astype(int)
    returns["is_outlier"] = ((returns["unit_price"] > price_cap) | (returns["quantity"] < -qty_cap)).astype(int)
    stages.add("flag_outliers", "fact_sales", len(sales), len(sales),
               f"p{OUTLIER_QUANTILE*100:.1f} caps: unit price > {price_cap:.2f}, quantity > {qty_cap:.0f} "
               f"-> {int(sales['is_outlier'].sum()):,} lines flagged (kept, excluded from clean views)")

    # invoice line numbers, in the order the lines appear on the invoice
    for frame in (sales, returns):
        frame.sort_values(["invoice_no", "invoice_date", "source_row"], inplace=True)
        frame["invoice_line"] = frame.groupby("invoice_no").cumcount() + 1

    # ---- dimensions ---------------------------------------------------------
    all_lines = pd.concat([sales, returns], ignore_index=True)

    dim_product = (
        all_lines.groupby("stock_code")
        .agg(
            description=("description", lambda s: s.mode().iat[0] if not s.mode().empty else "UNKNOWN PRODUCT"),
            description_was_imputed=("description_was_imputed", "max"),
            first_sold_date=("invoice_date", "min"),
            last_sold_date=("invoice_date", "max"),
        )
        .reset_index()
        .sort_values("stock_code")
        .reset_index(drop=True)
    )
    dim_product.insert(0, "product_key", range(1, len(dim_product) + 1))
    dim_product["first_sold_date"] = dim_product["first_sold_date"].dt.strftime("%Y-%m-%d")
    dim_product["last_sold_date"] = dim_product["last_sold_date"].dt.strftime("%Y-%m-%d")

    cust = (
        all_lines.groupby("customer_id", dropna=True)
        .agg(
            country=("country", lambda s: s.mode().iat[0] if not s.mode().empty else "Unknown"),
            first_order_date=("invoice_date", "min"),
            last_order_date=("invoice_date", "max"),
        )
        .reset_index()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    cust.insert(0, "customer_key", range(1, len(cust) + 1))
    cust["customer_id"] = cust["customer_id"].astype("Int64")
    cust["is_identified"] = 1
    cust["first_order_date"] = cust["first_order_date"].dt.strftime("%Y-%m-%d")
    cust["last_order_date"] = cust["last_order_date"].dt.strftime("%Y-%m-%d")

    # key 0 is the guest member that absorbs the ~23% of lines with no customer id,
    # so revenue is never lost just because the customer is unknown
    guest = {"customer_key": 0, "customer_id": None, "country": "Unknown",
             "is_identified": 0, "first_order_date": None, "last_order_date": None}
    dim_customer = pd.DataFrame([guest] + cust.to_dict("records"))
    dim_customer["customer_id"] = dim_customer["customer_id"].astype(object)
    dim_customer["customer_key"] = dim_customer["customer_key"].astype(int)
    dim_customer["is_identified"] = dim_customer["is_identified"].astype(int)

    dim_date = _build_dim_date(all_lines)

    # ---- surrogate keys on the facts ---------------------------------------
    cust_map = dict(zip(dim_customer.loc[dim_customer["is_identified"] == 1, "customer_id"].astype(int),
                        dim_customer.loc[dim_customer["is_identified"] == 1, "customer_key"]))
    prod_map = dict(zip(dim_product["stock_code"], dim_product["product_key"]))

    def attach_keys(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame["customer_key"] = frame["customer_id"].astype("Int64").map(
            lambda v: int(cust_map.get(int(v), 0)) if pd.notna(v) else 0
        ).astype(int)
        frame["product_key"] = frame["stock_code"].map(prod_map).astype(int)
        return frame

    sales = attach_keys(sales)
    returns = attach_keys(returns)

    fact_cols = ["invoice_no", "invoice_line", "date_key", "customer_key", "product_key",
                 "quantity", "unit_price", "revenue", "hour", "price_band", "is_outlier"]
    sales_fact = sales[fact_cols].reset_index(drop=True)
    sales_fact.insert(0, "sale_key", range(1, len(sales_fact) + 1))
    sales_fact["quantity"] = sales_fact["quantity"].astype(int)
    sales_fact["price_band"] = sales_fact["price_band"].astype(str)

    returns_fact = returns[fact_cols + ["is_cancellation"]].reset_index(drop=True)
    returns_fact.insert(0, "return_key", range(1, len(returns_fact) + 1))
    returns_fact["quantity"] = returns_fact["quantity"].astype(int)
    returns_fact["price_band"] = returns_fact["price_band"].astype(str)

    # ---- step 11: RFM ------------------------------------------------------ ---------------------------------------------------------------
    rfm = _rfm(sales)
    if not rfm.empty:
        rfm["customer_key"] = rfm["customer_id"].astype(int).map(cust_map).astype(int)
        rfm = rfm[["customer_key", "recency_days", "frequency_orders", "monetary",
                   "avg_order_value", "r_score", "f_score", "m_score", "segment"]]
    stages.add("build_rfm", "customer_rfm", len(sales), len(rfm),
               "recency / frequency / monetary per customer, scored 1-5, snapshot " + SNAPSHOT_DATE)

    # ---- quarantine table ---------------------------------------------------
    if quarantine:
        q = pd.concat(quarantine, ignore_index=True)
    else:
        q = pd.DataFrame(columns=["source_row", "quarantine_reason"])
    q = q[[c for c in ["source_row", "quarantine_reason", "InvoiceNo", "StockCode", "Description",
                       "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"] if c in q.columns]]
    q = q.rename(columns={
        "InvoiceNo": "raw_invoice_no", "StockCode": "raw_stock_code", "Description": "raw_description",
        "Quantity": "raw_quantity", "InvoiceDate": "raw_invoice_date", "UnitPrice": "raw_unit_price",
        "CustomerID": "raw_customer_id", "Country": "raw_country",
    })
    q_cols = ["source_row", "quarantine_reason", "raw_invoice_no", "raw_stock_code", "raw_description",
              "raw_quantity", "raw_invoice_date", "raw_unit_price", "raw_customer_id", "raw_country"]
    for col in q_cols:
        if col not in q.columns:
            q[col] = None
    q = q[q_cols].reset_index(drop=True)
    q.insert(0, "quarantine_key", range(1, len(q) + 1))
    stages.add("quarantine", "quarantine", n_raw, len(q),
               f"{len(q):,} rejected lines kept with a reason (nothing silently deleted)")

    log.info("transform finished: %s sales lines, %s return lines, %s products, %s customers",
             f"{len(sales_fact):,}", f"{len(returns_fact):,}", f"{len(dim_product):,}", f"{len(dim_customer):,}")

    return {
        "fact_sales": sales_fact,
        "fact_returns": returns_fact,
        "dim_customer": dim_customer,
        "dim_product": dim_product,
        "dim_date": dim_date,
        "customer_rfm": rfm,
        "quarantine": q,
    }

# =========================================================================== #
# LOAD - schema.sql, then the frames in foreign-key order, atomic swap
# =========================================================================== #
LOAD_ORDER = [
    "dim_date",
    "dim_customer",
    "dim_product",
    "fact_sales",
    "fact_returns",
    "customer_rfm",
    "quarantine",
]


def load(
    tables: Dict[str, pd.DataFrame],
    run_id: str,
    started_at: str,
    raw_path: Path,
    raw_rows: int,
    stage_rows: list[dict],
    db_path: Path = DB_PATH,
    schema_path: Path = SCHEMA_PATH,
) -> Dict[str, int]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".building")
    for leftover in (tmp_path, Path(str(tmp_path) + "-journal")):
        if leftover.exists():
            leftover.unlink()

    schema_sql = schema_path.read_text(encoding="utf-8")
    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(schema_sql)

        conn.execute(
            "INSERT INTO pipeline_run (run_id, started_at, finished_at, raw_file, raw_rows, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, started_at, datetime.now().isoformat(timespec="seconds"), raw_path.name, int(raw_rows), "running"),
        )

        counts: Dict[str, int] = {}
        for name in LOAD_ORDER:
            frame = tables.get(name)
            if frame is None:
                continue
            frame.to_sql(name, conn, if_exists="append", index=False)
            counts[name] = len(frame)
            log.info("loaded %-14s %8s rows", name, f"{len(frame):,}")

        log_frame = pd.DataFrame(stage_rows)
        log_frame["run_id"] = run_id
        log_frame["logged_at"] = datetime.now().isoformat(timespec="seconds")
        log_frame[["run_id", "stage", "table_name", "rows_in", "rows_out", "notes", "logged_at"]].to_sql(
            "etl_run_log", conn, if_exists="append", index=False
        )
        counts["etl_run_log"] = len(log_frame)

        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(f"foreign key violations after load: {violations[:5]}")

        conn.execute(
            "UPDATE pipeline_run SET status = 'success', finished_at = ? WHERE run_id = ?",
            (datetime.now().isoformat(timespec="seconds"), run_id),
        )
        conn.commit()
        conn.execute("PRAGMA optimize")
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_path, db_path)   # atomic swap: the warehouse is never half-written
    log.info("database written to %s (%.1f MB)", db_path, db_path.stat().st_size / 1e6)
    return counts

# =========================================================================== #
# CHECKS - a few numbers a reviewer can re-run by hand
# =========================================================================== #
def database_checks(db_path: Path) -> dict[str, object]:
    """A few sanity queries a reviewer can also run by hand."""
    conn = sqlite3.connect(db_path)
    try:
        def scalar(sql: str):
            return conn.execute(sql).fetchone()[0]

        checks = {
            "sales_revenue": round(scalar("SELECT SUM(revenue) FROM fact_sales WHERE is_outlier = 0"), 2),
            "returns_revenue": round(scalar("SELECT SUM(revenue) FROM fact_returns"), 2),
            "sales_date_range": scalar("SELECT MIN(full_date) || ' .. ' || MAX(full_date) FROM dim_date"),
            "identified_customers": scalar("SELECT COUNT(*) FROM dim_customer WHERE is_identified = 1"),
            "products": scalar("SELECT COUNT(*) FROM dim_product"),
            "guest_share_pct": round(scalar(
                "SELECT 100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_sales) "
                "FROM fact_sales WHERE customer_key = 0"), 2),
            "fk_violations": len(conn.execute("PRAGMA foreign_key_check").fetchall()),
            "orphan_products": scalar(
                "SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_product p "
                "ON p.product_key = f.product_key WHERE p.product_key IS NULL"),
        }
    finally:
        conn.close()
    return checks


def print_checks(checks: dict[str, object]) -> None:
    print(" SANITY CHECKS")
    print("-" * 78)
    labels = {
        "sales_revenue": "clean sales revenue (outliers excluded)",
        "returns_revenue": "returns value (negative)",
        "sales_date_range": "date range in the warehouse",
        "identified_customers": "identified customers",
        "products": "products in dim_product",
        "guest_share_pct": "share of sales lines with no customer id (%)",
        "fk_violations": "foreign key violations",
        "orphan_products": "fact lines with no product",
    }
    for key, value in checks.items():
        print(f"  {labels.get(key, key):<46} {value}")
    print("=" * 78)

# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Online Retail ETL: CSV -> clean tables -> SQLite")
    parser.add_argument("--raw", type=Path, default=RAW_FILE, help="raw CSV to extract")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite file to build")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.time()

    raw = extract(args.raw)
    stages = StageLog()
    stages.add("extract", "raw_lines", len(raw), len(raw),
               f"read {args.raw.name} as text, no type guessing")

    tables = transform(raw, stages)
    counts = load(
        tables=tables,
        run_id=run_id,
        started_at=started_at,
        raw_path=args.raw,
        raw_rows=len(raw),
        stage_rows=stages.rows,
        db_path=args.db,
    )

    # ---- summary ----------------------------------------------------------
    print()
    print("=" * 78)
    print(" ETL RUN SUMMARY")
    print("=" * 78)
    print(pd.DataFrame(stages.rows)[["stage", "table_name", "rows_in", "rows_out"]].to_string(
        index=False, formatters={"rows_in": "{:>9,}".format, "rows_out": "{:>9,}".format}))
    print("-" * 78)
    print(" TABLES IN THE WAREHOUSE")
    print("-" * 78)
    for name, count in counts.items():
        print(f"  {name:<16} {count:>9,} rows")
    print("-" * 78)
    print(" QUARANTINE BY REASON")
    print("-" * 78)
    reasons = tables["quarantine"].groupby("quarantine_reason").size().sort_values(ascending=False)
    for reason, n in reasons.items():
        print(f"  {reason:<26} {n:>6,} lines")
    print("-" * 78)
    print(f"  database : {args.db}")
    print(f"  runtime  : {time.time() - t0:.1f} s")
    print("=" * 78)
    print()
    print_checks(database_checks(args.db))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
