-- =====================================================================
--  Warehouse schema: star model built from the Online Retail extract.
--  SQLite dialect. Executed by pipeline.py on every run.
-- =====================================================================
PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------
-- Pipeline metadata (audit trail: what ran, when, how many rows)
-- ---------------------------------------------------------------------
CREATE TABLE pipeline_run (
    run_id       TEXT PRIMARY KEY,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    raw_file     TEXT NOT NULL,
    raw_rows     INTEGER NOT NULL,
    status       TEXT NOT NULL
);

CREATE TABLE etl_run_log (
    log_id     INTEGER PRIMARY KEY,
    run_id     TEXT NOT NULL REFERENCES pipeline_run(run_id),
    stage      TEXT NOT NULL,
    table_name TEXT NOT NULL,
    rows_in    INTEGER NOT NULL,
    rows_out   INTEGER NOT NULL,
    notes      TEXT,
    logged_at  TEXT NOT NULL
);

-- ---------------------------------------------------------------------
-- Dimensions
-- ---------------------------------------------------------------------
CREATE TABLE dim_customer (
    customer_key     INTEGER PRIMARY KEY,           -- surrogate key, 0 = guest/unknown
    customer_id      INTEGER UNIQUE,                -- natural key, NULL for the guest member
    country          TEXT NOT NULL,
    is_identified    INTEGER NOT NULL CHECK (is_identified IN (0, 1)),
    first_order_date TEXT,
    last_order_date  TEXT
);

CREATE TABLE dim_product (
    product_key             INTEGER PRIMARY KEY,
    stock_code              TEXT NOT NULL UNIQUE,   -- natural key, normalised to upper case
    description             TEXT NOT NULL,
    description_was_imputed INTEGER NOT NULL DEFAULT 0 CHECK (description_was_imputed IN (0, 1)),
    first_sold_date         TEXT,
    last_sold_date          TEXT
);

CREATE TABLE dim_date (
    date_key     INTEGER PRIMARY KEY,               -- yyyymmdd
    full_date    TEXT NOT NULL UNIQUE,
    year         INTEGER NOT NULL,
    quarter      INTEGER NOT NULL,
    month        INTEGER NOT NULL,
    month_name   TEXT NOT NULL,
    day          INTEGER NOT NULL,
    weekday_num  INTEGER NOT NULL,                  -- 0 = Monday
    weekday_name TEXT NOT NULL,
    is_weekend   INTEGER NOT NULL CHECK (is_weekend IN (0, 1))
);

-- ---------------------------------------------------------------------
-- Facts
-- ---------------------------------------------------------------------
CREATE TABLE fact_sales (
    sale_key     INTEGER PRIMARY KEY,
    invoice_no   TEXT NOT NULL,
    invoice_line INTEGER NOT NULL,
    date_key     INTEGER NOT NULL REFERENCES dim_date(date_key),
    customer_key INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    product_key  INTEGER NOT NULL REFERENCES dim_product(product_key),
    quantity     INTEGER NOT NULL CHECK (quantity > 0),
    unit_price   REAL NOT NULL CHECK (unit_price > 0),
    revenue      REAL NOT NULL,
    hour         INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
    price_band   TEXT NOT NULL,               -- budget / mid / high / premium (engineered)
    is_outlier   INTEGER NOT NULL DEFAULT 0 CHECK (is_outlier IN (0, 1)),
    UNIQUE (invoice_no, invoice_line)
);

CREATE TABLE fact_returns (
    return_key      INTEGER PRIMARY KEY,
    invoice_no      TEXT NOT NULL,
    invoice_line    INTEGER NOT NULL,
    date_key        INTEGER NOT NULL REFERENCES dim_date(date_key),
    customer_key    INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    product_key     INTEGER NOT NULL REFERENCES dim_product(product_key),
    quantity        INTEGER NOT NULL CHECK (quantity <> 0),
    unit_price      REAL NOT NULL CHECK (unit_price > 0),
    revenue         REAL NOT NULL,
    hour            INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
    price_band      TEXT NOT NULL,            -- budget / mid / high / premium (engineered)
    is_outlier      INTEGER NOT NULL DEFAULT 0 CHECK (is_outlier IN (0, 1)),
    is_cancellation INTEGER NOT NULL CHECK (is_cancellation IN (0, 1)),
    UNIQUE (invoice_no, invoice_line)
);

CREATE TABLE customer_rfm (
    customer_key     INTEGER PRIMARY KEY REFERENCES dim_customer(customer_key),
    recency_days     INTEGER NOT NULL,
    frequency_orders INTEGER NOT NULL,
    monetary         REAL NOT NULL,
    avg_order_value  REAL NOT NULL,
    r_score          INTEGER NOT NULL CHECK (r_score BETWEEN 1 AND 5),
    f_score          INTEGER NOT NULL CHECK (f_score BETWEEN 1 AND 5),
    m_score          INTEGER NOT NULL CHECK (m_score BETWEEN 1 AND 5),
    segment          TEXT NOT NULL
);

-- Rejected lines, kept for audit instead of being thrown away.
CREATE TABLE quarantine (
    quarantine_key    INTEGER PRIMARY KEY,
    source_row        INTEGER,               -- line number in the raw CSV
    quarantine_reason TEXT NOT NULL,
    raw_invoice_no    TEXT,                  -- raw values, exactly as delivered
    raw_stock_code    TEXT,
    raw_description   TEXT,
    raw_quantity      TEXT,
    raw_invoice_date  TEXT,
    raw_unit_price    TEXT,
    raw_customer_id   TEXT,
    raw_country       TEXT
);
