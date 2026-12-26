#!/usr/bin/env python3
"""Rebuild data/raw/online_retail_raw.csv from the official UCI download.

The repository does not ship the CSV (46 MB). This script downloads the UCI
archive, converts the .xlsx inside it to the CSV the pipeline reads, and writes
it to data/raw/online_retail_raw.csv.

    python scripts/fetch_data.py            # does nothing if the CSV is already there
    python scripts/fetch_data.py --force    # download again and overwrite

Dataset: UCI Machine Learning Repository, Online Retail (id 352), CC BY 4.0.
Needs openpyxl, which is in requirements.txt because the archive holds an .xlsx.
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "online_retail_raw.csv"

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
EXPECTED_ROWS = 541_909
COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]
TEXT_COLUMNS = {"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str}


def fetch(force: bool = False) -> int:
    if RAW_PATH.exists() and not force:
        size = RAW_PATH.stat().st_size / 1e6
        print(f"{RAW_PATH} already exists ({size:.1f} MB). Nothing to do; --force replaces it.")
        return 0

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=180) as response:
        payload = response.read()
    print(f"  {len(payload) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        sheets = [n for n in archive.namelist() if n.lower().endswith(".xlsx")]
        if not sheets:
            raise SystemExit(f"no .xlsx inside the archive, found: {archive.namelist()}")
        print(f"reading {sheets[0]} (about 20 s)")
        df = pd.read_excel(io.BytesIO(archive.read(sheets[0])), dtype=TEXT_COLUMNS)

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"unexpected columns in the extract, missing: {missing}")

    # The pipeline parses InvoiceDate as text, so write it in one fixed format.
    df = df[COLUMNS].copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"]).dt.strftime("%m/%d/%Y %H:%M")
    df.to_csv(RAW_PATH, index=False)

    if len(df) != EXPECTED_ROWS:
        print(f"warning: {len(df):,} rows, expected {EXPECTED_ROWS:,}", flush=True)
    print(f"wrote {RAW_PATH} ({RAW_PATH.stat().st_size / 1e6:.1f} MB, {len(df):,} rows)")
    print("next: python pipeline.py")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the UCI Online Retail extract as CSV")
    parser.add_argument("--force", action="store_true", help="download again even if the CSV exists")
    args = parser.parse_args()
    return fetch(force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
