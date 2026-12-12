from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

BASE_URL = "https://api.fda.gov/device/event.json"
PAGE_SIZE = 100
MAX_RETRIES = 3

EVENT_TEXT = "Description of Event or Problem"
MFR_TEXT = "Additional Manufacturer Narrative"


def build_search(product_codes, start, end):
    codes = " OR ".join(product_codes)
    return f"device.device_report_product_code:({codes}) AND date_received:[{start} TO {end}]"


def _get(url, params):
    for attempt in range(MAX_RETRIES):
        resp = requests.get(url, params=params, timeout=60)
        if resp.status_code not in (429, 500, 502, 503, 504):
            return resp
        time.sleep(2**attempt)
    resp.raise_for_status()
    return resp


def fetch_raw(search, out_path, max_records):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params: dict | None = {"search": search, "limit": PAGE_SIZE, "sort": "date_received:asc"}
    if api_key := os.getenv("OPENFDA_API_KEY"):
        params["api_key"] = api_key

    url: str | None = BASE_URL
    n = 0
    pbar = None
    with out_path.open("w") as f:
        while url and (max_records is None or n < max_records):
            resp = _get(url, params)
            if resp.status_code == 404:
                break
            resp.raise_for_status()
            payload = resp.json()

            if pbar is None:
                total = payload["meta"]["results"]["total"]
                pbar = tqdm(total=min(total, max_records or total), desc="fetching")

            for rec in payload["results"]:
                f.write(json.dumps(rec) + "\n")
            n += len(payload["results"])
            pbar.update(len(payload["results"]))

            url = resp.links.get("next", {}).get("url")
            params = None
            time.sleep(0.3)
    if pbar:
        pbar.close()
    return n


def _join_text(entries, text_type):
    parts = [e.get("text", "").strip() for e in entries if e.get("text_type_code") == text_type]
    return " ".join(dict.fromkeys(p for p in parts if p))


def normalize_record(rec):
    texts = rec.get("mdr_text") or []
    event_text = _join_text(texts, EVENT_TEXT)
    if not event_text:
        return None

    device = (rec.get("device") or [{}])[0]
    return {
        "mdr_report_key": rec.get("mdr_report_key"),
        "report_number": rec.get("report_number"),
        "date_received": rec.get("date_received"),
        "event_type": rec.get("event_type") or None,
        "product_code": device.get("device_report_product_code"),
        "generic_name": device.get("generic_name"),
        "brand_name": device.get("brand_name"),
        "problem_codes": list(dict.fromkeys(rec.get("product_problems") or [])),
        "event_text": event_text,
        "mfr_text": _join_text(texts, MFR_TEXT),
    }


def normalize_file(raw_path, out_path):
    rows = []
    with raw_path.open() as f:
        for line in tqdm(f, desc="normalizing"):
            row = normalize_record(json.loads(line))
            if row is not None:
                rows.append(row)

    df = pd.DataFrame(rows)
    df["date_received"] = pd.to_datetime(df["date_received"], format="%Y%m%d")
    df = df.drop_duplicates("mdr_report_key", keep="last").reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codes", nargs="+", default=["GCJ"])
    parser.add_argument("--start", default="20220101")
    parser.add_argument("--end", default="20251231")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/maude_events.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/reports.parquet"))
    parser.add_argument("--skip-fetch", action="store_true", help="reuse existing raw JSONL")
    args = parser.parse_args()

    if not args.skip_fetch:
        search = build_search(args.codes, args.start, args.end)
        fetch_raw(search, args.raw, args.max_records)

    df = normalize_file(args.raw, args.out)
    print(f"saved {len(df)} reports -> {args.out}")


if __name__ == "__main__":
    main()
