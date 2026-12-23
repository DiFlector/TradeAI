#!/usr/bin/env python3
"""Загрузка публичных исторических данных деривативов Bybit V5 (Funding, OI 4h, Long/Short 4h).

Строго публичные read-only market-data эндпоинты Bybit V5 без API-ключей.
Сохраняет отсортированные дедуплицированные UTC CSV.GZ в docs/datasets/bybit_derivatives/
и манифест с проверками целостности и SHA-256.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PAIRS_20: tuple[str, ...] = (
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT",
    "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT", "SUI/USDT",
    "NEAR/USDT", "TRX/USDT", "OP/USDT", "UNI/USDT", "BNB/USDT",
    "DOT/USDT", "FIL/USDT", "BCH/USDT", "XLM/USDT", "ICP/USDT",
)

BYBIT_BASE = "https://api.bybit.com"
DEFAULT_START = datetime(2023, 6, 15, 0, 0, tzinfo=timezone.utc)
DEFAULT_END = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


def _fetch_json_with_retry(url: str, *, retries: int = 5, timeout: float = 12.0) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "tradeAI-research/1.0 (+public-market-data)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            ret_code = payload.get("retCode")
            if ret_code == 0:
                return payload
            if ret_code in (10006, 10018):  # Rate limit
                time.sleep(1.0 * (2**attempt))
                continue
            raise RuntimeError(f"Bybit retCode={ret_code}: {payload.get('retMsg')}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_exc = exc
            time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Не удалось загрузить {url}: {last_exc}")


def _paginate_end_time(
    *,
    url_builder,
    ts_key: str,
    start_ms: int,
    end_ms: int,
    pace_secs: float = 0.05,
    max_pages: int = 250,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    cur_end = end_ms
    seen_min_ts: int | None = None

    for _ in range(max_pages):
        if cur_end < start_ms:
            break
        payload = _fetch_json_with_retry(url_builder(cur_end))
        rows = (payload.get("result") or {}).get("list") or []
        if not rows:
            break
        ts_vals = [int(r[ts_key]) for r in rows if r.get(ts_key) is not None]
        if not ts_vals:
            break
        for r in rows:
            ts = int(r[ts_key])
            if start_ms <= ts <= end_ms:
                collected.append(r)
        min_ts = min(ts_vals)
        if min_ts <= start_ms:
            break
        if seen_min_ts is not None and min_ts >= seen_min_ts:
            break
        seen_min_ts = min_ts
        cur_end = min_ts - 1
        time.sleep(pace_secs)

    return collected


def _write_rows_csv_gz(headers: list[str], rows: list[tuple[Any, ...]], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    with gzip.open(path, "wb", compresslevel=6) as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ms_to_iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()


def _stats(sorted_ts: list[int], file_name: str, sha: str) -> dict[str, Any]:
    if not sorted_ts:
        return {"file": file_name, "rows": 0, "first_utc": None, "last_utc": None, "monotonic_increasing": True, "duplicates": 0, "sha256": sha}
    dups = sum(1 for i in range(1, len(sorted_ts)) if sorted_ts[i] == sorted_ts[i - 1])
    mono = all(sorted_ts[i] > sorted_ts[i - 1] for i in range(1, len(sorted_ts)))
    return {
        "file": file_name,
        "rows": len(sorted_ts),
        "first_utc": _ms_to_iso(sorted_ts[0]),
        "last_utc": _ms_to_iso(sorted_ts[-1]),
        "monotonic_increasing": mono,
        "duplicates": dups,
        "sha256": sha,
    }


def _download_pair(pair: str, out_dir: Path, start_ms: int, end_ms: int) -> dict[str, Any]:
    sym = pair.replace("/", "")
    slug = pair.replace("/", "_")

    # 1. Funding Rate History (8h/4h/etc., category=linear)
    f_rows = _paginate_end_time(
        url_builder=lambda et: f"{BYBIT_BASE}/v5/market/funding/history?category=linear&symbol={sym}&endTime={et}&limit=200",
        ts_key="fundingRateTimestamp",
        start_ms=start_ms,
        end_ms=end_ms,
    )
    f_map = {int(r["fundingRateTimestamp"]): float(r["fundingRate"]) for r in f_rows}
    f_ts = sorted(f_map)
    f_csv_rows = [(_ms_to_iso(ts), f"{f_map[ts]:.10g}") for ts in f_ts]
    f_path = out_dir / f"{slug}-funding.csv.gz"
    f_sha = _write_rows_csv_gz(["date", "funding_rate"], f_csv_rows, f_path)

    # 2. Open Interest 4h
    oi_rows = _paginate_end_time(
        url_builder=lambda et: f"{BYBIT_BASE}/v5/market/open-interest?category=linear&symbol={sym}&intervalTime=4h&endTime={et}&limit=200",
        ts_key="timestamp",
        start_ms=start_ms,
        end_ms=end_ms,
    )
    oi_map = {int(r["timestamp"]): float(r["openInterest"]) for r in oi_rows}
    oi_ts = sorted(oi_map)
    oi_csv_rows = [(_ms_to_iso(ts), f"{oi_map[ts]:.12g}") for ts in oi_ts]
    oi_path = out_dir / f"{slug}-oi4h.csv.gz"
    oi_sha = _write_rows_csv_gz(["date", "open_interest"], oi_csv_rows, oi_path)

    # 3. Long/Short Account Ratio 4h
    ls_rows = _paginate_end_time(
        url_builder=lambda et: f"{BYBIT_BASE}/v5/market/account-ratio?category=linear&symbol={sym}&period=4h&endTime={et}&limit=500",
        ts_key="timestamp",
        start_ms=start_ms,
        end_ms=end_ms,
    )
    ls_map = {int(r["timestamp"]): (float(r["buyRatio"]), float(r["sellRatio"])) for r in ls_rows}
    ls_ts = sorted(ls_map)
    ls_csv_rows = [(_ms_to_iso(ts), f"{ls_map[ts][0]:.6g}", f"{ls_map[ts][1]:.6g}") for ts in ls_ts]
    ls_path = out_dir / f"{slug}-ls4h.csv.gz"
    ls_sha = _write_rows_csv_gz(["date", "buy_ratio", "sell_ratio"], ls_csv_rows, ls_path)

    return {
        "pair": pair,
        "symbol_linear": sym,
        "funding": _stats(f_ts, f_path.name, f_sha),
        "oi4h": _stats(oi_ts, oi_path.name, oi_sha),
        "ls4h": _stats(ls_ts, ls_path.name, ls_sha),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public Bybit V5 historical derivatives data")
    parser.add_argument("--out-dir", default="/srv/tradeAI/docs/datasets/bybit_derivatives")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_ms = int(DEFAULT_START.timestamp() * 1000)
    end_ms = int(DEFAULT_END.timestamp() * 1000)

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(_download_pair, pair, out_dir, start_ms, end_ms): pair
            for pair in PAIRS_20
        }
        for fut in concurrent.futures.as_completed(future_map):
            pair = future_map[fut]
            rec = fut.result()
            results.append(rec)
            print(
                f"[{len(results):2d}/{len(PAIRS_20)}] {pair:10s} "
                f"fund={rec['funding']['rows']:5d} ({str(rec['funding']['first_utc'])[:10]}) | "
                f"oi4h={rec['oi4h']['rows']:5d} ({str(rec['oi4h']['first_utc'])[:10]}) | "
                f"ls4h={rec['ls4h']['rows']:5d} ({str(rec['ls4h']['first_utc'])[:10]})",
                flush=True,
            )

    results.sort(key=lambda r: PAIRS_20.index(r["pair"]))
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "range_start_utc": DEFAULT_START.isoformat(),
        "range_end_utc": DEFAULT_END.isoformat(),
        "elapsed_secs": round(time.monotonic() - t0, 2),
        "pairs": results,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest saved: {manifest_path} ({manifest['elapsed_secs']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
