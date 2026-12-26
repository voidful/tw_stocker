#!/usr/bin/env python3
"""Report duplicate instants and conflicting closes without rewriting the archive."""
import argparse
import csv
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT = DATA / "quality.json"


def timestamp(text, daily):
    if daily:
        return date.fromisoformat(text)
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("intraday timestamp has no timezone")
    # Offset-aware datetime keys group equivalent wall times across timezones.
    return stamp


def inspect(path, daily, details=False):
    seen = {}
    repeated, conflicts = set(), set()
    count = missing = 0
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or header[0] != ("Date" if daily else "Datetime") or "Close" not in header:
            raise ValueError(f"{path.name}: expected timestamp and Close columns")
        idx = header.index("Close")
        for count, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"{path.name} line {reader.line_num}: incorrect field count")
            try:
                key = timestamp(row[0], daily)
                close = float(row[idx]) if row[idx].strip() else None
            except ValueError as exc:
                raise ValueError(f"{path.name} line {reader.line_num}: {exc}") from exc
            if close is None or not math.isfinite(close):
                missing += 1
                close = None
            if key in seen:
                repeated.add(key)
                if seen[key] is not None and close is not None and seen[key] != close:
                    conflicts.add(key)
                if seen[key] is None:
                    seen[key] = close
            else:
                seen[key] = close

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "records": count,
        "unique_timestamps": len(seen),
        "repeated_timestamps": len(repeated),
        "extra_rows": count - len(seen),
        "conflicting_close": len(conflicts),
        "missing_close": missing,
        "sha256": digest,
    }
    if details:
        result["conflicts"] = []
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            for row in reader:
                if timestamp(row[0], daily) in conflicts:
                    result["conflicts"].append({"line": reader.line_num, "time": row[0], "close": row[idx]})
    return result


def audit(item, details=False):
    path = ROOT / item["path"]
    result = inspect(path, item["frequency"] == "daily", details)
    for key in ("sha256", "records"):
        if result[key] != item[key]:
            raise ValueError(f"{path.name}: {key} differs from the manifest")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--ticker", help="print a single ticker, including conflicting source lines")
    modes.add_argument("--build", action="store_true", help="write data/quality.json")
    modes.add_argument("--check", action="store_true", help="check data/quality.json against all CSVs")
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    rows = {r["ticker"]: r for r in manifest["files"]}
    if args.ticker:
        code = args.ticker.strip().upper()
        if code not in rows:
            parser.error(f"unknown ticker: {code}")
        print(json.dumps(audit(rows[code], details=True), indent=2))
        return
    if set(rows) != {p.stem for p in DATA.glob("*.csv")}:
        raise ValueError("CSV list differs from manifest. Check the full archive before rebuilding.")
    files = {}
    for index, (ticker, item) in enumerate(rows.items(), 1):
        files[ticker] = audit(item)
        if index % 100 == 0:
            print(f"Checked {index}/{len(rows)}", flush=True)
    summary = {k: sum(r[k] for r in files.values())
               for k in ("records", "extra_rows", "repeated_timestamps", "conflicting_close", "missing_close")}
    summary["files_with_conflicts"] = sum(r["conflicting_close"] > 0 for r in files.values())
    summary["empty_files"] = sum(r["records"] == 0 for r in files.values())
    report = {"schema_version": 1, "summary": summary, "files": files}
    rendered = json.dumps(report, indent=2) + "\n"
    if args.check:
        if not REPORT.exists() or REPORT.read_text(encoding="utf-8") != rendered:
            raise ValueError("stale report, run scripts/audit_timestamps.py --build")
    else:
        REPORT.write_text(rendered, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        sys.exit(f"timestamp audit failed: {exc}")
