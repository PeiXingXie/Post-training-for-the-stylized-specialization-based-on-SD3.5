#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple


def _stringify_value(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float, str)):
        return str(v)
    # list / dict / others -> JSON string to preserve structure
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def flatten_json(obj: Any, prefix: str = "") -> Dict[str, Any]:
    """
    Flatten nested dicts into dotted keys.
    Lists are kept as-is (later JSON-stringified) to preserve structure.
    """
    out: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(flatten_json(v, key))
            else:
                out[key] = v
        return out

    # Non-dict at root
    out[prefix or "value"] = obj
    return out


def _iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSONL parse error at {path}:{line_no}: {e}") from e
            if not isinstance(obj, dict):
                # Keep consistent: wrap non-dict records
                yield {"value": obj}
            else:
                yield obj


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def jsonl_to_csv(jsonl_path: str, csv_path: str) -> None:
    # Pass 1: compute union header from flattened keys
    fieldnames_set = set()
    for rec in _iter_jsonl(jsonl_path):
        flat = flatten_json(rec)
        fieldnames_set.update(flat.keys())

    fieldnames = sorted(fieldnames_set)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    # Pass 2: write
    with open(csv_path, "w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in _iter_jsonl(jsonl_path):
            flat = flatten_json(rec)
            row = {k: _stringify_value(flat.get(k)) for k in fieldnames}
            writer.writerow(row)


def json_to_kv_csv(json_path: str, csv_path: str) -> None:
    """
    Convert a (possibly nested) JSON object into a 2-column CSV: path,value
    """
    root = _read_json(json_path)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    rows: List[Tuple[str, Any]] = []

    def walk(v: Any, p: str) -> None:
        if isinstance(v, dict):
            for kk, vv in v.items():
                np = f"{p}.{kk}" if p else str(kk)
                walk(vv, np)
            return
        if isinstance(v, list):
            rows.append((p, v))
            return
        rows.append((p, v))

    walk(root, "")

    with open(csv_path, "w", encoding="utf-8", newline="") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["path", "value"])
        for p, v in rows:
            writer.writerow([p, _stringify_value(v)])


@dataclass(frozen=True)
class ConvertResult:
    src: str
    dst: str
    kind: str


def convert_dir(original_dir: str, csv_dir: str) -> List[ConvertResult]:
    results: List[ConvertResult] = []
    os.makedirs(csv_dir, exist_ok=True)

    for name in sorted(os.listdir(original_dir)):
        src = os.path.join(original_dir, name)
        if not os.path.isfile(src):
            continue

        if name.endswith(".jsonl"):
            base = name[: -len(".jsonl")]
            dst = os.path.join(csv_dir, f"{base}.csv")
            jsonl_to_csv(src, dst)
            results.append(ConvertResult(src=src, dst=dst, kind="jsonl->csv"))
        elif name.endswith(".json"):
            base = name[: -len(".json")]
            dst = os.path.join(csv_dir, f"{base}.csv")
            json_to_kv_csv(src, dst)
            results.append(ConvertResult(src=src, dst=dst, kind="json->kv_csv"))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert JSON/JSONL datasets under original/ into CSV under csv/."
    )
    parser.add_argument(
        "--original-dir",
        default=os.path.join(os.path.dirname(__file__), "original"),
        help="Directory containing .json/.jsonl files",
    )
    parser.add_argument(
        "--csv-dir",
        default=os.path.join(os.path.dirname(__file__), "csv"),
        help="Output directory for .csv files",
    )
    args = parser.parse_args()

    results = convert_dir(args.original_dir, args.csv_dir)
    print(f"Converted {len(results)} files.")
    for r in results:
        print(f"- {r.kind}: {os.path.basename(r.src)} -> {os.path.basename(r.dst)}")


if __name__ == "__main__":
    main()

