#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from typing import List, Tuple


def add_id_column_inplace(csv_path: str, prefix: str) -> int:
    """
    Add/replace an 'id' column with values like f"{prefix}_{i}".
    The file is updated atomically via a temp file + replace.
    Returns number of data rows written.
    """
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        original_fields = list(reader.fieldnames)

        # Put id first; if it already exists, remove it from the remainder.
        remainder = [c for c in original_fields if c != "id"]
        fieldnames = ["id"] + remainder

        dir_name = os.path.dirname(csv_path) or "."
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            delete=False,
            dir=dir_name,
            prefix=os.path.basename(csv_path) + ".tmp.",
            suffix=".csv",
        ) as tmp:
            tmp_path = tmp.name
            writer = csv.DictWriter(tmp, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()

            count = 0
            for i, row in enumerate(reader):
                row_out = dict(row)
                row_out["id"] = f"{prefix}_{i}"
                writer.writerow(row_out)
                count += 1

    os.replace(tmp_path, csv_path)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Add split id column to CSV files.")
    parser.add_argument("--train", required=True, help="Path to train CSV")
    parser.add_argument("--test", required=True, help="Path to test CSV")
    parser.add_argument("--val", required=True, help="Path to val CSV")
    args = parser.parse_args()

    jobs: List[Tuple[str, str]] = [
        (args.train, "train"),
        (args.test, "test"),
        (args.val, "val"),
    ]

    for path, prefix in jobs:
        n = add_id_column_inplace(path, prefix)
        print(f"{os.path.basename(path)}: wrote {n} rows with id={prefix}_i")


if __name__ == "__main__":
    main()

