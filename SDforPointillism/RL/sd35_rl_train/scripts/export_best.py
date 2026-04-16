from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    from src.eval.report import export_best_checkpoint

    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", type=str, required=True)
    args = p.parse_args()
    export_best_checkpoint(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

