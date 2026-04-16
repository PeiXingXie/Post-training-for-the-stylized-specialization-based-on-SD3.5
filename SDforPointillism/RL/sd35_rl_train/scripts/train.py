from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from src.cli import build_train_parser, parse_and_load_config
    from src.trainer.train_loop import run_training

    parser = build_train_parser()
    cfg = parse_and_load_config(parser)
    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

