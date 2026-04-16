"""
兼容入口：原 val 专用脚本保留，但内部转发到通用脚本 `batch_generate_from_csv.py`。
建议直接使用 `batch_generate_from_csv.py` 处理 train/val/test 任意 CSV。
"""

from batch_generate_from_csv import main


if __name__ == "__main__":
    raise SystemExit(main())

