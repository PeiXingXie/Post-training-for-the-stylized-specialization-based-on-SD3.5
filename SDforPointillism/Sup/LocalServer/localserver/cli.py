from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .supervisor import main as supervisor_main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="localserver", description="Local model local deployment helpers")
    sub = p.add_subparsers(dest="cmd", required=True)

    sup = sub.add_parser("supervisor", help="start vLLM backends and router (resident)")
    # 直接复用 supervisor 的参数解析：把剩余 argv 原样转交
    sup.add_argument("args", nargs=argparse.REMAINDER, help="args passed to supervisor")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    # argparse 对“子命令后直接跟 --config 这类参数”的支持不理想（会被当成顶层参数）。
    # 这里做一个稳健转发：当检测到 `supervisor` 子命令时，后续参数全部原样交给 supervisor。
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0

    if argv[0] == "supervisor":
        rest = list(argv[1:])
        # 允许用户使用 `... supervisor -- --help` 这种写法
        if rest and rest[0] == "--":
            rest = rest[1:]
        return int(supervisor_main(rest))

    # 其他命令仍交由 argparse 给出一致的错误信息
    args = build_parser().parse_args(argv)
    raise SystemExit(f"unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

