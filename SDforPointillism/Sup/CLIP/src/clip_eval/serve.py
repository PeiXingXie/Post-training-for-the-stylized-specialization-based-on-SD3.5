from __future__ import annotations

import argparse

import uvicorn

from .scorer import ClipScorer
from .server import create_app


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CLIP similarity HTTP service (GPU-resident).")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--model-name", default="ViT-B-32")
    p.add_argument(
        "--pretrained",
        default="laion2b_s34b_b79k",
        help="OpenCLIP 的 pretrained 名称，或本地权重路径（文件/目录都可）。",
    )
    p.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])

    p.add_argument("--max-batch-pairs", type=int, default=256)
    p.add_argument("--max-wait-ms", type=int, default=2)
    p.add_argument("--encode-batch-size", type=int, default=64)

    p.add_argument(
        "--image-root",
        default=None,
        help="当请求里的 image_path 是相对路径时，用该目录拼接解析（默认：相对于进程 cwd）。",
    )

    p.add_argument("--log-level", default="info")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    scorer = ClipScorer(
        device=args.device,
        model_name=args.model_name,
        pretrained=args.pretrained,
        precision=args.precision,
    )

    app = create_app(
        scorer,
        max_batch_pairs=args.max_batch_pairs,
        max_wait_ms=args.max_wait_ms,
        encode_batch_size=args.encode_batch_size,
        image_root=args.image_root,
    )

    # IMPORTANT: keep a single worker per GPU to ensure model residency.
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()

