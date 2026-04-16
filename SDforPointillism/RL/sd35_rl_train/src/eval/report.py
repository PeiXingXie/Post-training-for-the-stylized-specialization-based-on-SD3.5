from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import shutil


def _list_eval_files(eval_dir: Path) -> List[Path]:
    if not eval_dir.exists():
        return []
    return sorted([p for p in eval_dir.glob("eval_step_*.json") if p.is_file()])


def export_best_checkpoint(output_dir: str) -> Path:
    out = Path(output_dir).expanduser().resolve()
    eval_dir = out / "eval"
    files = _list_eval_files(eval_dir)
    if not files:
        raise FileNotFoundError(f"No eval files found in: {eval_dir}")

    best_file = None
    best_score = -1e9
    best_step = 10**18
    best_ckpt = ""

    for f in files:
        j = json.loads(f.read_text(encoding="utf-8"))
        score = j.get("mean_total_reward")
        step = int(j.get("step", 10**18))
        ckpt = str(j.get("checkpoint_path", ""))
        if score is None:
            continue
        score = float(score)
        if (score > best_score) or (score == best_score and step < best_step):
            best_score = score
            best_step = step
            best_file = f
            best_ckpt = ckpt

    if best_file is None:
        raise RuntimeError("No valid eval summaries with mean_total_reward")

    export_dir = out / "best"
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "best_eval.json").write_text(best_file.read_text(encoding="utf-8"), encoding="utf-8")
    (export_dir / "best_checkpoint.txt").write_text(str(best_ckpt), encoding="utf-8")

    # 导出 best LoRA 权重（任务书要求交付）
    if best_ckpt:
        ckpt_dir = Path(best_ckpt).expanduser().resolve()
        lora_p = ckpt_dir / "lora_state.pt"
        if lora_p.exists():
            shutil.copy2(lora_p, export_dir / "best_lora_state.pt")
    return export_dir

