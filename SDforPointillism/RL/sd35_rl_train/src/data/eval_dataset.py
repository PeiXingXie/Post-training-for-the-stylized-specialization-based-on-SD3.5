from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .prompt_dataset import PromptDataset, PromptItem


def parse_seed_list(seed_list: str, *, eval_num_seeds: int, base_seed: int = 1234) -> List[int]:
    s = (seed_list or "").strip()
    if s:
        out: List[int] = []
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            out.append(int(part))
        if not out:
            raise ValueError("eval_seed_list provided but parsed empty")
        return out
    n = int(eval_num_seeds)
    if n <= 0:
        raise ValueError("eval_num_seeds must be > 0")
    return [int(base_seed) + i for i in range(n)]


@dataclass(frozen=True)
class EvalItem:
    prompt_id: str
    prompt: str
    style_tag: str
    metadata: dict


class EvalDataset:
    """
    固定评测 subset：
    - 顺序稳定：读取文件后不打乱
    - seed 列表固定：来自 eval_seed_list 或 eval_num_seeds 推导
    """

    def __init__(self, items: Sequence[PromptItem]):
        self.items = [EvalItem(x.prompt_id, x.prompt, x.style_tag, dict(x.metadata)) for x in items]

    @classmethod
    def from_path(cls, path: str) -> "EvalDataset":
        ds = PromptDataset.from_path(path)
        return cls(ds.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> EvalItem:
        return self.items[int(idx)]

