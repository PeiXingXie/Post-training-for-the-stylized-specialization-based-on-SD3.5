from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class LoRAConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: List[str] = None


def default_target_modules() -> List[str]:
    # 参考常见 attention 投影命名；SD3 transformer 大概率包含这些后缀
    return ["to_q", "to_k", "to_v", "to_out.0"]


def inject_lora_to_transformer(transformer, cfg: LoRAConfig):
    """
    将 LoRA 注入 SD3.5 transformer（仅 LoRA 参数可训练）。
    依赖：peft
    """
    from peft import LoraConfig as PeftLoraConfig, get_peft_model

    target_modules = cfg.target_modules or default_target_modules()
    peft_cfg = PeftLoraConfig(
        r=int(cfg.r),
        lora_alpha=int(cfg.alpha),
        lora_dropout=float(cfg.dropout),
        bias="none",
        target_modules=list(target_modules),
        # NOTE:
        # Do NOT set task_type here.
        # Some task-specific PEFT wrappers may inject NLP-only kwargs (e.g. input_ids)
        # into the base model forward, which breaks diffusers SD3 transformer forward().
    )
    peft_model = get_peft_model(transformer, peft_cfg)
    peft_model.print_trainable_parameters()
    return peft_model


@dataclass(frozen=True)
class OFTConfig:
    # Defaults aligned with existing OFT checkpoints in this project.
    block_size: int = 16
    module_dropout: float = 0.02
    eps: float = 6e-5
    num_cayley_neumann_terms: int = 5
    use_cayley_neumann: bool = True
    coft: bool = False
    block_share: bool = False
    target_modules: List[str] = None


def inject_oft_to_transformer(transformer, cfg: OFTConfig):
    """
    将 OFT 注入 SD3.5 transformer（仅 OFT 参数可训练）。
    依赖：peft
    """
    from peft import OFTConfig as PeftOFTConfig, get_peft_model

    target_modules = cfg.target_modules or default_target_modules()
    peft_cfg = PeftOFTConfig(
        # peft OFTConfig fields
        oft_block_size=int(cfg.block_size),
        module_dropout=float(cfg.module_dropout),
        eps=float(cfg.eps),
        num_cayley_neumann_terms=int(cfg.num_cayley_neumann_terms),
        use_cayley_neumann=bool(cfg.use_cayley_neumann),
        coft=bool(cfg.coft),
        block_share=bool(cfg.block_share),
        bias="none",
        target_modules=list(target_modules),
        # keep task_type unset for diffusers transformer compatibility
    )
    peft_model = get_peft_model(transformer, peft_cfg)
    peft_model.print_trainable_parameters()
    return peft_model


def _unwrap_module(m):
    """
    PEFT helpers expect the underlying PeftModel, but Accelerate may wrap it
    in DistributedDataParallel, which hides PEFT attributes like `peft_config`.
    """
    cur = m
    # DDP wraps the original module in `.module`
    while hasattr(cur, "module"):
        cur = getattr(cur, "module")
    return cur


def get_peft_state_dict(peft_model) -> dict:
    from peft.utils import get_peft_model_state_dict

    return get_peft_model_state_dict(_unwrap_module(peft_model))


def set_peft_state_dict(peft_model, state_dict: dict) -> None:
    from peft.utils import set_peft_model_state_dict

    set_peft_model_state_dict(_unwrap_module(peft_model), state_dict)


# Backward-compatible aliases (these now work for LoRA/OFT alike).
def get_lora_state_dict(peft_model) -> dict:
    return get_peft_state_dict(peft_model)


def set_lora_state_dict(peft_model, state_dict: dict) -> None:
    set_peft_state_dict(peft_model, state_dict)

