from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .utils import abs_path, ensure_dir


@dataclass(frozen=True)
class BackendLaunchSpec:
    host: str
    port: int
    gpu_id: Optional[int]
    model: str
    served_model_name: str
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 32768
    max_num_batched_tokens: int = 8192
    dtype: str = "bfloat16"
    trust_remote_code: bool = True
    disable_log_requests: bool = True
    enforce_eager: bool = False
    enable_flash_attn_shim: bool = False
    extra_args: Optional[List[str]] = None


def _get_api_server_help_text() -> str:
    """
    用于适配不同 vLLM 版本的参数名变化。
    """
    try:
        p = subprocess.run(
            ["python3", "-m", "vllm.entrypoints.openai.api_server", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return (p.stdout or "") + "\n" + (p.stderr or "")
    except Exception:
        return ""


_CACHED_API_SERVER_HELP: Optional[str] = None


def _api_server_supports(flag: str) -> bool:
    global _CACHED_API_SERVER_HELP
    if _CACHED_API_SERVER_HELP is None:
        _CACHED_API_SERVER_HELP = _get_api_server_help_text()
    return flag in (_CACHED_API_SERVER_HELP or "")


def normalize_model_arg(model: str) -> str:
    """
    vLLM 的 --model 既可以是 HF repo id，也可以是本地目录。
    - 如果看起来像相对路径且存在：转换为项目根目录下的绝对路径（避免依赖 cwd）
    - 否则保持原样（例如 HF repo id / 已是绝对路径）
    """
    m = str(model).strip()
    p = Path(m)
    if not p.is_absolute() and (abs_path(p)).exists():
        return str(abs_path(p))
    return m


def build_vllm_cmd(spec: BackendLaunchSpec) -> List[str]:
    cmd = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        spec.host,
        "--port",
        str(int(spec.port)),
        "--model",
        normalize_model_arg(spec.model),
        "--served-model-name",
        spec.served_model_name,
        "--tensor-parallel-size",
        str(int(spec.tensor_parallel_size)),
        "--gpu-memory-utilization",
        str(float(spec.gpu_memory_utilization)),
        "--max-model-len",
        str(int(spec.max_model_len)),
        "--max-num-batched-tokens",
        str(int(spec.max_num_batched_tokens)),
        "--dtype",
        str(spec.dtype),
    ]
    if spec.trust_remote_code:
        cmd.append("--trust-remote-code")

    # vLLM 不同版本对“是否记录 requests”的参数名不一致：
    # - 新版：--enable-log-requests / --no-enable-log-requests
    # - 旧版：--disable-log-requests（有些版本存在）
    if spec.disable_log_requests:
        if _api_server_supports("--no-enable-log-requests"):
            cmd.append("--no-enable-log-requests")
        elif _api_server_supports("--disable-log-requests"):
            cmd.append("--disable-log-requests")
        # else: 不传，保持默认
    else:
        if _api_server_supports("--enable-log-requests"):
            cmd.append("--enable-log-requests")

    if spec.extra_args:
        cmd.extend(spec.extra_args)

    # 兼容性优先：强制 eager 可避开 torch.compile/torchdynamo 相关依赖/环境问题
    if spec.enforce_eager and _api_server_supports("--enforce-eager"):
        cmd.append("--enforce-eager")
    return cmd


def launch_vllm_backend(
    spec: BackendLaunchSpec,
    *,
    log_file: Path,
    pid_file: Path,
    cwd: Optional[Path] = None,
) -> subprocess.Popen:
    ensure_dir(log_file.parent)
    ensure_dir(pid_file.parent)

    env = os.environ.copy()
    if spec.gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(spec.gpu_id))

    # 某些环境下 NETWORKX_* 会触发 networkx backends 配置 bug（字段名含 '-' 导致 SyntaxError）
    # 这里直接清理，避免影响 vLLM/torchdynamo 的导入链路。
    for k in list(env.keys()):
        if k.startswith("NETWORKX_"):
            env.pop(k, None)

    if spec.enforce_eager:
        # 双保险：同时禁用 dynamo/compile
        env.setdefault("TORCHDYNAMO_DISABLE", "1")
        env.setdefault("TORCH_COMPILE_DISABLE", "1")

    if spec.enable_flash_attn_shim:
        # 如果环境中存在损坏的 flash_attn（常见：undefined symbol），vLLM 会因 import flash_attn 崩溃。
        # 这里通过在 PYTHONPATH 前置 shim 包，提供 `flash_attn.ops.triton.rotary`，绕开 CUDA 扩展加载。
        shim_root = abs_path("localserver/shims/flash_attn")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(shim_root) + (f":{existing}" if existing else "")

    cmd = build_vllm_cmd(spec)
    with log_file.open("ab", buffering=0) as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid if os.name == "posix" else None,
        )
    pid_file.write_text(str(int(proc.pid)) + "\n", encoding="utf-8")
    return proc


def format_cmd(cmd: List[str]) -> str:
    return " ".join(shlex.quote(x) for x in cmd)

