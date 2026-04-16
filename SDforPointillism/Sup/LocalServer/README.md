# LocalServer（本地模型常驻部署）

LocalServer 用于把 vLLM 后端常驻起来，并在前面放一个 **OpenAI 兼容**的路由层（FastAPI + httpx），提供：
- **多 GPU 多实例**：1 GPU 1 后端实例，路由层 round-robin 轮询并在后端异常/5xx 时自动重试
- **统一入口**：客户端只需要请求 `http://<router-host>:<router-port>/v1/...`
- **可选 keepalive**：空闲期持续“热身/占用”
- **配置易覆盖**：默认来自 `configs/default.yaml`，CLI 显式参数优先级最高
- **（新增）任务 prompt 注入**：请求体声明 `task` 后自动注入对应 `Prompts/*.py` 的 system/user prompt，并做占位符替换

## 目录结构

- `localserver/`：路由与 supervisor（启动/管理后端）
- `configs/default.yaml`：默认配置
- `scripts/`：启动/停止/状态脚本
- `Prompts/`：任务 prompt（`system_prompt`、`user_prompt`）
- `test/`：并发压测与示例请求

## 安装

仅路由/启动管理所需依赖：

```bash
cd SDforPointillism/Sup/LocalServer
python3 -m pip install -r requirements.txt
```

注意：启动 vLLM 后端还要求你的 Python 环境已安装 `vllm`（以及 CUDA/驱动等）。

## 快速开始

### 1) 启动（推荐使用脚本）

```bash
cd SDforPointillism/Sup/LocalServer

bash scripts/start_localserver.sh \
  --model "Qwen/Qwen2.5-VL-7B-Instruct" \
  --gpus "0" \
  --backend-base-port 8001 \
  --router-port 9000
```

### 2) 健康检查

```bash
curl -s http://127.0.0.1:9000/health | python3 -m json.tool
curl -s http://127.0.0.1:9000/v1/models | python3 -m json.tool
```

### 3) 调用（OpenAI 兼容）

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "served-model",
    "messages": [{"role":"user","content":"ping"}],
    "max_tokens": 16,
    "temperature": 0
  }' | python3 -m json.tool
```

### 4) 停止

```bash
bash scripts/stop_localserver.sh
```

## 核心概念（两个端口）

- **后端端口起点 `--backend-base-port`**：每张 GPU 启 1 个 vLLM 实例，端口从 base 依次递增  
  例：`--gpus "0,1,2"` 且 base=8001 → 后端端口为 `8001/8002/8003`
- **路由端口 `--router-port`**：客户端统一入口  
  例：`http://127.0.0.1:9000/v1/chat/completions`

## 配置与覆盖优先级

优先级（从低到高）：
- `configs/default.yaml`
- `--config path/to/your.yaml`（可选）
- CLI 显式传入的参数（最高优先级）

## 常用参数（supervisor）

`bash scripts/start_localserver.sh ...` 最终会后台运行：

```bash
python3 -m localserver supervisor -- --config "configs/default.yaml" <CLI覆盖参数...>
```

### 1) 后端 vLLM（backends）

- **`--model`**：HF repo id 或本地模型目录（相对路径按项目根目录解析）
- **`--served-model-name`**：对外暴露的模型名（OpenAI 请求里的 `model` 字段要用它）
- **`--gpus`**：GPU 列表（如 `"0,1,2"`；每张卡启动 1 个后端实例）
- **`--backend-host`**：后端监听 host（默认 `127.0.0.1`）
- **`--backend-base-port`**：后端端口起点（每 GPU 端口递增）

性能/稳定性常用项：
- **`--gpu-memory-utilization`**：显存利用率（默认 `0.90`；过大会更容易 OOM）
- **`--max-model-len`**：最大上下文长度（默认 `32768`）
- **`--max-num-batched-tokens`**：动态批处理 token 上限（默认 `8192`）
- **`--dtype`**：如 `bfloat16`/`float16`
- **`--enforce-eager`**：更稳（避免 torch.compile/torchdynamo 环境问题）
- **`--enable-flash-attn-shim`**：环境里 flash-attn 损坏时用于绕开 import 崩溃

### 2) 路由 Router（FastAPI）

- **`--router-host`**：默认 `127.0.0.1`
- **`--router-port`**：默认 `9000`
- **`--router-workers`**：默认 `1`
- **`--router-request-timeout-sec`**：路由到后端请求超时（默认 `600` 秒）
- **`--router-max-inflight-per-backend`**：每个后端最大并发 in-flight（默认 `128`）

### 3) Keepalive（空闲期占用/热身）

- **`--keepalive-enabled` / `--keepalive-disabled`**
- **`--keepalive-interval-sec`**：周期（秒）
- **`--keepalive-concurrency`**：每个 tick 发送的并发强度（对每个 backend 都会打）
- **`--keepalive-max-tokens`**：只影响 keepalive 的 `max_tokens`
- **`--keepalive-prompt`**：keepalive 使用的 prompt（字符串）

示例：

```bash
bash scripts/start_localserver.sh \
  --model "models/Qwen3-VL-8B-Instruct" \
  --gpus "0,1" \
  --keepalive-enabled \
  --keepalive-interval-sec 2 \
  --keepalive-concurrency 8 \
  --keepalive-max-tokens 32 \
  --keepalive-prompt "ping"
```

## （新增）按任务类型自动注入 system/user prompt

对 `POST /v1/chat/completions`：当请求体包含 `task`（或 `task_type`）时，路由会：
- 从 `Prompts/*.py` 读取 `system_prompt` / `user_prompt`
- 用 `task_inputs`（或 `inputs`）替换 `user_prompt` 中的 `{占位符}`
- 重写为标准 OpenAI `messages=[system,user]`
- 若原请求包含图片等多模态 parts（`image_url` 等），会 **保留这些 parts** 并附加到 user message
- 转发前剥离自定义字段（避免后端因未知字段报错）

当前内置任务：
- `Style_Artifact`（别名：`style_artifact`/`artifact`/`style-artifact`）
- `SlotCheck`（别名：`slot_check`/`slotcheck`/`slot`/`slot-check`）

### 例 1：Style_Artifact（图文评估）

```json
{
  "model": "Qwen3-VL-8B-Instruct",
  "task": "Style_Artifact",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..." }}
    ]
  }],
  "max_tokens": 32768,
  "temperature": 0
}
```

### 例 2：SlotCheck（占位符替换 + 图片）

SlotCheck 的 `user_prompt` 需要这些占位符：`raw_caption/objects/attributes/counts/relations/scene_background`。你可以：
- 直接提供这些字段；或
- 提供 `slot_dict`，路由会自动拆成对应字段。

```json
{
  "model": "Qwen3-VL-8B-Instruct",
  "task": "SlotCheck",
  "task_inputs": {
    "raw_caption": "a woman sits on a bench in the park",
    "slot_dict": {
      "objects": ["woman", "bench", "trees"],
      "attributes": ["blue dress"],
      "counts": ["one woman"],
      "relations": ["woman sits on bench"],
      "scene_background": ["park"]
    }
  },
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..." }}
    ]
  }],
  "max_tokens": 32768,
  "temperature": 0
}
```

## 并发、压测与“concurrency”参数

### 两个不同的“并发”不要混淆

- **客户端并发**：你一次同时发多少个请求  
  - 例如 `test/concurrency_test.py --concurrency 16`
- **路由侧限流**：每个后端最多允许多少个 in-flight 转发  
  - 由 `--router-max-inflight-per-backend` 控制

### 并发压测脚本

脚本在 `test/concurrency_test.py`，用法参考 `test/README.md`。例如：

```bash
python3 test/concurrency_test.py --base-url http://127.0.0.1:9000 --model Qwen3-VL-8B-Instruct --mode mm --concurrency 16 --requests 64
```

## 调用示例（curl / SDK）

curl（非流式）：

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-VL-8B-Instruct",
    "messages": [{"role":"user","content":"ping"}],
    "max_tokens": 32,
    "temperature": 0
  }'
```

curl（流式 SSE，`"stream": true`）：

```bash
curl -N http://127.0.0.1:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-VL-8B-Instruct",
    "stream": true,
    "messages": [{"role":"user","content":"ping"}],
    "max_tokens": 64,
    "temperature": 0
  }'
```

Python（OpenAI SDK）：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen3-VL-8B-Instruct",
    messages=[{"role": "user", "content": "ping"}],
    max_tokens=32,
    temperature=0,
)
print(resp.choices[0].message.content)
```

## 常见问题（排错清单）

### 输出被截断/太短

按顺序排查：
1) **客户端请求的 `max_tokens` 是否太小**（它直接限制输出长度）  
2) **`输入token + max_tokens` 是否超过 `--max-model-len`**（超限会拒绝或提前终止）  
3) **是否被路由超时切断**：增大 `--router-request-timeout-sec`（如 `1200/1800`）  
4) **是否设置了 `stop` / `temperature` 等导致提前结束**

推荐启动模板（偏“避免截断”）：

```bash
bash scripts/start_localserver.sh \
  --model "models/Qwen3-VL-8B-Instruct" \
  --served-model-name "Qwen3-VL-8B-Instruct" \
  --gpus "0" \
  --backend-base-port 8001 \
  --router-port 9000 \
  --max-model-len 32768 \
  --max-num-batched-tokens 32768 \
  --router-request-timeout-sec 1200
```

### vLLM 未安装

启动报 `missing dependency: vllm`：说明当前 Python 环境没有安装 vLLM，需要先安装/切换到装有 vLLM 的环境。

### 端口被占用

更换 `--backend-base-port` 或 `--router-port`，或先执行：

```bash
bash scripts/stop_localserver.sh
```

### 后端不健康

查看：
- `http://127.0.0.1:<router-port>/health` 的 `last_error`
- 对应 `logs/backends/vllm_gpu*_port*_*.log`

## 日志与运行态文件

- supervisor 日志：`logs/supervisor_*.log`
- vLLM 后端日志：`logs/backends/vllm_gpu*_port*_*.log`
- PID：
  - `run/supervisor.pid`
  - `run/vllm_gpu*_port*.pid`
- 生效配置快照：`run/effective_config.json`

