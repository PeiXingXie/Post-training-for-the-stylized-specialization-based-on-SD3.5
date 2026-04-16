## CLIP 图文相似度评估（GPU 常驻 + 并发 + 多卡实例）

本目录提供一个基于 **OpenCLIP** 的图文相似度（CLIP similarity）打分器：

- **GPU 常驻**：进程启动即加载模型到 GPU，后续请求复用常驻模型
- **允许并发调用**：服务端支持并发请求；GPU 侧通过“短窗口动态 batch”合并请求提升吞吐
- **多卡分别构建实例**：每张卡启动一个进程（端口不同），各自常驻各自 GPU

---

## 安装依赖

建议在虚拟环境中安装：

```bash
python3 -m pip install -r requirements.txt
```

> 注：`torch` / `torchvision` 的安装方式依你的 CUDA 环境而定；如果你已在系统环境中装好，可忽略此处的版本选择。

---

## 作为 Python 库使用（本地直接调用）

```python
from clip_eval import ClipScorer

scorer = ClipScorer(
    device="cuda:0",
    model_name="ViT-B-32",
    pretrained="laion2b_s34b_b79k",  # 或本地权重路径（文件/目录）
)

scores = scorer.score_image_texts(
    image_paths=["/abs/path/to/a.jpg"],
    texts=["a photo of a cat", "a photo of a dog"],
    mode="all_pairs",  # 或 "pairwise"
)
print(scores)
```

---

## 启动 HTTP 服务（FastAPI）

```bash
cd Sup/CLIP

# 推荐用 supervisor 启动：一个后台常驻进程统一管理多卡实例（终端关闭不会中断）+ PID/run + timestamp 日志
# 单卡：
bash scripts/start_clip_server.sh --gpus "0" --base-port 18080
#
# 多卡（0/1 两张卡，端口 18080/18081）：
# bash scripts/start_clip_server.sh --gpus "0,1" --base-port 18080

# 日志目录：logs/clip/；PID 目录：run/
```

### Supervisor（推荐）参数速查

启动脚本 `scripts/start_clip_server.sh` 会后台运行：

```bash
python3 -m clip_eval.supervisor <args...>
```

#### 1) 多卡/端口相关

- `--gpus "0,1,2"`：使用哪些 GPU（每张卡启动一个常驻进程；端口按 GPU 顺序递增）
- `--base-port 18080`：第一个实例端口；多卡时端口为 `18080/18081/...`
- `--host 0.0.0.0`：服务监听地址（默认 `0.0.0.0`）

#### 2) 模型/精度相关（会透传给每个子进程 `clip_eval.serve`）

- `--model-name "ViT-B-32"`：OpenCLIP 模型结构名
- `--pretrained "laion2b_s34b_b79k"`：OpenCLIP pretrained tag，或本地权重路径（文件/目录均可）
- `--precision fp16|bf16|fp32`：精度（默认 `fp16`）

#### 3) 吞吐/批处理相关（服务端动态 batch）

- `--max-batch-pairs 256`：单次合并的最大 pair 数
- `--max-wait-ms 2`：等待合并窗口（毫秒）
- `--encode-batch-size 64`：实际 encoder 的 batch size（过大可能 OOM，过小吞吐下降）

#### 4) 路径与日志

- `--image-root /path/to/images`：当请求里的 `image_path` 是相对路径时，以该目录为根解析
- `--log-level info|warning|error`：uvicorn 日志等级
- `--run-dir run`：PID/运行态文件目录（一般不用改）
- `--logs-dir logs/clip`：日志目录（一般不用改）
- `--effective-config run/effective_config.json`：生效配置快照输出路径

#### 5) 子进程退出策略（一般不用开）

- `--restart-on-exit`：子进程异常退出自动重启（默认关闭：任一子进程退出则 supervisor fail-fast）
- `--restart-backoff-sec 2`：重启退避秒数

### 常用模板

单卡（最常用）：

```bash
bash scripts/start_clip_server.sh \
  --gpus "0" \
  --base-port 18080 \
  --model-name "ViT-L-14" \
  --pretrained "laion2b_s32b_b82k" \
  --precision fp16
```

多卡（每卡一进程）：

```bash
bash scripts/start_clip_server.sh \
  --gpus "0,1" \
  --base-port 18080 \
  --model-name "ViT-L-14" \
  --pretrained "laion2b_s32b_b82k" \
  --precision fp16
```

### 运行态文件（用于排查/运维）

- `run/clip_supervisor.pid`：supervisor PID
- `run/clip_gpu<gpu>_port<port>.pid`：每个实例的 PID
- `run/clip_gpu<gpu>_port<port>.json`：每个实例配置快照
- `run/effective_config.json`：总体生效配置快照
- 日志：`logs/clip/supervisor_*.log`、`logs/clip/clip_gpu*_port*_*.log`

### 停止/状态脚本

- `bash scripts/status_clip_server.sh`：查看 supervisor 和各实例存活、以及 `/health` 探测
- `bash scripts/stop_clip_server.sh`：停止（会**先停 supervisor**，再按 `run/clip_gpu*_port*.pid` 清理各实例）
- （可选）`bash scripts/stop_clip_supervisor.sh`：只停止 supervisor（一般不需要单独用）

#### 停止方法（常用命令）

停止**全部**实例（推荐）：

```bash
bash scripts/stop_clip_server.sh
```

只停止 supervisor（不建议日常用；如果你想保留子进程单独管理才用）：

```bash
bash scripts/stop_clip_supervisor.sh
```

按端口停止（用于你不是用 supervisor 启动、或只想停部分端口时）：

```bash
# 仅停止 18080 与 18081 两个端口对应的实例
bash scripts/stop_clip_server.sh --ports "18080,18081"
```

#### 停止逻辑说明（避免“关不掉/误杀”）

- 若 `run/clip_supervisor.pid` 存在且进程存活，`stop_clip_server.sh` 会先杀掉该 supervisor；正常情况下 supervisor 会负责优雅退出并带走所有子进程。
- 随后脚本会扫描 `run/clip_gpu*_port*.pid`，对残留子进程做兜底清理，并删除对应 pid 文件。
- 如果遇到“pid 文件存在但进程不存在”，脚本会当作 stale pid 自动清理。


单卡单实例（端口 18080）：

```bash
# 仍可直接跑前台（调试用）；权重路径允许用绝对路径
PYTHONPATH=src python3 -m clip_eval.serve \
  --host 0.0.0.0 --port 18080 \
  --device cuda:0 \
  --model-name "ViT-L-14" \
  --pretrained "/path/to/local/weights-or-openclip-tag"
```

多卡分别起实例（示例：0/1 两张卡，端口 18080/18081）：

```bash
bash scripts/start_clip_server.sh --gpus "0,1" --base-port 18080

# 查看/停止（脚本会读 run/*.pid）
bash scripts/status_clip_server.sh
bash scripts/stop_clip_server.sh
```

请求示例：

```bash
curl -s "http://127.0.0.1:18080/v1/clip/score" \
  -H "Content-Type: application/json" \
  -d '{
    "image_paths": ["/abs/path/to/a.jpg"],
    "texts": ["a photo of a cat", "a photo of a dog"],
    "mode": "all_pairs"
  }' | python3 -m json.tool
```

---

## Test：用 `valid_captions.csv` 调用服务并做耗时统计

脚本位置：`examples/test_server_with_valid_captions.py`

CLI 参数：
- `--base-url`：HTTP 服务的基础地址（如 `http://127.0.0.1:18080`），用于指定服务端点。
- `--csv`：CSV 文件路径，文件需包含图片路径和描述等信息。
- `--path-col`：指定 CSV 文件中图片路径的列名（默认 `path`）。
- `--caption-col`：指定 CSV 文件中描述（caption）的列名（默认 `caption`）。
- `--image-root`：图片根目录（可选）。如果 CSV 中图片路径为相对路径，则用该根目录拼接完整路径。
- `--concurrency`：并发请求数，即同时发送 HTTP 请求的线程数（默认 `8`）。
- `--request-batch`：每个 HTTP 请求中图片-文本对的批量大小，即每次请求携带的样本数量（默认 `8`）。
- `--timeout`：每个 HTTP 请求的超时时间（单位秒，默认 `120`）。
- `--output`：结果保存的 CSV 路径（默认在输入的 csv 文件名基础上追加 `.clip_scores.csv`）。
- `--mode`：请求服务时所用的打分模式（如 `all_pairs`, `diag`），详见服务端 API 文档（默认 `all_pairs`）。
- `--limit`：仅处理前 N 行数据（可选，如果未指定则不限制）。



```bash
python3 examples/test_server_with_valid_captions.py \
  --base-url "http://127.0.0.1:18080" \
  --csv "../../SFT/OFT_for_SD/Dataset/Exps/PointillismExpand/train_captions.csv" \
  --path-col path \
  --image-root "../../SFT/OFT_for_SD/" \
  --output "examples/test_result/test_clip_valid_captions.csv" \
  --caption-col caption \
  --limit 96 \
  --concurrency 1 \
  --request-batch 32 

```

如果 `path` 是相对路径（例如 `Dataset/...`），请额外指定图片根目录：

```bash
python3 examples/test_server_with_valid_captions.py \
  --base-url "http://127.0.0.1:18080" \
  --csv "../../SFT/OFT_for_SD/Dataset/Exps/PointillismHalf/valid_captions.csv" \
  --image-root "../.." \
  --concurrency 16 \
  --request-batch 8
```

输出：

- 会生成 `valid_captions.clip_scores.csv`（新增两列 `__clip_cosine_sim`、`__clip_logit`）
- 终端会打印 time report，包括：
  - `total_seconds`: 本次测试总耗时
  - `num_http_requests`: 发送到 server 的请求数
  - `requests_latency.p50/p90/p99_ms`: 单个请求延迟分位数
  - `pairs_per_second`: 整体吞吐（pairs/s）

## 返回字段说明

- `cosine_sim`: 归一化特征的余弦相似度（[-1, 1]）
- `clip_logit`: \(cosine\_sim \times exp(logit\_scale)\)（更接近 CLIP 训练时的 logits 形式）

