## 训练执行流程与命令（端到端）

本文档给出从 **本地 VLM(vLLM) 服务 + CLIP 服务启动**，到 **RL 训练 / 评测 / best 导出 / 断点续算** 的完整命令流程。

同时，本文件也提供 **各命令支持的关键参数速查**，便于你直接在这里完成“启动→训练→评测→导出”。

---

## 0. 前置准备

- **准备 SD3.5 diffusers 模型目录**（示例）：
  - `<PATH_TO_SD35_DIFFUSERS_MODEL>`
- **安装本工程依赖**（建议在你的 conda 环境中先装好匹配 CUDA 的 `torch`）：

```bash
cd sd35_rl_train
python3 -m pip install -r requirements.txt
```

### 0.1 配置与参数优先级（非常重要）

- **默认配置文件**：`configs/default.yaml`
- **优先级**：`CLI 参数` > `--config YAML` > `TrainConfig 默认值`
- **断点续算优先级**：当传入 `--resume_from <ckpt_dir>` 时，会先读取该 checkpoint 的 `config_snapshot.yaml` 作为 base，然后再用 CLI 覆盖（CLI 仍是最高优先级）。
- **bool 参数写法**：部分参数在 CLI 中用字符串传入（如 `--enable_reward_cache true`、`--ddp false`）。

### 0.2 数据文件格式（train/eval prompts）

`--train_prompts_path / --eval_prompts_path` 支持：
- `.csv/.tsv`：默认从列 `raw_caption`（或 `prompt`/`caption`）读取 prompt；`id`（或 `prompt_id`）作为 `prompt_id`
- `.jsonl`：每行一个 object，字段同上

补充（SlotCheck 所需 slots 字段）：
- 若你希望启用 **VLM SlotCheck + hard coding** 的 `slot` reward，请在数据中提供 slot 字典字段（推荐 CSV 列）：
  - `slots.objects / slots.attributes / slots.counts / slots.relations / slots.scene_background`
  - 这些列的内容通常是 JSON list 字符串（如 `["woman","bench"]`）。

---

## 1. 启动 VLM judge 服务（OpenAI 兼容，支持 `task/task_inputs`）

本工程的 VLM reward 客户端会调用（OpenAI 兼容）：
- `http://<vlm_endpoint>/v1/chat/completions`

同时，请确保你的服务支持在请求体中携带两个字段：
- `task`: `"SlotCheck"` / `"Style_Artifact"`
- `task_inputs`: JSON（用于服务端/路由层按任务注入 prompt）

示例（假设你的 VLM 服务监听在本机 9000 端口）：

```bash
curl -s http://127.0.0.1:9000/v1/models | python3 -m json.tool
```

---

## 1.1 后台启动训练（推荐：避免终端关闭导致训练退出）

本工程提供了两个脚本：
- `scripts/run_train_bg.sh`：后台启动训练（`setsid + nohup`），并把 **accelerate 的完整 stdout/stderr** 写入 `output_dir/logs/`
- `scripts/stop_train_bg.sh`：根据 `output_dir/train_bg.pgid` 或 `train_bg.pid` 停止整个训练进程组（多卡子进程也会一起退出）

示例：

```bash
cd sd35_rl_train

bash scripts/run_train_bg.sh \
  --output_dir "./outputs/run_007" \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --train_prompts_path "../RL_dataset/csv/synthetic_captions.train.csv" \
  --eval_prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --vlm_endpoint "http://127.0.0.1:9000" --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080"
```

停止：

```bash
cd sd35_rl_train
bash scripts/stop_train_bg.sh --output_dir "./outputs/run_007"
```

训练时参数对应：
- **`--vlm_endpoint`**：`http://127.0.0.1:9000`
- **`--vlm_model`**：`<SERVED_MODEL_NAME>`（必须与你的 VLM 服务侧模型名一致）

> 如果你遇到输出截断/超时：优先调大服务端超时/上下文长度，并适当调整客户端的 `vlm_max_tokens`。

---

## 2. 启动本地 CLIP 服务（FastAPI）

本工程的 CLIP reward 客户端会调用：
- `http://<clip_endpoint>/v1/clip/score_pairs`

启动（示例端口 18080）：
本仓库不提供 CLIP 服务实现，你需要自行准备一个提供该接口的常驻服务。

可用以下方式做最小连通性检查（若服务实现支持）：

```bash
curl -s http://127.0.0.1:18080/health | python3 -m json.tool
```

训练时参数对应：
- **`--clip_endpoint`**：`http://127.0.0.1:18080`

---

## 3. 执行训练（RL 后训练）

进入工程目录：

```bash
cd sd35_rl_train
```

单卡训练示例：

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/train.py \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --train_prompts_path "../RL_dataset/csv/synthetic_captions.train.csv" \
  --eval_prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --output_dir "./outputs/run_001" \
  --vlm_endpoint "http://127.0.0.1:9000" \
  --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080"
```

### 3.1 `scripts/train.py` 参数速查（常用）

#### 必填（通常都要显式传）
- **`--base_model_path`**：SD3.5 diffusers 模型目录
- **`--train_prompts_path`**：训练 prompts（推荐 CSV：`RL_dataset/csv/synthetic_captions.train.csv`）
- **`--eval_prompts_path`**：固定评测 subset（推荐 CSV：`RL_dataset/csv/synthetic_captions.val.csv`）
- **`--output_dir`**：输出目录（会创建 `checkpoints/ history/ manifests/ eval/ samples/ trajectories/`）
- **`--vlm_endpoint` / `--vlm_model`**：VLM judge 服务地址与 served model name
- **`--clip_endpoint`**：CLIP 服务地址

#### rollout（出图）
- **`--group_size`**：每个 prompt 的样本数 \(G\)
- **`--num_inference_steps`**：推理步数
- **`--guidance_scale`**：CFG scale
- **`--height` / `--width`**：分辨率
- **`--max_sequence_length`**：text encoder 最大长度（SD3 兼容）
  - 注意：diffusers 的 SD3.5 pipeline 目前要求 `max_sequence_length <= 512`；配置里若更大将自动截断到 512（避免运行时报错）。
- **`--save_trajectory_latents true|false`**：是否保存轨迹 `.pt`（训练复算 surrogate 必需；默认 true）

#### reward（并发/超时/缓存）
- **`--reward_timeout_sec`**：单次请求超时（秒）
- **`--reward_max_retry`**：失败重试次数（最终失败返回 `None`，样本标记无效，不参与训练与评测均值）
- **`--reward_retry_backoff_sec`**：重试退避
- **`--reward_max_concurrency`**：跨样本并发度（同一批样本并发请求）
- **`--enable_reward_cache true|false`**：是否启用 SQLite 缓存（`outputs/.../reward_cache/reward_cache.sqlite3`）

#### reward 计算方式（当前实现）

- **VLM（OpenAI 兼容接口）**：
  - `task="SlotCheck"`：输入 `raw_caption + slot_dict + image`，输出 checklist JSON；本项目用 `src/reward/hard_coding.py` 映射为标量 `slot∈[0,1]`
  - `task="Style_Artifact"`：输入 `image`，输出 style/artifact checklist JSON；映射为标量 `style∈[0,1]` 与 `artifact∈[0,1]`
- **CLIP（HTTP 服务）**：`/v1/clip/score_pairs` 返回 `cosine_sim`，映射到 `[0,1]` 得到 `clip`
- **总 reward**：`total = 0.45*slot + 0.20*clip + 0.20*style - 0.15*artifact`（裁剪到 `[0,1]`）

#### RL 更新（PPO-style）
- **`--clip_eps`**：PPO clip \(\epsilon_c\)
- **`--beta_kl`**：KL 正则系数
- **`--log_surrogate_sigma`**：surrogate 固定 \(\sigma\)（影响 logp/KL 的尺度）
- **`--old_policy_update_interval`**：old policy LoRA 快照刷新间隔（按 optimizer step）

#### PEFT（LoRA / OFT）初始化与训练方式
- **`--init_adapter_path`**：指定一个 **PEFT adapter 目录** 作为训练初始值（支持 LoRA / OFT）
  - 该目录需要包含 `adapter_config.json` 和权重文件（例如 `adapter_model.safetensors` 或 `pytorch_model.bin`）。
  - 当设置了该参数时，训练会 **优先加载该 adapter**，并以其权重作为初始值继续训练（不会再从头注入空白 adapter）。
- **`--trainable_mode auto|lora|oft`**：当你不传 `--init_adapter_path` 时，决定“从头注入”的 PEFT 类型
  - `auto`（默认行为等同于 LoRA）：从头注入 LoRA
  - `lora`：从头注入 LoRA
  - `oft`：从头注入 OFT
  - 注意：当你传了 `--init_adapter_path` 时，实际 PEFT 类型以该 adapter 的 `peft_type` 为准；若与 `--trainable_mode` 不一致，会输出 warning，但仍以加载结果继续。

#### 优化与显存
- **`--train_batch_size`**：每个 rank 的 prompt 数（多卡时每张卡各处理自己的 shard）
- **`--micro_batch_size`**：组内有效样本按 micro-batch 分块 backward（控显存）
- **`--grad_accum_steps`**：梯度累积步数（accelerate accumulation）
- **`--learning_rate` / `--weight_decay` / `--max_grad_norm`**
- **`--mixed_precision no|fp16|bf16`**
- **`--gradient_checkpointing true|false`**
- **`--enable_xformers true|false`**（若环境不支持会静默跳过）
- **`--offload_old_policy true|false`**（old policy LoRA 快照是否保存在 CPU）
- **`--ddp true|false`**（单机多卡数据并行）

#### 保存与评测触发
- **`--save_every_steps`**：每 N 个 optimizer step 保存一次 checkpoint
- **`--eval_every_steps`**：每 N 个 step 触发一次 eval（当前实现为“保存 checkpoint 时满足条件则 eval”）
- **`--max_checkpoints_to_keep`**：最多保留的 checkpoint 数（超出会清理最早的）
- **`--eval_num_seeds`**：每个 eval prompt 生成多少个 seed（当 `--eval_seed_list` 为空时生效）
- **`--eval_seed_list`**：显式指定 eval seed（逗号分隔，优先级最高）

常用可调参数（示例）：

```bash
python3 scripts/train.py \
  --config configs/default.yaml \
  --init_adapter_path "../checkpoint/base_oft_16/sd35m_std-s_exp/adapter/step_000500" \
  --group_size 4 \
  --train_batch_size 2 \
  --micro_batch_size 1 \
  --grad_accum_steps 4 \
  --mixed_precision bf16 \
  --reward_max_concurrency 8 \
  --save_every_steps 100 \
  --eval_every_steps 100 \
  --old_policy_update_interval 100 \
  --clip_eps 0.2 \
  --beta_kl 0.01
```

训练输出会写入 `output_dir`：
- `checkpoints/step_xxxxxx/`（含 `lora_state.pt`、`optimizer.pt`、`old_policy.pt`、`rng_state.pt`、`train_state.json` 等）
- `history/train_history.jsonl`
- `manifests/train_rollout.jsonl`
- `samples/`、`trajectories/`
- `eval/eval_step_xxxxxx.json(.jsonl)`（按 `eval_every_steps` 触发）
- `best_checkpoint.txt`、`best_score.txt`

---

## 4. 多卡训练（Accelerate）

示例：2 卡

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 scripts/train.py \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --train_prompts_path "../RL_dataset/csv/synthetic_captions.train.csv" \
  --eval_prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --output_dir "./outputs/run_001" \
  --vlm_endpoint "http://127.0.0.1:9000" \
  --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080"
```

注意：
- `train_batch_size` 是 **每张卡（每个 rank）** 的 prompt 数；整体 global batch 为 `world_size * train_batch_size`。
- 多卡下训练集按 rank 做 **strict sharding**（各 rank 消费互斥 prompt shard，不会重复采样同一 prompt）。
- 为避免 DDP rank-skew/死锁：当 epoch 尾部剩余 prompts **不足一个 global batch** 时会 `drop_last`（尾部样本丢弃）。

---

## 5. 断点续算（resume）

```bash
python3 scripts/train.py \
  --resume_from "./outputs/run_001/checkpoints/step_000100" \
  --output_dir "./outputs/run_001" \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --train_prompts_path "../RL_dataset/csv/synthetic_captions.train.csv" \
  --eval_prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --vlm_endpoint "http://127.0.0.1:9000" \
  --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080"
```

---

## 6. 手动评测某个 checkpoint

```bash
python3 scripts/evaluate.py \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --eval_prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --output_dir "./outputs/run_001" \
  --checkpoint_path "./outputs/run_001/checkpoints/step_000100" \
  --vlm_endpoint "http://127.0.0.1:9000" \
  --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080"
```

### 6.1 `scripts/evaluate.py` 参数速查

- **必填**：`--checkpoint_path`（要评测的 checkpoint 目录，包含 `lora_state.pt`）
- **其余常用**（同训练）：`--base_model_path --eval_prompts_path --output_dir --vlm_endpoint --vlm_model --clip_endpoint`
- **评测 seed 控制**：`--eval_seed_list` 或 `--eval_num_seeds`
- **并发/超时/缓存**：`--reward_*` 与 `--enable_reward_cache` 同训练

---

## 7. 导出 best（按 mean_total_reward）

```bash
python3 scripts/export_best.py \
  --output_dir "./outputs/run_001"
```

### 7.1 `scripts/export_best.py` 参数速查

- **必填**：`--output_dir`（训练输出目录）
- **输出**：`<output_dir>/best/`
  - `best_eval.json`
  - `best_checkpoint.txt`
  - `best_lora_state.pt`

输出目录：`outputs/run_001/best/`
- `best_eval.json`
- `best_checkpoint.txt`
- `best_lora_state.pt`

