## SD3.5 强化学习后训练（RL Post-training）

本工程实现任务书 `RL/task_card.md` 定义的 **SD3.5 + LoRA** 强化学习后训练流程：

- **old-policy rollout**：对每个 prompt 采样 `G=group_size` 个 seed，用 old policy 生成图像并落盘
- **reward**：并发调用本地 `VLM judge` 与 `CLIP` 服务，得到 4 项 reward，并按固定权重聚合
- **训练**：在固定的 old-policy 轨迹上，计算 new/old 的 trajectory surrogate logprob，做 group-relative PPO-style 更新
- **评测**：固定 subset 的定期评测 + best checkpoint 选取（按 mean_total_reward）
- **断点续算**：checkpoint 保存与恢复（LoRA/优化器/调度器/随机状态/采样器状态/old policy 快照等）

---

## 安装

建议使用独立环境：

```bash
python3 -m pip install -r requirements.txt
```

> 注意：`torch`/CUDA 版本与机器环境强相关，建议你在自己的 conda 环境中先安装匹配 CUDA 的 `torch`，再装本工程其余依赖。

更多细节见 `BUILD_AND_USAGE.md`。

---

## 与 SFT / Sup 的关系（推荐工作流）

- **SFT（监督微调）**：建议先用 `SDforPointillism/SFT/OFT_for_SD/` 训练一个 OFT/PEFT adapter，然后在本 RL 训练中通过 `--init_adapter_path <adapter_dir>` 作为初始化权重。
- **Sup（工具/服务）**：本 RL 训练需要两个 HTTP 服务：
  - VLM judge：OpenAI 兼容 `POST /v1/chat/completions`，且支持请求体字段 `task`/`task_inputs`
  - CLIP scorer：`POST /v1/clip/score_pairs`
  仓库提供参考实现：`SDforPointillism/Sup/LocalServer/` 与 `SDforPointillism/Sup/CLIP/`。

总入口与端到端步骤见仓库根目录 `README.md`。

---

## 启动训练

```bash
python3 scripts/train.py \
  --base_model_path ./models/sd35 \
  --train_prompts_path ../RL_dataset/csv/synthetic_captions.train.csv \
  --eval_prompts_path ../RL_dataset/csv/synthetic_captions.val.csv \
  --output_dir ./outputs/run_001 \
  --vlm_endpoint http://127.0.0.1:9000 \
  --vlm_model served-model \
  --clip_endpoint http://127.0.0.1:18080
```

### 多卡与 batch 语义（重要）

- `train_batch_size` 是 **每个 rank（每张卡）** 读取的 prompt 数。
- 若 `world_size=W`，则每次迭代的 **global batch** 为 \(W \times train\_batch\_size\) 个 prompts，各 rank 取互斥 shard（不会重复处理同一 prompt）。
- 若开启 `grad_accum_steps=K`，则每个 optimizer step 实际聚合了 \(K \times W \times train\_batch\_size\) 个 prompts 的梯度；`history/train_history.jsonl` 中的均值统计按该窗口聚合，并在 DDP 下做跨 rank 汇总。
- 为避免 DDP rank-skew/死锁：当一个 epoch 的剩余 prompts **不足一个 global batch** 时会 `drop_last`（尾部样本丢弃）。

---

## 单独评测

```bash
python3 scripts/evaluate.py \
  --base_model_path ./models/sd35 \
  --eval_prompts_path ../RL_dataset/csv/synthetic_captions.val.csv \
  --output_dir ./outputs/run_001 \
  --checkpoint_path ./outputs/run_001/checkpoints/step_000100
```

---

## 导出 best

```bash
python3 scripts/export_best.py --output_dir ./outputs/run_001
```

---

## 推理（单次实例 / 常驻实例）

本工程提供推理脚本，支持两类 adapter：

- **RL 结果**：checkpoint 里的 `lora_state.pt`（例如 `outputs/run_001/checkpoints/step_000100/lora_state.pt`）
- **OFT/PEFT 结果**：adapter 目录（可直接 `PeftModel.from_pretrained` 加载）

### 单次推理（一次性加载→生成→退出）

加载 **RL 的 `lora_state.pt`**：

```bash
python3 scripts/infer_sd35_adapter.py \
  --base_model_path ./models/sd35 \
  --adapter_path ./outputs/run_001/checkpoints/step_000100/lora_state.pt \
  --adapter_type rl_lora_state \
  --lora_r 8 --lora_alpha 16 --lora_target_modules "to_q,to_k,to_v,to_out.0" \
  --prompt "A capybara holding a sign that reads Hello World" \
  --out ./outputs/infer_rl.png
```

加载 **OFT/PEFT adapter 目录**：

```bash
python3 scripts/infer_sd35_adapter.py \
  --base_model_path ./models/sd35 \
  --adapter_path /abs/path/to/adapter_dir \
  --adapter_type peft_dir \
  --merge_and_unload \
  --prompt "A capybara holding a sign that reads Hello World" \
  --out ./outputs/infer_oft.png
```

### 常驻实例（daemon）

启动 daemon（可选启动时加载 adapter）：

```bash
python3 scripts/sd35_adapter_daemon_server.py \
  --host 127.0.0.1 --port 6320 \
  --base_model_path ./models/sd35 \
  --adapter_path ./outputs/run_001/checkpoints/step_000100/lora_state.pt \
  --adapter_type rl_lora_state \
  --log_dir ./outputs/daemon_logs \
  --progress_every 5
```

健康检查：

```bash
python3 scripts/sd35_adapter_daemon_client.py --ping --port 6320
```

生成图片：

```bash
python3 scripts/sd35_adapter_daemon_client.py \
  --port 6320 \
  --prompt "A capybara holding a sign that reads Hello World" \
  --out ./outputs/infer_daemon.png \
  --steps 40 --guidance 4.5 --seed 123 \
  --progress_every 5
```

运行中切换 adapter：

```bash
python3 scripts/sd35_adapter_daemon_client.py \
  --port 6320 \
  --set-adapter \
  --adapter-path /abs/path/to/adapter_or_lora_state.pt \
  --adapter-type auto
```

---

## 多 GPU 推理（数据并行 / data-parallel）

当你需要对一批 prompts **并行出图**（每张卡处理互斥 shard，避免重复），使用：
- `scripts/infer_distributed.py`

支持三种模式：
- **原始模型**（不加载 adapter）
- **OFT/PEFT adapter**（`--peft_adapter_dir <adapter_dir>`）
- **RL checkpoint**（`--rl_checkpoint_dir <outputs/.../checkpoints/step_xxxxxx>`，会自动读取 snapshot 里的 `init_adapter_path` 并加载 `lora_state.pt`）

示例：4 卡，使用 RL checkpoint：

```bash
cd sd35_rl_train
CUDA_VISIBLE_DEVICES=1,3,4,5 accelerate launch --num_processes 4 scripts/infer_distributed.py \
  --prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --output_dir "./outputs/run_008" \
  --rl_checkpoint_dir "./outputs/run_008/checkpoints/step_000020" \
  --num_inference_steps 30 --guidance_scale 3.0 \
  --num_images_per_prompt 2 --seed 1234
```

输出：
- 图片：`output_dir/samples/infer/<id>_<seed>.png`
- 清单：`output_dir/manifests/infer.jsonl`（自动合并各 rank 的 jsonl）

说明（seed 行为）：
- 若未提供 `--seed_list`，则对**每个 prompt**都会使用同一组 seeds：`seed, seed+1, ..., seed+num_images_per_prompt-1`。
- 若提供 `--seed_list`（逗号分隔），则对每个 prompt 使用该固定 seed 列表。

示例：4 卡，加载 OFT adapter 目录（非 RL checkpoint）：

```bash
CUDA_VISIBLE_DEVICES=1,3,4,5 accelerate launch --num_processes 4 scripts/infer_distributed.py \
  --prompts_path "/abs/path/to/prompts.csv" \
  --output_dir "/abs/path/to/out" \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --peft_adapter_dir "/abs/path/to/adapter_dir" \
  --num_inference_steps 30 --guidance_scale 3.0
```

---

## 对已有图片目录打分（按 id 与 CSV 对齐）

当你已经有一批图片（比如由别的推理流程生成），希望复用本工程的 reward 体系进行评测：
- `scripts/score_image_dir_by_id.py`

默认图片命名约定：
- `<id>_<seed>.png`（例如 `val_0_1234.png` 会解析得到 `id=val_0`）
- 若不符合该约定，则使用 `stem` 作为 id

示例：

```bash
python3 scripts/score_image_dir_by_id.py \
  --images_dir "./outputs/run_008/samples/eval/step_000020" \
  --prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --output_dir "./outputs/run_008" \
  --vlm_endpoint "http://127.0.0.1:9000" --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080"
```

输出：
- 逐图结果：`output_dir/eval/score_images.jsonl`
- 汇总信息：`output_dir/eval/score_images.json`

---

## 参数说明与使用方法

说明：
- 本工程默认配置在 `configs/default.yaml`。
- 所有脚本都支持 `--config path/to.yaml`（训练/评测脚本），且 **CLI 参数优先级最高**（会覆盖配置文件）。
- `true/false` 类型参数在 CLI 里用字符串传入（如 `--enable_reward_cache true`）。

### 训练参数（`scripts/train.py`）

#### 路径与恢复
- **`--base_model_path`**：SD3.5 diffusers 模型目录（必需存在）。
- **`--train_prompts_path`**：训练 prompts（支持 `.jsonl/.csv/.tsv`；字段可用 `prompt/raw_caption/caption`）。
- **`--eval_prompts_path`**：固定评测 subset（同上）。
- **`--output_dir`**：输出目录（会创建子目录：`checkpoints/ history/ manifests/ eval/ samples/ trajectories/`）。
- **`--resume_from`**：从 checkpoint 继续（形如 `outputs/.../checkpoints/step_000100`）。

#### reward 服务（本地接口）
- **`--vlm_endpoint`**：VLM 服务 base url（OpenAI 兼容；脚本会调用 `.../v1/chat/completions`）。
  - 本项目会在请求体中携带 `task`/`task_inputs`（用于按任务注入 prompt 的路由/服务实现）。
  - 你可以传 `http://127.0.0.1:9000`，也可以传带后缀的 `http://127.0.0.1:9000/judge`（代码会自动兼容）。
- **`--vlm_model`**：VLM served model name（必须与你的 VLM 服务侧模型名一致）。
- **`--clip_endpoint`**：CLIP 服务 base url（脚本会调用 `.../v1/clip/score_pairs`）。
- **`--reward_timeout_sec`**：单次请求超时（秒）。
- **`--reward_max_retry`**：失败重试次数（最终失败返回 `None`，样本无效）。
- **`--reward_retry_backoff_sec`**：重试退避间隔（秒）。
- **`--reward_max_concurrency`**：reward 并发度（同一组/同一批样本跨样本并发）。
- **`--enable_reward_cache`**：是否启用缓存（SQLite，路径：`outputs/.../reward_cache/reward_cache.sqlite3`；缓存的是标量 `slot/style/artifact/clip` 结果）。

#### reward 计算方式（当前实现）
- **VLM（两次调用/样本）**：
  - `SlotCheck`：输出 checklist JSON → 按 `src/reward/hard_coding.py` 规则映射为标量 `slot∈[0,1]`
  - `Style_Artifact`：输出 checklist JSON → 同时映射为标量 `style∈[0,1]` 与 `artifact∈[0,1]`（越大越差）
- **CLIP（一次调用/样本）**：`/v1/clip/score_pairs` 返回 cosine 相似度，再映射到 `[0,1]`
- **聚合**：`total = 0.45*slot + 0.20*clip + 0.20*style - 0.15*artifact`（并裁剪到 `[0,1]`）

##### 1) SlotCheck：VLM checklist → hard coding → 归一化
- **输入**（见 `src/reward/vlm_client.py::score_slot`）：
  - `raw_caption`（文本）
  - `slot_dict`（从数据集 CSV 的 `slots.*` 列解析得到，见 `src/data/prompt_dataset.py::extract_slot_dict`）
  - `image`
- **VLM 输出**：期望是一个 JSON，其中包含 5 个类别字段（类别内为 checklist item list）：
  - `objects / attributes / counts / relations / scene_background`
  - 每个 item 至少包含 `status`（字符串）：`present|weak|absent`
- **hard coding 映射**（见 `src/reward/hard_coding.py`）：
  - **item 映射**：`present→1.0`，`weak→0.5`，`absent→0.0`（未知状态按 `absent` 保守处理）
  - **类内平均**：同一类别内所有 item 的均值
  - **跨类别加权平均**：按固定权重聚合（只对“非空类别”做重归一化）
    - `objects:0.30, attributes:0.20, counts:0.15, relations:0.20, scene_background:0.15`
  - **归一化**：最终 `slot = clamp01(weighted_avg)`（`clamp01` 会裁剪到 `[0,1]`）

##### 2) Style_Artifact：VLM checklist → hard coding → 归一化
- **输入**（见 `src/reward/vlm_client.py::score_style_artifact`）：仅 `image`
- **VLM 输出**：期望 JSON 至少包含两个字段：
  - `style_check`：若干 style 维度的 checklist dict；每项包含 `status: strong|moderate|none`
  - `artifact_check`：若干 artifact 维度的 checklist dict；每项包含 `severity: none|minor|major`
- **hard coding 映射**（见 `src/reward/hard_coding.py`）：
  - **style 状态**：`strong→1.0`，`moderate→0.5`，`none→0.0`（未知按 `none`）
  - **artifact 严重度**：`none→0.0`，`minor→0.4`，`major→1.0`（未知按 `major` 保守）
  - **加权平均**：对存在的字段按固定权重聚合并 `clamp01`
    - style 维度权重：`discrete_dot_marks / separated_color_touches / dot_based_form_building / style_coverage / style_consistency / non_pointillist_conflict`
    - artifact 维度权重：`anatomy_breakage / object_geometry_error / part_duplication_or_loss / boundary_corruption / perspective_structure_error / local_texture_corruption / global_structure_failure`
  - **输出**：
    - `style∈[0,1]`（越大越“点彩风格强”）
    - `artifact∈[0,1]`（越大越“缺陷更严重”，在总 reward 中以减号扣分）

##### 3) CLIP：cosine → [0,1]
- **接口**：`src/reward/clip_client.py` 调用 `clip_endpoint + /v1/clip/score_pairs`
- **返回**：`cosine_sim ∈ [-1,1]`
- **归一化**（见 `src/reward/normalizer.py::cosine_to_01`）：`clip = clamp01((cosine_sim + 1) / 2)`

##### 4) 总分与有效性（valid_sample）
- **总分**（见 `src/reward/aggregator.py`）：  
  \( total = clamp01(w_s\cdot slot + w_c\cdot clip + w_{sty}\cdot style - w_a\cdot artifact) \)
- **有效性**：
  - 任一子项为 `None`（网络失败/解析失败等）则该样本 `valid_sample=false`，`total=None`
  - 训练与评测统计会跳过无效样本（无效原因会记录在 `invalid_reason`）

#### rollout（生成）
- **`--group_size`**：每个 prompt 生成的样本数 \(G\)（不同 seed）。
- **`--num_inference_steps`**：推理步数。
- **`--guidance_scale`**：CFG scale。
- **`--height` / `--width`**：分辨率。
- **`--scheduler_name`**：仅用于记录到 metadata（当前生成仍走 diffusers pipeline 默认 scheduler）。
- **`--save_trajectory_latents`**：是否保存轨迹（latents/timesteps），用于 surrogate 复算。

#### RL 更新（PPO-style）
- **`--clip_eps`**：PPO clip \(\epsilon_c\)（默认 0.2）。
- **`--beta_kl`**：KL 正则系数（默认 0.01）。
- **`--log_surrogate_sigma`**：surrogate 分布的固定 \(\sigma\)（越大越“平滑”，影响 logp/KL 尺度）。
- **`--old_policy_update_interval`**：old policy LoRA 快照刷新间隔（按 optimizer step 计）。

#### 优化与显存
- **`--train_batch_size`**：每个 step 的 prompt 数（每个 prompt 内部仍会生成 `group_size` 张图）。
- **`--micro_batch_size`**：组内有效样本切分的 micro-batch 大小（控制显存峰值）。
- **`--grad_accum_steps`**：梯度累积步数（accelerate accumulation）。
- **`--learning_rate` / `--weight_decay` / `--max_grad_norm`**：优化器超参。
- **`--mixed_precision`**：`no|fp16|bf16`（默认 `bf16`，仅 GPU 支持时生效）。
- **`--gradient_checkpointing`**：是否开启梯度检查点（降低显存、增加算力）。
- **`--enable_xformers`**：是否尝试启用 xformers 注意力加速（若环境不支持会静默跳过）。
- **`--offload_old_policy`**：old policy 快照是否保存在 CPU（默认 true）。
- **`--ddp`**：是否启用 DDP/Accelerate 数据并行（单机多卡）。

#### reward 权重（聚合公式）
- **`--reward_w_slot` / `--reward_w_clip` / `--reward_w_style` / `--reward_w_artifact`**：四项权重（默认与任务书一致）。

#### 保存与评测
- **`--save_every_steps`**：每 N 个 optimizer step 保存一次 checkpoint。
- **`--eval_every_steps`**：每 N 个 step 做一次评测（当前与保存逻辑绑定触发）。
- **`--max_checkpoints_to_keep`**：最多保留的 checkpoint 数（超出会清理最早的）。
- **`--eval_num_seeds`**：评测每个 prompt 生成的 seed 数（当 `--eval_seed_list` 为空时生效）。
- **`--eval_seed_list`**：显式指定评测 seed 列表（逗号分隔，优先级最高）。

### 评测参数（`scripts/evaluate.py`）
- **`--checkpoint_path`**：要评测的 checkpoint 目录（必填）。
- 其余参数与训练相同（至少需要 `--base_model_path --eval_prompts_path --output_dir`）。

### 导出 best（`scripts/export_best.py`）
- **`--output_dir`**：训练输出目录。
- 输出：`outputs/.../best/`（包含 `best_eval.json`、`best_checkpoint.txt`、`best_lora_state.pt`）。

### 推理参数（`scripts/infer_sd35_adapter.py`）

#### 模型与 adapter
- **`--base_model_path`**：SD3.5 模型目录。
- **`--adapter_path`**：可为空；可为：
  - RL：`.../lora_state.pt`
  - OFT/PEFT：adapter 目录
- **`--adapter_type`**：`auto|rl_lora_state|peft_dir`
- **`--merge_and_unload`**：仅对 `peft_dir` 生效，合并后推理更快。

#### RL `lora_state.pt` 的结构参数（必须与训练一致）
- **`--lora_r` / `--lora_alpha` / `--lora_dropout`**
- **`--lora_target_modules`**：逗号分隔（默认 `to_q,to_k,to_v,to_out.0`）

#### 生成参数
- **`--prompt` / `--negative_prompt`**
- **`--steps` / `--guidance` / `--seed`**
- **`--height` / `--width`**
- **`--num_images_per_prompt`**
- **`--max_sequence_length`**
- **`--out`**：输出图片路径

#### 精度与设备
- **`--device`**：`cuda|cuda:0|cpu`（默认自动选择）。
- **`--torch_dtype`**：`auto|bfloat16|float16|float32`（`auto` 会优先 bf16）。

### 常驻推理（daemon）

#### server（`scripts/sd35_adapter_daemon_server.py`）
- **`--host/--port`**：监听地址/端口
- **`--base_model_path`**：模型目录
- **`--device/--torch_dtype/--use_safetensors`**
- **`--log_dir`**：日志目录（终端 + 文件；文件名带时间戳前缀，避免覆盖）
- **`--progress_every`**：默认进度日志步频（每 N 步打印一次）
- **`--adapter_path/--adapter_type/--merge_and_unload`**：启动时加载 adapter（可选）
- **`--lora_r/--lora_alpha/--lora_dropout/--lora_target_modules`**：仅当 adapter 为 RL `lora_state.pt` 时使用

#### client（`scripts/sd35_adapter_daemon_client.py`）
- **`--ping`**：健康检查
- **生成**：`--prompt --out [--steps --guidance --seed --height --width ...]`
- **`--progress_every`**：覆盖该请求的 server-side 进度日志步频（可选）
- **切换 adapter**：`--set-adapter --adapter-path ... [--adapter-type auto|...]`

### 常见报错
- **`OSError: [Errno 98] Address already in use`**：端口被占用。换一个 `--port`，或停止占用该端口的旧进程后再启动。

