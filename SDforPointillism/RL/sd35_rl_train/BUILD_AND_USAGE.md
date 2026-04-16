## 构建说明与符合性检查（对齐 `RL/task_card.md`）

本文件说明：
- **项目构建逻辑**：训练/评测/断点续算的模块组织与数据流
- **reward 计算方法**：四项 reward 的调用、归一化、聚合与 valid/invalid 规则
- **参数更新方法**：group-relative PPO-style diffusion surrogate 更新方式
- **可传入参数**：CLI/配置字段、作用与使用方式
- **符合性检查**：与任务书逐条对照的“已实现/部分实现/缺失”项

---

## 1. 工程结构

工程根目录：`sd35_rl_train/`

```text
sd35_rl_train/
├── configs/default.yaml
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── export_best.py
│   ├── infer_sd35_adapter.py
│   ├── sd35_adapter_daemon_server.py
│   └── sd35_adapter_daemon_client.py
└── src/
    ├── cli.py
    ├── config.py
    ├── distributed.py
    ├── data/
    │   ├── prompt_dataset.py
    │   ├── eval_dataset.py
    │   └── manifest.py
    ├── models/
    │   ├── sd35_policy.py
    │   ├── lora.py
    │   └── old_policy.py
    ├── rollout/
    │   ├── generator.py
    │   ├── sampler.py
    │   └── storage.py
    ├── reward/
    │   ├── reward_client.py
    │   ├── vlm_client.py
    │   ├── clip_client.py
    │   ├── normalizer.py
    │   ├── aggregator.py
    │   └── cache_store.py
    ├── trainer/
    │   ├── rl_loss.py
    │   ├── advantage.py
    │   ├── accumulators.py
    │   ├── train_loop.py
    │   └── checkpoint.py
    ├── eval/
    │   ├── evaluator.py
    │   ├── metrics.py
    │   └── report.py
    ├── history/
    │   ├── recorder.py
    │   └── schema.py
    └── utils/
        ├── io.py
        ├── logger.py
        ├── retry.py
        ├── cache.py
        ├── seed.py
        ├── memory.py
        └── stats.py
```

---

## 2. 训练主流程（old-policy rollout + 固定轨迹更新）

入口：`scripts/train.py` → `src/trainer/train_loop.py::run_training`

每个训练 step 的数据流：

1. **取 prompt batch**
   - 从 `train_prompts_path` 读取 prompt（JSONL/CSV）
   - 每个 prompt 分配 `group_size=G` 个 seed（确定性生成，便于复现）

2. **old policy rollout**
   - `OldPolicyManager` 持有 old LoRA 快照（CPU/offload）
   - 生成前将 pipeline 切到 old LoRA；生成后切回 new LoRA（避免两份 base 常驻 GPU）
   - 生成后**立即落盘**：
     - 图片：`outputs/.../samples/train/step_xxxxxx/*.png`
     - 轨迹：`outputs/.../trajectories/train/step_xxxxxx/*.pt`（latents + timesteps）

3. **reward 并发打分**
   - 对同一组 `G` 张图调用 `RewardComputer.score_many` 做跨样本并发
   - 失败返回 `None`，样本标记为 `valid_sample=false`，不参与训练与评测均值统计

4. **组内 advantage**
   - `A_i = (R_i - mean) / (std + 1e-6)`（仅有效样本）
   - 若有效样本数 `<2`：该组跳过更新（只写 manifest/history）

5. **new/old surrogate + PPO-style update**
   - 固定 rollout 轨迹，不做 online regenerate
   - 对每个有效样本读取 trajectory（latents/timesteps）并计算：
     - `logp_new`（可反传）
     - `logp_old`（no_grad，用 old LoRA）
     - ratio：`r = exp(logp_new - logp_old)`
     - clipped policy loss
     - trajectory KL（new vs old 的 step-wise mean-only KL）

6. **梯度累积 + 组内 micro-batch**
   - `micro_batch_size`：将组内有效样本切成多个 micro-batch 分批 backward
   - `grad_accum_steps`：使用 accelerate 的 accumulation，在 sync 点做 `optimizer.step`

7. **history / checkpoint / eval**
   - history：`outputs/.../history/train_history.jsonl`（主进程流式写）
   - checkpoint：`outputs/.../checkpoints/step_xxxxxx/`
   - eval：按 `eval_every_steps`（依赖保存时机触发），写入 `outputs/.../eval/eval_step_xxxxxx.json(.jsonl)`
   - best：按 `mean_total_reward` 最大，导出 `outputs/.../best/`

---

## 3. reward 计算方法

### 3.1 子项与归一化

四项 reward 都归一化到 `[0,1]`：

- **slot（VLM + hard coding）**：
  - VLM 调用一个 OpenAI 兼容接口（`/v1/chat/completions`），并在请求体中携带 `task="SlotCheck"`（输出 checklist JSON）
  - 用 `src/reward/hard_coding.py::compute_slot_reward()` 映射为标量 `slot∈[0,1]`
- **clip（CLIP service）**：调用 `/v1/clip/score_pairs` 返回 `cosine_sim`（[-1,1]），映射到 `[0,1]`：
  - `clip01 = (cosine_sim + 1) / 2`
- **style（VLM + hard coding）**：
  - VLM 调用 `task="Style_Artifact"`（输出 style_check + artifact_check checklist JSON）
  - 用 `compute_style_reward()` 映射为标量 `style∈[0,1]`
- **artifact（VLM penalty + hard coding）**：
  - 同一次 `Style_Artifact` 调用中，用 `compute_artifact_penalty()` 映射为标量 `artifact∈[0,1]`（越大越差）

说明：
- 当前实现中，**每个样本的 VLM 调用次数为 2 次**：一次 `SlotCheck`，一次 `Style_Artifact`。
- `SlotCheck` 的 `task_inputs` 会从训练/评测 prompts 的 metadata 中提取 `slot_dict`（兼容 CSV 列：`slots.objects/slots.attributes/slots.counts/slots.relations/slots.scene_background`）。

### 3.2 聚合公式（固定权重）

总 reward：

\[
R = w_{slot}R_{slot} + w_{clip}R_{clip} + w_{style}R_{style} - w_{artifact}P_{artifact}
\]

默认权重（可通过 CLI 覆盖，但默认值对齐任务书）：
- `reward_w_slot=0.45`
- `reward_w_clip=0.20`
- `reward_w_style=0.20`
- `reward_w_artifact=0.15`

### 3.3 valid/invalid 规则

- 任一子项为 `None` → `valid_sample=false`，`total=None`
- invalid 样本：
  - **训练**：从 advantage/loss 移除
  - **评测**：从均值统计移除，同时计入 `invalid_count`
- manifest 会记录 `invalid_reason` 与 `retry_count`

### 3.4 timeout / retry / 并发 / 缓存

- timeout：`reward_timeout_sec`
- retry：`reward_max_retry` + `reward_retry_backoff_sec`
- 并发：`reward_max_concurrency`
  - 单样本内部为串行（`SlotCheck`→`CLIP`→`Style_Artifact`）
  - **批内跨样本并发**：通过 `RewardComputer` 的共享线程池并发提交；训练 loop 会把一个 iteration 内的所有样本尽早 submit，并按“哪个 prompt 组 reward 先齐就先训练”的方式做流水线 overlap。
- 缓存：
  - SQLite：`outputs/.../reward_cache/reward_cache.sqlite3`
  - key = (kind, endpoint, prompt, image_path)

---

## 4. 参数更新方法（PPO-style diffusion surrogate）

### 4.1 Advantage（组内标准化）

对同一 prompt 的 `G` 个样本（有效子集）：

\[
A_i = \frac{R_i - \mu_R}{\sigma_R + 10^{-6}}
\]

有效样本数 `<2`：该组跳过更新。

### 4.2 Surrogate logprob（当前实现）

任务书要求在同一噪声初始化/同一 scheduler/timestep 序列上对轨迹做 surrogate。

当前实现的 surrogate 近似：
- 在 rollout 阶段通过 diffusers callback 抓取每一步 latents（保存为 `.pt`）
- 训练阶段把每步的 “latents 增量” 作为 target：

\[
\log \tilde p \approx -\sum_t \frac{\|\mu_\theta(x_t) - (x_{t+1}-x_t)\|^2}{2\sigma^2}
\]

其中 \(\sigma\) 由 `log_surrogate_sigma` 控制。

### 4.3 PPO clipped objective + KL

ratio：
\[
r_i = \exp(\log \tilde p_{\theta}(x_i) - \log \tilde p_{\theta_{old}}(x_i))
\]

clipped loss：
\[
L_i = - \min(r_i A_i,\ \mathrm{clip}(r_i, 1-\epsilon_c, 1+\epsilon_c)A_i)
\]

总 loss：
\[
L = \frac{1}{N_{valid}}\sum_i L_i + \beta_{kl}\,\mathrm{KL}_{traj}(\theta || \theta_{old})
\]

其中 trajectory KL 使用 mean-only 高斯近似：
\[
\mathrm{KL}\approx \mathbb{E}_t\left[\frac{\|\mu_{new}-\mu_{old}\|^2}{2\sigma^2}\right]
\]

---

## 5. 可传入参数（CLI）

所有参数在 `src/cli.py` 注册，优先级：CLI > config。

### 5.1 路径与恢复
- `--config`：配置文件路径（默认 `configs/default.yaml`）
- `--base_model_path`：SD3.5 模型目录
- `--train_prompts_path`：训练 prompts（JSONL/CSV）
- `--eval_prompts_path`：固定评测 subset
- `--output_dir`：输出目录
- `--resume_from`：checkpoint 目录（如 `.../checkpoints/step_000100`）

### 5.2 reward 服务
- `--vlm_endpoint`：本地 VLM 服务 base url（OpenAI 兼容）
- `--vlm_model`：VLM served model name
- `--clip_endpoint`：CLIP 服务 base url
- `--reward_timeout_sec / --reward_max_retry / --reward_retry_backoff_sec`
- `--reward_max_concurrency`
- `--enable_reward_cache`

### 5.3 rollout
- `--group_size`
- `--num_inference_steps`
- `--guidance_scale`
- `--height / --width`
- `--scheduler_name`
- `--save_trajectory_latents`

### 5.4 训练
- `--num_epochs`
- `--train_batch_size`
- `--micro_batch_size`
- `--grad_accum_steps`
- `--learning_rate / --weight_decay / --max_grad_norm`
- `--clip_eps`
- `--beta_kl`
- `--old_policy_update_interval`
- `--log_surrogate_sigma`

### 5.5 reward 权重
- `--reward_w_slot / --reward_w_clip / --reward_w_style / --reward_w_artifact`

### 5.6 eval/save
- `--eval_every_steps`
- `--save_every_steps`
- `--max_checkpoints_to_keep`
- `--eval_num_seeds`
- `--eval_seed_list`

### 5.7 显存与并行
- `--mixed_precision`：no/fp16/bf16
- `--gradient_checkpointing`
- `--enable_xformers`
- `--offload_old_policy`
- `--ddp`

---

## 6. 使用方法

### 6.1 训练

```bash
python3 scripts/train.py \
  --base_model_path "<SD3.5模型目录>" \
  --train_prompts_path "<train.csv>" \
  --eval_prompts_path "<eval.csv>" \
  --output_dir "./outputs/run_001" \
  --vlm_endpoint "http://127.0.0.1:9000" \
  --vlm_model "served-model" \
  --clip_endpoint "http://127.0.0.1:18080"
```

### 6.2 评测

```bash
python3 scripts/evaluate.py \
  --base_model_path "<SD3.5模型目录>" \
  --eval_prompts_path "<eval.csv>" \
  --output_dir "./outputs/run_001" \
  --checkpoint_path "./outputs/run_001/checkpoints/step_000100"
```

### 6.3 导出 best

```bash
python3 scripts/export_best.py --output_dir "./outputs/run_001"
```

### 6.4 推理（单次 / 常驻）

单次推理：

```bash
python3 scripts/infer_sd35_adapter.py \
  --base_model_path "<SD3.5模型目录>" \
  --adapter_path "<adapter_dir_or_lora_state.pt>" \
  --adapter_type auto \
  --prompt "..." \
  --out "./outputs/infer.png"
```

常驻 daemon：

```bash
python3 scripts/sd35_adapter_daemon_server.py \
  --base_model_path "<SD3.5模型目录>" \
  --host 127.0.0.1 --port 6320 \
  --log_dir "./outputs/daemon_logs" \
  --progress_every 5
```

---

## 7. 与任务书的符合性检查（摘要）

### 已实现（关键条目）
- old-policy rollout + 固定轨迹训练（不做 online regenerate）
- reward：timeout/retry/并发（跨样本）/缓存/失败返回 None/无 fallback
- 组内 advantage 标准化 + valid<2 跳过更新
- micro-batch（组内分批）+ grad accumulation
- history/manifest/eval 结果落盘（JSONL/JSON）
- checkpoint 保存/恢复（LoRA/optimizer/rng/old policy/train state）
- best 选取（按 mean_total_reward）与导出
- OOM 不吞异常（直接中断）

### 部分实现 / 偏差项（需要你确认优先级再加强）
- **多卡数据并行的数据切分**：已实现 **strict sharding**（每个 rank 消费互斥的 prompt shard，按 `data_cursor + rank*train_batch_size` 切片；不足一个 global batch 时 drop_last，避免 rank-skew/死锁）。如需“保留尾部样本/不 drop_last”，可再引入 padding 或更完整的 sampler 状态保存。
- **rollout 复现信息**：manifest 已记录 `seed`、`timestep_seq`、`latent_shape`、`trajectory_path`，但未显式记录“初始噪声 tensor/完整 scheduler config”（目前依赖 seed + diffusers 的生成过程）。
- **surrogate 定义的精确性**：当前 surrogate logprob 是基于 latents 增量的高斯 MSE 近似；若你需要完全对齐 diffusers 的 scheduler/ODE/离散更新分布，需要进一步把 sampler loop 显式化并记录更细的中间量。
- **eval 触发条件**：当前 eval 在保存 checkpoint 时按 `eval_every_steps` 触发；任务书要求“epoch 结束/训练结束前最后一次”也触发，建议后续补齐。
- **checkpoint 中 dataloader/sampler 状态**：当前保存了 `data_cursor`，但没有保存 DistributedSampler 的完整状态（严格断点续算可进一步增强）。

