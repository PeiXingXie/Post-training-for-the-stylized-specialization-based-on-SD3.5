
---

# SD3.5 强化学习后训练项目任务书

---

## 1. 项目目标

实现一个针对 **SD3.5** 的强化学习后训练项目，满足以下能力：

1. 对输入 prompt 生成 **G 张不同 seed 的图像样本**；
2. 对每张样本计算：
   - **VLM-based slot check reward**
   - **CLIP 全局图文相似度 reward**
   - **VLM-based style reward**
   - **VLM-based artifact penalty**
3. 基于 **old-policy rollout** 样本，对 **new policy** 进行组相对优势更新；
4. 支持：
   - **梯度累积**
   - **组内分批累积**
   - **多卡数据并行**
5. 支持固定评测 subset 的定期评测；
6. 支持训练历史、manifest、评测结果的持久化保存；
7. 支持 CLI 覆盖关键参数并提供默认值；
8. reward 模型仅通过**本地部署接口调用**，支持：
   - 阻塞等待
   - timeout
   - retry
   - 并发调用
   - 缓存
9. 支持 checkpoint 保存、恢复与**断点续算**；
10. 显存占用必须可控，中间结果及时落盘与释放；
11. **出现 OOM 直接报错并停止训练**。

---

# 2. Requirement

---

## 2.1 输入

项目输入固定为：

- `base_model_path`：SD3.5 基础模型路径
- `train_prompts_path`：训练 prompt 数据文件
- `eval_prompts_path`：固定评测 subset 文件
- `output_dir`：输出目录
- `vlm_endpoint`：本地部署 VLM judge 服务接口
- `clip_endpoint`：本地部署 CLIP 接口
- `trainable_mode`：固定为 `lora`
- `old_policy_update_interval`：old policy 刷新周期
- 训练超参数（batch、group size、lr、accumulation、eval/save 等）

---

## 2.2 输出

项目必须输出：

1. **训练后的 LoRA 权重**
2. **周期 checkpoint**
3. **best checkpoint**
4. **训练历史记录文件**
5. **定期评测结果文件**
6. **rollout 样本图像与 reward 明细**
7. **失败样本与异常日志**
8. **resume 所需状态文件**

---

## 2.3 固定 reward 定义

总 reward 固定为：

\[
R = w_{slot}R_{slot} + w_{clip}R_{clip} + w_{style}R_{style} - w_{artifact}P_{artifact}
\]

其中：

- `R_slot`：VLM-based slot check
- `R_clip`：CLIP-ViT-L-14-laion2B-s32B-b82K 图文相似度
- `R_style`：VLM-based style reward
- `P_artifact`：VLM-based artifact penalty

默认权重固定为：

- `w_slot = 0.45`
- `w_clip = 0.20`
- `w_style = 0.20`
- `w_artifact = 0.15`

所有 reward 子项必须归一化到 `[0,1]`。

---

## 2.4 固定训练范式

训练范式固定为：

1. 对一个 prompt 采样 `G` 个 seed；
2. 用 **old policy** 生成 `G` 张图；
3. 计算 reward；
4. 保存样本及 reward；
5. 基于同一 rollout 轨迹，用 **new policy / old policy** 重新计算训练所需的 **diffusion trajectory surrogate logprob**；
6. 基于 old/new ratio 与组内标准化 advantage 更新；
7. 支持将同一组样本拆成多次 forward/backward 完成累积；
8. **不实现 online new-policy regenerate**，训练样本固定来自 old-policy rollout。

---

# 3. 技术方案

---

## 3.1 训练对象

训练对象固定为：

- **SD3.5 主干上的 LoRA adapter**

冻结以下模块：

- VAE
- text encoder
- tokenizer
- 所有 reward model

不做全参数训练。

---

## 3.2 并行与训练架构

训练架构固定为：

- **单机单卡或单机多卡**
- 多卡模式固定为：**PyTorch DDP / Accelerate 数据并行**
- 每张卡处理各自的 prompt batch
- rollout、reward、训练、评测均兼容多卡
- checkpoint 保存仅主进程执行
- manifest/history/report 采用主进程或安全聚合后写入

---

## 3.3 算法方案

算法固定为：**group-relative PPO-style optimization for diffusion surrogate objective**

### 样本级数据

对每个 prompt，生成一组 `G` 个样本：

\[
\{x_i\}_{i=1}^{G}
\]

每个样本记录：

- prompt
- seed
- rollout metadata
- reward `R_i`

### 组内标准化 advantage

\[
A_i = \frac{R_i - \mu_R}{\sigma_R + \epsilon}
\]

其中：

- \(\mu_R\)：组内有效样本 reward 均值
- \(\sigma_R\)：组内有效样本 reward 标准差
- \(\epsilon = 1e-6\)

若某组有效样本数 `< 2`，该组**跳过训练更新**，仅保留日志与样本记录。

### policy ratio

训练时计算 diffusion rollout 轨迹上的 surrogate ratio：

\[
r_i = \exp(\log \tilde p_{\theta}(x_i) - \log \tilde p_{\theta_{old}}(x_i))
\]

其中：

- \(\log \tilde p\) 不是最终像素图像的精确 likelihood
- 固定定义为：**在 old-policy rollout 的相同噪声初始化、相同 scheduler、相同 timestep 序列下，对 denoising trajectory 的 step-wise surrogate logprob 聚合值**

### clipped objective

\[
L_i = - \min(r_i A_i,\ \mathrm{clip}(r_i, 1-\epsilon_c, 1+\epsilon_c)A_i)
\]

默认：

- `clip_eps = 0.2`

### KL regularization

\[
L = \frac{1}{N_{\text{valid}}}\sum_i L_i + \beta_{kl}\,\mathrm{KL}_{traj}(\theta || \theta_{old})
\]

其中：

- `N_valid` 为有效样本数
- `KL_traj` 固定定义为：**在 rollout 轨迹采样步上，new/old policy 的 step-wise surrogate 分布 KL 平均值**

默认：

- `beta_kl = 0.01`

---

## 3.4 rollout 方案

rollout 固定流程：

1. 从训练 prompt 集中取一个 batch 的 prompt；
2. 每个 prompt 生成 `G` 张图像；
3. 每张图像记录：
   - image_path
   - prompt
   - seed
   - scheduler config
   - guidance scale
   - num inference steps
   - height / width
   - latent shape
   - timestep 序列
   - 初始噪声复现信息
   - old-policy surrogate 复算所需 metadata
4. 图像生成后**立即保存到磁盘**；
5. 保存 rollout metadata 到 manifest；
6. 释放图像 tensor、latent tensor、中间缓存；
7. reward 仅基于 `image_path` 调用。

---

## 3.5 old policy 管理

old policy 固定定义为：

- 与 new policy **共享同一冻结 base model**
- old/new 的区别仅在 **LoRA 权重快照**
- old policy 默认保存在 **CPU/offload**
- 计算 old surrogate logprob 时按需加载 old LoRA
- 不允许两份完整 SD3.5 主干同时常驻 GPU

刷新规则：

- 每 `old_policy_update_interval` 个 optimizer step
- 用当前 new policy 的 LoRA 权重覆盖 old policy 快照

---

## 3.6 reward 接口方案

项目不实现 reward 模型本体，仅实现统一客户端。

### VLMJudgeClient

提供同步阻塞接口：

- `score_slot(prompt: str, image_path: str) -> Optional[float]`
- `score_style(prompt: str, image_path: str) -> Optional[float]`
- `score_artifact(prompt: str, image_path: str) -> Optional[float]`

### CLIPClient

提供同步阻塞接口：

- `score_clip_similarity(prompt: str, image_path: str) -> Optional[float]`

---

## 3.7 reward 调用约束

所有 reward 调用必须满足：

1. 阻塞等待结果；
2. 支持 timeout；
3. 支持 retry；
4. 支持并发调用；
5. 支持结果缓存；
6. 返回值统一归一化到 `[0,1]`；
7. 最终失败时返回 `None`；
8. **失败样本不使用固定 fallback 值，不参与训练损失与评测均值统计**；
9. 必须记录失败原因与失败次数。

### 默认 retry 规则

- `timeout_sec = 30`
- `max_retry = 3`
- `retry_backoff_sec = 2.0`

### 有效样本规则

对单个样本：

- 四项 reward 全部成功返回，记为 `valid_sample = true`
- 任一 reward 最终失败，记为 `valid_sample = false`

处理规则：

- **训练阶段**：无效样本从该组 advantage 与 loss 计算中移除
- **评测阶段**：无效样本从汇总均值中移除，并单独统计 `invalid_count`
- manifest 中必须保留该样本记录与失败原因

---

## 3.8 reward 并发规则

reward 调用固定支持受控并发：

- 同一批样本可并发提交 reward 请求
- 并发度由 CLI 参数控制
- 单样本四项 reward 可串行或并行实现，但必须返回统一结果
- 必须保证：
  - timeout 独立生效
  - retry 独立生效
  - cache 正确生效
  - 日志可追踪到 sample 级别

---

## 3.9 定期评测方案

必须实现固定评测 subset 的评测流程。

### 评测触发条件

满足以下任一条件即执行：

- 每 `eval_every_steps` 步
- 每个 epoch 结束
- 训练结束前最后一次

### 评测内容

对固定 eval subset 中每个 prompt：

1. 用当前 new policy 生成固定数量图像；
2. 计算四项 reward；
3. 汇总有效样本的：
   - `mean_slot`
   - `mean_clip`
   - `mean_style`
   - `mean_artifact`
   - `mean_total_reward`
4. 保存评测样本图；
5. 写入评测 JSONL 和 summary JSON；
6. 记录无效样本数与 reward 失败统计。

### best checkpoint 选取规则

以：

- `mean_total_reward`

最大者作为 best checkpoint。  
若并列，则取更早 step。

---

# 4. 项目代码结构与必须实现功能

---

## 4.1 目录结构

```text
sd35_rl_train/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── export_best.py
├── src/
│   ├── cli.py
│   ├── config.py
│   ├── distributed.py
│   ├── utils/
│   │   ├── io.py
│   │   ├── logger.py
│   │   ├── retry.py
│   │   ├── cache.py
│   │   ├── seed.py
│   │   ├── memory.py
│   │   └── stats.py
│   ├── data/
│   │   ├── prompt_dataset.py
│   │   ├── eval_dataset.py
│   │   └── manifest.py
│   ├── models/
│   │   ├── sd35_policy.py
│   │   ├── lora.py
│   │   └── old_policy.py
│   ├── rollout/
│   │   ├── generator.py
│   │   ├── sampler.py
│   │   └── storage.py
│   ├── reward/
│   │   ├── reward_client.py
│   │   ├── vlm_client.py
│   │   ├── clip_client.py
│   │   ├── normalizer.py
│   │   ├── aggregator.py
│   │   └── cache_store.py
│   ├── trainer/
│   │   ├── rl_loss.py
│   │   ├── advantage.py
│   │   ├── accumulators.py
│   │   ├── train_loop.py
│   │   └── checkpoint.py
│   ├── eval/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── report.py
│   └── history/
│       ├── recorder.py
│       └── schema.py
└── outputs/
```

---

## 4.2 关键文件功能

### `scripts/train.py`

必须实现：

- 解析 CLI 参数
- 加载配置
- 初始化分布式环境
- 初始化模型、LoRA、optimizer、scheduler、reward clients
- 支持 `resume_from`
- 启动训练主循环
- 周期保存 checkpoint
- 周期触发评测
- 训练结束时保存最终状态

---

### `scripts/evaluate.py`

必须实现：

- 加载指定 checkpoint
- 在固定评测 subset 上执行完整评测
- 输出评测样本与指标文件

---

### `scripts/export_best.py`

必须实现：

- 从评测记录中选取 best checkpoint
- 导出 best LoRA 权重
- 输出 best summary

---

### `src/cli.py`

必须实现：

- 所有关键参数 CLI 注册
- CLI 参数优先级高于配置文件
- 输出最终生效配置

---

### `src/config.py`

必须实现：

- 默认配置加载
- 配置校验
- CLI 覆盖合并
- 路径合法性检查
- resume 配置恢复与覆盖规则

---

### `src/distributed.py`

必须实现：

- 单卡/多卡初始化
- rank / world size / local rank 获取
- barrier / all_reduce / gather 封装
- 仅主进程写文件控制

---

### `src/data/prompt_dataset.py`

必须实现：

- 从 JSONL/CSV 读取训练 prompt
- prompt 格式统一校验
- 返回标准字段：
  - `prompt_id`
  - `prompt`
  - `style_tag`
  - `metadata`

---

### `src/data/eval_dataset.py`

必须实现：

- 读取固定评测 subset
- 保证顺序稳定
- 支持固定 seed 列表

---

### `src/data/manifest.py`

必须实现：

- 将 rollout 样本流式写入 manifest
- 每条记录包含：
  - prompt_id
  - prompt
  - seed
  - image_path
  - 四项 reward
  - total_reward
  - valid_sample
  - invalid_reason
  - generation metadata
  - rollout surrogate metadata

---

### `src/models/sd35_policy.py`

必须实现：

- 加载 SD3.5
- 注入 LoRA
- new/old LoRA 切换
- 提供：
  - `generate_images(...)`
  - `compute_surrogate_logprob(...)`
  - `compute_trajectory_kl(...)`

---

### `src/models/old_policy.py`

必须实现：

- old LoRA 快照管理
- 按 `old_policy_update_interval` 刷新
- CPU/offload 存储
- 加载到共享基座上进行 old policy 计算

---

### `src/rollout/generator.py`

必须实现：

- 给定 prompt 和 seeds 生成 G 张图像
- 生成后立即保存到磁盘
- 返回 image path 列表与完整 rollout metadata
- 释放显存

---

### `src/rollout/storage.py`

必须实现：

- rollout 图像目录管理
- 临时文件命名
- 清理策略
- 训练样本与评测样本分目录保存

---

### `src/reward/vlm_client.py`

必须实现：

- 本地接口调用：
  - slot
  - style
  - artifact
- timeout / retry / backoff
- 支持并发调度接入
- 返回 `Optional[float]`
- 异常日志记录

---

### `src/reward/clip_client.py`

必须实现：

- 调用本地 CLIP 接口
- timeout / retry / backoff
- 返回 `[0,1]` 或 `None`

---

### `src/reward/normalizer.py`

必须实现：

- 各 reward 子项归一化
- clip score 映射到 `[0,1]`
- VLM 原始返回解析与边界裁剪

---

### `src/reward/aggregator.py`

必须实现：

- 聚合四项 reward
- 若任一项为 `None`，返回 `valid_sample=false`
- 输出：
  - `slot`
  - `clip`
  - `style`
  - `artifact`
  - `total`
  - `valid_sample`

---

### `src/trainer/advantage.py`

必须实现：

- 组内有效样本 reward 均值、标准差、标准化
- 输出 advantage
- 处理 `std=0`
- 处理有效样本不足情况

---

### `src/trainer/rl_loss.py`

必须实现：

- 计算 surrogate ratio
- 计算 clipped policy loss
- 计算 trajectory KL loss
- 输出总 loss 及分项 loss

---

### `src/trainer/accumulators.py`

必须实现：

- 训练 batch 维度梯度累积
- 单组 G 个样本拆成微批次计算
- 支持：
  - `micro_batch_size`
  - `grad_accum_steps`
  - `group_accum_mode=True`

---

### `src/trainer/train_loop.py`

必须实现完整训练循环：

1. 取 prompt batch
2. old policy rollout 样本
3. reward 并发打分
4. 过滤无效样本
5. 计算 advantage
6. 分组计算 new/old surrogate logprob
7. 组内累积 backward
8. optimizer.step
9. 记录 history
10. checkpoint/eval
11. old policy 刷新

---

### `src/trainer/checkpoint.py`

必须实现：

- 保存：
  - LoRA 权重
  - optimizer state
  - scheduler state
  - global step
  - epoch
  - sampler/dataloader 状态
  - old policy 快照
  - config snapshot
  - random states
- 加载恢复训练
- resume 后从正确 step 继续

---

### `src/eval/evaluator.py`

必须实现：

- 固定评测 subset rollout
- reward 计算
- 无效样本过滤
- 汇总指标
- 保存图像与结果

---

### `src/eval/metrics.py`

必须实现：

- 计算有效样本上的均值、方差、分位数
- 统计 invalid_count / invalid_ratio
- 输出 summary

---

### `src/eval/report.py`

必须实现：

- 生成 JSON/CSV 报告
- 记录每次评测结果
- 标记 best checkpoint

---

### `src/history/recorder.py`

必须实现：

- 按 step 写入训练历史 JSONL
- 每步记录：
  - step
  - epoch
  - prompt_ids
  - valid_sample_count
  - invalid_sample_count
  - mean_slot
  - mean_clip
  - mean_style
  - mean_artifact
  - mean_total_reward
  - mean_advantage
  - policy_loss
  - kl_loss
  - total_loss
  - lr
  - elapsed_time
  - retry_count

---

# 5. 关键 CLI 参数与默认值

---

## 5.1 基础路径

```bash
--base_model_path            default=./models/sd35
--train_prompts_path         default=./data/train_prompts.jsonl
--eval_prompts_path          default=./data/eval_prompts.jsonl
--output_dir                 default=./outputs/run_001
--resume_from                default=""
```

---

## 5.2 reward 接口

```bash
--vlm_endpoint               default=http://127.0.0.1:9000/judge
--clip_endpoint              default=http://127.0.0.1:9001/clip
--reward_timeout_sec         default=30
--reward_max_retry           default=3
--reward_retry_backoff_sec   default=2.0
--reward_max_concurrency     default=8
--enable_reward_cache        default=true
```

---

## 5.3 rollout 参数

```bash
--group_size                 default=4
--num_inference_steps        default=20
--guidance_scale             default=4.5
--height                     default=1024
--width                      default=1024
--scheduler_name             default=flowmatch_euler
```

---

## 5.4 训练参数

```bash
--num_epochs                 default=3
--train_batch_size           default=2
--micro_batch_size           default=1
--grad_accum_steps           default=4
--group_accum_mode           default=true
--learning_rate              default=1e-4
--weight_decay               default=0.0
--max_grad_norm              default=1.0
--clip_eps                   default=0.2
--beta_kl                    default=0.01
--old_policy_update_interval default=100
```

---

## 5.5 reward 权重

```bash
--reward_w_slot              default=0.45
--reward_w_clip              default=0.20
--reward_w_style             default=0.20
--reward_w_artifact          default=0.15
```

---

## 5.6 评测与保存

```bash
--eval_every_steps           default=100
--save_every_steps           default=100
--max_checkpoints_to_keep    default=5
--eval_num_seeds             default=2
```

---

## 5.7 显存与并行

```bash
--mixed_precision            default=bf16
--gradient_checkpointing     default=true
--enable_xformers            default=true
--offload_old_policy         default=true
--ddp                        default=true
```

---

# 6. 训练主流程

---

## Step 1：初始化

- 加载 SD3.5
- 注入 LoRA
- 构建 new policy
- 创建 old LoRA 快照
- 初始化 optimizer / scheduler
- 初始化 reward clients
- 初始化分布式环境
- 初始化 history recorder
- 初始化 checkpoint manager
- 若 `resume_from` 非空，则恢复训练状态并继续

---

## Step 2：读取 prompt batch

- 从训练集取 `train_batch_size` 个 prompt
- 对每个 prompt 分配 `group_size` 个 seed

---

## Step 3：old policy rollout

- old policy 逐 prompt 生成 G 张图
- 图像保存到磁盘
- 记录完整 rollout metadata
- 立即释放图像 tensor / latent
- 写入初始 manifest

---

## Step 4：reward 并发打分

对样本并发调用：

- slot check
- clip similarity
- style reward
- artifact penalty

聚合 reward，标记有效/无效样本。

---

## Step 5：组内 advantage

- 对每个 prompt 的有效样本 reward 做标准化
- 若有效样本数不足 2，则该组跳过更新

---

## Step 6：new/old surrogate logprob 计算

- 按 `micro_batch_size` 拆分每组有效样本
- 分别计算 new policy / old policy surrogate logprob
- old policy 计算使用 no_grad
- 计算 ratio、policy loss、KL loss

---

## Step 7：梯度累积

- 每个微批次 backward
- 到达 `grad_accum_steps` 后 optimizer.step
- 梯度裁剪
- 清零梯度
- 释放中间变量

---

## Step 8：训练历史保存

每个训练 step 记录：

- reward 分项均值
- 有效/无效样本计数
- loss 分项
- lr
- time
- retry 数

持久化到 JSONL。

---

## Step 9：checkpoint 与评测

- 满足保存条件则保存 checkpoint
- 满足评测条件则执行固定评测 subset
- 若评测总分最好，则更新 best checkpoint 标记

---

## Step 10：old policy 刷新

- 每 `old_policy_update_interval` 步
- 用当前 new policy 的 LoRA 权重刷新 old policy 快照

---

# 7. 显存与中间结果管理要求

必须实现：

1. rollout 图像生成后**立即保存磁盘**；
2. reward 阶段只传 `image_path`；
3. old policy 默认 CPU/offload；
4. 每个微批次结束后删除：
   - image tensor
   - latent
   - noise prediction
   - temporary surrogate tensors
5. history、manifest、eval report 采用**流式写入**；
6. checkpoint 保存后清理非必要缓存；
7. **发生 OOM 时立即抛出异常并终止训练，不继续执行**；
8. group 内样本必须支持按 `micro_batch_size` 分批计算，以在 1024 分辨率下控制显存。

---

# 8. reward 接口行为定义

---

## 8.1 VLM slot check

输入：

- prompt
- image_path

输出：

- `[0,1]` float 或 `None`

语义：

- 判断 prompt 中关键对象、属性、数量、关系是否满足。

---

## 8.2 CLIP similarity

固定模型：

- **CLIP-ViT-L-14-laion2B-s32B-b82K**

输入：

- prompt
- image_path

输出：

- `[0,1]` float 或 `None`

---

## 8.3 VLM style reward

输入：

- prompt
- image_path

输出：

- `[0,1]` float 或 `None`

语义：

- 判断图像风格是否符合统一 style 要求。

---

## 8.4 VLM artifact penalty

输入：

- prompt
- image_path

输出：

- `[0,1]` float 或 `None`，值越大表示 artifact 越严重。

语义：

- 关注模糊、结构崩坏、畸形、重复纹理、局部错位、严重曝光等。

---

# 9. 历史记录与结果文件格式

---

## 9.1 训练历史

文件：

```text
outputs/.../history/train_history.jsonl
```

每行一条 JSON，至少包括：

```json
{
  "step": 120,
  "epoch": 1,
  "valid_sample_count": 6,
  "invalid_sample_count": 2,
  "mean_slot": 0.62,
  "mean_clip": 0.71,
  "mean_style": 0.55,
  "mean_artifact": 0.18,
  "mean_total_reward": 0.58,
  "mean_advantage": 0.00,
  "policy_loss": -0.03,
  "kl_loss": 0.01,
  "total_loss": -0.02,
  "lr": 0.0001,
  "elapsed_sec": 15.3,
  "retry_count": 2
}
```

---

## 9.2 rollout manifest

文件：

```text
outputs/.../manifests/train_rollout.jsonl
```

每条记录至少包括：

```json
{
  "prompt_id": "p001",
  "prompt": "a red car on snow in anime style",
  "seed": 12345,
  "image_path": "outputs/.../samples/train/step_120/p001_12345.png",
  "slot": 0.8,
  "clip": 0.7,
  "style": 0.9,
  "artifact": 0.1,
  "total_reward": 0.73,
  "valid_sample": true,
  "invalid_reason": "",
  "advantage": 1.02,
  "scheduler": "flowmatch_euler",
  "guidance_scale": 4.5,
  "num_inference_steps": 20
}
```

---

## 9.3 eval report

文件：

```text
outputs/.../eval/eval_step_XXXX.json
```

内容至少包括：

- 每项 reward 均值
- 总 reward 均值
- valid / invalid sample 计数
- checkpoint 路径
- 是否 best
- 样本目录

---

# 10. 断点续算要求

必须支持断点续算。

恢复时必须加载：

- LoRA 权重
- optimizer state
- scheduler state
- global step / epoch
- old policy 快照
- dataloader / sampler 状态
- random seed states
- best checkpoint 当前记录
- 历史文件继续追加写入

恢复后要求：

- step 连续
- 不重复覆盖历史记录
- 后续 checkpoint 编号连续
- eval/best 逻辑连续

---

# 11. 结论

本项目以 **SD3.5 + LoRA** 为训练主体，采用 **old-policy rollout + group-relative PPO-style diffusion surrogate optimization** 的后训练方案；reward 固定由 **VLM slot check、CLIP 全局相似度、VLM style reward、VLM artifact penalty** 四部分组成；训练过程支持 **CLI 参数覆盖、梯度累积、组内累积、多卡数据并行、reward 并发调用、checkpoint 恢复、定期评测、训练历史持久化、显存节省与中间结果及时清理**；reward 失败样本**不使用固定 fallback 值**，而是**从训练与评测统计中剔除**；交付物为**可断点续算的完整工程、周期 checkpoint、best checkpoint、评测报告、rollout manifest 与训练历史**。