## 风格化专精后训练（基于 SD3.5）

本仓库是一个围绕 **Stable Diffusion 3.5（Diffusers）** 的“风格化专精”后训练工作台，按功能分为三块：

- **SFT**（监督微调 / adapter 训练）：`SDforPointillism/SFT/`
- **RL**（强化学习后训练 / reward 驱动）：`SDforPointillism/RL/`
- **Sup**（Supporting tools）：`SDforPointillism/Sup/`，包含 VLM/CLIP 常驻服务、数据预处理、可视化等

### 目录导览

- `SDforPointillism/SFT/OFT_for_SD/`：基于 PEFT 的 **OFT adapter** 训练/推理/合并（支持 SD1.5/SDXL/SD3.5）
- `SDforPointillism/RL/sd35_rl_train/`：SD3.5 的 **LoRA + RL post-training**（old-policy rollout + reward 聚合 + PPO-style 更新）
- `SDforPointillism/Sup/LocalServer/`：VLM（vLLM + Router）**OpenAI 兼容**服务，支持 `task/task_inputs` 注入 prompt
- `SDforPointillism/Sup/CLIP/`：OpenCLIP 图文相似度打分 HTTP 服务（支持并发/多卡）
- `SDforPointillism/Sup/Preprocess/`：CSV/图片预处理、外部文生图扩增、MLLM 提取等
- `SDforPointillism/Sup/Visualization/`：本地 HTML 可视化 + 轻量文件 API（需 `--allow-prefix` 白名单）

---

## 推荐流程（SFT → Sup 服务 → RL）

### 0) 前置：准备本地 Diffusers 权重

- 你需要自行准备 SD3.5（以及可选的 SD1.5/SDXL）**Diffusers 格式**权重目录（包含 `model_index.json`）。
- SFT 模块默认从 `SDforPointillism/SFT/OFT_for_SD/models/` 读取，也支持用环境变量覆盖（见 `SDforPointillism/SFT/OFT_for_SD/models/README.md`）。

---

### 1) SFT：训练一个 OFT/PEFT adapter（可选，但推荐作为 RL 初始化）

进入 SFT 工程并安装依赖：

```bash
cd SDforPointillism/SFT/OFT_for_SD
python3 -m pip install -r _OFT/requirements.txt
```

以 **SD3.5 Medium + OFT** 为例（命令中的数据/输出路径均可按需调整）：

```bash
accelerate launch _OFT/scripts/train_sd3_5_medium_oft_t2i.py \
  --model_dir models/stable-diffusion-3.5-medium \
  --train_csv Dataset/Exps/PointillismExpand/train_captions.csv \
  --val_csv Dataset/Exps/PointillismExpand/valid_captions.csv \
  --image_col path --text_col caption \
  --image_root . \
  --output_dir _OFT/outputs/sd35m_oft_run1 \
  --resolution 1024 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_train_steps 1000 \
  --save_steps 200 \
  --mixed_precision bf16 \
  --max_sequence_length 256
```

训练完成后，你会得到一个 adapter 目录，例如：

- `SDforPointillism/SFT/OFT_for_SD/_OFT/outputs/sd35m_oft_run1/adapter/step_000200/`

后续 RL 训练可用 `--init_adapter_path` 指向该目录作为初始化权重。

更多细节：`SDforPointillism/SFT/OFT_for_SD/README.md`、`SDforPointillism/SFT/OFT_for_SD/_OFT/README.md`

---

### 2) Sup：启动 reward 所需的两个本地服务（VLM + CLIP）

RL 训练需要两个 HTTP 端点：

- **VLM judge（OpenAI 兼容）**：`POST /v1/chat/completions`，并支持请求体字段 `task`/`task_inputs`
- **CLIP scorer**：`POST /v1/clip/score_pairs`

仓库提供了可直接使用的参考实现：

#### 2.1 启动 VLM LocalServer（vLLM + Router）

```bash
cd SDforPointillism/Sup/LocalServer
python3 -m pip install -r requirements.txt

# 需要你当前环境已安装 vllm，并具备可用 GPU/CUDA
bash scripts/start_localserver.sh \
  --model "<HF_REPO_ID_OR_LOCAL_MODEL_DIR>" \
  --served-model-name "<SERVED_MODEL_NAME>" \
  --gpus "0" \
  --backend-base-port 8001 \
  --router-port 9000
```

更多细节与 `task` 注入规则：`SDforPointillism/Sup/LocalServer/README.md`

#### 2.2 启动 CLIP 服务（OpenCLIP）

```bash
cd SDforPointillism/Sup/CLIP
python3 -m pip install -r requirements.txt

bash scripts/start_clip_server.sh \
  --gpus "0" \
  --base-port 18080 \
  --model-name "ViT-L-14" \
  --pretrained "laion2b_s32b_b82k" \
  --precision fp16
```

更多细节：`SDforPointillism/Sup/CLIP/README.md`

---

### 3) RL：开始强化学习后训练（LoRA + reward 聚合）

安装依赖：

```bash
cd SDforPointillism/RL/sd35_rl_train
python3 -m pip install -r requirements.txt
```

最小训练示例（不依赖绝对路径；可选用 SFT 的 adapter 初始化）：

```bash
python3 scripts/train.py \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --train_prompts_path "../RL_dataset/csv/synthetic_captions.train.csv" \
  --eval_prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --output_dir "./outputs/run_001" \
  --vlm_endpoint "http://127.0.0.1:9000" --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080" \
  --init_adapter_path "<OPTIONAL_PATH_TO_SFT_ADAPTER_DIR>"
```

其中 `--init_adapter_path` 可以指向：

- SFT 产物：`SDforPointillism/SFT/OFT_for_SD/_OFT/outputs/.../adapter/step_XXXXXX/`
- 或本仓库自带的示例 adapter：`SDforPointillism/RL/checkpoint/.../adapter/step_XXXXXX/`

更完整的端到端命令与排错：`SDforPointillism/RL/sd35_rl_train/TRAINING_WORKFLOW.md`

---

## Sup：数据与可视化（可选但常用）

- **预处理**：`SDforPointillism/Sup/Preprocess/README.md`
  - CSV 列加工：`Sup/Preprocess/easy_act_csv.py`
  - 批量 resize：`Sup/Preprocess/Resize/`
  - 外部文生图扩增：`Sup/Preprocess/Sample_expand/`（密钥请用 env/CLI，不要写进仓库）
- **可视化**：`SDforPointillism/Sup/Visualization/README.md`
  - 必须使用 `--allow-prefix` 白名单；不要暴露到公网

---

## 公开发布注意事项（重要）

- **不要提交密钥**：任何 app_id/secret_key/API key/token 只通过环境变量或命令行传入。
- **不要提交运行产物**：训练输出、`run/`、`logs/`、`*.pid`、缓存数据库等都应被忽略（见根目录 `.gitignore`）。
- **不要把本地绝对路径写进文档**：本仓库的示例命令统一使用相对路径或 `<PLACEHOLDER>` 占位符。

