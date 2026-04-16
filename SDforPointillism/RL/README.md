## SD3.5 强化学习后训练（RL Post-training）

本目录包含一个面向 **Stable Diffusion 3.5（diffusers）** 的强化学习后训练实现（LoRA），以及配套的数据生成脚本与示例 adapter。

### 目录结构

- `sd35_rl_train/`：训练 / 评测 / 推理脚本与核心实现
- `RL_dataset/`：基于常驻推理 daemon 的批量出图脚本；以及可选的 prompts 生成器 `gen.py`
- `checkpoint/`：示例 PEFT adapter 目录（可用于推理或作为训练初始值）

### 快速开始（训练）

1) 安装依赖：

```bash
cd sd35_rl_train
python3 -m pip install -r requirements.txt
```

2) 准备两个本地服务（自行实现/部署）：

- **VLM judge**：OpenAI 兼容的 `POST /v1/chat/completions`，并支持请求体字段 `task`/`task_inputs`
- **CLIP scorer**：`POST /v1/clip/score_pairs`

3) 启动训练：

```bash
cd sd35_rl_train
python3 scripts/train.py \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --train_prompts_path "../RL_dataset/csv/synthetic_captions.train.csv" \
  --eval_prompts_path "../RL_dataset/csv/synthetic_captions.val.csv" \
  --output_dir "./outputs/run_001" \
  --vlm_endpoint "http://127.0.0.1:9000" --vlm_model "<SERVED_MODEL_NAME>" \
  --clip_endpoint "http://127.0.0.1:18080"
```

更完整的端到端流程见：
- `sd35_rl_train/TRAINING_WORKFLOW.md`
- `sd35_rl_train/BUILD_AND_USAGE.md`

### 公开发布注意事项

- **不要提交密钥**：任何 API key/token 请通过环境变量或命令行参数传入。
- **不要提交训练产物**：`sd35_rl_train/outputs/` 等运行目录已在 `.gitignore` 中忽略。

