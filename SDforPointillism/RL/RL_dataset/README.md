## RL_dataset 批量生成说明

本目录提供 CSV 批处理脚本，用于通过 **SD3.5 常驻推理 daemon** 批量生成样本图像。

---

## 1) 前置：启动常驻 daemon

在 `sd35_rl_train/` 下启动（示例端口 26413）：

```bash
python3 ../sd35_rl_train/scripts/sd35_adapter_daemon_server.py \
  --device cuda:0 \
  --host 127.0.0.1 --port 26413 \
  --log_dir "./result/run0412/logs" \
  --progress_every 5 \
  --base_model_path "<PATH_TO_SD35_DIFFUSERS_MODEL>" \
  --adapter_path "../checkpoint/base_oft_16/sd35m_std-s_exp/adapter/step_000500" \
  --adapter_type peft_dir
```

---

## 2) 通用批处理脚本（推荐）

脚本：`batch_generate_from_csv.py`

### 关键特性
- **支持任意 CSV（train/val/test）**
- **输出命名统一**：`<id_col的value>.png`（默认 `id_col=id`）
- **prompt 列自动识别**：若不传 `--prompt_col`，会按 `raw_caption -> prompt -> caption` 顺序尝试
- **区间截断**：`--start`（包含）与 `--end`（不包含），即 `[start,end)`
- **进度输出**：`--print_every`
- **manifest**：默认写到 `<out_dir>/manifest.jsonl`

### 常用参数
- **`--csv`**：输入 CSV
- **`--out_dir`**：输出图像目录
- **`--manifest`**：可选，指定 manifest JSONL 路径
- **`--id_col`**：输出命名使用的列（默认 `id`）
- **`--prompt_col`**：prompt 列（可选；为空则自动识别）
- **`--delimiter`**：CSV 分隔符（默认 `,`）
- **`--start/--end`**：截断区间（0-based，`end=-1` 表示到文件末尾）
- **`--host/--port/--timeout_sec`**：daemon 地址与超时
- **`--server_progress_every`**：让 server 每 N 步打印一次生成进度（写入 server 日志）
- **`--steps/--guidance/--height/--width/--max_sequence_length`**：生成超参
- **`--seed`**：固定 seed（可选）
- **`--seed_base`**：基于 `id` hash 推导每样本 seed（可选）
- **`--overwrite`**：覆盖已存在图片

### 示例：生成 test 集

```bash
python3 batch_generate_from_csv.py \
  --csv ./csv/synthetic_captions.test.csv \
  --out_dir ./result/test_samples/OFT \
  --host 127.0.0.1 --port 26413 \
  --start 0 --end -1 \
  --steps 40 --guidance 4.5 --height 1024 --width 1024 \
  --server_progress_every 5 \
  --print_every 1
```

---

## 3) 兼容脚本

`batch_generate_val_samples.py` 仍保留，但内部已转发到 `batch_generate_from_csv.py`。

---

## 4) 与 RL 训练的字段对齐（重要）

`sd35_rl_train` 训练/评测时会从 prompts 文件读取：
- `id`（或 `prompt_id`）：作为 `prompt_id`
- `raw_caption`（或 `prompt/caption`）：作为 prompt 文本

若你希望启用 **VLM SlotCheck + hard coding** 的 `slot` reward，请确保 CSV 中包含以下列（内容通常为 JSON list 字符串）：
- `slots.objects`
- `slots.attributes`
- `slots.counts`
- `slots.relations`
- `slots.scene_background`

这些字段会被组装成 `slot_dict` 并随 VLM 请求的 `task="SlotCheck"` 一起发送（见 `sd35_rl_train/src/reward/vlm_client.py`）。

