# LocalServer 测试数据与并发测试

本目录提供：
- **纯文本输入**示例（OpenAI 兼容 `chat/completions`）
- **图文输入**示例（图片 base64 + message parts）
- **并发压测脚本**（async httpx）

## 纯文本请求样例

- **文件**：`requests_text.jsonl`
- **说明**：每行是一条 `POST /v1/chat/completions` 的 JSON payload（可直接被脚本读取发送）。

## 图文请求样例

- **文件**：`requests_mm.template.json`
- **说明**：这是模板（不直接运行）。并发脚本会读取图片并自动填充 base64，生成可发送 payload。
- **图片**：默认使用本目录的 `arkhip-kuindzhi_winter-2_resize1024.jpg`

## 并发压测

脚本：`concurrency_test.py`

### 纯文本并发

```bash
cd SDforPointillism/Sup/LocalServer
python3 test/concurrency_test.py --base-url http://127.0.0.1:9000 --model Qwen3-VL-8B-Instruct --mode text --concurrency 16 --requests 64
```

### 图文并发

```bash
cd SDforPointillism/Sup/LocalServer
python3 test/concurrency_test.py --base-url http://127.0.0.1:9000 --model Qwen3-VL-8B-Instruct --mode mm --concurrency 8 --requests 16
```

### 混合（text + mm）

```bash
cd SDforPointillism/Sup/LocalServer
python3 test/concurrency_test.py --base-url http://127.0.0.1:9000 --model Qwen3-VL-8B-Instruct --mode both --concurrency 16 --requests 64
```

