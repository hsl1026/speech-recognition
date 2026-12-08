# 语音识别对比 Demo

一段音频，一次提交，同时跑 **本地 Whisper** 和 **四家云 API**，把结果并排放在一起比。

- 本地模型：faster-whisper（CPU 可跑，无需显卡）
- 云 API：阿里云百炼（千问 ASR）、讯飞语音转写、腾讯云录音文件识别、任意 OpenAI 兼容接口
- 不配任何 Key 也能完整跑通：内置 `mock` 提供方 + 本地模型
- 对比维度：CER/WER、字符级 diff、耗时与 RTF、分段与时间戳对齐、归一化打分、JSON/CSV 导出

## 快速开始

```bash
cd D:\work\back-end\nandou\speech-recognition

# 1. 安装（Python 3.11+）；装不上就直接用 run.py，效果一样
pip install -e .

# 2. 配置（可选，不配也能用本地模型和 mock）
copy .env.example .env

# 3. 启动
python -m speech_compare
# 或者不安装：python run.py
# 打开 http://127.0.0.1:8100
```

启动后：拖入音频或点「开始录音」→ 勾选引擎 → 开始识别。

首次使用本地模型会从 HuggingFace 下载（`small` 约 244MB），之后再启动直接加载本地缓存。

## 配置

全部配置在 `.env`，改完重启生效。缺哪家的 Key，那家就会在页面上灰显并注明原因，不影响其它引擎。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SPEECH_PROVIDERS` | 全部 6 个 | 启用哪些提供方，逗号分隔 |
| `SPEECH_BASELINE` | `local_whisper` | 计分基准，页面上也能切换 |
| `SPEECH_LANGUAGE` | `zh` | 默认语言 |
| `SPEECH_PROVIDER_TIMEOUT` | `60` | 单段请求超时（秒） |
| `SPEECH_HOST` / `SPEECH_PORT` | `127.0.0.1` / `8100` | 监听地址与端口 |
| `SPEECH_MAX_UPLOAD_MB` | `200` | 上传体积上限 |
| `WHISPER_MODEL` | `small` | `tiny`/`base`/`small`/`medium`/`large-v3`，或本地目录绝对路径 |
| `WHISPER_MODEL_DIR` | `models` | 模型缓存目录 |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `cpu` / `int8` | 有 GPU 可改 `cuda` / `float16` |
| `DASHSCOPE_API_KEY` | 空 | 阿里云百炼 Key |
| `XFYUN_APP_ID` / `XFYUN_API_KEY` / `XFYUN_API_SECRET` | 空 | 讯飞语音转写三件套 |
| `TENCENT_SECRET_ID` / `TENCENT_SECRET_KEY` | 空 | 腾讯云访问密钥 |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_ASR_MODEL` | 空 / 官方 / `whisper-1` | 任何兼容 `/audio/transcriptions` 的服务 |

## 各家是怎么接的

| 提供方 | 接口 | 单次时长上限 | 结果形态 |
|---|---|---|---|
| `local_whisper` | faster-whisper 本地推理 | 不限（整段） | 全文 + 分段 + 语言 |
| `dashscope` | 千问 ASR，OpenAI 兼容 `chat/completions`，音频 base64 | 300s | 全文 |
| `xfyun` | 语音转写 lfasr：prepare→upload→merge→轮询 | 5 小时 | 全文 + 分句时间戳 |
| `tencent` | `CreateRecTask` + `DescribeTaskStatus`，TC3 签名，base64 上传 | 150s（base64 上限 5MB） | 全文 + 分句时间戳 |
| `openai_like` | `POST /audio/transcriptions`，multipart | 600s | 全文 + 分段 |
| `mock` | 不联网 | — | 固定演示文本 |

超过上限的音频会按提供方自动切段（优先在静音处切），识别后按时间轴拼接。

## 指标口径

- **CER**：字错误率 =(替换 + 删除 + 插入) ÷ 基准字数。中文逐字比较。
- **WER**：词错误率，按空白分词后比较，适合英文。两个指标都会给出。
- **归一化**：默认先做 NFKC（全半角统一）、去空白、小写、去标点、中文数字转阿拉伯数字，再计分；页面上的「计分时忽略标点」可以关掉。
- **diff 配色**：灰=相同，橙=替换，红=漏识（基准有、对方没有），蓝=多识（对方多出来）。
- **RTF**：识别耗时 ÷ 音频时长，越小越快；本地模型在 CPU 上通常在 0.1–0.5 之间。
- 基准文本为空时不给分（显示 `—`），而不是记成 100% 错误。

## 目录结构

```
src/speech_compare/
├─ core/       config / models / audio / metrics / align / registry / jobs
├─ providers/  base + 六家实现
└─ web/        Flask 路由 + 单页前端（无构建链）
tests/         87 个用例，云接口全部用 MockTransport，不发真实请求
docs/          设计文档与实现计划
```

## 测试

```bash
pytest -q            # 全量（不联网、不加载真实模型）
pytest -m slow -q    # 额外跑本地 Whisper 冒烟（需要已下载模型）
```

## 常见问题

**本地模型下载失败，报 `Permission denied ... dummy_file_src`**
在受限目录 / 受限账户下，HuggingFace 的符号链接探测会失败。设置环境变量后重试：

```bash
set HF_HUB_DISABLE_SYMLINKS=1
```

**腾讯云提示音频过大**
base64 方式单次上限 5MB，对应约 150 秒 16k 单声道。更长的音频请调小 `TENCENT` 切段上限（`providers/tencent.py` 的 `max_seconds`）或改用 COS URL 方式。

**讯飞建议 5 分钟以上音频**
短音频也能识别，只是官方建议长音频使用该接口；短音频对比用其它引擎更合适。

**页面里某家是灰的**
鼠标悬停有原因提示；通常是没配 Key。

## 已知限制

- 只做整段识别，不含实时流式。
- 任务是内存态，重启后历史任务列表清空（已落盘的 `data/jobs/<id>/report.json` 还在）。
- 无鉴权，仅适合本机演示，不要直接暴露到公网。
