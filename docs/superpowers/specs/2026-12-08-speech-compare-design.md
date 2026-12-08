# 语音识别对比 Demo 设计

- 日期：2026-12-08
- 状态：待评审
- 目录：`D:\work\back-end\nandou\speech-recognition`

## 1. 背景与目标

选型语音识别服务时，需要同一段音频在「本地部署模型」和「多家第三方云 API」上的表现差异。目前缺少一个能一次跑多家、并把结果放在一起对比的工具。

本 demo 的目标：

1. 一段音频，一次提交，同时跑通 **本地 Whisper** 与 **四家云 API**（阿里云百炼、讯飞、腾讯云、OpenAI 兼容接口）。
2. 在同一个页面上并排展示识别结果，并给出可解释的对比指标：字/词错误率、文本差异高亮、耗时与实时率、分段/时间戳对齐。
3. 没有 API Key 时也能完整跑通全链路（内置本地模型 + mock 提供方），拿到 Key 后只改配置、不改代码。
4. 单条命令启动，直接浏览器演示。

## 2. 范围

### 2.1 本期包含

- Web 单页：浏览器录音、文件上传、URL 拉流三种输入。
- 五个识别提供方：`local_whisper`、`dashscope`、`xfyun`、`tencent`、`openai_like`，外加 `mock`。
- 短音频（秒级到几分钟）与长音频（分钟级到小时级，按各提供方上限自动切段）。
- 六项对比：CER/WER、字符级 diff、耗时/RTF、分段与时间戳对齐、归一化打分、JSON/CSV 导出。
- 提供方并行执行、单家失败隔离、缺 Key 优雅降级。
- 单元测试 + 提供方请求构造的离线测试。

### 2.2 本期不包含

- 实时流式识别（边说边出字）。本期不定义流式接口、不留空实现；后续演进时在 `Provider` 上新增 `stream()` 即可，现有同步契约不变。
- 说话人分离、情绪识别、热词/自学习、翻译。
- 多用户、鉴权、任务持久化（重启丢任务，落盘报告保留）。
- 生产级任务队列（Celery/Redis）与横向扩容。

## 3. 术语

| 术语 | 含义 |
|---|---|
| Provider | 一个识别提供方（本地模型或云 API），实现统一适配器契约 |
| 基准（baseline） | 计算 CER/WER 时作为"参考答案"的那一家，默认本地 Whisper，可切换 |
| 段（Segment） | 一段带起止时间的文本；本地模型来自 VAD/解码分段，云端来自接口返回 |
| 切段（chunk） | 长音频按提供方时长上限切成的小块，识别后拼接 |
| RTF | 实时率 = 识别耗时 ÷ 音频时长，越小越快 |
| CER / WER | 字错误率 / 词错误率 = (替换 + 删除 + 插入) ÷ 参考答案长度 |

## 4. 总体架构

```
┌──────────────────────────────────────────────┐
│ 浏览器单页（原生 JS，无构建链）                 │
│ 录音 / 上传 / URL → 勾选引擎 → 并排结果 + 高亮  │
└───────────────┬──────────────────────────────┘
                │ POST /api/jobs      GET /api/jobs/{id}（轮询）
┌───────────────▼──────────────────────────────┐
│ Flask（web/app.py）                           │
│  ├─ core/audio.py    解码 → 16k 单声道 → 切段  │
│  ├─ core/jobs.py     线程池并发 + 任务表       │
│  ├─ core/metrics.py  归一化 → CER/WER → diff   │
│  └─ core/registry.py 提供方注册与能力声明       │
└───────────────┬──────────────────────────────┘
                │ 统一契约 Provider.transcribe()
   ┌────────────┴─────────────┬──────────────┬──────────────┐
   ▼                          ▼              ▼              ▼
local_whisper            dashscope        xfyun         tencent / openai_like
(faster-whisper, CPU)   (OpenAI 兼容)   (lfasr 分片)    (TC3 签名 / multipart)
```

设计原则：

- **适配器薄、核心厚**：厂商差异只允许出现在 `providers/` 下，`core/` 不知道任何厂商细节。
- **契约稳定**：所有提供方都返回同一个 `ProviderResult`，Web 层与指标层从不接触厂商原始报文。
- **失败隔离**：任何一家失败都只影响自己那一列，报告仍然生成。

## 5. 数据模型

`core/models.py`（pydantic v2）：

```python
Status = Literal["ok", "failed", "skipped"]

class Segment(BaseModel):
    start: float          # 秒
    end: float
    text: str

class Transcript(BaseModel):
    text: str                        # 全文
    segments: list[Segment] = []     # 可能为空（有的接口只给全文）
    language: str | None = None

class ProviderResult(BaseModel):
    provider: str                    # 稳定 id，如 "dashscope"
    status: Status
    transcript: Transcript | None = None
    latency_ms: int = 0              # 端到端耗时（含切段合并）
    audio_seconds: float = 0.0
    rtf: float = 0.0                 # latency_ms/1000 / audio_seconds
    chunks: int = 1                  # 实际切段数
    error: str | None = None         # failed/skipped 的简短原因
    raw: dict | None = None          # 厂商原始响应摘要（仅排错，不进 CSV）

class DiffOp(BaseModel):
    op: Literal["equal", "replace", "delete", "insert"]
    ref: str        # 基准片段（insert 时为空）
    hyp: str        # 对比方片段（delete 时为空）

class PairComparison(BaseModel):
    baseline: str
    other: str
    cer: float | None         # 参考文本为空时为 None（页面显示 "—"）
    wer: float | None
    hits: int                 # 相等字符数
    substitutions: int
    deletions: int            # 基准有、对比方无（漏识）
    insertions: int           # 对比方多出（多识）
    ref_len: int
    diff: list[DiffOp] = []

class AlignmentRow(BaseModel):
    start: float
    end: float
    baseline_text: str
    others: dict[str, str] = {}   # provider -> 该时间段文本

class ComparisonReport(BaseModel):
    job_id: str
    audio: AudioInfo
    baseline: str
    results: list[ProviderResult]
    comparisons: list[PairComparison]
    alignment: list[AlignmentRow]
```

`AudioInfo`：`filename`、`source`（`upload|record|url`）、`duration_seconds`、`sample_rate`、`channels`、`format`、`sha256`（同文件复用解码结果）。

## 6. 音频处理

`core/audio.py`

1. **输入落盘**：上传/录音存到 `data/uploads/<job_id>/input.<ext>`；URL 先下载（`httpx` 流式，上限 200 MB，超时 60 s，跟随最多 3 次重定向）。
2. **解码**：用 PyAV（`av` 包，随 faster-whisper 依赖已装）打开，无需系统 ffmpeg 可执行文件。失败时给出明确错误："无法解码音频，请确认格式（支持 wav/mp3/m4a/flac/ogg/webm）"。
3. **统一格式**：重采样到 16 kHz、单声道、s16le，写 `data/uploads/<job_id>/audio16k.wav`，同时保留原始文件用于回放。
4. **探测时长**：取解码帧数 / 采样率。
5. **切段**：见 7.3。切出的段写 `seg_000.wav`、`seg_001.wav`…
6. **缓存**：以 `sha256` 为键缓存解码结果，同一文件重复提交不再解码。

空音频 / 全静音：时长 < 0.2 s 直接 400；全静音仍然送识别，让各家给出空字符串，指标按 0 长度参考处理。

## 7. Provider 适配器

### 7.1 统一契约

`providers/base.py`

```python
class Capabilities(BaseModel):
    max_seconds: float | None = None   # 单次请求音频上限，None 表示不限
    supports_url: bool = False         # 是否接受公网 URL 直传
    needs_key: bool = True
    languages: list[str] | None = None # None 表示不限制

class Provider(ABC):
    id: str            # "dashscope"
    label: str         # "阿里云百炼"
    capabilities: Capabilities

    def available(self) -> tuple[bool, str | None]:
        """(是否可用, 不可用原因)。缺 Key 返回 (False, "未配置 DASHSCOPE_API_KEY")。"""

    async def transcribe(self, audio: Path, *, language: str | None, timeout: float) -> Transcript
    # 切段由 core 负责：core 逐段调用 transcribe，再合并为完整 Transcript
```

约束：

- `transcribe` 只接受**单段、已规整的 16k 单声道 wav**，不自己切段、不自己下载 URL。
- 需要"公网 URL"的厂商（腾讯云录音文件识别、DashScope paraformer 文件转写），由 `core/audio.py` 提供可选的本地 HTTP 静态文件服务（`/media/<job>/seg_X.wav`），仅监听 `127.0.0.1`；若配置了 `SPEECH_PUBLIC_BASE_URL` 则使用该地址。演示时若两者都不可达，该提供方标记 `skipped` 并给出明确原因（"该接口要求公网可访问的音频 URL"）。
- 每家一个异常类型 `ProviderError(message, retryable: bool)`，`core` 统一翻译成 `failed`。

### 7.2 各适配器接入方式

> 端点与参数以官方文档为准；实现时把每条请求固化进 `tests/fixtures/` 的录制报文，参数变更测试会立刻失败。

| id | 接入方式 | 音频传入 | 备注 |
|---|---|---|---|
| `local_whisper` | faster-whisper，本地 CPU | 文件路径 | 模型默认 `small`，`int8`，懒加载单例；返回分段与语言 |
| `dashscope` | OpenAI 兼容端点 `POST {base}/compatible-mode/v1/chat/completions`，模型 `qwen3-asr-flash`（[Qwen-ASR HTTP API](https://platform.qianwenai.com/docs/api-reference/speech-recognition/qwen-asr/api-reference)） | base64 `input_audio` | 单次时长有限，超限切段；另有 paraformer 文件转写 REST（异步 task + `file_urls`，需公网 URL）作为长音频可选实现 |
| `xfyun` | 语音转写（lfasr）：分片上传 → 合并 → 轮询结果，HMAC-SHA1 `signa` 鉴权（[讯飞语音转写 API](https://www.xfyun.cn/doc/asr/lfasr/API.html)） | 分片 multipart | 多步接口，封装在适配器内部，对外仍是一次 `transcribe` |
| `tencent` | 录音文件识别 `CreateRecTask` + `DescribeTaskStatus` 轮询，TC3-HMAC-SHA256 签名（[腾讯云录音文件识别](https://cloud.tencent.com/document/product/1093/37823)） | 公网 URL 或 base64（按接口版本） | 结果需轮询，适配器内轮询到完成或超时 |
| `openai_like` | `POST {base_url}/audio/transcriptions`，multipart，`response_format=verbose_json`（[OpenAI Create transcription](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create)） | multipart 文件 | 兼容任何同协议网关；`base_url`、`model` 可配 |
| `mock` | 不联网 | — | 固定返回带时间戳的中文假文本，用于无 Key 演示与前端联调 |

### 7.3 能力声明与切段

`core/audio.py::plan_chunks(duration, capability)`

- `max_seconds is None` → 整段不切（本地 Whisper 走这条路）。
- 超过上限 → 目标段长 = `min(max_seconds, 配置上限)`，切点优先落在能量低谷（200 ms 窗口的 RMS 最小值），找不到合适静音就定长切。
- 段间重叠 0 s，避免重复文本；拼接时 `start` 偏移累加，保持全局时间轴。
- 每段单独调用 `transcribe`，任一段失败 → 整家 `failed`（保留已完成段文本作为 `raw.partial` 便于排查）。
- 合并：`text` 直接按段拼接（段末补空格），`segments` 平铺，`latency_ms` 为总耗时，`chunks` 记录段数。

## 8. 对比指标

`core/metrics.py`，纯函数，无 I/O。

### 8.1 归一化（`normalize(text, lang)`）

按顺序执行：NFKC（全半角统一）→ 去所有空白 → 小写（英文）→ 标点替换为统一分隔或删除（可配 `strip_punct`，默认 `True`）→ 中文数字与阿拉伯数字统一（`五` ↔ `5`，可配，默认开启）→ 繁转简（仅当 `opencc` 可用，否则跳过并记日志）。

归一化只用于**算分与 diff**；页面展示保留原始文本，并标注"已按归一化规则计分"。

### 8.2 CER / WER

- 中文（或 `language` 以 `zh` 开头）：按字符算 `cer` = (S+D+I)/len(ref_chars)。
- 英文：按空白切词算 `wer`；`cer` 同时给出（按字符）。
- 同时输出两者，UI 默认展示主指标，鼠标悬停显示另一个。
- 参考长度 0 的处理：ref 为空、hyp 非空 → `cer=None`（显示 "—" 而非 100%）；两者都空 → 0.0。

Levenshtein 用一维数组 DP 实现（O(n·m) 时间、O(min) 空间），中文长度 1 万以内性能足够；为避免超长文本卡顿，超过 20000 字符时按段分别算再按长度加权平均。

### 8.3 字符级 diff

`difflib.SequenceMatcher(None, ref, hyp)` 的 `get_opcodes()` → `DiffOp` 列表。UI 约定：`equal` 灰、`replace` 橙、`delete`（基准有、对方漏）红、`insert`（对方多）蓝。

### 8.4 分段与时间戳对齐

以基准的 `segments` 为行：

1. 对每个基准段，取对比方所有与该段**时间重叠 > 0.3 s** 的段；
2. 重叠不足时退化为"按字符比例位置窗口"匹配；
3. 命中的对比方文本按时间排序拼接，作为该行该列内容；
4. 行内再算一次 CER，用于"哪一家断句/对齐更接近"的快速判断。

基准段为空（本地模型没给 segments）时，整表退化为单行全文对齐。

### 8.5 汇总报告

- `results` 按注册顺序排列；`skipped` 与 `failed` 保留在列表里，UI 灰显并展示原因。
- `comparisons` 只对 `status == "ok"` 且非基准的提供方生成。
- 导出 CSV 列：`provider,status,text,cer,wer,latency_ms,rtf,chunks,error`；JSON 导出完整 `ComparisonReport`。
- 报告落盘 `data/jobs/<job_id>/report.json`。

## 9. Web API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 单页 UI |
| `GET` | `/api/providers` | 列表：`id,label,available,reason,capabilities` |
| `POST` | `/api/jobs` | `multipart/form-data`：`audio`（文件）或 `url`（文本），`providers`（逗号分隔或重复字段），`language`，`baseline`，`strip_punct` |
| `GET` | `/api/jobs/{job_id}` | `{status: queued|running|done|failed, progress: 0..1, per_provider: {...}, report: ...}` |
| `GET` | `/api/jobs/{job_id}/export?format=json\|csv` | 下载报告 |
| `GET` | `/media/{job_id}/{name}` | 切段音频，供需要 URL 的厂商拉取；仅本机可访问 |

- 创建任务立即返回 `202 {job_id}`；识别在线程池里跑（`max_workers=6`，等于提供方数量上限）。超时分两层：单段请求 `SPEECH_PROVIDER_TIMEOUT`（默认 60 s，长音频上传/轮询型接口单独配置），单家总耗时上限 `60 + 30 × 段数` 秒，超即 `failed`。
- 轮询间隔前端 500 ms；`progress` = 已完成家数 / 总数。
- 请求体上限 200 MB。允许的扩展名：`wav mp3 m4a aac flac ogg opus webm amr`。

## 10. 前端

单页 `web/static/index.html` + `app.js` + `style.css`，无框架、无构建。

布局（自上而下）：

1. **输入区**：拖拽上传 / 文件选择 / 「开始录音」（`MediaRecorder` → webm/opus） / URL 输入框；音频时长与波形条（`AudioContext` 解码后画简易 RMS 波形即可）。
2. **引擎区**：六个可勾选项（含 mock），不可用的灰显并显示原因；语言选择（自动/中文/英文）；基准选择；归一化开关（去标点、数字统一，默认开）。
3. **进度区**：每家一个进度点（排队/识别中/完成/失败）。
4. **结果区**：每家一列，列头显示 `名称 · 耗时 · RTF · CER`；正文展示原始文本；失败列显示错误原因。
5. **对比区**：基准 vs 各家的 diff 高亮；下方"分段对齐"表格（时间 | 基准 | 各家 | 行内 CER）。
6. **导出**：JSON / CSV 两个按钮。

细节：录音结束自动填入并可直接提交；结果区支持"只看差异"开关；长文本虚拟滚动不做（行数按段计，通常 < 200 行）。

## 11. 配置

`core/config.py`（pydantic-settings，读 `.env`）：

```dotenv
SPEECH_PROVIDERS=local_whisper,dashscope,xfyun,tencent,openai_like,mock
SPEECH_BASELINE=local_whisper
SPEECH_LANGUAGE=zh
SPEECH_PROVIDER_TIMEOUT=60       # 单段请求超时（秒）
SPEECH_PUBLIC_BASE_URL=          # 留空则用 http://127.0.0.1:<port>/media

WHISPER_MODEL=small              # tiny/base/small/medium/large-v3 或本地目录
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
WHISPER_MODEL_DIR=models

DASHSCOPE_API_KEY=
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com
DASHSCOPE_ASR_MODEL=qwen3-asr-flash

XFYUN_APP_ID=
XFYUN_API_KEY=
XFYUN_API_SECRET=

TENCENT_SECRET_ID=
TENCENT_SECRET_KEY=
TENCENT_REGION=ap-shanghai
TENCENT_ENGINE=16k_zh

OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_ASR_MODEL=whisper-1
```

规则：`available()` 只看必需字段是否非空，**不在启动时校验、不因缺 Key 崩溃**；`.env` 已在 `.gitignore`，另提供 `.env.example`。

## 12. 错误处理

| 场景 | 行为 |
|---|---|
| 缺 Key | 该提供方 `skipped`，原因写入 `error`，UI 灰显 |
| HTTP 401/403 | `failed`，提示"鉴权失败，检查 Key 与权限"，不重试 |
| HTTP 429 / 5xx / 连接超时 | 退避重试 1 次（0.5 s→1 s），仍失败则 `failed` |
| 接口返回业务错误码 | 透传厂商 code + message（截断 200 字） |
| 分段中某段失败 | 整家 `failed`，`raw.partial` 保留已完成段 |
| 本地模型加载失败 | `failed`，提示"检查 WHISPER_MODEL 或先手动下载模型" |
| 音频无法解码 / 空音频 / 超 200 MB | 创建任务即 400，返回具体原因 |
| 任务积压（同时排队 > 50 个） | 503，提示稍后重试 |

所有异常在 `web/app.py` 统一包装成 `{"error": {"code": "...", "message": "..."}}`，不把堆栈暴露给前端；堆栈只进日志。

## 13. 测试

`tests/`，`pytest`，`pythonpath=["src"]`（沿用隔壁 `live-translate` 的约定）。

| 文件 | 覆盖 |
|---|---|
| `test_metrics.py` | 归一化各规则；CER/WER 手算对照（含全对、全错、空参考、插入型）；diff opcode 顺序；长文本加权 |
| `test_audio.py` | 合成正弦波 wav 解码/重采样；定长与静音切段；时长探测；`plan_chunks` 边界（刚好等于上限、0 秒、无上限） |
| `test_align.py` | 时间重叠匹配、比例窗口退化、空 segments 退化单行 |
| `test_providers_request.py` | 用 `httpx.MockTransport` 断言四家的 URL、鉴权头/签名、multipart 字段、响应解析；错误码映射；重试次数 |
| `test_api.py` | Flask `test_client`：创建任务 → 轮询到完成（用 mock 提供方）；缺 Key → skipped；坏文件 → 400；导出 CSV 列名 |
| `test_whisper_smoke.py` | 标 `@pytest.mark.slow`：1 秒静音 + 0.5 秒正弦，断言返回结构完整；默认不跑，`pytest -m slow` 手动执行 |

CI 不联网：所有云接口测试都用 `MockTransport`，不发真实请求。

## 14. 目录结构

```
speech-recognition/
├─ pyproject.toml
├─ .env.example
├─ .gitignore
├─ README.md
├─ docs/superpowers/specs/2026-12-08-speech-compare-design.md
├─ models/                     # faster-whisper 模型（git 忽略）
├─ data/                       # uploads/ jobs/（git 忽略）
├─ src/speech_compare/
│  ├─ __init__.py
│  ├─ __main__.py              # python -m speech_compare
│  ├─ core/{__init__,config,models,audio,metrics,jobs,registry,errors}.py
│  ├─ providers/{__init__,base,local_whisper,dashscope,xfyun,tencent,openai_like,mock}.py
│  └─ web/{__init__,app}.py + static/{index.html,app.js,style.css}
└─ tests/{conftest,test_metrics,test_audio,test_align,test_providers_request,test_api,test_whisper_smoke}.py
```

## 15. 依赖

运行：`flask>=3.0`、`httpx>=0.27`、`pydantic>=2.6`、`pydantic-settings>=2.2`、`faster-whisper>=1.0`、`av>=12`、`numpy>=1.26`、`python-dotenv`。
开发：`pytest>=8`、`pytest-asyncio`。
（均已安装在当前 Python 3.14 环境，无需联网初始化。）

## 16. 验收标准

1. `python -m speech_compare` 启动后，浏览器打开首页即可录音/上传并得到本地 Whisper + mock 的对比结果（无需任何 Key）。
2. 配好某家 Key 后重启，该家自动出现在可选列表并返回真实识别结果。
3. 30 秒中文音频：五家（可用者）全部出结果，页面显示 CER/WER、diff 高亮、耗时与 RTF、分段对齐表。
4. 10 分钟音频：超过单次上限的提供方自动切段并成功合并，`chunks` 与耗时正确。
5. 故意填错一家 Key：该家 `failed` 且原因清晰，其余四家结果不受影响。
6. `pytest` 全绿（不含 `slow`），联网接口零真实调用。
7. JSON/CSV 导出可打开，列与设计一致。

## 17. 风险与应对

| 风险 | 应对 |
|---|---|
| 厂商接口/参数与文档不一致或改版 | 适配器隔离 + 录制报文夹具；先跑通 mock，再逐家联调 |
| 部分接口要求公网 URL，本地 demo 拿不到 | 本机 `127.0.0.1` 媒体服务 + `SPEECH_PUBLIC_BASE_URL` 覆盖；不可达时 `skipped` 并说明 |
| Python 3.14 上个别云 SDK 无轮子 | 全部用 `httpx` 手工构造请求，不依赖厂商 SDK（签名逻辑自己实现，单测覆盖） |
| 长音频切段后文本边界重复/丢失 | 无重叠切分 + 段末标点补空格；对齐表可直接看出边界问题 |
| 本地模型 CPU 慢（medium 以上） | 默认 `small`；UI 显示 RTF，文档给出提速选项（`int8`、`num_workers`） |
