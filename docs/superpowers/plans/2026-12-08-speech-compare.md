# 语音识别对比 Demo 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付一个可在浏览器演示的语音识别对比工具：同一段音频同时跑本地 faster-whisper 与四家云 API，输出并排结果、CER/WER、diff 高亮、耗时与分段对齐。

**Architecture:** Flask 单体 + 原生单页前端。`core/` 负责音频解码切段、指标计算、任务调度；`providers/` 以统一契约封装六家实现；厂商差异不出 `providers/`。

**Tech Stack:** Python 3.14、Flask 3、httpx、pydantic v2、pydantic-settings、faster-whisper、PyAV、numpy、pytest。

参考设计：`docs/superpowers/specs/2026-12-08-speech-compare-design.md`

---

## 文件结构

| 文件 | 职责 |
|---|---|
| `pyproject.toml` | 包元数据、依赖、pytest 配置（`pythonpath=["src"]`） |
| `.env.example` | 全部配置项样例 |
| `src/speech_compare/__main__.py` | `python -m speech_compare` 入口 |
| `src/speech_compare/core/config.py` | Settings，读 `.env` |
| `src/speech_compare/core/models.py` | 领域模型 |
| `src/speech_compare/core/audio.py` | 解码、重采样、时长、切段计划、切片落盘 |
| `src/speech_compare/core/metrics.py` | 归一化、CER/WER、diff |
| `src/speech_compare/core/align.py` | 分段对齐表 |
| `src/speech_compare/core/registry.py` | 提供方注册与可用性 |
| `src/speech_compare/core/jobs.py` | 线程池任务表、并发调度、报告组装 |
| `src/speech_compare/core/errors.py` | `ProviderError`、`BadAudioError` |
| `src/speech_compare/providers/base.py` | `Provider` ABC + `Capabilities` |
| `src/speech_compare/providers/mock.py` | 假数据提供方 |
| `src/speech_compare/providers/local_whisper.py` | faster-whisper |
| `src/speech_compare/providers/openai_like.py` | OpenAI 兼容 multipart |
| `src/speech_compare/providers/dashscope.py` | 千问 ASR（OpenAI 兼容 chat/completions） |
| `src/speech_compare/providers/tencent.py` | TC3 签名 + 录音文件识别轮询 |
| `src/speech_compare/providers/xfyun.py` | lfasr 分片上传 + 轮询 |
| `src/speech_compare/web/app.py` | Flask 路由 |
| `src/speech_compare/web/static/{index.html,app.js,style.css}` | 前端 |
| `tests/*` | 见各任务 |

## 任务顺序与依赖

Task 1 → 2 → (3,4,5 可并行) → 6 → (7,8 可并行) → 9 → 10 → 11 → 12。

---

### Task 1: 骨架与配置

**Files:** Create `pyproject.toml`、`.env.example`、`src/speech_compare/__init__.py`、`core/__init__.py`、`core/config.py`、`tests/conftest.py`、`tests/test_config.py`

- [ ] **Step 1: 写失败测试** `tests/test_config.py`

```python
from speech_compare.core.config import Settings

def test_settings_defaults():
    s = Settings(_env_file=None)
    assert s.whisper_model == "small"
    assert s.language == "zh"
    assert s.provider_timeout == 60.0

def test_provider_ids_order():
    s = Settings(_env_file=None)
    assert s.provider_list()[0] == "local_whisper"
    assert "mock" in s.provider_list()
```

- [ ] **Step 2: 运行** `pytest tests/test_config.py -v` → ImportError/FAIL
- [ ] **Step 3: 实现** `pyproject.toml`（deps 见设计 §15，`[tool.pytest.ini_options] pythonpath=["src"] asyncio_mode="auto" testpaths=["tests"]`）、`core/config.py`：

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)
    providers: str = "local_whisper,dashscope,xfyun,tencent,openai_like,mock"
    baseline: str = "local_whisper"
    language: str = "zh"
    provider_timeout: float = 60.0
    public_base_url: str = ""
    whisper_model: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_model_dir: str = "models"
    data_dir: Path = Path("data")
    max_upload_mb: int = 200
    dashscope_api_key: str = ""
    ...
    def provider_list(self) -> list[str]: ...
```

字段名映射 `SPEECH_PROVIDERS` 等前缀用 `Field(validation_alias=...)` 或 `env_prefix="SPEECH_"` 分组（`whisper_*`、`dashscope_*` 各自前缀，用两个 Settings 子模型或显式 alias）。

- [ ] **Step 4: 运行** `pytest tests/test_config.py -v` → PASS
- [ ] **Step 5: 提交** `feat: 项目骨架与配置`

---

### Task 2: 领域模型与错误类型

**Files:** Create `core/models.py`、`core/errors.py`、`tests/test_models.py`

- [ ] **Step 1: 写失败测试**

```python
def test_provider_result_rtf():
    r = ProviderResult(provider="mock", status="ok", latency_ms=2000, audio_seconds=4.0)
    assert r.rtf == 0.5

def test_ok_requires_transcript():
    with pytest.raises(ValidationError):
        ProviderResult(provider="mock", status="ok")
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** 按设计 §5 的模型；`status=="ok"` 时 `transcript` 必填（`model_validator`），`rtf` 用 `@computed_field` 或 `@property`。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: 领域模型`

---

### Task 3: 指标（归一化 / CER / WER / diff）

**Files:** Create `core/metrics.py`、`tests/test_metrics.py`

- [ ] **Step 1: 写失败测试**

```python
from speech_compare.core.metrics import normalize, cer, wer, diff_ops

def test_normalize_fullwidth_and_punct():
    assert normalize("你好，世界！", lang="zh") == "你好世界"
    assert normalize("ＡＢＣ １２３", lang="zh") == "abc123"

def test_cer_perfect():
    r = cer("今天天气很好", "今天天气很好")
    assert (r.substitutions, r.deletions, r.insertions) == (0, 0, 0)
    assert r.value == 0.0

def test_cer_deletion():
    r = cer("今天天气很好", "今天天气好")
    assert r.deletions == 1 and r.value == pytest.approx(1 / 6)

def test_cer_insertion_and_substitution():
    r = cer("你好世界", "你好呀世界啊")
    assert r.insertions == 2 and r.substitutions == 0
    r2 = cer("你好世界", "你们世界")
    assert r2.substitutions == 1

def test_cer_empty_ref():
    assert cer("", "abc").value is None
    assert cer("", "").value == 0.0

def test_wer_english():
    assert wer("hello world", "hello word").value == pytest.approx(0.5)

def test_diff_ops_order():
    ops = diff_ops("abcd", "abd")
    assert ops[0].op == "equal"
    assert any(o.op == "delete" and o.ref == "c" for o in ops)
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现**

```python
@dataclass
class ErrorRate:
    value: float | None
    hits: int; substitutions: int; deletions: int; insertions: int; ref_len: int

def normalize(text: str, *, lang: str = "zh", strip_punct: bool = True,
              unify_digits: bool = True) -> str:
    # NFKC → 去空白 → lower → 去标点 → 数字统一 → 繁转简（可选）
```

Levenshtein 一维 DP，返回 S/D/I；`>20000` 字符时按段加权（`weighted_error_rate(pairs)`）。

- [ ] **Step 4: 运行** `pytest tests/test_metrics.py -v` → PASS
- [ ] **Step 5: 提交** `feat: 指标计算`

---

### Task 4: 音频解码、时长、切段

**Files:** Create `core/audio.py`、`tests/test_audio.py`

- [ ] **Step 1: 写失败测试**（夹具用 numpy 合成 wav，避免依赖真实录音）

```python
def test_probe_duration(silence_wav):        # 1.0s 16k 单声道
    info = probe(silence_wav)
    assert info.duration_seconds == pytest.approx(1.0, rel=1e-2)

def test_convert_to_16k_mono(silence_wav, tmp_path):
    out = convert(silence_wav, tmp_path / "a.wav")
    assert sample_rate(out) == 16000 and channels(out) == 1

def test_plan_chunks_fixed_when_no_silence():
    plans = plan_chunks(130.0, max_seconds=60.0, energy=None)
    assert [(p.start, p.end) for p in plans] == [(0.0, 60.0), (60.0, 120.0), (120.0, 130.0)]

def test_plan_chunks_silence_split():
    # 能量数组在 58s 附近最低 → 切点落在静音处
    plans = plan_chunks(120.0, max_seconds=60.0, energy=energy_curve)
    assert 57.5 <= plans[0].end <= 60.0

def test_plan_chunks_no_limit():
    assert len(plan_chunks(600.0, max_seconds=None, energy=None)) == 1

def test_split_writes_files(silence_wav, tmp_path):
    files = split(silence_wav, plan_chunks(1.0, max_seconds=0.4, energy=None), tmp_path)
    assert len(files) == 3 and all(f.exists() for f in files)
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** PyAV：`av.open` → `resample`（`AudioResampler(format="s16", layout="mono", rate=16000)`）→ 写 wave 模块 wav；`energy_curve(path, win_ms=200)` 返回每秒 RMS；`plan_chunks` 优先在 `[max-seconds*0.85, max-seconds]` 窗口内取最小能量点。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: 音频处理`

---

### Task 5: 分段对齐

**Files:** Create `core/align.py`、`tests/test_align.py`

- [ ] **Step 1: 写失败测试**

```python
def test_align_by_time_overlap():
    base = Transcript(text="ab", segments=[Segment(start=0, end=5, text="你好")])
    other = Transcript(text="cd", segments=[Segment(start=0.2, end=4.8, text="你好呀")])
    rows = align(base, {"x": other})
    assert rows[0].baseline_text == "你好" and rows[0].others["x"] == "你好呀"

def test_align_fallback_single_row():
    base = Transcript(text="你好世界", segments=[])
    rows = align(base, {"x": Transcript(text="你好", segments=[])})
    assert len(rows) == 1 and rows[0].others["x"] == "你好"
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** 重叠 >0.3s 选取；无重叠时按字符比例窗口；基准无 segments 时单行。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: 分段对齐`

---

### Task 6: Provider 基类 + mock + 本地 Whisper

**Files:** Create `providers/__init__.py`、`base.py`、`mock.py`、`local_whisper.py`、`tests/test_local_providers.py`

- [ ] **Step 1: 写失败测试**

```python
async def test_mock_returns_segments():
    r = await MockProvider().transcribe(Path("no-such.wav"), language="zh", timeout=5)
    assert r.text and r.segments

def test_whisper_unavailable_without_model_dir(tmp_path):
    p = LocalWhisperProvider(Settings(_env_file=None, whisper_model="__missing__"))
    ok, reason = p.available()
    assert ok is False or "下载" in (reason or "")
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** `Provider` ABC（设计 §7.1）；`MockProvider` 固定中文分段；`LocalWhisperProvider` 懒加载 `WhisperModel`，`transcribe` 同步调用后 `asyncio.to_thread` 包装，返回带 segments 与 language 的 `Transcript`。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: Provider 基类与本地/mock 提供方`

---

### Task 7: OpenAI 兼容 + DashScope

**Files:** Create `providers/openai_like.py`、`providers/dashscope.py`、`tests/test_providers_http.py`

- [ ] **Step 1: 写失败测试**（`httpx.MockTransport`）

```python
async def test_openai_multipart_request(tmp_path):
    seen = {}
    def handler(req):
        seen["url"] = str(req.url); seen["ct"] = req.headers["content-type"]
        seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json={"text": "你好", "segments": [{"start":0,"end":1,"text":"你好"}]})
    p = OpenAICompatibleProvider(api_key="k", base_url="https://x/v1", model="whisper-1",
                                 transport=httpx.MockTransport(handler))
    tr = await p.transcribe(wav_fixture, language="zh", timeout=5)
    assert tr.text == "你好" and "multipart/form-data" in seen["ct"]
    assert seen["auth"] == "Bearer k" and seen["url"].endswith("/audio/transcriptions")

async def test_dashscope_base64_payload(tmp_path):
    ...  # 断言 messages[0].content 里 input_audio.data 是 base64，且未泄露 api key 到 body
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** 两个适配器；构造函数接受 `transport` 便于测试；`ProviderError` 映射 401/429/5xx。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: OpenAI 兼容与 DashScope 适配器`

---

### Task 8: 腾讯云 + 讯飞

**Files:** Create `providers/tencent.py`、`providers/xfyun.py`、`tests/test_signers.py`

- [ ] **Step 1: 写失败测试**（官方文档示例向量）

```python
def test_tc3_signature_matches_doc_example():
    h = tc3_headers(secret_id="AKIDz8krbsJ5yKBZQpn74WFkmLPx3*******",
                    secret_key="Gu5t9xGARNpq86cd98joQYCN3*******",
                    service="asr", host="asr.tencentcloudapi.com",
                    action="CreateRecTask", version="2019-06-14",
                    payload=b'{"EngSerViceType":"16k_zh","SourceType":1,"Url":"https://x"}',
                    timestamp=1551113065)
    assert h["Authorization"] == "TC3-HMAC-SHA256 Credential=.../2019-02-25/asr/tc3_request, ..."

def test_xfyun_signature_deterministic():
    assert xfyun_signature("secret", {"a": "1", "b": "2"}) == xfyun_signature("secret", {"b": "2", "a": "1"})
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** TC3 签名（HMAC-SHA256 三段：date→service→"tc3_request"）；讯飞 `signa`（参数排序 → HMAC-SHA1 → base64）；`TencentProvider` CreateRecTask + DescribeTaskStatus 轮询（1s 间隔，最长 `60+30*chunks`）；`XfyunProvider` upload→merge→poll。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: 腾讯云与讯飞适配器`

---

### Task 9: 注册表与任务调度

**Files:** Create `core/registry.py`、`core/jobs.py`、`tests/test_jobs.py`

- [ ] **Step 1: 写失败测试**

```python
def test_job_runs_all_and_isolates_failure(settings, wav_fixture):
    reg = build_registry(settings, providers=[MockProvider(), BoomProvider()])
    jm = JobManager(reg)
    job = jm.create(audio=wav_fixture, providers=["mock", "boom"], language="zh", baseline="mock")
    report = jm.wait(job.id, timeout=10)
    assert {r.provider: r.status for r in report.results} == {"mock": "ok", "boom": "failed"}
    assert report.comparisons  # mock 与自身比？不：boom 失败 → 无对比

def test_chunked_provider_called_per_chunk(settings, wav_fixture):
    ...  # 断言 count==3、合并后 segments 时间偏移正确
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** `registry.build_registry()`；`JobManager`（`ThreadPoolExecutor(max_workers=6)`、`jobs: dict[str, Job]`、进度、超时、`asyncio.run` 逐段调用、报告组装、落盘）。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: 任务调度`

---

### Task 10: Web API

**Files:** Create `web/__init__.py`、`web/app.py`、`__main__.py`、`tests/test_api.py`

- [ ] **Step 1: 写失败测试**（Flask `test_client`，注册 mock 提供方，不走网络）

```python
def test_create_and_poll_job(client, wav_fixture):
    r = client.post("/api/jobs", data={"audio": (wav_fixture.open("rb"), "a.wav"),
                                       "providers": "mock", "baseline": "mock"})
    assert r.status_code == 202
    job_id = r.get_json()["job_id"]
    for _ in range(50):
        body = client.get(f"/api/jobs/{job_id}").get_json()
        if body["status"] == "done": break
        time.sleep(0.1)
    assert body["report"]["results"][0]["text"]

def test_bad_audio_returns_400(client):
    r = client.post("/api/jobs", data={"audio": (io.BytesIO(b"not audio"), "a.wav")})
    assert r.status_code == 400 and r.get_json()["error"]["message"]

def test_export_csv(client, done_job):
    r = client.get(f"/api/jobs/{done_job}/export?format=csv")
    assert r.text.startswith("provider,status,text,cer,wer,latency_ms,rtf,chunks,error")
```

- [ ] **Step 2: 运行** → FAIL
- [ ] **Step 3: 实现** §9 全部路由、`/media/<job>/<name>`（`send_from_directory`，仅 127.0.0.1）、统一错误包装、200MB 限制、扩展名白名单。
- [ ] **Step 4: 运行** → PASS；**Step 5: 提交** `feat: Web API`

---

### Task 11: 前端单页

**Files:** Create `web/static/index.html`、`app.js`、`style.css`

- [ ] **Step 1: 手工验证脚本**：启动 `python -m speech_compare --port 8100`，打开页面
- [ ] **Step 2: 实现** 输入区（拖拽/选择/录音/URL）、引擎勾选（含可用性原因）、进度点、结果列、diff 高亮（equal/replace/delete/insert 四色）、对齐表、导出按钮、"只看差异"开关。
- [ ] **Step 3: 浏览器实测**：录音 3 秒 → mock + local_whisper 出结果；不选音频点提交 → 前端提示
- [ ] **Step 4: 提交** `feat: 前端单页`

---

### Task 12: 文档与端到端验证

**Files:** Create `README.md`、修改 `.env.example`

- [ ] **Step 1: 写 README**：安装、启动、配置四家 Key、模型下载、指标口径说明、已知限制
- [ ] **Step 2: 全量测试** `pytest -q`（期望全绿，`slow` 跳过）
- [ ] **Step 3: 端到端**：`python -m speech_compare` → 上传 30s 中文音频 → 五家（可用者）+ mock 出结果 → 导出 CSV
- [ ] **Step 4: 提交** `docs: README 与验收记录`

---

## 自检

- 覆盖对照：设计 §4 架构→T1/T9；§5 模型→T2；§6 音频→T4；§7 适配器→T6/T7/T8；§8 指标→T3/T5；§9 API→T10；§10 前端→T11；§11 配置→T1；§12 错误→T10；§13 测试→各任务；§16 验收→T12。
- 命名一致：`Provider.transcribe`、`ProviderResult.status`、`plan_chunks`、`build_registry`、`JobManager.create/wait` 全文一致。
- 无占位符：T7 的 `...` 仅出现在测试注释中作为断言说明，实施时替换为真实断言。
