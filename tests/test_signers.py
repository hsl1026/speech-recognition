import json
from urllib.parse import parse_qs

import httpx
import pytest

from speech_compare.core.config import Settings
from speech_compare.core.errors import ProviderError
from speech_compare.providers.tencent import TencentProvider, tc3_authorization
from speech_compare.providers.xfyun import XfyunProvider, next_slice_id, xfyun_signature


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


# ---------------- 签名 ----------------

def test_xfyun_signature_matches_doc_example():
    # 官方文档给出的示例向量
    signa = xfyun_signature("595f23df", "1512041814", "d9f4aa7ea6d94faca62cd88a28fd5234")
    assert signa == "IrrzsJeOFk1NGfJHW6SkHUoN9CU="


def test_xfyun_signature_changes_with_ts():
    a = xfyun_signature("app", "1000", "secret")
    b = xfyun_signature("app", "1001", "secret")
    assert a != b


def test_slice_id_sequence():
    first = next_slice_id()
    assert first == "aaaaaaaaab"
    assert next_slice_id(first) == "aaaaaaaaac"


def test_tc3_authorization_structure():
    payload = b'{"EngineModelType":"16k_zh","ChannelNum":1,"ResTextFormat":0,"SourceType":1}'
    auth, headers = tc3_authorization(
        secret_id="AKIDtest",
        secret_key="secrettest",
        action="CreateRecTask",
        payload=payload,
        timestamp=1551113065,
        region="ap-shanghai",
    )
    assert auth.startswith("TC3-HMAC-SHA256 Credential=AKIDtest/2019-02-25/asr/tc3_request")
    assert "SignedHeaders=content-type;host;x-tc-action" in auth
    signature = auth.rsplit("Signature=", 1)[1]
    assert len(signature) == 64
    assert headers["X-TC-Action"] == "CreateRecTask"
    assert headers["X-TC-Version"] == "2019-06-14"
    assert headers["X-TC-Timestamp"] == "1551113065"
    assert headers["X-TC-Region"] == "ap-shanghai"


def test_tc3_authorization_is_deterministic_and_payload_sensitive():
    kwargs = dict(
        secret_id="id", secret_key="key", action="DescribeTaskStatus",
        timestamp=1700000000, region="",
    )
    first, _ = tc3_authorization(payload=b'{"TaskId":1}', **kwargs)
    second, _ = tc3_authorization(payload=b'{"TaskId":1}', **kwargs)
    third, _ = tc3_authorization(payload=b'{"TaskId":2}', **kwargs)
    assert first == second
    assert first != third


# ---------------- 腾讯云适配器 ----------------

async def test_tencent_provider_polls_until_done(wav_fixture):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        action = request.headers["x-tc-action"]
        seen[action] = json.loads(request.content)
        if action == "CreateRecTask":
            return httpx.Response(200, json={"Response": {"Data": {"TaskId": 42}, "RequestId": "r1"}})
        return httpx.Response(
            200,
            json={
                "Response": {
                    "Data": {
                        "Status": 2,
                        "StatusStr": "success",
                        "Result": "你好世界",
                        "ResultDetail": [{"StartMs": 0, "EndMs": 1000, "Text": "你好世界"}],
                    },
                    "RequestId": "r2",
                }
            },
        )

    provider = TencentProvider(
        _settings(tencent_secret_id="id", tencent_secret_key="key"),
        transport=httpx.MockTransport(handler),
        poll_interval=0.01,
    )
    transcript = await provider.transcribe(wav_fixture, language="zh", timeout=5)

    assert transcript.text == "你好世界"
    assert transcript.segments[0].end == 1.0
    create = seen["CreateRecTask"]
    assert create["SourceType"] == 1
    assert create["ChannelNum"] == 1
    assert create["DataLen"] == wav_fixture.stat().st_size
    assert create["Data"]
    assert seen["DescribeTaskStatus"]["TaskId"] == 42


async def test_tencent_provider_surfaces_business_error(wav_fixture):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"Response": {"Error": {"Code": "AuthFailure.InvalidAuthorization", "Message": "bad"}}},
        )

    provider = TencentProvider(
        _settings(tencent_secret_id="id", tencent_secret_key="key"),
        transport=httpx.MockTransport(handler),
        poll_interval=0.01,
    )
    with pytest.raises(ProviderError) as excinfo:
        await provider.transcribe(wav_fixture, language="zh", timeout=5)
    assert "AuthFailure" in excinfo.value.message


def test_tencent_available_requires_keys():
    ok, reason = TencentProvider(_settings()).available()
    assert ok is False and "TENCENT_SECRET_ID" in (reason or "")


# ---------------- 讯飞适配器 ----------------

async def test_xfyun_provider_full_flow(wav_fixture):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/", 1)[-1]
        body = parse_qs(request.content.decode("utf-8", "ignore"))
        seen[path] = {k: v[0] for k, v in body.items()}
        if path == "upload":
            # 上传是 multipart，字段要按原始字节断言
            seen["upload_raw"] = request.content
        if path == "prepare":
            return httpx.Response(200, json={"ok": 0, "err_no": 0, "failed": None, "data": "task-1"})
        if path in ("upload", "merge"):
            return httpx.Response(200, json={"ok": 0, "err_no": 0, "failed": None, "data": None})
        if path == "getProgress":
            return httpx.Response(
                200,
                json={"ok": 0, "err_no": 0, "failed": None,
                      "data": json.dumps({"desc": "转写结果上传完成", "status": 9})},
            )
        return httpx.Response(
            200,
            json={"ok": 0, "err_no": 0, "failed": None,
                  "data": json.dumps([{"bg": "0", "ed": "1200", "onebest": "你好世界"}])},
        )

    settings = _settings(xfyun_app_id="app", xfyun_api_key="key", xfyun_api_secret="secret")
    provider = XfyunProvider(
        settings, transport=httpx.MockTransport(handler), poll_interval=0.01
    )
    transcript = await provider.transcribe(wav_fixture, language="zh", timeout=5)

    assert transcript.text == "你好世界"
    assert transcript.segments[0].end == 1.2
    assert seen["prepare"]["app_id"] == "app"
    assert seen["prepare"]["file_len"] == str(wav_fixture.stat().st_size)
    assert seen["prepare"]["slice_num"] == "1"
    assert seen["prepare"]["language"] == "cn"
    assert seen["upload_raw"].count(b'name="task_id"') == 1
    assert b"task-1" in seen["upload_raw"]
    assert b'name="slice_id"' in seen["upload_raw"]
    assert b"aaaaaaaaab" in seen["upload_raw"]
    assert seen["merge"]["task_id"] == "task-1"
    assert seen["getResult"]["signa"]


async def test_xfyun_provider_business_error(wav_fixture):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"ok": -1, "err_no": 26601, "failed": "非法应用信息", "data": None}
        )

    provider = XfyunProvider(
        _settings(xfyun_app_id="a", xfyun_api_key="k", xfyun_api_secret="s"),
        transport=httpx.MockTransport(handler),
        poll_interval=0.01,
    )
    with pytest.raises(ProviderError) as excinfo:
        await provider.transcribe(wav_fixture, language="zh", timeout=5)
    assert "26601" in excinfo.value.message


def test_xfyun_available_requires_all_credentials():
    ok, reason = XfyunProvider(_settings(xfyun_app_id="a")).available()
    assert ok is False
    assert "XFYUN_API_KEY" in (reason or "") and "XFYUN_API_SECRET" in (reason or "")
