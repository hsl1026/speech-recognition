import time

import pytest

from speech_compare.core.config import Settings
from speech_compare.web.app import create_app


MOCK_TEXT = "这是一个用于演示的模拟语音识别结果它不调用任何外部服务"


def _settings(tmp_dir, **kwargs) -> Settings:
    base = dict(
        providers="mock",
        data_dir=tmp_dir / "data",
        whisper_model_dir=str(tmp_dir / "models"),
    )
    base.update(kwargs)
    return Settings(_env_file=None, **base)


@pytest.fixture
def client(tmp_dir):
    app = create_app(_settings(tmp_dir))
    return app.test_client()


def _post_audio(client, path, **fields):
    with open(path, "rb") as handle:
        data = {"audio": (handle, "a.wav")}
        fields.setdefault("reference_text", MOCK_TEXT)
        data.update({k: str(v) for k, v in fields.items()})
        return client.post("/api/jobs", data=data, content_type="multipart/form-data")


def _poll(client, job_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}").get_json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("任务没有在预期时间内完成")


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "语音识别对比" in response.get_data(as_text=True)


def test_list_providers(client):
    body = client.get("/api/providers").get_json()
    assert body["providers"][0]["id"] == "mock"
    assert body["providers"][0]["available"] is True


def test_create_and_poll_job(client, wav_fixture):
    response = _post_audio(client, wav_fixture, providers="mock", reference_text=MOCK_TEXT)
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]

    body = _poll(client, job_id)
    assert body["status"] == "done"
    assert body["progress"] == 1.0
    report = body["report"]
    assert report["reference_text"] == MOCK_TEXT
    assert report["results"][0]["provider"] == "mock"
    assert report["results"][0]["transcript"]["text"]
    assert report["comparisons"][0]["provider"] == "mock"
    assert report["comparisons"][0]["cer"] == 0.0
    assert report["audio"]["duration_seconds"] == pytest.approx(1.0, rel=0.05)


def test_missing_reference_text_returns_400(client, wav_fixture):
    with open(wav_fixture, "rb") as handle:
        response = client.post(
            "/api/jobs",
            data={"audio": (handle, "a.wav"), "providers": "mock"},
            content_type="multipart/form-data",
        )
    assert response.status_code == 400
    assert "源文本" in response.get_json()["error"]["message"]


def test_bad_audio_returns_400(client, tmp_dir):
    bad = tmp_dir / "bad.wav"
    bad.write_bytes(b"definitely not audio")
    response = _post_audio(client, bad)
    assert response.status_code == 400
    assert response.get_json()["error"]["message"]


def test_missing_input_returns_400(client):
    response = client.post("/api/jobs", data={})
    assert response.status_code == 400
    assert "音频" in response.get_json()["error"]["message"]


def test_unsupported_extension_returns_400(client, wav_fixture):
    with open(wav_fixture, "rb") as handle:
        response = client.post(
            "/api/jobs",
            data={"audio": (handle, "a.txt"), "reference_text": MOCK_TEXT},
            content_type="multipart/form-data",
        )
    assert response.status_code == 400
    assert "不支持" in response.get_json()["error"]["message"]


def test_unknown_job_returns_404(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/export").status_code == 404


def test_export_csv(client, wav_fixture):
    job_id = _post_audio(client, wav_fixture).get_json()["job_id"]
    _poll(client, job_id)

    response = client.get(f"/api/jobs/{job_id}/export?format=csv")
    assert response.status_code == 200
    text = response.get_data(as_text=True)
    assert "provider,status,text,cer,wer,latency_ms,rtf,chunks,error" in text
    assert "mock,ok" in text


def test_export_json(client, wav_fixture):
    job_id = _post_audio(client, wav_fixture).get_json()["job_id"]
    _poll(client, job_id)

    response = client.get(f"/api/jobs/{job_id}/export?format=json")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["job_id"] == job_id
    assert payload["reference_text"] == MOCK_TEXT


def test_media_rejects_unknown_file(client):
    assert client.get("/media/abc/../../secret.wav").status_code == 404
    assert client.get("/media/abc/seg_000.wav").status_code == 404
