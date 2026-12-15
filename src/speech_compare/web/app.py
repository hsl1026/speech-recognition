"""Flask 应用：单页 UI + 任务 API。"""

from __future__ import annotations

import csv
import io
import uuid
from pathlib import Path
from urllib.parse import urlparse

import httpx
from flask import Flask, Response, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from ..core.audio import probe
from ..core.config import Settings
from ..core.errors import BadAudioError, SpeechCompareError
from ..core.jobs import JobManager
from ..core.registry import build_registry

ALLOWED_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".webm", ".amr",
}
MAX_URL_BYTES = 200 * 1024 * 1024


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def create_app(
    settings: Settings | None = None,
    *,
    registry=None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Flask:
    settings = settings or Settings()
    settings.ensure_dirs()
    if registry is None:
        registry = build_registry(settings, transport=transport)

    manager = JobManager(registry, settings)
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    app.json.ensure_ascii = False
    app.extensions["job_manager"] = manager
    app.extensions["settings"] = settings

    # ---------------- 页面 ----------------

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    # ---------------- API ----------------

    @app.get("/api/providers")
    def list_providers():
        return jsonify({"providers": manager.describe_providers()})

    @app.post("/api/jobs")
    def create_job():
        payload = request.get_json(silent=True) if request.is_json else None
        form = request.form

        def field(name: str, default: str = "") -> str:
            if payload is not None:
                return str(payload.get(name, default) or default)
            return form.get(name, default)

        provider_ids = [
            item.strip() for item in field("providers").split(",") if item.strip()
        ]
        language = field("language") or None
        if language == "auto":
            language = None
        strip_punct = field("strip_punct", "true").lower() not in ("false", "0", "no")

        uploaded = request.files.get("audio")
        url = field("url").strip()
        if not ((uploaded and uploaded.filename) or url):
            raise ApiError("请提供音频文件或音频 URL")
        reference_text = field("reference_text").strip()
        if not reference_text:
            raise ApiError("请填写录音的源文本")

        if uploaded and uploaded.filename:
            path, filename, source = _save_upload(uploaded, settings)
        else:
            path, filename, source = _download(url, settings)

        # 同步校验一次可解码性，让明显的坏文件直接 400，而不是任务失败
        try:
            probe(path)
        except BadAudioError as exc:
            path.unlink(missing_ok=True)
            raise ApiError(str(exc)) from exc

        try:
            job = manager.create(
                audio=path,
                filename=filename,
                provider_ids=provider_ids or None,
                language=language,
                reference_text=reference_text,
                source=source,
                strip_punct=strip_punct,
            )
        except RuntimeError as exc:
            raise ApiError(str(exc), status=503) from exc
        return jsonify({"job_id": job.id, "status": job.status}), 202

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id: str):
        job = manager.get(job_id)
        if job is None:
            raise ApiError("任务不存在", status=404)
        return jsonify(job.snapshot())

    @app.get("/api/jobs/<job_id>/export")
    def export_job(job_id: str):
        job = manager.get(job_id)
        if job is None:
            raise ApiError("任务不存在", status=404)
        if job.report is None:
            raise ApiError("任务尚未完成", status=409)

        fmt = (request.args.get("format") or "json").lower()
        if fmt == "csv":
            text = "\ufeff" + _to_csv(job.report)
            return Response(
                text,
                mimetype="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="report-{job_id}.csv"'},
            )
        return Response(
            job.report.model_dump_json(indent=2).encode("utf-8"),
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="report-{job_id}.json"'},
        )

    @app.get("/media/<job_id>/<path:name>")
    def media(job_id: str, name: str):
        base = (settings.jobs_dir() / job_id / "chunks").resolve()
        target = (base / name).resolve()
        if base not in target.parents or not target.is_file():
            abort(404)
        return send_from_directory(base, name)

    # ---------------- 错误处理 ----------------

    @app.errorhandler(ApiError)
    def handle_api_error(exc: ApiError):
        return jsonify({"error": {"code": "bad_request", "message": exc.message}}), exc.status

    @app.errorhandler(SpeechCompareError)
    def handle_domain_error(exc: SpeechCompareError):
        return jsonify({"error": {"code": type(exc).__name__, "message": str(exc)}}), 400

    @app.errorhandler(413)
    def handle_too_large(exc):
        return (
            jsonify({"error": {"code": "too_large", "message": "音频超过大小限制"}}),
            413,
        )

    @app.errorhandler(Exception)
    def handle_unexpected(exc):
        if isinstance(exc, HTTPException):
            return exc
        app.logger.exception("未处理的异常")
        return (
            jsonify({"error": {"code": "internal", "message": f"{type(exc).__name__}: {exc}"}}),
            500,
        )

    return app


# ---------------- 辅助 ----------------

def _save_upload(uploaded, settings: Settings) -> tuple[Path, str, str]:
    filename = uploaded.filename or "audio.wav"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ApiError(
            f"不支持的音频格式 {suffix or '(无扩展名)'}，支持：{', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    target_dir = settings.upload_dir() / uuid.uuid4().hex[:12]
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"input{suffix}"
    uploaded.save(path)
    if path.stat().st_size == 0:
        path.unlink(missing_ok=True)
        raise ApiError("上传的音频是空文件")
    return path, filename, "upload"


def _download(url: str, settings: Settings) -> tuple[Path, str, str]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ApiError("音频 URL 必须以 http:// 或 https:// 开头")

    suffix = Path(parsed.path).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        suffix = ".wav"

    target_dir = settings.upload_dir() / uuid.uuid4().hex[:12]
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"input{suffix}"

    total = 0
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            if response.status_code >= 400:
                raise ApiError(f"下载音频失败：HTTP {response.status_code}")
            with open(path, "wb") as handle:
                for block in response.iter_bytes():
                    total += len(block)
                    if total > MAX_URL_BYTES:
                        raise ApiError("远程音频超过 200MB 限制")
                    handle.write(block)
    except httpx.HTTPError as exc:
        path.unlink(missing_ok=True)
        raise ApiError(f"下载音频失败：{exc}") from exc

    if total == 0:
        path.unlink(missing_ok=True)
        raise ApiError("远程音频是空文件")
    return path, Path(parsed.path).name or "remote.wav", "url"


def _to_csv(report) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["provider", "status", "text", "cer", "wer", "latency_ms", "rtf", "chunks", "error"]
    )
    scores = {c.provider: c for c in report.comparisons}
    for result in report.results:
        compare = scores.get(result.provider)
        writer.writerow(
            [
                result.provider,
                result.status,
                (result.transcript.text if result.transcript else ""),
                "" if compare is None or compare.cer is None else round(compare.cer, 4),
                "" if compare is None or compare.wer is None else round(compare.wer, 4),
                result.latency_ms,
                result.rtf,
                result.chunks,
                result.error or "",
            ]
        )
    return buffer.getvalue()
