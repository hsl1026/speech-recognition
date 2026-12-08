/* 语音识别对比 demo 前端：无框架、无构建。 */
(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    file: null,
    recording: false,
    recorder: null,
    chunks: [],
    jobId: null,
    pollTimer: null,
    providers: [],
  };

  // ---------------- 提供方 ----------------

  async function loadProviders() {
    const response = await fetch("/api/providers");
    const body = await response.json();
    state.providers = body.providers || [];

    const container = $("providers");
    const baseline = $("baseline");
    container.innerHTML = "";
    baseline.innerHTML = "";

    state.providers.forEach((provider) => {
      const label = document.createElement("label");
      label.className = "provider" + (provider.available ? "" : " disabled");
      label.title = provider.reason || provider.capabilities.note || "";

      const box = document.createElement("input");
      box.type = "checkbox";
      box.value = provider.id;
      box.checked = provider.available;
      box.disabled = !provider.available;
      box.addEventListener("change", refreshBaseline);

      const name = document.createElement("span");
      name.textContent = provider.label;

      label.append(box, name);
      if (!provider.available) {
        const note = document.createElement("small");
        note.textContent = `（${provider.reason || "不可用"}）`;
        label.append(note);
      }
      container.append(label);

      if (provider.available) {
        const option = document.createElement("option");
        option.value = provider.id;
        option.textContent = provider.label;
        baseline.append(option);
      }
    });

    const preferred = state.providers.find((p) => p.id === "local_whisper" && p.available);
    if (preferred) baseline.value = "local_whisper";
  }

  function refreshBaseline() {
    const selected = selectedProviders();
    const baseline = $("baseline");
    const current = baseline.value;
    [...baseline.options].forEach((option) => {
      option.disabled = !selected.includes(option.value);
    });
    if (!selected.includes(current) && selected.length) {
      baseline.value = selected.includes("local_whisper") ? "local_whisper" : selected[0];
    }
  }

  function selectedProviders() {
    return [...document.querySelectorAll("#providers input:checked")].map((el) => el.value);
  }

  // ---------------- 音频输入 ----------------

  function setFile(file, label) {
    state.file = file;
    $("filehint").textContent = label || `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
    const player = $("player");
    player.src = URL.createObjectURL(file);
    player.hidden = false;
    $("url").value = "";
  }

  $("pick").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", (event) => {
    if (event.target.files[0]) setFile(event.target.files[0]);
  });

  const dropzone = $("dropzone");
  ["dragenter", "dragover"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag");
    })
  );
  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (file) setFile(file);
  });
  dropzone.addEventListener("click", (event) => {
    if (event.target.id !== "pick") $("file").click();
  });

  // ---------------- 录音 ----------------

  $("record").addEventListener("click", async () => {
    if (state.recording) {
      state.recorder.stop();
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      $("rechint").textContent = `无法访问麦克风：${error.message}`;
      return;
    }
    state.chunks = [];
    state.recorder = new MediaRecorder(stream);
    state.recorder.ondataavailable = (event) => event.data.size && state.chunks.push(event.data);
    state.recorder.onstop = () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(state.chunks, { type: "audio/webm" });
      setFile(new File([blob], "record.webm", { type: "audio/webm" }), "录音完成，可以开始识别");
      state.recording = false;
      $("record").textContent = "● 开始录音";
      $("record").classList.remove("recording");
    };
    state.recorder.start();
    state.recording = true;
    $("record").textContent = "■ 停止录音";
    $("record").classList.add("recording");
    $("rechint").textContent = "正在录音…";
  });

  // ---------------- 提交与轮询 ----------------

  $("submit").addEventListener("click", async () => {
    const providers = selectedProviders();
    if (!providers.length) {
      $("submithint").textContent = "至少选择一个引擎";
      return;
    }
    const url = $("url").value.trim();
    if (!state.file && !url) {
      $("submithint").textContent = "请先选择/录制音频，或填入 URL";
      return;
    }

    const form = new FormData();
    if (state.file) form.append("audio", state.file);
    if (url) form.append("url", url);
    form.append("providers", providers.join(","));
    form.append("language", $("language").value);
    form.append("baseline", $("baseline").value);
    form.append("strip_punct", $("strip_punct").checked ? "true" : "false");

    $("submit").disabled = true;
    $("submithint").textContent = "上传中…";
    $("status").textContent = "处理中";

    try {
      const response = await fetch("/api/jobs", { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error?.message || `HTTP ${response.status}`);
      state.jobId = body.job_id;
      $("progressPanel").hidden = false;
      $("resultPanel").hidden = true;
      $("comparePanel").hidden = true;
      startPolling(body.job_id, providers);
    } catch (error) {
      $("submithint").textContent = `失败：${error.message}`;
      $("status").textContent = "出错";
      $("submit").disabled = false;
    }
  });

  function startPolling(jobId, providers) {
    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      const response = await fetch(`/api/jobs/${jobId}`);
      const body = await response.json();
      if (!response.ok) {
        clearInterval(state.pollTimer);
        $("submithint").textContent = body.error?.message || "查询失败";
        $("submit").disabled = false;
        return;
      }
      renderProgress(body, providers);
      if (body.status === "done") {
        clearInterval(state.pollTimer);
        renderReport(body.report);
        $("submit").disabled = false;
        $("submithint").textContent = "";
        $("status").textContent = "完成";
      } else if (body.status === "failed") {
        clearInterval(state.pollTimer);
        $("submithint").textContent = `任务失败：${body.error || "未知原因"}`;
        $("status").textContent = "失败";
        $("submit").disabled = false;
      }
    }, 500);
  }

  // ---------------- 渲染 ----------------

  const LABELS = () => Object.fromEntries(state.providers.map((p) => [p.id, p.label]));

  function renderProgress(body, providers) {
    const labels = LABELS();
    const list = $("progress");
    list.innerHTML = "";
    providers.forEach((id) => {
      const info = body.per_provider?.[id];
      const status = body.status === "done" ? "ok" : info?.status || "running";
      const item = document.createElement("li");
      item.innerHTML = `<span><i class="dot ${status === "ok" ? "ok" : status}"></i>${
        labels[id] || id
      }</span><span>${statusText(status)}${info?.latency_ms ? ` · ${info.latency_ms} ms` : ""}</span>`;
      list.append(item);
    });
    $("submithint").textContent = `进度 ${(body.progress * 100).toFixed(0)}%`;
  }

  function statusText(status) {
    return { ok: "完成", failed: "失败", skipped: "跳过", running: "识别中", queued: "排队" }[status] || status;
  }

  function renderReport(report) {
    if (!report) return;
    const labels = LABELS();

    $("results").innerHTML = "";
    report.results.forEach((result) => {
      const card = document.createElement("div");
      card.className = "result" + (result.status === "ok" ? "" : " error");
      const header = document.createElement("header");
      header.innerHTML = `<strong>${labels[result.provider] || result.provider}</strong>
        <span>${result.status === "ok" ? `${result.latency_ms} ms · RTF ${result.rtf}` : statusText(result.status)}</span>`;
      const body = document.createElement("p");
      body.textContent = result.status === "ok" ? result.transcript.text || "（空）" : result.error || "";
      card.append(header, body);
      $("results").append(card);
    });

    $("compare").innerHTML = "";
    report.comparisons.forEach((comparison) => {
      const item = document.createElement("div");
      item.className = "compare-item";
      const header = document.createElement("header");
      header.innerHTML = `<b>${labels[comparison.other] || comparison.other}</b>
        <span>CER ${format(comparison.cer)}</span>
        <span>WER ${format(comparison.wer)}</span>
        <span>替换 ${comparison.substitutions}</span>
        <span>漏识 ${comparison.deletions}</span>
        <span>多识 ${comparison.insertions}</span>`;
      const text = document.createElement("div");
      text.className = "compare-text";
      text.append(...comparison.diff.map(renderOp));
      item.append(header, text);
      $("compare").append(item);
    });

    renderAlignment(report);
    $("resultPanel").hidden = false;
    $("comparePanel").hidden = false;
  }

  function format(value) {
    return value === null || value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
  }

  function renderOp(op) {
    const span = document.createElement("span");
    if (op.op === "equal") {
      span.className = "equal";
      span.textContent = op.ref;
    } else if (op.op === "replace") {
      span.className = "replace";
      span.textContent = `${op.ref}→${op.hyp}`;
    } else if (op.op === "delete") {
      span.className = "delete";
      span.textContent = op.ref;
    } else {
      span.className = "insert";
      span.textContent = op.hyp;
    }
    return span;
  }

  function renderAlignment(report) {
    const table = $("alignment");
    const others = report.comparisons.map((c) => c.other);
    const labels = LABELS();
    table.querySelector("thead").innerHTML = `<tr><th>时间</th><th>基准（${
      labels[report.baseline] || report.baseline
    }）</th>${others.map((id) => `<th>${labels[id] || id}</th>`).join("")}</tr>`;
    table.querySelector("tbody").innerHTML = report.alignment
      .map(
        (row) => `<tr><td class="time">${row.start.toFixed(1)}–${row.end.toFixed(1)}s</td>
          <td>${escapeHtml(row.baseline_text)}</td>
          ${others.map((id) => `<td>${escapeHtml(row.others[id] || "")}</td>`).join("")}</tr>`
      )
      .join("");
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (ch) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch])
    );
  }

  // ---------------- 导出 ----------------

  function download(format) {
    if (!state.jobId) return;
    window.location.href = `/api/jobs/${state.jobId}/export?format=${format}`;
  }

  $("exportJson").addEventListener("click", () => download("json"));
  $("exportCsv").addEventListener("click", () => download("csv"));

  // ---------------- 启动 ----------------

  loadProviders().catch((error) => {
    $("status").textContent = "加载提供方失败";
    console.error(error);
  });
})();
