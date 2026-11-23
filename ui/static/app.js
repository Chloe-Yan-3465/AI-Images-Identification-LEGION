const $ = (selector) => document.querySelector(selector);

const dropzone = $("#dropzone");
const fileInput = $("#fileInput");
const imageList = $("#imageList");
const imgCount = $("#imgCount");
const inferBtn = $("#inferBtn");
const inferMsg = $("#inferMsg");
const resultsEl = $("#results");
const resultCount = $("#resultCount");
const statusBadge = $("#statusBadge");

let polling = null;
let isInferring = false;
let inferenceAvailable = false;
let healthMessage = "正在检查推理环境";
let inferMode = "classification";

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data = {};
  try { data = await response.json(); } catch (_) { /* 非 JSON 错误 */ }
  if (!response.ok) throw new Error(data.detail || data.message || `请求失败（${response.status}）`);
  return data;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function setStatus(kind, text) {
  statusBadge.className = `status ${kind}`;
  statusBadge.textContent = text;
}

function updateInferButton() {
  inferBtn.disabled = isInferring || !inferenceAvailable;
  inferBtn.textContent = isInferring ? "推理中…" : inferenceAvailable
    ? (inferMode === "classification" ? "执行整图检测" : (inferMode === "tiled" ? "分类并分块定位" : "执行定位与解释")) : "当前不可推理";
  dropzone.classList.toggle("disabled", isInferring);
  dropzone.style.pointerEvents = isInferring ? "none" : "";
  dropzone.style.opacity = isInferring ? "0.6" : "";
}

function setInferring(value) {
  isInferring = value;
  updateInferButton();
  renderDeleteState();
}

function renderDeleteState() {
  imageList.querySelectorAll(".del").forEach((button) => { button.disabled = isInferring; });
}

async function loadHealth() {
  try {
    const health = await api("/api/health");
    inferenceAvailable = Boolean(health.inference_available);
    inferMode = health.mode || "classification";
    healthMessage = health.message || "";
    setStatus(inferenceAvailable ? "done" : "offline", inferenceAvailable ? "推理可用" : "无 GPU");
    inferMsg.textContent = inferenceAvailable ? "" : healthMessage;
  } catch (error) {
    inferenceAvailable = false;
    healthMessage = error.message;
    setStatus("failed", "服务异常");
    inferMsg.textContent = error.message;
  }
  updateInferButton();
}

async function loadImages() {
  const data = await api("/api/images");
  renderImages(data.images || []);
}

function renderImages(images) {
  imgCount.textContent = `${images.length} 张`;
  if (!images.length) {
    imageList.innerHTML = '<li class="empty">暂无图片，请先上传</li>';
    return;
  }
  imageList.innerHTML = images.map((name) => `
    <li>
      <span class="name">${escapeHtml(name)}</span>
      <button class="del" data-name="${escapeHtml(name)}" ${isInferring ? "disabled" : ""}>移除输入</button>
    </li>`).join("");
}

imageList.addEventListener("click", async (event) => {
  const button = event.target.closest(".del");
  if (!button || isInferring) return;
  const name = button.dataset.name;
  if (!confirm(`确定移除输入图片 ${name}？已有输出文件会保留。`)) return;
  try {
    const data = await api(`/api/images/${encodeURIComponent(name)}`, { method: "DELETE" });
    renderImages(data.images || []);
    await loadResults();
  } catch (error) {
    inferMsg.textContent = error.message;
  }
});

dropzone.addEventListener("click", () => { if (!isInferring) fileInput.click(); });
fileInput.addEventListener("change", () => uploadFiles(fileInput.files));
["dragenter", "dragover"].forEach((name) => dropzone.addEventListener(name, (event) => {
  event.preventDefault();
  if (!isInferring) dropzone.classList.add("dragover");
}));
["dragleave", "drop"].forEach((name) => dropzone.addEventListener(name, (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
}));
dropzone.addEventListener("drop", (event) => {
  if (!isInferring && event.dataTransfer.files.length) uploadFiles(event.dataTransfer.files);
});

async function uploadFiles(files) {
  if (!files?.length || isInferring) return;
  const form = new FormData();
  for (const file of files) form.append("files", file);
  inferMsg.textContent = "上传并校验中…";
  try {
    const data = await api("/api/upload", { method: "POST", body: form });
    inferMsg.textContent = `已上传 ${data.saved.length} 张`;
    renderImages(data.images || []);
    await loadResults();
    setTimeout(() => { inferMsg.textContent = inferenceAvailable ? "" : healthMessage; }, 2200);
  } catch (error) {
    inferMsg.textContent = error.message;
  } finally {
    fileInput.value = "";
  }
}

inferBtn.addEventListener("click", async () => {
  if (isInferring || !inferenceAvailable) return;
  setInferring(true);
  inferMsg.textContent = "正在启动推理…";
  try {
    await api("/api/infer", { method: "POST" });
    setStatus("running", "推理中…");
    startPolling();
  } catch (error) {
    inferMsg.textContent = error.message;
    setInferring(false);
    await loadHealth();
  }
});

function startPolling() {
  stopPolling();
  setInferring(true);
  polling = setInterval(async () => {
    try {
      const state = await api("/api/infer/status");
      if (state.status === "running") {
        setStatus("running", "推理中…");
        inferMsg.textContent = "推理中，请稍候…";
      } else if (state.status === "done") {
        setStatus("done", "推理完成");
        inferMsg.textContent = "推理完成";
        stopPolling();
        setInferring(false);
        await Promise.all([loadImages(), loadResults(), loadHealth()]);
      } else if (state.status === "failed") {
        setStatus("failed", "推理失败");
        inferMsg.textContent = state.message || "推理失败";
        stopPolling();
        setInferring(false);
      }
    } catch (error) {
      stopPolling();
      setInferring(false);
      setStatus("failed", "状态查询失败");
      inferMsg.textContent = error.message;
    }
  }, 2000);
}

function stopPolling() {
  if (polling) clearInterval(polling);
  polling = null;
}

async function loadResults() {
  const data = await api("/api/results");
  renderResults(data.results || []);
}

function renderResults(results) {
  resultCount.textContent = `${results.length} 条`;
  if (!results.length) {
    resultsEl.innerHTML = '<div class="empty">暂无有效结果；当前无 GPU 时仍可查看服务器已有输出</div>';
    return;
  }
  resultsEl.innerHTML = results.map((result) => {
    const cls = result.classification;
    const label = cls ? ({ synthetic: "疑似 AI 生成", real: "倾向真实照片", uncertain: "不确定，请人工复核" }[cls.label] || "结果无效") : "尚无整图检测结果";
    const score = cls ? Number(cls.score_synthetic).toPrecision(4) : "—";
    const coverage = result.artifact_coverage == null ? "—" : `${result.artifact_coverage}%`;
    const states = {
      localized: ["localized", "已定位疑似伪影区域"],
      empty: ["empty", "未定位到区域"],
      missing: ["missing", "Mask 缺失"],
      invalid: ["missing", "Mask 无法解析"],
    };
    const [tagClass, tagText] = states[result.mask_status] || states.missing;
    const mask = result.has_mask
      ? `<div class="media"><span class="label">定位 Mask（白色 = 疑似伪影区域）</span><img src="${result.mask_url}" alt="定位 mask" loading="lazy" /></div>`
      : "";
    const localization = result.has_mask || result.explanation
      ? `<span class="tag ${tagClass}">${tagText}</span>
         <div class="coverage">疑似伪影区域覆盖率：${coverage}（不是真假概率）</div>
         <div class="explain">${escapeHtml(result.explanation || "无解释文本")}</div>`
      : "";
    return `
      <article class="card">
        <div class="media">
          <span class="label">原图</span>
          <img src="${result.original_url}" alt="原图" loading="lazy" />
        </div>
        ${mask}
        <div class="info">
          <div class="file">${escapeHtml(result.filename)}</div>
          <div class="coverage">整图检测：${escapeHtml(label)}；模型分数 ${escapeHtml(score)}（未校准，不能当作概率）</div>
          ${localization}
        </div>
      </article>`;
  }).join("");
}

(async function init() {
  try {
    await Promise.all([loadHealth(), loadImages(), loadResults()]);
    const state = await api("/api/infer/status");
    if (state.status === "running") startPolling();
    else if (state.status === "failed") {
      setStatus("failed", "上次推理失败");
      inferMsg.textContent = state.message || "推理失败";
    }
  } catch (error) {
    setStatus("failed", "初始化失败");
    inferMsg.textContent = error.message;
  }
})();
