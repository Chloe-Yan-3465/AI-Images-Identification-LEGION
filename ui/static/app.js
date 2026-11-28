const $ = (sel) => document.querySelector(sel);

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

// Local backend adapter; the supplied layout and display settings are unchanged.
async function api(path, options = {}) {
  const res = await fetch(path, options);
  let data = {};
  try { data = await res.json(); } catch (_) {}
  if (!res.ok) throw new Error(data.detail || data.message || `请求失败（${res.status}）`);
  return data;
}

// 翻译缓存
const translateCache = {};

// 异步翻译函数（使用 Google 免费接口）
async function translateText(text) {
  if (!text || !/[a-zA-Z]/.test(text)) return text;
  if (translateCache[text]) return translateCache[text];

  try {
    const url = `https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=zh-CN&dt=t&q=${encodeURIComponent(text)}`;
    const res = await fetch(url);
    const data = await res.json();
    const result = data[0].map(item => item[0]).join('');
    translateCache[text] = result;
    return result;
  } catch (e) {
    console.warn("翻译失败，退回原文", e);
    return text;
  }
}

function setInferring(flag) {
  isInferring = flag;
  if (flag) {
    dropzone.classList.add("disabled");
    dropzone.style.pointerEvents = "none";
    dropzone.style.opacity = "0.6";
    inferBtn.disabled = true;
  } else {
    dropzone.classList.remove("disabled");
    dropzone.style.pointerEvents = "";
    dropzone.style.opacity = "";
    inferBtn.disabled = false;
  }
}

async function loadImages() {
  const data = await api("/api/images");
  renderImages(data.images || []);
}

function renderImages(images) {
  imgCount.textContent = `${images.length} 张`;
  if (!images.length) {
    imageList.innerHTML = `<li class="empty">暂无图片，请先上传</li>`;
    return;
  }
  imageList.innerHTML = images
    .map(
      (name) => `
      <li>
        <span class="name">${escapeHtml(name)}</span>
        <button class="del" data-name="${escapeHtml(name)}" ${isInferring ? "disabled" : ""}>移除输入</button>
      </li>`
    )
    .join("");
}

imageList.addEventListener("click", async (e) => {
  const btn = e.target.closest(".del");
  if (!btn) return;
  if (isInferring) return alert("检测进行中，暂不能移除图片");
  const name = btn.dataset.name;
  if (!confirm(`确定移除 ${name}？`)) return;
  try {
    await api(`/api/images/${encodeURIComponent(name)}`, { method: "DELETE" });
    await loadImages();
    await loadResults();
  } catch (error) {
    inferMsg.textContent = error.message;
  }
});

dropzone.addEventListener("click", () => { if (!isInferring) fileInput.click(); });
fileInput.addEventListener("change", () => uploadFiles(fileInput.files));

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    if (!isInferring) dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => {
  if (isInferring) return alert("检测进行中，暂不能上传图片");
  if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
});

async function uploadFiles(files) {
  if (!files || !files.length || isInferring) return;
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  inferMsg.textContent = "上传中…";
  try {
    const data = await api("/api/upload", { method: "POST", body: fd });
    inferMsg.textContent = `已上传 ${data.saved.length} 张`;
    renderImages(data.images || []);
    await loadImages();
    await loadResults();
    setTimeout(() => (inferMsg.textContent = ""), 2000);
  } catch (error) {
    inferMsg.textContent = error.message;
  } finally {
    fileInput.value = "";
  }
}

inferBtn.addEventListener("click", async () => {
  if (isInferring) return;
  setInferring(true);
  inferMsg.textContent = "正在启动…";
  try {
    const data = await api("/api/infer", { method: "POST" });
    if (!data.ok) throw new Error(data.message || "启动失败");
    setStatus("running", "分析中…");
    startPolling();
  } catch (error) {
    inferMsg.textContent = error.message;
    setStatus("failed", "失败");
    setInferring(false);
  }
});

function startPolling() {
  stopPolling();
  setInferring(true);
  polling = setInterval(async () => {
    try {
      const st = await api("/api/infer/status");
      if (st.status === "running") {
        setStatus("running", "分析中…");
        inferMsg.textContent = "分析中，请稍候…";
      } else if (st.status === "done") {
        setStatus("done", "完成");
        inferMsg.textContent = "分析完成";
        stopPolling();
        setInferring(false);
        await loadImages();
        await loadResults();
      } else if (st.status === "failed") {
        setStatus("failed", "失败");
        inferMsg.textContent = st.message || "分析失败";
        stopPolling();
        setInferring(false);
      }
    } catch (error) {
      stopPolling();
      setInferring(false);
      setStatus("failed", "失败");
      inferMsg.textContent = error.message;
    }
  }, 2000);
}

function stopPolling() {
  if (polling) { clearInterval(polling); polling = null; }
}

function setStatus(cls, text) {
  statusBadge.className = "status " + cls;
  statusBadge.textContent = text;
}

async function loadResults() {
  const data = await api("/api/results");
  await renderResults(data.results || []);
}

async function renderResults(results) {
  resultCount.textContent = `${results.length} 条`;
  if (!results.length) {
    resultsEl.innerHTML = `<div class="empty">暂无结果，点击“开始检测”启动</div>`;
    return;
  }

  resultsEl.innerHTML = results.map((r, idx) => {
    // Classification determines the image label; mask coverage is localization only.
    const decision = r.classification && r.classification.label;
    let tagCls = "unknown";
    let label = "未知";
    if (decision === "synthetic") {
      tagCls = "ai";
      label = "AI 生成";
    } else if (decision === "real") {
      tagCls = "real";
      label = "非 AI";
    } else if (decision === "uncertain") {
      label = "不确定";
    }
    const whiteRatio = r.artifact_coverage == null ? null : r.artifact_coverage;
    const mask = r.has_mask && r.mask_url
      ? `<img src="${escapeHtml(r.mask_url)}" alt="mask" loading="lazy" />`
      : `<div class="empty">暂无 Mask</div>`;

    return `
      <div class="card">
        <div class="media">
          <span class="label">原图</span>
          <img src="${escapeHtml(r.original_url)}" alt="original" loading="lazy" />
        </div>
        <div class="media">
          <span class="label">定位 Mask（白色 = 疑似AI痕迹）</span>
          ${mask}
        </div>
        <div class="info">
          <div class="file">${escapeHtml(r.filename)}</div>
          <span class="tag ${tagCls}">${label}</span>
          <div class="ratio">AI痕迹覆盖率：${whiteRatio !== null ? whiteRatio : '—'}%</div>
          <div class="explain" id="explain-${idx}">翻译中…</div>
        </div>
      </div>
    `;
  }).join("");

  results.forEach(async (r, idx) => {
    const el = document.getElementById(`explain-${idx}`);
    if (!r.explanation) {
      el.textContent = "无详细解释";
      return;
    }
    const translated = await translateText(r.explanation);
    if (document.getElementById(`explain-${idx}`) !== el) return;
    el.innerHTML = `<div class="explain-zh">${escapeHtml(translated)}</div>
                    <div class="explain-en">${escapeHtml(r.explanation)}</div>`;
  });
}

function escapeHtml(str) {
  return String(str).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

(async function init() {
  try {
    await loadImages();
    await loadResults();
    const st = await api("/api/infer/status");
    if (st.status === "running") {
      setStatus("running", "分析中…");
      inferMsg.textContent = "分析中，请稍候…";
      startPolling();
    } else if (st.status === "done") {
      setStatus("done", "完成");
    } else if (st.status === "failed") {
      setStatus("failed", "失败");
    }
  } catch (error) {
    setStatus("failed", "失败");
    inferMsg.textContent = error.message;
  }
})();