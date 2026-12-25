const form = document.querySelector("#generateForm");
const prompt = document.querySelector("#prompt");
const promptCount = document.querySelector("#promptCount");
const imageInput = document.querySelector("#image");
const uploadZone = document.querySelector("#uploadZone");
const uploadPreview = document.querySelector("#uploadPreview");
const uploadEmpty = document.querySelector("#uploadEmpty");
const previewImage = document.querySelector("#previewImage");
const uploadFileName = document.querySelector("#uploadFileName");
const videoPreview = document.querySelector("#videoPreview");
const emptyPreview = document.querySelector("#emptyPreview");
const logOutput = document.querySelector("#logOutput");
const generateButton = document.querySelector("#generateButton");
const cancelButton = document.querySelector("#cancelButton");
const downloadButton = document.querySelector("#downloadButton");
let currentJobId = null;
let polling = null;
let downloadUrl = null;
let imagePreviewUrl = null;

const previewColumn = document.querySelector(".preview-column");
const previewCard = document.querySelector(".preview-card");
const logCard = document.querySelector(".log-card");
const panelResizer = document.querySelector("#panelResizer");

function setPanelHeights(previewHeight) {
  const columnHeight = previewColumn.clientHeight;
  const dividerHeight = panelResizer.offsetHeight;
  const previewMin = 220;
  const logMin = 120;
  const previewMax = columnHeight - dividerHeight - logMin;
  const safePreviewHeight = Math.max(previewMin, Math.min(previewMax, previewHeight));
  const logHeight = columnHeight - dividerHeight - safePreviewHeight;

  previewCard.style.flex = `0 0 ${safePreviewHeight}px`;
  previewCard.style.height = `${safePreviewHeight}px`;
  logCard.style.flex = `0 0 ${logHeight}px`;
  logCard.style.height = `${logHeight}px`;
}

const savedPreviewHeight = Number(localStorage.getItem("wanPreviewHeight"));
if (savedPreviewHeight > 0) {
  requestAnimationFrame(() => setPanelHeights(savedPreviewHeight));
}

const previewResizeObserver = new ResizeObserver(() => {
  if (panelResizer.classList.contains("dragging")) return;
  const savedHeight = Number(localStorage.getItem("wanPreviewHeight"));
  if (savedHeight > 0) setPanelHeights(savedHeight);
});
previewResizeObserver.observe(previewColumn);

panelResizer.addEventListener("pointerdown", event => {
  event.preventDefault();
  panelResizer.setPointerCapture(event.pointerId);
  panelResizer.classList.add("dragging");
  document.body.style.cursor = "row-resize";
  document.body.style.userSelect = "none";
});

panelResizer.addEventListener("pointermove", event => {
  if (!panelResizer.hasPointerCapture(event.pointerId)) return;
  const columnRect = previewColumn.getBoundingClientRect();
  const previewHeight = event.clientY - columnRect.top;
  setPanelHeights(previewHeight);
});

function finishResizing(event) {
  if (panelResizer.hasPointerCapture(event.pointerId)) {
    panelResizer.releasePointerCapture(event.pointerId);
  }
  panelResizer.classList.remove("dragging");
  document.body.style.cursor = "";
  document.body.style.userSelect = "";
  localStorage.setItem("wanPreviewHeight", previewCard.offsetHeight);
}

panelResizer.addEventListener("pointerup", finishResizing);
panelResizer.addEventListener("pointercancel", finishResizing);

panelResizer.addEventListener("keydown", event => {
  if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
  event.preventDefault();
  const delta = event.key === "ArrowUp" ? 20 : -20;
  setPanelHeights(previewCard.offsetHeight + delta);
  localStorage.setItem("wanPreviewHeight", previewCard.offsetHeight);
});

const example = "一只红狐狸在日出时分的雪地中奔跑，电影级航拍视角，风吹动毛发，雪花飘落，柔和的金色晨光，自然流畅的动作";
prompt.value = example;
promptCount.textContent = `${prompt.value.length} / 2000`;
document.querySelector("#imageSection").style.display = "none";

prompt.addEventListener("input", () => {
  promptCount.textContent = `${prompt.value.length} / 2000`;
});

document.querySelector("#promptExample").addEventListener("click", () => {
  prompt.value = example;
  promptCount.textContent = `${prompt.value.length} / 2000`;
});

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(item => item.classList.remove("active"));
    tab.classList.add("active");
    const mode = tab.dataset.mode;
    document.querySelector("#imageSection").style.display = mode === "image" ? "" : "none";
  });
});

const rangeBindings = [
  ["frameNum", "frameOutput"],
  ["sampleSteps", "stepsOutput"],
  ["sampleShift", "shiftOutput"],
  ["guideScale", "guideOutput"],
];
rangeBindings.forEach(([inputId, outputId]) => {
  const input = document.querySelector(`#${inputId}`);
  const output = document.querySelector(`#${outputId}`);
  input.addEventListener("input", () => output.textContent = input.value);
});

function showImage(file) {
  if (!file) return;
  if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
  imagePreviewUrl = URL.createObjectURL(file);
  previewImage.src = imagePreviewUrl;
  uploadFileName.textContent = file.name;
  uploadFileName.title = file.name;
  uploadEmpty.hidden = true;
  uploadPreview.hidden = false;
}

imageInput.addEventListener("change", () => showImage(imageInput.files[0]));
document.querySelector("#removeImage").addEventListener("click", event => {
  event.stopPropagation();
  imageInput.value = "";
  if (imagePreviewUrl) {
    URL.revokeObjectURL(imagePreviewUrl);
    imagePreviewUrl = null;
  }
  previewImage.removeAttribute("src");
  uploadFileName.textContent = "";
  uploadFileName.removeAttribute("title");
  uploadPreview.hidden = true;
  uploadEmpty.hidden = false;
});
["dragenter", "dragover"].forEach(name => uploadZone.addEventListener(name, event => {
  event.preventEvent?.();
  event.preventDefault();
  uploadZone.classList.add("dragging");
}));
["dragleave", "drop"].forEach(name => uploadZone.addEventListener(name, event => {
  event.preventDefault();
  uploadZone.classList.remove("dragging");
}));
uploadZone.addEventListener("drop", event => {
  const file = event.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    imageInput.files = transfer.files;
    showImage(file);
  }
});

async function refreshStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    if (data.gpu.available) {
      const gpu = data.gpu;
      document.querySelector("#gpuStatus").textContent = gpu.memoryUsed
        ? `${gpu.name} · ${gpu.memoryUsed}/${gpu.memoryTotal} MB`
        : gpu.name;
    } else {
      document.querySelector("#gpuStatus").textContent = data.gpu.name;
    }
    if (data.files.length && !downloadUrl) {
      const latest = data.files[0];
      showVideo(latest.url);
    }
  } catch (error) {
    document.querySelector("#gpuStatus").textContent = "服务器不可用";
  }
}

function showVideo(url) {
  downloadUrl = url;
  emptyPreview.hidden = true;
  videoPreview.hidden = false;
  videoPreview.src = url;
  videoPreview.style.width = "100%";
  videoPreview.style.height = "100%";
  videoPreview.style.objectFit = "contain";
  downloadButton.disabled = false;
  downloadButton.onclick = () => window.open(url, "_blank");
}

async function pollJob(jobId) {
  try {
    const response = await fetch(`/api/jobs/${jobId}`);
    const job = await response.json();
    logOutput.textContent = job.log || "正在等待输出...";
    logOutput.scrollTop = logOutput.scrollHeight;
    if (job.status === "running" || job.status === "queued") {
      cancelButton.hidden = job.status !== "running";
      return;
    }
    clearInterval(polling);
    polling = null;
    generateButton.disabled = false;
    generateButton.querySelector("span").textContent = "生成视频";
    cancelButton.hidden = true;
    if (job.status === "completed") {
      logOutput.textContent += "\n生成完成。";
      const statusResponse = await fetch("/api/status");
      const status = await statusResponse.json();
      if (status.files.length) showVideo(status.files[0].url);
    } else if (job.status === "cancelled") {
      logOutput.textContent += "\n任务已取消。";
    } else if (job.status === "failed") {
      logOutput.textContent += `\n错误：${job.error || "未知错误"}`;
    }
  } catch (error) {
    logOutput.textContent = "无法读取任务状态。";
  }
}

form.addEventListener("submit", async event => {
  event.preventEvent?.();
  event.preventDefault();
  if (!prompt.value.trim()) {
    prompt.focus();
    return;
  }
  generateButton.disabled = true;
  generateButton.querySelector("span").textContent = "正在生成...";
  logOutput.textContent = "正在排队等待生成任务...";
  const body = new FormData(form);
  try {
    const response = await fetch("/api/generate", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Failed to start generation");
    currentJobId = data.jobId;
    cancelButton.hidden = true;
    polling = setInterval(() => pollJob(currentJobId), 800);
  } catch (error) {
    generateButton.disabled = false;
    generateButton.querySelector("span").textContent = "生成视频";
    logOutput.textContent = `错误：${error.message}`;
  }
});

cancelButton.addEventListener("click", async () => {
  if (!currentJobId) return;
  await fetch(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
});

document.querySelector("#refreshFiles").addEventListener("click", async () => {
  const response = await fetch("/api/files");
  const data = await response.json();
  if (data.files.length) showVideo(data.files[0].url);
});

document.addEventListener("keydown", event => {
  if (event.ctrlKey && event.key === "Enter") form.requestSubmit();
});

refreshStatus();
setInterval(refreshStatus, 10000);
