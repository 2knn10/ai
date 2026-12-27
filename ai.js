
import {
  pipeline,
  env,
  RawImage
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;

const MODEL = "Xenova/owlvit-base-patch32";

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const input = document.getElementById("targetInput");
const addBtn = document.getElementById("addBtn");
const targetList = document.getElementById("targetList");
const status = document.getElementById("status");

let detector = null;
let stream = null;
let targets = [];
let busy = false;
let lastScan = 0;

const frameCanvas = document.createElement("canvas");
const frameCtx = frameCanvas.getContext("2d");

const SCAN_INTERVAL = 1200;
const CONFIDENCE = 0.10;

function setStatus(message) {
  status.textContent = message;
}

function loadTargets() {
  try {
    targets = JSON.parse(
      localStorage.getItem("visionTargets") || "[]"
    );
    if (!Array.isArray(targets)) targets = [];
  } catch {
    targets = [];
  }

  renderTargets();
}

function saveTargets() {
  localStorage.setItem(
    "visionTargets",
    JSON.stringify(targets)
  );

  renderTargets();
}

function renderTargets() {
  targetList.innerHTML = "";

  targets.forEach((target, index) => {
    const item = document.createElement("div");
    item.className = "target";

    const name = document.createElement("span");
    name.textContent = target;

    const remove = document.createElement("button");
    remove.textContent = "حذف";

    remove.onclick = () => {
      targets.splice(index, 1);
      saveTargets();
      clearBoxes();
    };

    item.append(name, remove);
    targetList.appendChild(item);
  });
}

addBtn.addEventListener("click", addTarget);

input.addEventListener("keydown", event => {
  if (event.key === "Enter") addTarget();
});

function addTarget() {
  const value = input.value.trim();

  if (!value) return;

  if (!targets.includes(value)) {
    targets.push(value);
    saveTargets();
  }

  input.value = "";
}

function clearBoxes() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

async function loadAI() {
  setStatus("تحميل نموذج الذكاء الاصطناعي...");

  detector = await pipeline(
    "zero-shot-object-detection",
    MODEL
  );

  setStatus("تم تحميل النموذج");
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: "environment",
      width: { ideal: 640 },
      height: { ideal: 480 }
    }
  });

  video.srcObject = stream;

  await new Promise((resolve, reject) => {
    video.onloadedmetadata = resolve;
    video.onerror = reject;
  });

  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  frameCanvas.width = video.videoWidth;
  frameCanvas.height = video.videoHeight;
}

function drawResults(results) {
  clearBoxes();

  for (const result of results) {
    const box = result.box;

    if (!box) continue;

    const x = box.xmin;
    const y = box.ymin;
    const width = box.xmax - box.xmin;
    const height = box.ymax - box.ymin;

    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      width <= 0 ||
      height <= 0
    ) continue;

    const confidence = Math.round(result.score * 100);
    const label = `${result.label} ${confidence}%`;

    ctx.strokeStyle = "#00ff66";
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, width, height);

    ctx.font = "16px Arial";

    const labelWidth = ctx.measureText(label).width + 14;
    const labelY = Math.max(0, y - 26);

    ctx.fillStyle = "#00ff66";
    ctx.fillRect(x, labelY, labelWidth, 26);

    ctx.fillStyle = "#001b0c";
    ctx.fillText(label, x + 7, labelY + 18);
  }
}

async function scan() {
  if (
    busy ||
    !detector ||
    !video.videoWidth ||
    targets.length === 0
  ) return;

  busy = true;

  try {
    frameCtx.drawImage(
      video,
      0,
      0,
      frameCanvas.width,
      frameCanvas.height
    );

    const image = RawImage.fromCanvas(frameCanvas);

    const results = await detector(
      image,
      [...targets],
      {
        threshold: CONFIDENCE,
        top_k: 10
      }
    );

    drawResults(results);

    setStatus(`الفحص مكتمل — ${results.length} نتيجة`);

  } catch (error) {
    console.error("VISION AI SCAN ERROR:", error);

    setStatus(
      "خطأ في الفحص: " +
      (error?.message || String(error))
    );

  } finally {
    busy = false;
  }
}

function loop(now) {
  if (now - lastScan >= SCAN_INTERVAL) {
    lastScan = now;
    scan();
  }

  requestAnimationFrame(loop);
}

async function start() {
  try {
    loadTargets();

    await startCamera();
    setStatus("الكاميرا جاهزة، جاري تحميل AI...");

    await loadAI();

    setStatus("VISION AI جاهز");

    requestAnimationFrame(loop);

  } catch (error) {
    console.error("VISION AI START ERROR:", error);

    setStatus(
      "خطأ في التشغيل: " +
      (error?.message || String(error))
    );
  }
}

start();
