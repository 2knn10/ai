
import { pipeline, env } from
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;

const MODEL = "Xenova/owlvit-base-patch32";

let detector;
let busy = false;
let stream;
let targets = [];
let lastScan = 0;

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const input = document.getElementById("targetInput");
const addBtn = document.getElementById("addBtn");
const targetList = document.getElementById("targetList");
const status = document.getElementById("status");

function setStatus(message) {
  status.textContent = message;
}

function loadTargets() {
  try {
    targets = JSON.parse(
      localStorage.getItem("visionTargets") || "[]"
    );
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
    };

    item.append(name, remove);
    targetList.appendChild(item);
  });
}

addBtn.addEventListener("click", () => {
  const value = input.value.trim();

  if (!value) return;

  if (!targets.includes(value)) {
    targets.push(value);
    saveTargets();
  }

  input.value = "";
});

async function loadAI() {
  setStatus("جاري تحميل نموذج الذكاء الاصطناعي...");

  detector = await pipeline(
    "zero-shot-object-detection",
    MODEL
  );

  setStatus("النموذج جاهز");
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "environment",
      width: { ideal: 640 },
      height: { ideal: 480 }
    },
    audio: false
  });

  video.srcObject = stream;

  await new Promise(resolve => {
    video.onloadedmetadata = resolve;
  });

  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

function drawResults(results) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (const result of results) {
    const [x1, y1, x2, y2] = result.box;

    ctx.strokeStyle = "#00ff66";
    ctx.lineWidth = 3;

    ctx.strokeRect(
      x1,
      y1,
      x2 - x1,
      y2 - y1
    );

    const confidence = Math.round(result.score * 100);
    const label = `${result.label} ${confidence}%`;

    ctx.font = "16px Arial";

    const width = ctx.measureText(label).width + 12;
    const top = Math.max(0, y1 - 25);

    ctx.fillStyle = "#00ff66";
    ctx.fillRect(x1, top, width, 25);

    ctx.fillStyle = "#000";
    ctx.fillText(label, x1 + 6, top + 18);
  }
}

async function scan() {
  if (!detector || !video.videoWidth || busy || targets.length === 0) {
    return;
  }

  busy = true;

  try {
    const results = await detector(video, targets, {
      threshold: 0.15
    });

    drawResults(results);

    setStatus(`تم الفحص: ${results.length} نتيجة`);

  } catch (error) {
    console.error("VISION AI ERROR:", error);

    setStatus(
      "خطأ: " + (error?.message || String(error))
    );

  } finally {
    busy = false;
  }
}

async function loop() {
  if (performance.now() - lastScan >= 1500) {
    lastScan = performance.now();
    await scan();
  }

  requestAnimationFrame(loop);
}

async function start() {
  try {
    loadTargets();

    await startCamera();
    await loadAI();

    setStatus("VISION AI يعمل");

    loop();

  } catch (error) {
    console.error("START ERROR:", error);

    setStatus(
      "خطأ في التشغيل: " +
      (error?.message || String(error))
    );
  }
}

start();
