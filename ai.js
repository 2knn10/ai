
import { pipeline, env } from
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;
env.useBrowserCache = true;

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const input = document.getElementById("targetInput");
const addBtn = document.getElementById("addBtn");
const targetList = document.getElementById("targetList");
const status = document.getElementById("status");
const result = document.getElementById("result");

let detector = null;
let targets = JSON.parse(
  localStorage.getItem("visionTargets") || "[]"
);

let cameraReady = false;
let scanning = false;
let busy = false;

const arabicWords = {
  "مكيف": "air conditioner",
  "مكيف هواء": "air conditioner",
  "سيارة": "car",
  "كرسي": "chair",
  "طاولة": "table",
  "باب": "door",
  "نافذة": "window",
  "شباك": "window",
  "جوال": "mobile phone",
  "هاتف": "mobile phone",
  "شخص": "person",
  "إنسان": "person",
  "كلب": "dog",
  "قطة": "cat",
  "قط": "cat",
  "تلفزيون": "television",
  "ثلاجة": "refrigerator",
  "سرير": "bed",
  "لمبة": "lamp",
  "مصباح": "lamp",
  "أبيض": "white",
  "أحمر": "red",
  "أسود": "black",
  "أزرق": "blue",
  "أخضر": "green",
  "خشبي": "wooden"
};

function translateDescription(text) {
  let translated = text;

  const phrases = Object.keys(arabicWords)
    .sort((a, b) => b.length - a.length);

  for (const word of phrases) {
    translated = translated.replaceAll(
      word,
      arabicWords[word]
    );
  }

  return translated;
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
    const row = document.createElement("div");
    row.className = "target";

    const name = document.createElement("span");
    name.textContent = target;

    const remove = document.createElement("button");
    remove.textContent = "حذف";

    remove.onclick = () => {
      targets.splice(index, 1);
      saveTargets();
    };

    row.append(name, remove);
    targetList.appendChild(row);
  });
}

async function loadModel() {
  if (detector) return;

  status.textContent = "جاري تحميل نموذج الذكاء الاصطناعي...";

  detector = await pipeline(
    "zero-shot-object-detection",
    "Xenova/owlvit-base-patch32"
  );

  status.textContent = "النموذج جاهز";
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "environment" }
    });

    video.srcObject = stream;
    await video.play();

    cameraReady = true;
    status.textContent = "الكاميرا تعمل";

    if (targets.length) startScanning();

  } catch (error) {
    status.textContent =
      "تعذر تشغيل الكاميرا. تأكد من السماح بإذن الكاميرا.";
  }
}

async function startScanning() {
  if (!cameraReady || !targets.length || scanning) return;

  scanning = true;

  try {
    await loadModel();
    scanLoop();
  } catch (error) {
    scanning = false;
    status.textContent = "خطأ في تحميل النموذج: " + error.message;
  }
}

function drawBoxes(predictions) {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  predictions.forEach(item => {
    const box = item.box;
    const x = box.xmin;
    const y = box.ymin;
    const w = box.xmax - box.xmin;
    const h = box.ymax - box.ymin;

    ctx.strokeStyle = "#00ff88";
    ctx.lineWidth = 4;
    ctx.strokeRect(x, y, w, h);

    const percentage = Math.round(item.score * 100);
    const label = `${item.label} ${percentage}%`;

    ctx.font = "bold 17px Arial";
    const width = ctx.measureText(label).width + 14;
    const top = Math.max(0, y - 30);

    ctx.fillStyle = "#00ff88";
    ctx.fillRect(x, top, width, 28);

    ctx.fillStyle = "#10131a";
    ctx.fillText(label, x + 7, top + 20);
  });

  result.textContent =
    predictions.length
      ? `تم اكتشاف ${predictions.length} نتيجة`
      : "لم يتم اكتشاف الأهداف حالياً";
}

async function scanLoop() {
  if (!scanning) return;

  if (busy || !video.videoWidth || !targets.length) {
    setTimeout(scanLoop, 300);
    return;
  }

  busy = true;

  try {
    const frame = document.createElement("canvas");
    frame.width = video.videoWidth;
    frame.height = video.videoHeight;

    const frameCtx = frame.getContext("2d");
    frameCtx.drawImage(video, 0, 0);

    const image = frame.toDataURL("image/jpeg", 0.65);

    const labels = targets.map(translateDescription);

    const predictions = await detector(
      image,
      labels,
      { threshold: 0.10, top_k: 10 }
    );

    drawBoxes(predictions);

    status.textContent = "المسح المستمر يعمل";

  } catch (error) {
    status.textContent = "خطأ أثناء المسح: " + error.message;
    scanning = false;

  } finally {
    busy = false;

    if (scanning) {
      setTimeout(scanLoop, 700);
    }
  }
}

addBtn.onclick = async () => {
  const value = input.value.trim();
  if (!value) return;

  if (!targets.includes(value)) {
    targets.push(value);
    saveTargets();
  }

  input.value = "";

  if (cameraReady) {
    await startScanning();
  }
};

input.addEventListener("keydown", event => {
  if (event.key === "Enter") addBtn.click();
});

renderTargets();
startCamera();
