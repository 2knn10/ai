
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const input = document.getElementById("targetInput");
const addBtn = document.getElementById("addBtn");
const targetList = document.getElementById("targetList");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const status = document.getElementById("status");
const result = document.getElementById("result");

let detector = null;
let targets = JSON.parse(localStorage.getItem("visionTargets") || "[]");
let scanning = false;
let busy = false;
let lastScan = 0;

function saveTargets() {
  localStorage.setItem("visionTargets", JSON.stringify(targets));
  renderTargets();
}

function renderTargets() {
  targetList.innerHTML = "";

  targets.forEach((target, index) => {
    const item = document.createElement("div");
    item.textContent = target + " ";

    const remove = document.createElement("button");
    remove.textContent = "حذف";
    remove.onclick = () => {
      targets.splice(index, 1);
      saveTargets();
    };

    item.appendChild(remove);
    targetList.appendChild(item);
  });
}

addBtn.onclick = () => {
  const value = input.value.trim();
  if (!value) return;

  if (!targets.includes(value)) {
    targets.push(value);
    saveTargets();
  }

  input.value = "";
};

renderTargets();

async function loadModel() {
  if (detector) return;

  status.textContent = "جاري تحميل الذكاء الاصطناعي...";
  detector = await pipeline(
    "zero-shot-object-detection",
    "Xenova/owlvit-base-patch32"
  );

  status.textContent = "النموذج جاهز";
}

startBtn.onclick = async () => {
  try {
    await loadModel();

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false
    });

    video.srcObject = stream;
    await video.play();

    scanning = true;
    scanLoop();

    status.textContent = "المسح المستمر يعمل";
  } catch (error) {
    status.textContent = "خطأ: " + error.message;
  }
};

stopBtn.onclick = () => {
  scanning = false;

  if (video.srcObject) {
    video.srcObject.getTracks().forEach(track => track.stop());
    video.srcObject = null;
  }

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  status.textContent = "تم إيقاف المسح";
};

async function scanLoop() {
  if (!scanning) return;

  requestAnimationFrame(scanLoop);

  if (busy || !video.videoWidth) return;

  if (Date.now() - lastScan < 900) return;

  lastScan = Date.now();
  busy = true;

  try {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const image = canvas.toDataURL("image/jpeg", 0.65);

    if (targets.length === 0) {
      busy = false;
      return;
    }

    const labels = targets.map(target =>
      /[\u0600-\u06FF]/.test(target)
        ? target
        : target
    );

    const predictions = await detector(image, labels, {
      threshold: 0.10,
      top_k: 10
    });

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    predictions.forEach(item => {
      const box = item.box;
      const x = box.xmin;
      const y = box.ymin;
      const w = box.xmax - box.xmin;
      const h = box.ymax - box.ymin;

      ctx.strokeStyle = "#00ff88";
      ctx.lineWidth = 4;
      ctx.strokeRect(x, y, w, h);

      const confidence = Math.round(item.score * 100);
      const label = `${item.label} ${confidence}%`;

      ctx.font = "bold 18px Arial";
      const textWidth = ctx.measureText(label).width;

      ctx.fillStyle = "#00ff88";
      ctx.fillRect(x, Math.max(0, y - 28), textWidth + 12, 28);

      ctx.fillStyle = "#000";
      ctx.fillText(label, x + 6, Math.max(20, y - 8));
    });

    result.textContent =
      predictions.length
        ? `تم اكتشاف ${predictions.length} نتيجة`
        : "لم يتم اكتشاف شيء حالياً";

  } catch (error) {
    status.textContent = "خطأ في التحليل: " + error.message;
    scanning = false;
  } finally {
    busy = false;
  }
}
