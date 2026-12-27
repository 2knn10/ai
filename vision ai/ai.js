
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("startBtn");
const statusText = document.getElementById("status");

const targetInput = document.getElementById("targetInput");
const addBtn = document.getElementById("addBtn");
const targetList = document.getElementById("targetList");

const STORAGE_KEY = "visionTargets";

let targets = loadTargets();
let model = null;
let cameraStream = null;
let detecting = false;

// قراءة الأهداف المحفوظة
function loadTargets() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    return Array.isArray(saved) ? saved : ["سيارة", "كرسي"];
  } catch {
    return ["سيارة", "كرسي"];
  }
}

// حفظ الأهداف
function saveTargets() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(targets));
}

// عرض الأهداف
function renderTargets() {
  targetList.innerHTML = "";

  targets.forEach((target, index) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    const removeBtn = document.createElement("button");

    name.textContent = target;
    removeBtn.textContent = "حذف";
    removeBtn.className = "delete";

    removeBtn.addEventListener("click", () => {
      targets.splice(index, 1);
      saveTargets();
      renderTargets();
    });

    li.append(name, removeBtn);
    targetList.appendChild(li);
  });
}

// إضافة هدف جديد
addBtn.addEventListener("click", addTarget);

targetInput.addEventListener("keydown", event => {
  if (event.key === "Enter") addTarget();
});

function addTarget() {
  const value = targetInput.value.trim();

  if (!value) return;

  if (targets.length >= 3) {
    statusText.textContent = "وصلت إلى الحد الأقصى: 3 أهداف.";
    return;
  }

  if (targets.includes(value)) {
    statusText.textContent = "هذا الهدف موجود مسبقاً.";
    return;
  }

  targets.push(value);
  saveTargets();
  renderTargets();

  targetInput.value = "";
  statusText.textContent = "تم حفظ الهدف.";
}

// تحويل أسماء الأهداف إلى فئات النموذج
const categoryMap = {
  "سيارة": "car",
  "سيارات": "car",
  "car": "car",
  "كراسي": "chair",
  "كرسي": "chair",
  "chair": "chair"
};

function getAllowedCategories() {
  return targets
    .map(target => categoryMap[target.toLowerCase()])
    .filter(Boolean);
}

// تشغيل الكاميرا والنموذج
startBtn.addEventListener("click", startSystem);

async function startSystem() {
  if (detecting) return;

  try {
    startBtn.disabled = true;
    statusText.textContent = "جارٍ تشغيل الكاميرا...";

    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "environment"
      },
      audio: false
    });

    video.srcObject = cameraStream;

    await new Promise(resolve => {
      video.onloadedmetadata = resolve;
    });

    await video.play();

    statusText.textContent = "جارٍ تحميل الذكاء الاصطناعي...";

    await tf.ready();

    model = await cocoSsd.load();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    detecting = true;
    statusText.textContent = "VISION AI يعمل الآن.";

    detectObjects();

  } catch (error) {
    console.error(error);
    statusText.textContent = "تعذر التشغيل: " + error.message;
    startBtn.disabled = false;
  }
}

// التعرف على الأشياء
async function detectObjects() {
  if (!detecting) return;

  try {
    const predictions = await model.detect(video);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const allowed = getAllowedCategories();

    predictions.forEach(prediction => {
      if (!allowed.includes(prediction.class)) return;

      const [x, y, width, height] = prediction.bbox;

      const confidence = prediction.score;

      ctx.strokeStyle = confidence >= 0.99
        ? "#36d6a0"
        : "#ffad42";

      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, width, height);

      const label =
        prediction.class === "car" ? "سيارة" : "كرسي";

      const percent = Math.round(confidence * 100);

      ctx.fillStyle = ctx.strokeStyle;
      ctx.fillRect(x, Math.max(0, y - 28), 125, 26);

      ctx.fillStyle = "#07130f";
      ctx.font = "bold 14px Arial";
      ctx.fillText(
        `${label} ${percent}%`,
        x + 5,
        Math.max(18, y - 10)
      );
    });

  } catch (error) {
    console.error(error);
    statusText.textContent = "حدث خطأ أثناء التعرف.";
  }

  requestAnimationFrame(detectObjects);
}

// عرض الأهداف عند فتح الموقع
renderTargets();
