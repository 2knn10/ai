
import {
  pipeline,
  env
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

// إعداد تحميل النموذج
env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;

// عناصر الموقع
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const input = document.getElementById("targetInput");
const addBtn = document.getElementById("addBtn");
const analyzeBtn = document.getElementById("analyzeBtn");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

const targetList = document.getElementById("targetList");
const statusText = document.getElementById("status");
const resultText = document.getElementById("result");

// إعدادات النظام
const STORAGE_KEY = "visionTargets";

let targets = loadTargets();
let detector = null;
let cameraStream = null;
let busy = false;

// قراءة الأوصاف المحفوظة
function loadTargets() {
  try {
    const data = JSON.parse(
      localStorage.getItem(STORAGE_KEY)
    );

    return Array.isArray(data) ? data : [];
  } catch {
    return [];
  }
}

// حفظ الأوصاف
function saveTargets() {
  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(targets)
  );
}

// عرض القائمة
function renderTargets() {
  targetList.innerHTML = "";

  targets.forEach((target, index) => {
    const li = document.createElement("li");

    const name = document.createElement("span");
    name.className = "target-name";
    name.textContent = target;

    const actions = document.createElement("div");
    actions.className = "target-actions";

    const selectBtn = document.createElement("button");
    selectBtn.textContent = "اختيار";

    selectBtn.className = "secondary";

    selectBtn.addEventListener("click", () => {
      input.value = target;
    });

    const deleteBtn = document.createElement("button");
    deleteBtn.textContent = "حذف";
    deleteBtn.className = "danger";

    deleteBtn.addEventListener("click", () => {
      targets.splice(index, 1);
      saveTargets();
      renderTargets();
    });

    actions.append(selectBtn, deleteBtn);
    li.append(name, actions);

    targetList.appendChild(li);
  });
}

// إضافة وصف
addBtn.addEventListener("click", () => {
  const value = input.value.trim();

  if (!value) {
    statusText.textContent = "اكتب وصفاً أولاً.";
    return;
  }

  if (targets.length >= 5) {
    statusText.textContent = "الحد الأقصى خمسة أوصاف.";
    return;
  }

  if (targets.includes(value)) {
    statusText.textContent = "الوصف محفوظ مسبقاً.";
    return;
  }

  targets.push(value);

  saveTargets();
  renderTargets();

  statusText.textContent = "تم حفظ الوصف.";
});

// تشغيل الكاميرا
startBtn.addEventListener("click", startCamera);

async function startCamera() {
  try {
    statusText.textContent = "جارٍ طلب إذن الكاميرا...";

    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "environment"
      }
    });

    video.srcObject = cameraStream;

    await new Promise(resolve => {
      video.onloadedmetadata = resolve;
    });

    await video.play();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    document.querySelector(".camera-box").style.aspectRatio =
      `${video.videoWidth} / ${video.videoHeight}`;

    startBtn.disabled = true;
    stopBtn.disabled = false;

    statusText.textContent =
      "الكاميرا تعمل. اكتب وصفاً ثم اضغط تحليل الصورة.";

  } catch (error) {
    console.error(error);

    statusText.textContent =
      "تعذر تشغيل الكاميرا: " + error.message;
  }
}

// إيقاف الكاميرا
stopBtn.addEventListener("click", () => {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }

  video.srcObject = null;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  startBtn.disabled = false;
  stopBtn.disabled = true;

  statusText.textContent = "تم إيقاف الكاميرا.";
});

// تحميل نموذج الذكاء الاصطناعي
async function loadAI() {
  if (detector) return;

  statusText.textContent =
    "جارٍ تحميل محرك الذكاء الاصطناعي... قد يستغرق ذلك وقتاً.";

  detector = await pipeline(
    "zero-shot-object-detection",
    "Xenova/owlvit-base-patch32"
  );
}

// تحليل الصورة
analyzeBtn.addEventListener("click", analyzeImage);

async function analyzeImage() {
  if (busy) return;

  const prompt = input.value.trim();

  if (!prompt) {
    statusText.textContent = "اكتب وصف الشيء المطلوب أولاً.";
    return;
  }

  if (!cameraStream || !video.videoWidth) {
    statusText.textContent = "شغّل الكاميرا أولاً.";
    return;
  }

  busy = true;
  analyzeBtn.disabled = true;
  addBtn.disabled = true;

  try {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    await loadAI();

    statusText.textContent =
      "جارٍ تحليل الصورة، انتظر...";

    // أخذ صورة من الكاميرا
    const imageData = document.createElement("canvas");

    imageData.width = video.videoWidth;
    imageData.height = video.videoHeight;

    const imageContext = imageData.getContext("2d");

    imageContext.drawImage(
      video,
      0,
      0,
      imageData.width,
      imageData.height
    );

    const imageURL = imageData.toDataURL(
      "image/jpeg",
      0.85
    );

    // البحث عن الوصف المكتوب
    const predictions = await detector(
      imageURL,
      [prompt],
      {
        threshold: 0.05,
        top_k: 10
      }
    );

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    let found = 0;

    predictions.forEach(item => {
      const box = item.box;

      const x = box.xmin;
      const y = box.ymin;
      const width = box.xmax - box.xmin;
      const height = box.ymax - box.ymin;

      const percent = Math.round(item.score * 100);

      ctx.strokeStyle = "#36d6a0";
      ctx.lineWidth = 4;

      ctx.strokeRect(x, y, width, height);

      ctx.fillStyle = "#36d6a0";
      ctx.fillRect(x, Math.max(0, y - 30), 170, 27);

      ctx.fillStyle = "#07130f";
      ctx.font = "bold 14px Arial";

      ctx.fillText(
        `${percent}%`,
        x + 8,
        Math.max(19, y - 11)
      );

      found++;
    });

    if (found > 0) {
      resultText.textContent =
        `تم العثور على ${found} نتيجة محتملة للوصف.`;

      statusText.textContent =
        "انتهى التحليل بنجاح.";
    } else {
      resultText.textContent =
        "لم تظهر نتيجة تتجاوز حد الثقة المحدد.";

      statusText.textContent =
        "جرّب وصفاً آخر أو غيّر زاوية الكاميرا.";
    }

  } catch (error) {
    console.error(error);

    statusText.textContent =
      "حدث خطأ أثناء التحليل: " + error.message;

  } finally {
    busy = false;
    analyzeBtn.disabled = false;
    addBtn.disabled = false;
  }
}

// تشغيل القائمة عند فتح الموقع
renderTargets();
