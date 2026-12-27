
import * as ort from
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs";

let session = null;

export async function loadDetector() {
  if (session) return session;

  const options = {
    executionProviders: ["webgpu", "wasm"]
  };

  session = await ort.InferenceSession.create(
    "./models/yolo.onnx",
    options
  );

  return session;
}

export async function detectObjects(imageData) {
  if (!session) await loadDetector();

  // نموذج YOLO يجب أن يستقبل صورة بحجم 640 × 640
  const size = 640;
  const input = new Float32Array(1 * 3 * size * size);

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;

  const ctx = canvas.getContext("2d");
  ctx.drawImage(imageData, 0, 0, size, size);

  const pixels = ctx.getImageData(0, 0, size, size).data;

  for (let i = 0; i < size * size; i++) {
    input[i] = pixels[i * 4] / 255;
    input[size * size + i] = pixels[i * 4 + 1] / 255;
    input[2 * size * size + i] = pixels[i * 4 + 2] / 255;
  }

  const tensor = new ort.Tensor(
    "float32",
    input,
    [1, 3, size, size]
  );

  const inputName = session.inputNames[0];

  const output = await session.run({
    [inputName]: tensor
  });

  return output;
}
