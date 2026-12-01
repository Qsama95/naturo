import { bestDetection, INPUT_SIZE, packBgr, soundtrack } from "./inference.mjs";

const assets = new URL("../assets/", import.meta.url);
const modelRoot = new URL("../models/yolox-seals-webcam-v2/", import.meta.url);
const tracks = [
  "naruto_the-raising-fighting-spirit.mp3",
  "naruto_need-to-be-strong.mp3",
  "naruto_ripple-toshiro-masuda.mp3",
  "naruto_i-said-i-m-naruto.mp3",
];
const animals = ["鼠", "牛", "虎", "兔", "龙", "蛇", "马", "羊", "猴", "鸡", "狗", "猪"];
const byId = (id) => document.getElementById(id);
const video = byId("camera");
const overlay = byId("overlay");
const graphics = overlay.getContext("2d");
const sample = document.createElement("canvas");
sample.width = sample.height = INPUT_SIZE;
const sampler = sample.getContext("2d", { willReadFrequently: true });
const audio = new Audio();
audio.preload = "none";
audio.volume = 0.30;

let playlist;
let sessionPromise;
let stream;
let generation = 0;
let animation = 0;
let activeLabel = -1;

async function loadMetadata() {
  const response = await fetch(new URL("seals.json", modelRoot));
  if (!response.ok) throw new Error("类别表加载失败");
  const metadata = await response.json();
  const cards = metadata.labels.map((label, index) => {
    const image = new Image();
    image.alt = "";
    image.src = new URL(`seal-rings/${label}.png`, assets).href;
    const card = document.createElement("li");
    card.className = "seal";
    const caption = document.createElement("span");
    caption.textContent = `${metadata.characters[index]} · ${animals[index]}`;
    card.append(image, caption);
    byId("seals").append(card);
    return { card, image, caption: caption.textContent };
  });
  return { metadata, cards };
}

let catalog = [];
let catalogPromise;
function getCatalog() {
  catalogPromise ??= loadMetadata().catch((error) => {
    catalogPromise = undefined;
    throw error;
  });
  return catalogPromise;
}
getCatalog().then(({ cards }) => { catalog = cards; }).catch(() => {
  byId("status").textContent = "暂时无法加载手印，点击「进入道场」可重试。";
});

function getSession() {
  sessionPromise ??= import("./vendor/ort.wasm.min.mjs").then(async (ort) => {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
    const model = new URL("seals.onnx", modelRoot).href;
    return { ort, session: await ort.InferenceSession.create(model, { executionProviders: ["wasm"] }) };
  }).catch((error) => {
    sessionPromise = undefined;
    throw error;
  });
  return sessionPromise;
}

function nextTrack() {
  if (!playlist) return;
  audio.src = new URL(`musics/${playlist.next().value}`, assets).href;
  audio.play().catch(() => {});
}
audio.addEventListener("ended", nextTrack);

byId("sound").addEventListener("click", () => {
  audio.muted = !audio.muted;
  byId("sound").textContent = audio.muted ? "音乐：关" : "音乐：开";
  byId("sound").setAttribute("aria-pressed", String(audio.muted));
  if (!audio.muted && playlist) audio.play().catch(() => {});
});

function showDetection(detection) {
  const label = detection?.label ?? -1;
  if (activeLabel !== label) {
    catalog[activeLabel]?.card.classList.remove("active");
    catalog[label]?.card.classList.add("active");
    byId("detection").textContent = catalog[label]?.caption ?? "—";
    activeLabel = label;
  }
  byId("confidence").textContent = detection ? `${Math.round(detection.score * 100)}%` : "";
}

function drawDetection(detection) {
  const { width, height } = overlay;
  graphics.clearRect(0, 0, width, height);
  if (!detection) return;
  const { left, top, right, bottom, label, score } = detection;
  const image = catalog[label]?.image;
  if (!image?.complete || !image.naturalWidth) return;
  const size = Math.min(width, height, Math.max(112, 1.4 * Math.hypot(right - left, bottom - top)));
  const x = Math.max(0, Math.min(width - size, width - (left + right) / 2 - size / 2));
  const y = Math.max(0, Math.min(height - size, (top + bottom) / 2 - size * 268 / 512));
  graphics.drawImage(image, x, y, size, size);

  const caption = `${Math.round(score * 100)}%`;
  graphics.font = "600 15px system-ui";
  graphics.textAlign = "center";
  graphics.textBaseline = "middle";
  const w = graphics.measureText(caption).width + 12;
  const badgeX = Math.min(width - w / 2, x + size * .82);
  const badgeY = Math.max(11, y + size * .12);
  graphics.fillStyle = "#172025";
  graphics.fillRect(badgeX - w / 2, badgeY - 11, w, 22);
  graphics.fillStyle = "#f6deb7";
  graphics.fillText(caption, badgeX, badgeY);
}

function stop(message = "摄像头已关闭") {
  generation++;
  cancelAnimationFrame(animation);
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  video.srcObject = null;
  video.hidden = overlay.hidden = true;
  byId("welcome").hidden = false;
  byId("start").disabled = false;
  byId("stop").hidden = true;
  byId("status").textContent = message;
  playlist = undefined;
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  showDetection(null);
  drawDetection(null);
}

function cameraMessage(error) {
  if (error.name === "NotAllowedError") return "请在浏览器地址栏允许摄像头，再点「进入道场」。";
  if (error.name === "NotFoundError") return "没有找到摄像头。连接后再试一次。";
  if (error.name === "NotReadableError") return "摄像头可能被其他应用占用。关闭占用后再试。";
  return "暂时无法开始。请刷新页面，或试用新版 Chrome 或 Edge。";
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia) {
    byId("status").textContent = "当前浏览器无法访问摄像头。请用 Chrome 或 Edge 打开此链接。";
    return;
  }
  const token = ++generation;
  byId("start").disabled = true;
  byId("stop").hidden = false;
  byId("status").textContent = "请允许浏览器使用摄像头…";
  playlist = soundtrack(tracks);
  nextTrack();
  try {
    const camera = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    if (token !== generation) {
      camera.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = camera;
    camera.getVideoTracks()[0]?.addEventListener("ended", () => {
      if (token === generation) stop("摄像头连接中断。请重新进入道场。");
    });
    video.srcObject = camera;
    await video.play();
    if (token !== generation) return;
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    video.hidden = overlay.hidden = false;
    byId("welcome").hidden = true;
    byId("status").textContent = "正在加载手印模型…";

    const [{ ort, session }, { metadata, cards }] = await Promise.all([getSession(), getCatalog()]);
    if (token !== generation) return;
    catalog = cards;
    byId("status").textContent = "摄像头已开启 · 请摆出手印";
    const scale = Math.min(INPUT_SIZE / overlay.width, INPUT_SIZE / overlay.height);
    const pixels = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
    const input = new ort.Tensor("float32", pixels, metadata.input_shape);
    let lastRun = -Infinity;

    async function recognize(now) {
      if (token !== generation) return;
      try {
        if (now - lastRun >= 80 && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
          lastRun = now;
          sampler.fillStyle = "#727272";
          sampler.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
          sampler.drawImage(video, 0, 0, Math.floor(overlay.width * scale), Math.floor(overlay.height * scale));
          packBgr(sampler.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data, pixels);
          const output = await session.run({ [session.inputNames[0]]: input });
          if (token !== generation) return;
          const detection = bestDetection(output[session.outputNames[0]].data, metadata.labels.length,
            scale, overlay.width, overlay.height);
          showDetection(detection);
          drawDetection(detection);
        }
        animation = requestAnimationFrame(recognize);
      } catch (error) {
        if (token === generation) stop(cameraMessage(error));
      }
    }
    animation = requestAnimationFrame(recognize);
  } catch (error) {
    if (token === generation) stop(cameraMessage(error));
  }
}

byId("start").addEventListener("click", start);
byId("stop").addEventListener("click", () => stop());
window.addEventListener("pagehide", () => stop());
