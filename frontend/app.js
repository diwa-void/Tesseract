// TESSERACT frontend: state, UI widgets and the chat engine.
import {
  CONFIG_KEY,
  MIGRATION_KEY,
  authErrorMessage,
  configModuleSource,
  describeConfig,
  isPlaceholderConfig,
  parseFirebaseConfig,
  profilePayload,
  threadsToUpload,
  validateCredentials
} from "./cloud.js";
import { chunkText, rankChunks } from "./retrieval.js";

// Optional: paste your project's config here instead of using Sync → Connect
// Firebase. Either way the app works; these placeholders keep cloud sync off so
// chats stay in this browser.
const FIREBASE_CONFIG = {
  apiKey: "YOUR_API_KEY",
  authDomain: "YOUR_PROJECT_ID.firebaseapp.com",
  projectId: "YOUR_PROJECT_ID",
  storageBucket: "YOUR_PROJECT_ID.appspot.com",
  messagingSenderId: "YOUR_SENDER_ID",
  appId: "YOUR_APP_ID"
};

let auth = null;
let db = null;
let unsubCloud = null;
let fbMod = null;
let firebaseWatching = false;
let firebaseLoading = null;

function storedFirebaseConfig() {
  try {
    const raw = localStorage.getItem(CONFIG_KEY);
    if (!raw) return null;
    return parseFirebaseConfig(raw);
  } catch {
    return null;
  }
}

let resolvedConfig = null;
let resolvedConfigSource = "";
let configLoad = null;
let hostedConfigLoad = null;

/* An optional firebase-config.js next to index.html, so a second device finds
   the same project instead of asking for the config again. Resolved at runtime:
   a missing file is just a failed import. */
function hostedFirebaseConfig() {
  if (!hostedConfigLoad) {
    const url = new URL("./firebase-config.js", import.meta.url).href;
    hostedConfigLoad = import(url)
      .then(mod => parseFirebaseConfig(JSON.stringify(mod?.default ?? mod)))
      .catch(() => null);
  }
  return hostedConfigLoad;
}

/* Where the project config comes from, in order: pasted in this browser, the
   firebase-config.js file the site ships, then the constant above. */
async function loadActiveConfig() {
  if (!configLoad) {
    configLoad = (async () => {
      const stored = storedFirebaseConfig();
      if (stored) return { config: stored, source: "this browser" };
      const hosted = await hostedFirebaseConfig();
      if (hosted) return { config: hosted, source: "firebase-config.js" };
      if (!isPlaceholderConfig(FIREBASE_CONFIG)) return { config: FIREBASE_CONFIG, source: "app.js" };
      return { config: null, source: "" };
    })().then(result => {
      resolvedConfig = result.config;
      resolvedConfigSource = result.source;
      return result.config;
    });
  }
  return configLoad;
}

function forgetLoadedConfig() {
  configLoad = null;
  hostedConfigLoad = null;
  resolvedConfig = null;
  resolvedConfigSource = "";
}

const STORAGE_KEY = "tesseract_ui_v3_sessions";
const URL_KEY = "tesseract_ui_v3_tunnel";
const TOKEN_KEY = "tesseract_ui_v3_token";
const ACCOUNT_KEY = "tesseract_ui_v3_account";
const ACCENT_KEY = "tesseract_accent";
const CLOUD_MIGRATION_KEY = MIGRATION_KEY;
const HISTORY_SAVE_MS = 1200;   // the app writes on every turn; batch the database saves
const ACCENTS = ["ice", "violet", "ember", "mint", "rose", "sand"];
const IMAGE_EXTS = /\.(png|jpe?g|webp)$/i;
const PDF_EXT = /\.pdf$/i;

const clampNum = (val, min, max) => Math.min(max, Math.max(min, val));
const $ = id => document.getElementById(id);

function getAccessToken() {
  try { return (localStorage.getItem(TOKEN_KEY) || "").trim(); } catch { return ""; }
}

function requestHeaders(extra = {}) {
  const token = getAccessToken();
  const headers = token ? { ...extra, "X-TESSERACT-Token": token } : { ...extra };
  // Signed in, every backend call is identified by this account's token.
  if (appState.account?.token) headers.Authorization = `Bearer ${appState.account.token}`;
  return headers;
}

function showNotice(message, ms = 3200) {
  if (!message) return;
  const statusEl = $("statusText");
  if (!statusEl) return;
  const prev = statusEl.textContent;
  statusEl.textContent = message;
  clearTimeout(showNotice._timer);
  showNotice._timer = setTimeout(() => {
    if ($("statusText") && $("statusText").textContent === message) {
      $("statusText").textContent = prev;
    }
  }, ms);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatText(raw) {
  let safe = escapeHtml(String(raw ?? ""));
  const codeBlocks = [];

  const codeLangs = [];
  safe = safe.replace(/```([\s\S]*?)```/g, (_, code) => {
    const idx = codeBlocks.length;
    let lang = "";
    const m = code.match(/^[ \t]*([A-Za-z][\w+#.-]*)[ \t]*\n/);
    if (m) {
      lang = m[1];
      code = code.slice(m[0].length);
    } else {
      code = code.replace(/^[ \t]*\n/, "");
    }
    codeLangs.push(lang);
    codeBlocks.push(code.replace(/^\n+|\n+$/g, ""));
    return `@@CODEBLOCK_${idx}@@`;
  });

  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/\n/g, "<br>");
  safe = safe.replace(/(?:<br>)+(@@CODEBLOCK_\d+@@)/g, "$1").replace(/(@@CODEBLOCK_\d+@@)(?:<br>)+/g, "$1");

  safe = safe.replace(/@@CODEBLOCK_(\d+)@@/g, (_, idxStr) => {
    const idx = Number(idxStr);
    const codeContent = codeBlocks[idx] ?? "";
    return `
      <div class="code-block-wrap" data-code-idx="${idx}">
        <div class="code-block-head">
          <span class="code-lang">${codeLangs[idx] || "code"}</span>
          <button type="button" class="btn-copy-code" data-copy-btn>Copy</button>
        </div>
        <pre><code>${codeContent}</code></pre>
      </div>
    `;
  });

  return { html: safe, rawCodeBlocks: codeBlocks };
}

function attachCopyHandlers(container, rawCodeBlocks = []) {
  container.querySelectorAll("[data-copy-btn]").forEach(btn => {
    btn.addEventListener("click", async e => {
      e.stopPropagation();
      const wrap = btn.closest(".code-block-wrap");
      const idx = Number(wrap?.dataset.codeIdx ?? -1);
      const textToCopy = (rawCodeBlocks[idx] ?? wrap?.querySelector("code")?.textContent ?? "")
        .replace(/&quot;/g, '"')
        .replace(/&gt;/g, ">")
        .replace(/&lt;/g, "<")
        .replace(/&amp;/g, "&");

      try {
        await navigator.clipboard.writeText(textToCopy);
        btn.textContent = "Copied!";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = "Copy";
          btn.classList.remove("copied");
        }, 1600);
      } catch {
        btn.textContent = "Failed";
        setTimeout(() => {
          btn.textContent = "Copy";
        }, 1400);
      }
    });
  });
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function safeCreateShader(gl, type, source) {
  if (!gl || (type !== gl.VERTEX_SHADER && type !== gl.FRAGMENT_SHADER)) return null;
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (gl.getShaderParameter(sh, gl.COMPILE_STATUS)) return sh;
  gl.deleteShader(sh);
  return null;
}

const appState = {
  user: null,
  account: null,
  sessions: [],
  currentId: null,
  isGenerating: false,
  pendingDocs: [],
  pendingImage: null,
  voiceActive: false,
  deployedTunnelUrl: "",
  tokenRequired: false
};

let promptBarApi = null;
let voiceTranscript = "";
let voiceBase = "";
let voiceDiscard = false;
let recognitionInstance = null;
let activeAbortController = null;

// Metallic paint hero logo
const MP_WORKING_SIZE = 512;
const MP_MAX_SIDE = 2048;
const MP_MAX_PIXELS = 2560 * 1600 * 2;
const MP_STRIP_PIXELS = 1 << 18;
const MP_RELAX_BUDGET = 1 << 21;

const MP_VERTEX = `#version 300 es
layout(location = 0) in vec2 a_position;
uniform vec2 u_resolution;
uniform float u_imageAspect;
uniform float u_scale;
uniform float u_rotation;
out vec2 v_imageUV;

void main() {
  gl_Position = vec4(a_position, 0.0, 1.0);
  vec2 uv = a_position * 0.5;
  float r = u_rotation * 3.14159265358979323846 / 180.0;
  mat2 turn = mat2(cos(r), sin(r), -sin(r), cos(r));
  vec2 imageBox;
  imageBox.x = min(u_resolution.x / u_imageAspect, u_resolution.y) * u_imageAspect;
  imageBox.y = imageBox.x / u_imageAspect;
  v_imageUV = uv * (u_resolution / imageBox) / u_scale;
  v_imageUV.x *= u_imageAspect;
  v_imageUV = turn * v_imageUV;
  v_imageUV.x /= u_imageAspect;
  v_imageUV += 0.5;
  v_imageUV.y = 1.0 - v_imageUV.y;
}`;

const MP_FRAGMENT = `#version 300 es
precision highp float;

uniform sampler2D u_image;
uniform vec2 u_resolution;
uniform float u_time;
uniform vec4 u_colorBack;
uniform vec4 u_colorTint;
uniform float u_softness;
uniform float u_repetition;
uniform float u_shiftRed;
uniform float u_shiftBlue;
uniform float u_distortion;
uniform float u_contour;
uniform float u_angle;
uniform vec2 u_tilt;
uniform float u_reveal;
uniform float u_light;

in vec2 v_imageUV;
out vec4 fragColor;

#define PI 3.14159265358979323846

vec2 rotate2D(vec2 uv, float th) {
  return mat2(cos(th), sin(th), -sin(th), cos(th)) * uv;
}

vec3 permute3(vec3 x) { return mod(((x * 34.0) + 1.0) * x, 289.0); }

float snoise2(vec2 v) {
  const vec4 C = vec4(0.211324865405187, 0.366025403784439, -0.577350269189626, 0.024390243902439);
  vec2 i = floor(v + dot(v, C.yy));
  vec2 x0 = v - i + dot(i, C.xx);
  vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  vec4 x12 = x0.xyxy + C.xxzz;
  x12.xy -= i1;
  i = mod(i, 289.0);
  vec3 p = permute3(permute3(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
  vec3 m = max(0.5 - vec3(dot(x0, x0), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), 0.0);
  m = m * m;
  m = m * m;
  vec3 x = 2.0 * fract(p * C.www) - 1.0;
  vec3 h = abs(x) - 0.5;
  vec3 ox = floor(x + 0.5);
  vec3 a0 = x - ox;
  m *= 1.79284291400159 - 0.85373472095314 * (a0 * a0 + h * h);
  vec3 g;
  g.x = a0.x * x0.x + h.x * x0.y;
  g.yz = a0.yz * x12.xz + h.yz * x12.yw;
  return 130.0 * dot(m, g);
}

float getColorChanges(float c1, float c2, float stripe, vec3 w, float blur, float bump, float tint) {
  float ch = mix(c2, c1, smoothstep(0.0, 2.0 * blur, stripe));
  float border = w[0];
  ch = mix(ch, c2, smoothstep(border, border + 2.0 * blur, stripe));
  bump = smoothstep(0.2, 0.8, bump);
  border = w[0] + 0.4 * (1.0 - bump) * w[1];
  ch = mix(ch, c1, smoothstep(border, border + 2.0 * blur, stripe));
  border = w[0] + 0.5 * (1.0 - bump) * w[1];
  ch = mix(ch, c2, smoothstep(border, border + 2.0 * blur, stripe));
  border = w[0] + w[1];
  ch = mix(ch, c1, smoothstep(border, border + 2.0 * blur, stripe));
  float gradientT = (stripe - w[0] - w[1]) / w[2];
  float gradient = mix(c1, c2, smoothstep(0.0, 1.0, gradientT));
  ch = mix(ch, gradient, smoothstep(border, border + 0.5 * blur, stripe));
  ch = mix(ch, 1.0 - min(1.0, (1.0 - ch) / max(tint, 0.0001)), u_colorTint.a);
  return ch;
}

float getImgFrame(vec2 uv, float th) {
  float frame = 1.0;
  frame *= smoothstep(0.0, th, uv.y);
  frame *= 1.0 - smoothstep(1.0 - th, 1.0, uv.y);
  frame *= smoothstep(0.0, th, uv.x);
  frame *= 1.0 - smoothstep(1.0 - th, 1.0, uv.x);
  return frame;
}

float blurEdge3x3(sampler2D tex, vec2 uv, vec2 dudx, vec2 dudy, float radius, float centerSample) {
  vec2 texel = 1.0 / vec2(textureSize(tex, 0));
  vec2 r = radius * texel;
  float sum = 4.0 * centerSample;
  sum += 2.0 * textureGrad(tex, uv + vec2(0.0, -r.y), dudx, dudy).r;
  sum += 2.0 * textureGrad(tex, uv + vec2(0.0, r.y), dudx, dudy).r;
  sum += 2.0 * textureGrad(tex, uv + vec2(-r.x, 0.0), dudx, dudy).r;
  sum += 2.0 * textureGrad(tex, uv + vec2(r.x, 0.0), dudx, dudy).r;
  sum += textureGrad(tex, uv + vec2(-r.x, -r.y), dudx, dudy).r;
  sum += textureGrad(tex, uv + vec2(r.x, -r.y), dudx, dudy).r;
  sum += textureGrad(tex, uv + vec2(-r.x, r.y), dudx, dudy).r;
  sum += textureGrad(tex, uv + vec2(r.x, r.y), dudx, dudy).r;
  return sum / 16.0;
}

void main() {
  const float firstFrameOffset = 2.8;
  float t = 0.3 * (u_time + firstFrameOffset);

  vec2 uv = v_imageUV;
  vec2 dudx = dFdx(v_imageUV);
  vec2 dudy = dFdy(v_imageUV);
  vec4 img = textureGrad(u_image, uv, dudx, dudy);

  float cycleWidth = u_repetition;

  vec2 rotatedUV = uv - vec2(0.5);
  float angle = (-u_angle + 70.0) * PI / 180.0;
  float cosA = cos(angle);
  float sinA = sin(angle);
  rotatedUV = vec2(rotatedUV.x * cosA - rotatedUV.y * sinA, rotatedUV.x * sinA + rotatedUV.y * cosA) + vec2(0.5);

  float edge = blurEdge3x3(u_image, uv, dudx, dudy, 6.0, img.r);
  edge = pow(edge, 1.6);
  edge *= smoothstep(0.0, 0.4, u_contour);

  float opacity = img.g * getImgFrame(v_imageUV, 0.002);
  float depth = img.r;

  float diagBLtoTR = rotatedUV.x - rotatedUV.y;
  float diagTLtoBR = rotatedUV.x + rotatedUV.y;

  vec3 color1 = mix(vec3(0.98, 0.98, 1.0), vec3(0.9, 0.9, 0.93), u_light);
  vec3 color2 = vec3(0.1, 0.1, 0.1 + 0.1 * smoothstep(0.7, 1.3, diagTLtoBR));

  vec2 gradUV = uv - 0.5 - u_tilt * vec2(0.18, -0.12);
  float dist = length(gradUV + vec2(0.0, 0.2 * diagBLtoTR));
  gradUV = rotate2D(gradUV, (0.25 - 0.2 * diagBLtoTR) * PI);
  float direction = gradUV.x;

  float bump = pow(1.8 * dist, 1.2);
  bump = 1.0 - bump;
  bump *= pow(max(uv.y, 0.0001), 0.3);

  float thinStrip1 = 0.12 / cycleWidth * (1.0 - 0.4 * bump);
  float thinStrip2 = 0.07 / cycleWidth * (1.0 + 0.4 * bump);
  float wideStrip = 1.0 - thinStrip1 - thinStrip2;

  float noise = snoise2(uv - t);
  edge += (1.0 - edge) * u_distortion * noise;

  direction += diagBLtoTR;
  direction -= 2.0 * noise * diagBLtoTR * (smoothstep(0.0, 1.0, edge) * (1.0 - smoothstep(0.0, 1.0, edge)));
  direction *= mix(1.0, 1.0 - edge, smoothstep(0.5, 1.0, u_contour));
  direction -= 1.7 * edge * smoothstep(0.5, 1.0, u_contour);
  direction += 0.2 * pow(u_contour, 4.0) * (1.0 - smoothstep(0.0, 1.0, edge));

  bump *= clamp(pow(max(uv.y, 0.0001), 0.1), 0.3, 1.0);
  direction *= 0.1 + (1.1 - edge) * bump;
  direction *= 0.4 + 0.6 * (1.0 - smoothstep(0.5, 1.0, edge));
  direction += 0.18 * (smoothstep(0.1, 0.2, uv.y) * (1.0 - smoothstep(0.2, 0.4, uv.y)));
  direction += 0.03 * (smoothstep(0.1, 0.2, 1.0 - uv.y) * (1.0 - smoothstep(0.2, 0.4, 1.0 - uv.y)));
  direction *= 0.5 + 0.5 * pow(uv.y, 2.0);
  direction *= cycleWidth;
  direction -= t + dot(u_tilt, vec2(0.35, 0.2));

  float colorDispersion = clamp(1.0 - bump, 0.0, 1.0);
  float dispersionRed = colorDispersion;
  dispersionRed += 0.03 * bump * noise;
  dispersionRed += 5.0 * (smoothstep(-0.1, 0.2, uv.y) * (1.0 - smoothstep(0.1, 0.5, uv.y))) * (smoothstep(0.4, 0.6, bump) * (1.0 - smoothstep(0.4, 1.0, bump)));
  dispersionRed -= diagBLtoTR;

  float dispersionBlue = colorDispersion * 1.3;
  dispersionBlue += (smoothstep(0.0, 0.4, uv.y) * (1.0 - smoothstep(0.1, 0.8, uv.y))) * (smoothstep(0.4, 0.6, bump) * (1.0 - smoothstep(0.4, 0.8, bump)));
  dispersionBlue -= 0.2 * edge;

  dispersionRed *= u_shiftRed / 20.0;
  dispersionBlue *= u_shiftBlue / 20.0;

  float softness = 0.05 * u_softness;
  float blur = softness + 0.5 * smoothstep(1.0, 10.0, u_repetition) * smoothstep(0.0, 1.0, edge);
  float smallCanvas = 1.0 - smoothstep(100.0, 500.0, min(u_resolution.x, u_resolution.y));
  blur += smallCanvas * smoothstep(0.0, 1.0, edge);
  float rExtraBlur = softness * (0.05 + 0.1 * (u_shiftRed / 20.0) * bump);
  float gExtraBlur = softness * 0.05 / max(0.001, abs(1.0 - diagBLtoTR));

  vec3 w = vec3(thinStrip1 * cycleWidth, thinStrip2 * cycleWidth, wideStrip);
  w[1] -= 0.02 * smoothstep(0.0, 1.0, edge + bump);
  float stripeR = fract(direction + dispersionRed);
  float r = getColorChanges(color1.r, color2.r, stripeR, w, blur + fwidth(stripeR) + rExtraBlur, bump, u_colorTint.r);
  float stripeG = fract(direction);
  float g = getColorChanges(color1.g, color2.g, stripeG, w, blur + fwidth(stripeG) + gExtraBlur, bump, u_colorTint.g);
  float stripeB = fract(direction - dispersionBlue);
  float b = getColorChanges(color1.b, color2.b, stripeB, w, blur + fwidth(stripeB), bump, u_colorTint.b);

  vec3 sheen = mix(vec3(1.0), u_colorTint.rgb, 0.45 * u_colorTint.a);
  r *= sheen.r;
  g *= sheen.g;
  b *= sheen.b;

  float rim = smoothstep(0.78, 1.0, depth) * u_light;
  r *= 1.0 - rim * 0.62;
  g *= 1.0 - rim * 0.62;
  b *= 1.0 - rim * 0.58;

  float pour = u_reveal * 1.25 - 0.1;
  opacity *= smoothstep(1.0 - pour, 1.15 - pour, depth) * smoothstep(0.0, 0.25, u_reveal);

  vec3 color = vec3(r, g, b) * opacity;
  vec3 back = u_colorBack.rgb * u_colorBack.a;
  color += back * (1.0 - opacity);
  opacity += u_colorBack.a * (1.0 - opacity);
  color += 1.0 / 256.0 * (fract(sin(dot(0.014 * gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453123) - 0.5);
  fragColor = vec4(color, opacity);
}`;

const mpParseColor = (() => {
  let ctx = null;
  return (value, fallback) => {
    if (typeof document === "undefined") return fallback;
    ctx ??= document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    if (!ctx) return fallback;
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = "rgba(0, 0, 0, 0)";
    ctx.fillStyle = String(value);
    ctx.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
    return [r / 255, g / 255, b / 255, a / 255];
  };
})();

function createFallbackHypercubeCanvas() {
  const cnv = document.createElement("canvas");
  cnv.width = 512;
  cnv.height = 512;
  const ctx = cnv.getContext("2d");
  ctx.clearRect(0, 0, 512, 512);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 22;
  ctx.lineJoin = "round";
  ctx.strokeRect(104, 104, 304, 304);
  ctx.strokeRect(176, 176, 160, 160);
  ctx.beginPath();
  ctx.moveTo(104, 104); ctx.lineTo(176, 176);
  ctx.moveTo(408, 104); ctx.lineTo(336, 176);
  ctx.moveTo(104, 408); ctx.lineTo(176, 336);
  ctx.moveTo(408, 408); ctx.lineTo(336, 336);
  ctx.stroke();
  return cnv;
}

const mpLoadImage = src =>
  new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("MetallicPaint: failed to load image"));
    img.src = src;
  });

const mpDrawImageSource = async src => {
  try {
    const img = await mpLoadImage(src);
    let width = img.naturalWidth || img.width || MP_MAX_SIDE;
    let height = img.naturalHeight || img.height || MP_MAX_SIDE;
    const longest = Math.max(width, height);
    const fit = clampNum(1024 / longest, 1, MP_MAX_SIDE / longest);
    width = Math.max(1, Math.round(width * fit));
    height = Math.max(1, Math.round(height * fit));
    const cnv = document.createElement("canvas");
    cnv.width = width;
    cnv.height = height;
    const ctx = cnv.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, width, height);
    const data = ctx.getImageData(0, 0, width, height);

    let transparentCount = 0;
    for (let i = 3; i < data.data.length; i += 4) {
      if (data.data[i] < 245) transparentCount++;
    }

    if (transparentCount < width * height * 0.02) {
      let br = 0, bg = 0, bb = 0, n = 0;
      const sample = idx => {
        br += data.data[idx * 4];
        bg += data.data[idx * 4 + 1];
        bb += data.data[idx * 4 + 2];
        n++;
      };
      for (let x = 0; x < width; x++) {
        sample(x);
        sample((height - 1) * width + x);
      }
      for (let y = 0; y < height; y++) {
        sample(y * width);
        sample(y * width + width - 1);
      }
      br /= n; bg /= n; bb /= n;
      for (let i = 0; i < data.data.length; i += 4) {
        const diff = Math.max(
          Math.abs(data.data[i] - br),
          Math.abs(data.data[i + 1] - bg),
          Math.abs(data.data[i + 2] - bb)
        );
        data.data[i + 3] = Math.round(clampNum((diff - 22) / 48, 0, 1) * 255);
      }
      ctx.putImageData(data, 0, 0);
    }
    return cnv;
  } catch {
    return createFallbackHypercubeCanvas();
  }
};

const mpNextTask = () =>
  new Promise(resolve => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => {
      ch.port1.close();
      resolve();
    };
    ch.port2.postMessage(0);
  });

const mpPreparePoisson = (mask, width, height) => {
  const interior = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!mask[i]) continue;
      const boundary =
        x === 0 || y === 0 || x === width - 1 || y === height - 1 ||
        !mask[i - 1] || !mask[i + 1] || !mask[i - width] || !mask[i + width] ||
        !mask[i - width - 1] || !mask[i - width + 1] || !mask[i + width - 1] || !mask[i + width + 1];
      if (!boundary) interior.push(i);
    }
  }
  const field = new Float32Array(width * height);
  const red = [];
  const black = [];
  interior.forEach(i => (((i % width) + Math.floor(i / width)) % 2 === 0 ? red.push(i) : black.push(i)));
  const relax = list => {
    for (let k = 0; k < list.length; k++) {
      const i = list[k];
      const sum = field[i + 1] + field[i - 1] + field[i - width] + field[i + width];
      field[i] = 1.9 * ((0.01 + sum) / 4) - 0.9 * field[i];
    }
  };
  const peak = () => {
    let top = 0;
    interior.forEach(i => {
      if (field[i] > top) top = field[i];
    });
    return top || 1;
  };
  return { field, red, black, relax, peak };
};

const mpSolvePoisson = async (mask, width, height, live) => {
  const { field, red, black, relax, peak } = mpPreparePoisson(mask, width, height);
  await mpNextTask();
  if (!live()) return null;
  const batch = clampNum(Math.floor(MP_RELAX_BUDGET / Math.max(1, red.length + black.length)), 1, 8);
  for (let iteration = 0; iteration < 40; iteration++) {
    relax(red);
    relax(black);
    if (iteration % batch === batch - 1 && iteration < 39) {
      await mpNextTask();
      if (!live()) return null;
    }
  }
  return { field, peak: peak() };
};

const mpReadMask = (source, workW, workH) => {
  const small = document.createElement("canvas");
  small.width = workW;
  small.height = workH;
  const smallCtx = small.getContext("2d", { willReadFrequently: true });
  smallCtx.drawImage(source, 0, 0, workW, workH);
  const smallData = smallCtx.getImageData(0, 0, workW, workH).data;
  const mask = new Uint8Array(workW * workH);
  for (let i = 0; i < mask.length; i++) mask[i] = smallData[i * 4 + 3] > 20 ? 1 : 0;
  return { small, smallCtx, mask };
};

const mpDrawDepth = async ({ small, smallCtx, mask }, { field, peak }, workW, workH, width, height, live) => {
  const gradient = smallCtx.createImageData(workW, workH);
  for (let i = 0; i < mask.length; i++) {
    const p = i * 4;
    const value = mask[i] ? 255 * (1 - field[i] / peak) : 255;
    gradient.data[p] = value;
    gradient.data[p + 1] = value;
    gradient.data[p + 2] = value;
    gradient.data[p + 3] = mask[i] ? 255 : 0;
  }
  smallCtx.putImageData(gradient, 0, 0);

  const out = document.createElement("canvas");
  out.width = width;
  out.height = height;
  const outCtx = out.getContext("2d", { willReadFrequently: true });
  outCtx.imageSmoothingEnabled = true;
  outCtx.imageSmoothingQuality = "high";
  if (width <= workW || height <= workH) {
    outCtx.drawImage(small, 0, 0, workW, workH, 0, 0, width, height);
    return outCtx.getImageData(0, 0, width, height);
  }
  const image = outCtx.createImageData(width, height);
  const rows = Math.max(1, Math.floor(MP_STRIP_PIXELS / width));
  for (let y = 0; y < height; y += rows) {
    const strip = Math.min(rows, height - y);
    outCtx.save();
    outCtx.beginPath();
    outCtx.rect(0, y, width, strip);
    outCtx.clip();
    outCtx.drawImage(small, 0, 0, workW, workH, 0, 0, width, height);
    outCtx.restore();
    image.data.set(outCtx.getImageData(0, y, width, strip).data, y * width * 4);
    if (y + strip < height) {
      await mpNextTask();
      if (!live()) return null;
    }
  }
  return image;
};

const mpPackChannels = async (result, source, width, height, live) => {
  const original = source.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, width, height).data;
  const bounds = [width, height, -1, -1];
  const rows = Math.max(1, Math.floor(MP_STRIP_PIXELS / width));
  for (let y = 0, i = 0; y < height; y++) {
    if (y && y % rows === 0) {
      await mpNextTask();
      if (!live()) return null;
    }
    for (let x = 0; x < width; x++, i += 4) {
      const alpha = original[i + 3];
      if (alpha === 0) {
        result.data[i] = 255;
        result.data[i + 1] = 0;
      } else {
        result.data[i] = result.data[i + 3] === 0 ? 0 : result.data[i];
        result.data[i + 1] = alpha;
        if (x < bounds[0]) bounds[0] = x;
        if (x > bounds[2]) bounds[2] = x;
        if (y < bounds[1]) bounds[1] = y;
        bounds[3] = y;
      }
      result.data[i + 2] = 255;
      result.data[i + 3] = 255;
    }
  }
  return bounds;
};

const mpProcessShape = async (source, live) => {
  await mpNextTask();
  if (!live()) return null;
  const width = source.width;
  const height = source.height;
  const fit = MP_WORKING_SIZE / Math.min(width, height);
  const workW = Math.max(2, Math.round(width * fit));
  const workH = Math.max(2, Math.round(height * fit));
  const work = mpReadMask(source, workW, workH);
  await mpNextTask();
  if (!live()) return null;
  const solved = await mpSolvePoisson(work.mask, workW, workH, live);
  if (!solved) return null;
  await mpNextTask();
  if (!live()) return null;
  const image = await mpDrawDepth(work, solved, workW, workH, width, height, live);
  if (!image) return null;
  await mpNextTask();
  if (!live()) return null;
  const bounds = await mpPackChannels(image, source, width, height, live);
  if (!bounds) return null;
  return { image, bounds };
};

function mountMetallicPaint(container, opts = {}) {
  if (!container) return () => {};
  container.classList.add("metallic-paint");
  const canvas = document.createElement("canvas");
  canvas.className = "metallic-paint-canvas";
  container.appendChild(canvas);

  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false });
  if (!gl) {
    canvas.remove();
    return () => {};
  }

  const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  const settings = {
    imageSrc: opts.imageSrc ?? "./logo.png",
    tint: mpParseColor(opts.color ?? "#bae6fd", [0.73, 0.9, 0.99, 1]),
    back: mpParseColor(opts.backgroundColor ?? "transparent", [0, 0, 0, 0]),
    density: clampNum(opts.density ?? 2.2, 0.5, 12),
    softness: clampNum(opts.softness ?? 0.12, 0, 1),
    dispersion: clampNum(opts.dispersion ?? 0.35, -1, 1),
    distortion: clampNum(opts.distortion ?? 0.08, 0, 1),
    edgeBend: clampNum(opts.edgeBend ?? 0.65, 0, 1),
    angle: opts.angle ?? 70,
    speed: opts.speed ?? 1.2,
    scale: Math.max(0.05, opts.scale ?? 0.95),
    rotation: opts.rotation ?? 0,
    mouseTilt: clampNum(opts.mouseTilt ?? 0.65, 0, 1.5),
    lightMode: opts.lightMode ?? false,
    intro: opts.intro ?? true,
    paused: opts.paused ?? false,
    dpr: opts.dpr
  };

  const mpState = {
    raf: 0,
    last: 0,
    time: 0,
    visible: true,
    pending: false,
    hasImage: false,
    imageAspect: 1,
    imageWidth: 1,
    imageHeight: 1,
    bounds: null,
    width: 0,
    height: 0,
    revealStart: -1,
    reveal: settings.intro && !reduce ? 0 : 1,
    tiltX: 0,
    tiltY: 0,
    velocityX: 0,
    velocityY: 0,
    targetX: 0,
    targetY: 0,
    alive: true
  };

  const onContextLost = e => {
    e.preventDefault();
    mpState.alive = false;
    cancelAnimationFrame(mpState.raf);
  };
  canvas.addEventListener("webglcontextlost", onContextLost, false);

  const vs = safeCreateShader(gl, gl.VERTEX_SHADER, MP_VERTEX);
  const fs = safeCreateShader(gl, gl.FRAGMENT_SHADER, MP_FRAGMENT);
  const program = gl.createProgram();
  if (!vs || !fs || !program) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    if (program) gl.deleteProgram(program);
    canvas.remove();
    return () => {};
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    canvas.remove();
    return () => {};
  }

  gl.useProgram(program);
  const uniforms = {};
  const uCount = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < uCount; i++) {
    const info = gl.getActiveUniform(program, i);
    if (info) uniforms[info.name] = gl.getUniformLocation(program, info.name);
  }
  gl.uniform1i(uniforms.u_image, 0);

  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const texture = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 0, 255, 255]));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

  const resize = () => {
    const rect = container.getBoundingClientRect();
    let ratio = Math.min(settings.dpr ?? window.devicePixelRatio ?? 1, 2);
    const pixels = rect.width * rect.height * ratio * ratio;
    if (pixels > MP_MAX_PIXELS) ratio *= Math.sqrt(MP_MAX_PIXELS / pixels);
    const w = Math.max(1, Math.round(rect.width * ratio));
    const h = Math.max(1, Math.round(rect.height * ratio));
    if (w === mpState.width && h === mpState.height) return;
    mpState.width = w;
    mpState.height = h;
    canvas.width = w;
    canvas.height = h;
    gl.viewport(0, 0, w, h);
  };

  const draw = () => {
    if (mpState.pending || !mpState.hasImage) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return;
    }
    gl.useProgram(program);
    gl.uniform2f(uniforms.u_resolution, mpState.width, mpState.height);
    gl.uniform1f(uniforms.u_time, mpState.time);
    gl.uniform1f(uniforms.u_imageAspect, mpState.imageAspect);
    gl.uniform1f(uniforms.u_scale, settings.scale);
    gl.uniform1f(uniforms.u_rotation, settings.rotation);
    gl.uniform4f(uniforms.u_colorBack, settings.back[0], settings.back[1], settings.back[2], settings.back[3]);
    gl.uniform4f(uniforms.u_colorTint, settings.tint[0], settings.tint[1], settings.tint[2], settings.tint[3]);
    gl.uniform1f(uniforms.u_softness, settings.softness);
    gl.uniform1f(uniforms.u_repetition, settings.density);
    gl.uniform1f(uniforms.u_shiftRed, settings.dispersion);
    gl.uniform1f(uniforms.u_shiftBlue, settings.dispersion);
    gl.uniform1f(uniforms.u_distortion, settings.distortion);
    gl.uniform1f(uniforms.u_contour, settings.edgeBend);
    gl.uniform1f(uniforms.u_angle, settings.angle);
    gl.uniform2f(uniforms.u_tilt, mpState.tiltX, mpState.tiltY);
    gl.uniform1f(uniforms.u_reveal, mpState.reveal);
    gl.uniform1f(uniforms.u_light, settings.lightMode ? 1 : 0);

    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindVertexArray(vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };

  const wake = () => {
    // A paused logo ignores pointer/resize nudges; its one-off draw still runs.
    if (settings.paused) return;
    if (!mpState.raf && mpState.alive && mpState.visible) {
      mpState.raf = requestAnimationFrame(frame);
    }
  };

  function frame(now) {
    mpState.raf = 0;
    if (!mpState.alive) return;
    const dt = mpState.last ? Math.min(0.05, (now - mpState.last) / 1000) : 1 / 60;
    mpState.last = now;
    const moving = !settings.paused && !reduce && settings.speed !== 0;
    if (moving) mpState.time += dt * settings.speed;

    let busy = moving;
    if (mpState.reveal < 1 && !mpState.pending) {
      if (mpState.revealStart < 0) mpState.revealStart = now;
      const progress = clampNum((now - mpState.revealStart) / 1600, 0, 1);
      mpState.reveal = 1 - (1 - progress) ** 3;
      if (moving) mpState.time += dt * 2.4 * (1 - progress) ** 2;
      busy = true;
    }

    const stiffness = 60;
    const damping = 14;
    const steps = Math.max(1, Math.ceil(dt / (1 / 240)));
    const h = dt / steps;
    for (let i = 0; i < steps; i++) {
      mpState.velocityX += (stiffness * (mpState.targetX * settings.mouseTilt - mpState.tiltX) - damping * mpState.velocityX) * h;
      mpState.velocityY += (stiffness * (mpState.targetY * settings.mouseTilt - mpState.tiltY) - damping * mpState.velocityY) * h;
      mpState.tiltX += mpState.velocityX * h;
      mpState.tiltY += mpState.velocityY * h;
    }
    if (
      Math.abs(mpState.targetX * settings.mouseTilt - mpState.tiltX) > 0.0005 ||
      Math.abs(mpState.targetY * settings.mouseTilt - mpState.tiltY) > 0.0005 ||
      Math.abs(mpState.velocityX) + Math.abs(mpState.velocityY) > 0.0005
    ) {
      busy = true;
    }

    draw();
    if (busy && mpState.visible) mpState.raf = requestAnimationFrame(frame);
    else mpState.last = 0;
  }

  const uploadShape = shape => {
    mpState.pending = false;
    gl.bindTexture(gl.TEXTURE_2D, texture);
    if (shape && shape.bounds[2] >= shape.bounds[0]) {
      const data = shape.image;
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, data);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      mpState.imageAspect = data.width / data.height;
      mpState.imageWidth = data.width;
      mpState.imageHeight = data.height;
      mpState.bounds = shape.bounds;
      mpState.hasImage = true;
    } else {
      mpState.hasImage = false;
    }
    draw();
    wake();
  };

  const updateTiltFromClient = (clientX, clientY) => {
    const rect = container.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    mpState.targetX = clampNum(((clientX - rect.left) / rect.width) * 2 - 1, -1.2, 1.2);
    mpState.targetY = clampNum(((clientY - rect.top) / rect.height) * 2 - 1, -1.2, 1.2);
    wake();
  };

  const onPointerMove = e => updateTiltFromClient(e.clientX, e.clientY);
  const onTouchMove = e => {
    if (e.touches?.length) updateTiltFromClient(e.touches[0].clientX, e.touches[0].clientY);
  };

  const ro = new ResizeObserver(() => {
    resize();
    draw();
    wake();
  });
  ro.observe(container);

  window.addEventListener("pointermove", onPointerMove, { passive: true });
  window.addEventListener("touchmove", onTouchMove, { passive: true });

  resize();
  draw();

  if (settings.imageSrc) {
    mpState.pending = true;
    mpDrawImageSource(settings.imageSrc)
      .then(cnv => (mpState.alive && cnv ? mpProcessShape(cnv, () => mpState.alive) : null))
      .then(async shape => {
        if (!mpState.alive) return;
        if (shape && shape.bounds[2] >= shape.bounds[0]) {
          uploadShape(shape);
        } else {
          const fallback = await mpProcessShape(createFallbackHypercubeCanvas(), () => mpState.alive);
          if (mpState.alive) uploadShape(fallback);
        }
      })
      .catch(async () => {
        if (!mpState.alive) return;
        const fallback = await mpProcessShape(createFallbackHypercubeCanvas(), () => mpState.alive);
        if (mpState.alive) uploadShape(fallback);
      });
  }

  const destroy = () => {
    mpState.alive = false;
    cancelAnimationFrame(mpState.raf);
    ro.disconnect();
    canvas.removeEventListener("webglcontextlost", onContextLost);
    window.removeEventListener("pointermove", onPointerMove);
    window.removeEventListener("touchmove", onTouchMove);
    gl.deleteTexture(texture);
    gl.deleteBuffer(vbo);
    gl.deleteVertexArray(vao);
    gl.deleteProgram(program);
    canvas.remove();
  };
  // Lets a caller freeze the logo (no frames, no CPU) without losing the
  // uploaded image, so showing it again is instant instead of a re-render.
  destroy.setPaused = paused => {
    settings.paused = !!paused;
    if (paused) {
      cancelAnimationFrame(mpState.raf);
      mpState.raf = 0;
      mpState.last = 0;
      return;
    }
    // The canvas had no area while hidden; size it now, before the first frame.
    resize();
    draw();
    wake();
  };
  return destroy;
}

// Status line (plain elapsed timer)
const fmtElapsed = sec => (sec < 60 ? `${sec.toFixed(1)}s` : `${Math.floor(sec / 60)}m ${(sec % 60).toFixed(1)}s`);

function createStatusLine({ working = true, elapsedSec = 0 } = {}) {
  const root = document.createElement("div");
  root.className = "status-line";
  root.setAttribute("role", "status");
  root.toggleAttribute("data-working", working);
  const label = document.createElement("span");
  label.className = "status-line__label";
  const timer = document.createElement("span");
  timer.className = "status-line__timer";
  root.append(label, timer);

  let startedAt = performance.now();
  let interval = 0;
  const elapsed = () => (performance.now() - startedAt) / 1000;

  if (working) {
    label.textContent = "Working";
    timer.textContent = fmtElapsed(0);
    interval = setInterval(() => { timer.textContent = fmtElapsed(elapsed()); }, 100);
  } else {
    label.textContent = "Done in";
    timer.textContent = fmtElapsed(elapsedSec);
  }

  return {
    element: root,
    getElapsed: () => Number(elapsed().toFixed(1)),
    setLabel(text) {
      if (root.hasAttribute("data-working")) label.textContent = text;
    },
    settle(finalSec) {
      clearInterval(interval);
      root.removeAttribute("data-working");
      label.textContent = "Done in";
      timer.textContent = fmtElapsed(typeof finalSec === "number" && !Number.isNaN(finalSec) ? finalSec : elapsed());
    }
  };
}


// Promptbar controller
const PB_SOURCES = [
  { key: "image", name: "Photo", description: "One image, sent with your message", action: "image" },
  { key: "docs", name: "Documents", description: "PDF, DOCX, text, code", action: "docs" }
];
const PB_COMMANDS = [
  { key: "summarize", name: "/summarize", description: "Digest the thread so far", withText: "Summarize the following in 3 to 5 short bullet points:", bare: "Summarize our conversation so far in 3 to 5 short bullet points." },
  { key: "compare", name: "/compare", description: "Two options side by side", withText: "Compare these two options side by side, listing pros and cons for each:", bare: "Compare the two options we have been discussing side by side, with pros and cons for each." },
  { key: "draft", name: "/draft", description: "Write a first version", withText: "Write a first draft of the following:", bare: "Write a first draft based on what we have discussed." },
  { key: "explain", name: "/explain", description: "A plain-language walkthrough", withText: "Explain the following in plain language, step by step:", bare: "Explain the last answer in plain language, step by step." },
  { key: "tasks", name: "/tasks", description: "Turn this into a to-do list", withText: "Turn the following into a clear numbered to-do list:", bare: "Turn what we have discussed into a clear numbered to-do list." }
];
function mountPromptBar(mountEl, { onSend, onStop, onAttach, onMic }) {
  if (!mountEl) return null;
  mountEl.innerHTML = `
    <div class="prompt-bar" id="pbRoot">
      <div class="prompt-bar__menu" id="pbMenu" role="listbox" style="display:none;"></div>
      <div class="prompt-bar__field" id="pbField">
        <textarea class="prompt-bar__input" id="pbInput" rows="1" placeholder="Ask anything (@ sources, / commands)" aria-label="Prompt"></textarea>
        <div class="prompt-bar__bar">
          <button type="button" class="prompt-bar__tool" id="pbPlusBtn" aria-label="Add files and sources" title="Sources & Files">+</button>
          <span class="prompt-bar__spacer"></span>
          <button type="button" class="prompt-bar__tool" id="pbMicBtn" aria-label="Start dictation" aria-pressed="false" title="Dictate">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/></svg>
          </button>
          <button type="button" class="prompt-bar__send" id="pbSendBtn" disabled aria-label="Send">
            <svg class="prompt-bar__glyph" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="2" stroke-linejoin="round">
              <path id="pbGlyphPath" d="M12 4.5L18.5 11L14.25 11L14.25 19.5L9.75 19.5L9.75 11L5.5 11Z" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  `;

  const pbRoot = mountEl.querySelector("#pbRoot");
  const pbMenu = mountEl.querySelector("#pbMenu");
  const pbField = mountEl.querySelector("#pbField");
  const pbInput = mountEl.querySelector("#pbInput");
  const pbPlusBtn = mountEl.querySelector("#pbPlusBtn");
  const pbSendBtn = mountEl.querySelector("#pbSendBtn");
  const pbMicBtn = mountEl.querySelector("#pbMicBtn");
  const pbGlyphPath = mountEl.querySelector("#pbGlyphPath");

  let menuKind = null;
  let activeIdx = 0;
  const lastIndexByKind = { at: 0, slash: 0 };
  let busy = false;
  let hasAttachment = false;
  let listening = false;
  let dismissed = false;

  const updateSendState = () => {
    const armed = busy || pbInput.value.trim().length > 0 || hasAttachment;
    pbSendBtn.disabled = !armed;
    pbSendBtn.toggleAttribute("data-armed", armed);
    pbRoot.toggleAttribute("data-busy", busy);
    pbSendBtn.setAttribute("aria-label", busy ? "Stop" : "Send");
    pbGlyphPath.setAttribute(
      "d",
      busy ? "M6 6L18 6L18 18L6 18Z" : "M12 4.5L18.5 11L14.25 11L14.25 19.5L9.75 19.5L9.75 11L5.5 11Z"
    );
  };

  const closeMenu = () => {
    menuKind = null;
    pbMenu.style.display = "none";
    pbMenu.innerHTML = "";
    pbPlusBtn.removeAttribute("data-on");
  };

  const parseToken = text => {
    const m = /(^|\s)([@/])([\w-]*)$/.exec(text);
    if (!m) return null;
    return { kind: m[2] === "@" ? "at" : "slash", query: m[3].toLowerCase(), start: m.index + m[1].length };
  };

  const glideToIndex = idx => {
    const rows = [...pbMenu.querySelectorAll(".prompt-bar__row")];
    const indicator = pbMenu.querySelector(".prompt-bar__glide-indicator");
    if (!rows.length || !indicator) return;
    activeIdx = clampNum(idx, 0, rows.length - 1);
    if (menuKind) lastIndexByKind[menuKind] = activeIdx;
    rows.forEach((r, i) => r.setAttribute("data-active", String(i === activeIdx)));
    const targetRow = rows[activeIdx];
    indicator.style.transform = `translateY(${targetRow.offsetTop - 6}px)`;
    indicator.style.height = `${targetRow.offsetHeight}px`;
  };

  const renderMenu = (kind, queryStr = "") => {
    menuKind = kind;
    pbMenu.style.display = "block";
    pbMenu.setAttribute("data-kind", kind);
    pbPlusBtn.toggleAttribute("data-on", kind === "at");

    const items = kind === "at"
      ? PB_SOURCES.filter(s => s.name.toLowerCase().includes(queryStr))
      : PB_COMMANDS.filter(c => c.name.replace(/^\//, "").toLowerCase().startsWith(queryStr));

    if (!items.length) {
      pbMenu.innerHTML = `<div class="prompt-bar__empty">No matches for “${escapeHtml(queryStr)}”</div>`;
      return;
    }

    const startIdx = Math.min(lastIndexByKind[kind] ?? 0, items.length - 1);

    pbMenu.innerHTML = `
      <div class="prompt-bar__glide-indicator" aria-hidden="true"></div>
      ${items.map((row, idx) => `
        <button type="button" class="prompt-bar__row" role="option" data-idx="${idx}" data-active="${idx === startIdx}">
          <span class="prompt-bar__row-name">${escapeHtml(row.name)}</span>
          ${row.description ? `<span class="prompt-bar__row-tag">${escapeHtml(row.description)}</span>` : ""}
        </button>
      `).join("")}
    `;

    glideToIndex(startIdx);

    pbMenu.querySelectorAll(".prompt-bar__row").forEach((btn, idx) => {
      btn.addEventListener("pointerenter", () => glideToIndex(idx));
      btn.addEventListener("click", () => {
        const chosen = items[idx];
        const tok = parseToken(pbInput.value);
        const head = tok ? pbInput.value.slice(0, tok.start) : pbInput.value;
        lastIndexByKind[kind] = idx;
        if (chosen.action) {
          pbInput.value = head;
          closeMenu();
          onAttach?.(chosen.action);
        } else {
          pbInput.value = `${head}${chosen.name} `;
          closeMenu();
        }
        autoResizeInput();
        updateSendState();
        pbInput.focus();
      });
    });
  };

  const autoResizeInput = () => {
    pbInput.style.height = "0px";
    pbInput.style.height = `${Math.min(pbInput.scrollHeight, 22 * 5)}px`;
  };

  const triggerSend = () => {
    if (busy) {
      onStop?.();
      return;
    }
    const text = pbInput.value.trim();
    if (!text && !hasAttachment) return;
    onSend?.(text);
    pbInput.value = "";
    autoResizeInput();
    dismissed = false;
    closeMenu();
    updateSendState();
  };

  pbInput.addEventListener("input", () => {
    dismissed = false;
    autoResizeInput();
    updateSendState();
    const tok = !dismissed ? parseToken(pbInput.value) : null;
    if (tok) renderMenu(tok.kind, tok.query);
    else if (menuKind === "at" || menuKind === "slash") closeMenu();
  });

  pbInput.addEventListener("keydown", e => {
    if (menuKind) {
      const rows = pbMenu.querySelectorAll(".prompt-bar__row");
      if (e.key === "ArrowDown" && rows.length) {
        e.preventDefault();
        glideToIndex((activeIdx + 1) % rows.length);
        return;
      }
      if (e.key === "ArrowUp" && rows.length) {
        e.preventDefault();
        glideToIndex((activeIdx - 1 + rows.length) % rows.length);
        return;
      }
      if (e.key === "Enter" && !e.shiftKey && rows[activeIdx]) {
        e.preventDefault();
        rows[activeIdx].click();
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        dismissed = true;
        closeMenu();
        return;
      }
    }
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); triggerSend(); }
  });

  pbPlusBtn.addEventListener("click", () => (menuKind === "at" ? closeMenu() : renderMenu("at", "")));
  pbSendBtn.addEventListener("click", triggerSend);
  pbMicBtn.addEventListener("click", () => onMic?.(listening));
  pbField.addEventListener("click", e => { if (e.target === pbField) pbInput.focus(); });
  document.addEventListener("pointerdown", e => { if (!pbRoot.contains(e.target)) closeMenu(); });

  return {
    getText() { return pbInput.value; },
    setBusy(val) { busy = !!val; updateSendState(); },
    setHasAttachment(val) { hasAttachment = !!val; updateSendState(); },
    setDictationState(val) {
      listening = !!val;
      pbMicBtn.toggleAttribute("data-on", listening);
      pbMicBtn.setAttribute("aria-pressed", String(listening));
      pbMicBtn.setAttribute("aria-label", listening ? "Stop dictation" : "Start dictation");
      if (listening) closeMenu();
      pbInput.placeholder = listening ? "Listening…" : "Ask anything (@ sources, / commands)";
    },
    setText(txt) {
      pbInput.value = String(txt ?? "");
      autoResizeInput();
      updateSendState();
      pbInput.focus();
      pbInput.setSelectionRange(pbInput.value.length, pbInput.value.length);
    },
    destroy() { closeMenu(); }
  };
}

// App state, file handling & chat engine
function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

/* ---------- Documents: parsing, storage and retrieval ---------- */
const DOC_LIMITS = {
  perMessage: 5,
  perChat: 10,
  textBytes: 2 * 1024 * 1024,
  binaryBytes: 15 * 1024 * 1024,
  imageBytes: 6 * 1024 * 1024,
  charsPerDoc: 300000
};
// Moondream2 has a short (~2k token) context, so everything injected into a prompt is capped.
const DOC_CONTEXT_CHARS = 2400;
const HISTORY_TURNS = 4;
const HISTORY_CHARS = 450;
const DOCX_EXT = /\.docx$/i;
const TEXT_EXT = /\.(txt|md|markdown|py|js|mjs|ts|tsx|jsx|c|cc|cpp|h|hpp|java|kt|go|rs|rb|php|cs|swift|sh|bash|html|htm|css|scss|json|jsonl|csv|tsv|sql|xml|yml|yaml|toml|ini|cfg|log|tex|r|ipynb)$/i;
const GENERIC_DOC_RE = /\b(summari[sz]e|summary|overview|tl;?dr|analy[sz]e|review|main points?|key points?|attached|this (document|file|pdf|doc|paper|report|code|text|notes?)|the (document|file|pdf|doc|paper|report|notes?)|what('?s| is) (it|this) about)\b/i;
const newDocId = () => `doc_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
const clip = (s, n) => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s);

/* Readers load from vendor/, which ships with the site; the CDN entries are
   only a fallback for a checkout where the vendored bundles are missing. */
const PDFJS_SOURCES = [
  { mod: "./vendor/pdf.min.mjs", worker: "./vendor/pdf.worker.min.mjs" },
  {
    mod: "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs",
    worker: "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs"
  }
];
const MAMMOTH_SOURCES = [
  "./vendor/mammoth.browser.min.js",
  "https://cdn.jsdelivr.net/npm/mammoth@1.8.0/mammoth.browser.min.js"
];

let pdfjsPromise = null;
function loadPdfjs() {
  if (!pdfjsPromise) {
    pdfjsPromise = (async () => {
      for (const source of PDFJS_SOURCES) {
        try {
          const mod = await import(source.mod);
          mod.GlobalWorkerOptions.workerSrc = new URL(source.worker, import.meta.url).href;
          return mod;
        } catch {
          /* try the next source */
        }
      }
      throw new Error("couldn't load the PDF reader");
    })().catch(err => {
      pdfjsPromise = null;
      throw err instanceof Error ? err : new Error("couldn't load the PDF reader");
    });
  }
  return pdfjsPromise;
}

let mammothPromise = null;
function loadMammoth() {
  if (window.mammoth) return Promise.resolve(window.mammoth);
  if (!mammothPromise) {
    mammothPromise = MAMMOTH_SOURCES.reduce(
      (chain, src) => chain.catch(() => new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = new URL(src, import.meta.url).href;
        s.onload = () => (window.mammoth ? resolve(window.mammoth) : reject(new Error("no reader")));
        s.onerror = () => reject(new Error("no reader"));
        document.head.appendChild(s);
      })),
      Promise.reject(new Error("no reader"))
    );
    mammothPromise = mammothPromise.catch(() => {
      mammothPromise = null;
      throw new Error("couldn't load the DOCX reader");
    });
  }
  return mammothPromise;
}

async function extractPdfText(file) {
  const pdfjs = await loadPdfjs();
  const data = new Uint8Array(await file.arrayBuffer());
  let pdf;
  try {
    pdf = await pdfjs.getDocument({ data }).promise;
  } catch (err) {
    if (err?.name === "PasswordException") throw new Error("password-protected PDF");
    throw new Error("not a readable PDF");
  }
  try {
    let out = "";
    for (let p = 1; p <= pdf.numPages && out.length < DOC_LIMITS.charsPerDoc; p++) {
      const page = await pdf.getPage(p);
      const content = await page.getTextContent();
      const lines = [];
      let line = "";
      for (const item of content.items) {
        if (typeof item.str !== "string") continue;
        line += item.str;
        if (item.hasEOL) {
          lines.push(line);
          line = "";
        }
      }
      if (line) lines.push(line);
      out += `${lines.join("\n")}\n\n`;
    }
    return out;
  } finally {
    pdf.destroy();
  }
}

async function extractDocxText(file) {
  const mammoth = await loadMammoth();
  try {
    const { value } = await mammoth.extractRawText({ arrayBuffer: await file.arrayBuffer() });
    return value;
  } catch {
    throw new Error("not a readable DOCX");
  }
}

async function readDocumentText(file) {
  const name = file.name || "";
  if (PDF_EXT.test(name) || file.type === "application/pdf") {
    if (file.size > DOC_LIMITS.binaryBytes) throw new Error("larger than 15 MB");
    return { kind: "pdf", text: await extractPdfText(file) };
  }
  if (DOCX_EXT.test(name)) {
    if (file.size > DOC_LIMITS.binaryBytes) throw new Error("larger than 15 MB");
    return { kind: "docx", text: await extractDocxText(file) };
  }
  if (TEXT_EXT.test(name) || (file.type || "").startsWith("text/")) {
    if (file.size > DOC_LIMITS.textBytes) throw new Error("larger than 2 MB");
    const text = await file.text();
    if (text.includes("\u0000")) throw new Error("looks like a binary file");
    return { kind: "text", text };
  }
  throw new Error("unsupported type (use PDF, DOCX, text or code)");
}

function normalizeDocText(text) {
  return String(text)
    .replace(/\r\n?/g, "\n")
    .replace(/\u0000/g, "")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/* Documents are indexed the first time a question is asked: their chunks are
   embedded on the user's own backend, so a question that shares no words with
   the text can still find the right passage. Without embeddings (older backend,
   no tunnel) ranking falls back to the keyword score alone. */
const EMBED_BATCH = 48;
const EMBED_TIMEOUT_MS = 15000;

async function embedTexts(texts) {
  if (!Array.isArray(texts) || !texts.length) return null;
  const base = normalizeTunnelUrl(appState.deployedTunnelUrl || $("tunnelUrl")?.value);
  if (!base) return null;
  const vectors = [];
  for (let i = 0; i < texts.length; i += EMBED_BATCH) {
    const batch = texts.slice(i, i + EMBED_BATCH);
    const res = await fetch(`${base}/embed`, {
      method: "POST",
      headers: requestHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ texts: batch }),
      signal: AbortSignal.timeout(EMBED_TIMEOUT_MS)
    });
    if (!res.ok) throw new Error(`embed HTTP ${res.status}`);
    const data = await res.json();
    const got = Array.isArray(data?.vectors) ? data.vectors : [];
    if (got.length !== batch.length) throw new Error("embedding count mismatch");
    for (const vector of got) vectors.push(Float32Array.from(vector));
  }
  return vectors;
}

/* Embeds documents that have no vectors yet and writes them back, so each file
   is indexed once. Any failure leaves the document on keyword search. */
async function indexSessionDocs(sid, docs) {
  const todo = docs.filter(d => Array.isArray(d.chunks) && d.chunks.length && !(d.vectors && d.vectors.length === d.chunks.length));
  if (!todo.length) return;
  try {
    for (const doc of todo) {
      const vectors = await embedTexts(doc.chunks);
      if (!vectors) return;
      doc.vectors = vectors;
    }
    await saveSessionDocs(sid, docs);
  } catch {
    /* no embeddings: keyword ranking still works */
  }
}

async function questionVector(text) {
  try {
    const vectors = await embedTexts([clip(String(text || ""), 4000)]);
    return vectors?.[0] || null;
  } catch {
    return null;
  }
}

// Picks the chunks most relevant to the question, within a character budget.
function retrieveDocContext(docs, query, budget, justAttached, vector = null) {
  const items = [];
  docs.forEach((d, di) => (d.chunks || []).forEach((text, ci) => {
    items.push({ di, ci, name: d.name, text, vector: d.vectors?.[ci] || null });
  }));
  if (!items.length) return { text: "", used: [] };

  // Nothing matched. Only fall back to the start of the documents when the user is clearly
  // talking about them (just attached, or "summarize this"); otherwise leave them out.
  const fallback = justAttached || GENERIC_DOC_RE.test(query);
  const { chosen } = rankChunks(items, query, { budget, queryVector: vector, fallback });
  const names = [...new Set(chosen.map(c => c.name))];
  const text = names
    .map(n => `[${n}]\n${chosen.filter(c => c.name === n).map(c => c.text).join("\n…\n")}`)
    .join("\n\n");
  return { text, used: names };
}

/* Per-chat document store (IndexedDB, with an in-memory cache). Not synced to the cloud. */
const docCache = new Map();

function openDocDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("tesseract_docs", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("docs", { keyPath: "sid" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function docDbRun(mode, fn) {
  const db = await openDocDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("docs", mode);
    const req = fn(tx.objectStore("docs"));
    tx.oncomplete = () => {
      db.close();
      resolve(req?.result);
    };
    tx.onerror = tx.onabort = () => {
      db.close();
      reject(tx.error);
    };
  });
}

async function getSessionDocs(sid) {
  if (docCache.has(sid)) return docCache.get(sid);
  let docs = [];
  try {
    const row = await docDbRun("readonly", store => store.get(sid));
    docs = row?.docs || [];
  } catch {}
  docCache.set(sid, docs);
  return docs;
}

async function saveSessionDocs(sid, docs) {
  docCache.set(sid, docs);
  try {
    await docDbRun("readwrite", store => store.put({ sid, docs }));
  } catch {
    showNotice("Documents won't survive a reload (browser storage unavailable)", 6000);
  }
}

async function deleteSessionDocs(sid) {
  docCache.delete(sid);
  try {
    await docDbRun("readwrite", store => store.delete(sid));
  } catch {}
}

/* ---------- Attachments (composer tray) ---------- */
function clearAttachedFile() {
  appState.pendingDocs = [];
  appState.pendingImage = null;
  if ($("fileInput")) $("fileInput").value = "";
  if ($("docInput")) $("docInput").value = "";
  renderAttachmentTray();
}

function renderAttachmentTray() {
  const tray = $("attachmentTray");
  if (!tray) return;
  tray.textContent = "";

  const rows = [];
  if (appState.pendingImage) {
    const img = appState.pendingImage;
    rows.push({ thumb: img.dataUrl, name: img.name, meta: `${formatBytes(img.size)} · sent with your message`, remove: () => { appState.pendingImage = null; } });
  }
  for (const d of appState.pendingDocs) {
    rows.push({
      name: d.name,
      meta: d.loading ? "Reading…" : `${formatBytes(d.size)} · ${d.chars.toLocaleString("en-US")} characters${d.truncated ? " (trimmed)" : ""}`,
      remove: () => { appState.pendingDocs = appState.pendingDocs.filter(x => x !== d); }
    });
  }

  for (const row of rows) {
    const item = document.createElement("div");
    item.className = "attachment-item";
    if (row.thumb) {
      const thumb = document.createElement("img");
      thumb.className = "attachment-thumb visible";
      thumb.alt = "";
      thumb.src = row.thumb;
      item.appendChild(thumb);
    } else {
      const icon = document.createElement("span");
      icon.className = "attachment-doc-icon";
      icon.setAttribute("aria-hidden", "true");
      icon.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>';
      item.appendChild(icon);
    }
    const text = document.createElement("div");
    text.className = "attachment-text-group";
    const name = document.createElement("div");
    name.className = "attachment-name";
    name.textContent = row.name;
    const meta = document.createElement("div");
    meta.className = "attachment-meta";
    meta.textContent = row.meta;
    text.append(name, meta);
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "btn-remove-file";
    rm.setAttribute("aria-label", `Remove ${row.name}`);
    rm.innerHTML = "&times;";
    rm.onclick = () => {
      row.remove();
      renderAttachmentTray();
    };
    item.append(text, rm);
    tray.appendChild(item);
  }

  tray.classList.toggle("open", rows.length > 0);
  promptBarApi?.setHasAttachment(rows.length > 0);
}

async function handleImageSelected(file) {
  if ($("fileInput")) $("fileInput").value = "";
  if (!file) return;
  const okType = /^image\/(png|jpe?g|webp)$/.test(file.type) || IMAGE_EXTS.test(file.name);
  if (!okType) {
    showNotice("Use a PNG, JPG or WebP image", 6000);
    return;
  }
  if (file.size > DOC_LIMITS.imageBytes) {
    showNotice(`Image is larger than ${formatBytes(DOC_LIMITS.imageBytes)}`, 6000);
    return;
  }
  try {
    const dataUrl = await readAsDataUrl(file);
    appState.pendingImage = { name: file.name, size: file.size, dataUrl };
    renderAttachmentTray();
  } catch {
    showNotice("Unable to read that image", 6000);
  }
}

async function handleDocsSelected(fileList) {
  const files = Array.from(fileList || []);
  if ($("docInput")) $("docInput").value = "";
  if (!files.length) return;

  const sess = getActiveSession();
  const stored = sess ? (await getSessionDocs(sess.id)).length : 0;
  const pending = appState.pendingDocs.length;
  const room = Math.min(DOC_LIMITS.perMessage - pending, DOC_LIMITS.perChat - stored - pending);
  if (room <= 0) {
    showNotice(`Limit reached: ${DOC_LIMITS.perMessage} documents per message, ${DOC_LIMITS.perChat} per chat`, 6000);
    return;
  }

  const errors = [];
  if (files.length > room) errors.push(`only ${room} more allowed here, skipped ${files.length - room}`);

  await Promise.all(files.slice(0, room).map(async file => {
    if (appState.pendingDocs.some(d => d.name === file.name && d.size === file.size)) return;
    const stub = { id: newDocId(), name: file.name, size: file.size, loading: true };
    appState.pendingDocs.push(stub);
    renderAttachmentTray();
    try {
      const { kind, text } = await readDocumentText(file);
      const normalized = normalizeDocText(text);
      if (normalized.length < 10) throw new Error(kind === "pdf" ? "no text found (scanned PDF?)" : "no readable text");
      const clean = normalized.slice(0, DOC_LIMITS.charsPerDoc);
      Object.assign(stub, {
        loading: false,
        kind,
        chars: clean.length,
        truncated: normalized.length > clean.length,
        chunks: chunkText(clean)
      });
    } catch (err) {
      appState.pendingDocs = appState.pendingDocs.filter(d => d !== stub);
      errors.push(`${file.name}: ${err.message || "couldn't read it"}`);
    }
    renderAttachmentTray();
  }));

  if (errors.length) showNotice(errors[0] + (errors.length > 1 ? ` (+${errors.length - 1} more)` : ""), 7000);
}

/* ---------- Web search and prompt assembly ---------- */
function safeHttpUrl(value) {
  try {
    const u = new URL(String(value));
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : "";
  } catch {
    return "";
  }
}

const hostOf = url => {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
};

/* Web search runs on the backend, so the client only assembles document context. */
function buildPrompt({ question, docText }) {
  if (!docText) return question;
  return `Excerpts from the user's documents:\n${docText}\n\n`
    + `Answer using the excerpts above. If they do not contain the answer, say so.\n\n`
    + `Question: ${question}`;
}

function parseSlashCommand(text) {
  const m = String(text).match(/^\/(\w+)\b[ \t]*([\s\S]*)$/);
  const cmd = m && PB_COMMANDS.find(c => c.key === m[1].toLowerCase());
  return cmd ? { cmd, rest: m[2].trim() } : { cmd: null, rest: String(text).trim() };
}

function expandSlashCommand(text) {
  const { cmd, rest } = parseSlashCommand(text);
  if (!cmd) return text;
  return rest ? `${cmd.withText}\n${rest}` : cmd.bare;
}

function startVoiceCapture() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    showNotice("Speech recognition isn't supported here");
    return false;
  }
  try {
    const rec = new SpeechRecognition();
    rec.lang = "en-US";
    rec.continuous = true;
    rec.interimResults = true;
    voiceTranscript = "";
    voiceDiscard = false;
    voiceBase = promptBarApi?.getText?.() ?? "";
    // Write straight into the composer so words appear while you speak.
    rec.onresult = ev => {
      let interim = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const chunk = ev.results[i][0].transcript;
        if (ev.results[i].isFinal) voiceTranscript += `${chunk} `;
        else interim += chunk;
      }
      const live = `${voiceBase}${voiceTranscript}${interim}`.replace(/\s+/g, " ").trim();
      if (live) promptBarApi?.setText(live);
    };
    rec.onerror = ev => {
      if (ev.error === "not-allowed" || ev.error === "service-not-allowed") {
        voiceDiscard = true;
        showNotice("Microphone permission denied");
      } else if (ev.error !== "no-speech" && ev.error !== "aborted") {
        showNotice("Voice capture ran into an issue");
      }
    };
    rec.onend = () => {
      if (recognitionInstance !== rec) return;
      recognitionInstance = null;
      appState.voiceActive = false;
      promptBarApi?.setDictationState(false);
      if (voiceDiscard) promptBarApi?.setText(voiceBase.trim());
      else {
        const text = `${voiceBase}${voiceTranscript}`.replace(/\s+/g, " ").trim();
        if (text) promptBarApi?.setText(text);
      }
      voiceTranscript = "";
    };
    recognitionInstance = rec;
    rec.start();
    appState.voiceActive = true;
    promptBarApi?.setDictationState(true);
    return true;
  } catch {
    recognitionInstance = null;
    showNotice("Couldn't start microphone");
    return false;
  }
}

function stopVoiceCapture(reason) {
  if (reason === "cancel") {
    voiceDiscard = true;
    try { recognitionInstance?.abort(); } catch {}
  } else {
    try { recognitionInstance?.stop(); } catch {}
  }
  if (!recognitionInstance) promptBarApi?.setDictationState(false);
}

function getActiveSession() {
  return appState.sessions.find(s => s.id === appState.currentId);
}

function openDrawer() {
  $("sidebar")?.classList.add("open");
  $("drawerBackdrop")?.classList.add("open");
  $("menuToggleBtn")?.classList.remove("collapsed");
  $("menuToggleBtn")?.setAttribute("aria-expanded", "true");
}

function closeDrawer() {
  $("sidebar")?.classList.remove("open");
  $("drawerBackdrop")?.classList.remove("open");
  $("menuToggleBtn")?.classList.add("collapsed");
  $("menuToggleBtn")?.setAttribute("aria-expanded", "false");
}

function saveLocalSessions() {
  try {
    localStorage.setItem(sessionStorageKey(), JSON.stringify(appState.sessions));
  } catch {
    while (appState.sessions.length > 1) {
      const idx = appState.sessions.findIndex(s => s.id !== appState.currentId);
      if (idx === -1) break;
      appState.sessions.splice(idx, 1);
      try {
        localStorage.setItem(sessionStorageKey(), JSON.stringify(appState.sessions));
        return;
      } catch {}
    }
  }
  scheduleHistorySave();
}

let historyDatabase = false;   // the backend reported a database in /health
let historyPulled = false;     // one pull per page load
let historyPulling = false;    // a pull is in flight
let historySkippedSave = false;
let historySaveTimer = 0;

function historyBaseUrl() {
  return normalizeTunnelUrl(appState.deployedTunnelUrl || $("tunnelUrl")?.value);
}

/** Newest copy of each thread wins, so a pull can never drop a local chat. */
function mergeSessions(local, remote) {
  const byId = new Map();
  for (const sess of [...remote, ...local]) {
    if (!sess || !sess.id) continue;
    const prev = byId.get(sess.id);
    if (!prev || (sess.updatedAt || 0) > (prev.updatedAt || 0)) byId.set(sess.id, sess);
  }
  return [...byId.values()].sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
}

async function pushHistory() {
  if (!historyDatabase) return;
  // Never write before this account's stored threads have been read once: the
  // local list may be empty, and a save replaces the whole history.
  if (appState.account && !historyPulled) return;
  const base = historyBaseUrl();
  if (!base) return;
  try {
    const res = await fetchWithTimeout(`${base}/history`, 10000, {
      method: "PUT",
      headers: requestHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ sessions: appState.sessions })
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch (err) {
    // The browser copy stays authoritative while the database is unreachable.
    console.warn("Database sync: save failed", err);
  }
}

function scheduleHistorySave() {
  if (!historyDatabase) return;
  if (historyPulling) {
    // The local list would replace threads the pull is still fetching.
    historySkippedSave = true;
    return;
  }
  clearTimeout(historySaveTimer);
  historySaveTimer = setTimeout(() => { pushHistory(); }, HISTORY_SAVE_MS);
}

async function pullHistory() {
  if (!historyDatabase || historyPulled) return;
  const base = historyBaseUrl();
  if (!base) return;
  historyPulled = true;
  historyPulling = true;
  let remote = [];
  try {
    const res = await fetchWithTimeout(`${base}/history`, 8000, { headers: requestHeaders() });
    if (res.status === 401 && appState.account) {
      // The stored token expired or was revoked: drop it, don't pretend.
      appState.account = null;
      saveStoredAccount(null);
      historyPulled = true;
      renderAccountState();
      loadLocal();
      showLanding();
      setAccountError("Session expired — sign in again");
      return;
    }
    if (res.status === 503) {
      historyDatabase = false;
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json().catch(() => ({}));
    remote = Array.isArray(data.sessions) ? data.sessions : [];
  } catch (err) {
    console.warn("Database sync: load failed", err);
    return;
  } finally {
    historyPulling = false;
    // A change made while the pull ran still has to reach the database.
    if (historySkippedSave) {
      historySkippedSave = false;
      scheduleHistorySave();
    }
  }
  const merged = mergeSessions(storedLocalSessions(), remote);
  if (!merged.length) return;
  appState.sessions = merged;
  saveLocalSessions();   // also seeds an empty database with the local chats
  if (!merged.some(s => s.id === appState.currentId)) appState.currentId = merged[0].id;
  renderHistory();
  renderMessages();
}

async function persistSession(session) {
  session.updatedAt = Date.now();
  saveLocalSessions();
  if (appState.user && db && fbMod) {
    try {
      await fbMod.setDoc(fbMod.doc(db, "users", appState.user.uid, "threads", session.id), session);
    } catch (err) {
      // The local copy is already written; Firestore retries queued writes when
      // the connection comes back, so this must never block the reply.
      console.warn("Cloud sync: write failed", err);
    }
  }
}

async function removeSession(id, e) {
  e.stopPropagation();
  deleteSessionDocs(id);
  appState.sessions = appState.sessions.filter(s => s.id !== id);
  saveLocalSessions();
  if (appState.user && db && fbMod) {
    await fbMod.deleteDoc(fbMod.doc(db, "users", appState.user.uid, "threads", id));
  }
  if (appState.currentId === id) {
    appState.currentId = appState.sessions[0]?.id || null;
  }
  if (!appState.currentId) createNewSession();
  else {
    renderHistory();
    renderMessages();
  }
}

function createNewSession() {
  const newSess = {
    id: "thread_" + Date.now(),
    title: "New Chat",
    updatedAt: Date.now(),
    messages: []
  };
  appState.sessions.unshift(newSess);
  appState.currentId = newSess.id;
  clearAttachedFile();
  persistSession(newSess);
  renderHistory();
  renderMessages();
  closeDrawer();
}

function loadLocal() {
  try {
    appState.sessions = JSON.parse(localStorage.getItem(sessionStorageKey())) || [];
  } catch {
    appState.sessions = [];
  }
  if (appState.sessions.length === 0) createNewSession();
  else {
    appState.currentId = appState.sessions[0].id;
    renderHistory();
    renderMessages();
  }
}

function storedLocalSessions() {
  try {
    const parsed = JSON.parse(localStorage.getItem(sessionStorageKey()));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

/* First sign-in on this browser: push the chats that exist only locally.
   Attaching the Firestore listener replaces the sidebar with the cloud list,
   so without this step those chats look deleted. Runs once per account, and
   only marks itself done when every upload succeeded. */
async function uploadLocalSessionsOnce(uid) {
  if (!db || !fbMod) return 0;
  const flag = `${CLOUD_MIGRATION_KEY}:${uid}`;
  try {
    if (localStorage.getItem(flag) === "1") return 0;
  } catch {}

  const local = storedLocalSessions().filter(s => s && s.id);
  if (local.length === 0) {
    try { localStorage.setItem(flag, "1"); } catch {}
    return 0;
  }

  const cloud = new Map();
  try {
    const snapshot = await fbMod.getDocs(fbMod.collection(db, "users", uid, "threads"));
    snapshot.docs.forEach(d => cloud.set(d.id, d.data()));
  } catch (err) {
    // Usually rules not published yet, or the device is offline. The caller
    // falls back to the local chats, and the migration retries next sign-in.
    throw err;
  }

  const uploads = threadsToUpload(local, cloud);

  let written = 0;
  let failed = 0;
  for (const session of uploads) {
    try {
      await fbMod.setDoc(fbMod.doc(db, "users", uid, "threads", session.id), session);
      written += 1;
    } catch (err) {
      failed += 1;
      console.warn("Cloud sync: couldn't upload", session.id, err);
    }
  }

  if (failed === 0) {
    try { localStorage.setItem(flag, "1"); } catch {}
  }
  if (written) {
    showNotice(`Uploaded ${written} local ${written === 1 ? "chat" : "chats"} to your account`, 5000);
  } else if (failed) {
    showNotice("Some local chats couldn't be uploaded", 5000);
  }
  return written;
}

function listenToFirestore(uid) {
  if (!db || !fbMod) return;
  if (unsubCloud) unsubCloud();
  const q = fbMod.query(fbMod.collection(db, "users", uid, "threads"), fbMod.orderBy("updatedAt", "desc"));
  unsubCloud = fbMod.onSnapshot(q, snapshot => {
    appState.sessions = snapshot.docs.map(d => d.data());
    if (appState.sessions.length === 0) createNewSession();
    else {
      if (!appState.sessions.find(s => s.id === appState.currentId)) {
        appState.currentId = appState.sessions[0].id;
      }
      renderHistory();
      renderMessages();
    }
  });
}

/* ---------- TESSERACT accounts: user ID + password, per-account chats ---------- */

/** Chats live under the signed-in account, so two accounts never share them. */
function sessionStorageKey() {
  return appState.account ? `${STORAGE_KEY}:${appState.account.id}` : STORAGE_KEY;
}

function loadStoredAccount() {
  try {
    const parsed = JSON.parse(localStorage.getItem(ACCOUNT_KEY) || "null");
    if (!parsed || !parsed.id || !parsed.username || !parsed.token) return null;
    return { id: String(parsed.id), username: String(parsed.username), token: String(parsed.token) };
  } catch {
    return null;
  }
}

function saveStoredAccount(account) {
  try {
    if (account) localStorage.setItem(ACCOUNT_KEY, JSON.stringify(account));
    else localStorage.removeItem(ACCOUNT_KEY);
  } catch {}
}

function setAccountError(text) {
  const el = $("authLandingError");
  if (el) el.textContent = text ? String(text) : "";
}

function accountBackendUrl() {
  return normalizeTunnelUrl(appState.deployedTunnelUrl || $("tunnelUrl")?.value);
}

function accountErrorMessage(status, detail) {
  if (status === 401) return "Wrong user ID or password";
  if (status === 409) return "That user ID is already taken — sign in instead";
  if (status === 429) return "Too many attempts. Wait a few minutes, then try again";
  if (status === 503) return "The account database is not configured on the backend";
  return typeof detail === "string" && detail ? detail : `Request failed (HTTP ${status})`;
}

/** One POST to the backend account routes, with readable failures. */
async function accountPost(path, body, { token = "" } = {}) {
  const base = accountBackendUrl();
  if (!base) throw new Error("Connect your Colab tunnel first (sidebar → Connect).");
  const headers = { "Content-Type": "application/json", ...requestHeaders() };
  if (token) headers.Authorization = `Bearer ${token}`;
  let res;
  try {
    res = await fetchWithTimeout(`${base}${path}`, 12000, {
      method: "POST",
      headers,
      body: JSON.stringify(body)
    });
  } catch {
    throw new Error("The backend did not answer. Is the Colab cell still running?");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(accountErrorMessage(res.status, data.detail));
  return data;
}

function validateAccountCredentials(username, password, { creating }) {
  const name = String(username || "").trim();
  if (!/^[A-Za-z0-9._-]{3,32}$/.test(name)) {
    throw new Error("User ID: 3-32 letters, numbers, dots, dashes or underscores");
  }
  if (String(password || "").length < (creating ? 8 : 1)) {
    throw new Error(creating ? "Use a password of at least 8 characters" : "Type your password");
  }
  return { username: name, password: String(password) };
}

/** Adopt a signed-in account: its own local chats, then its stored chats. */
async function activateAccount(account, token) {
  appState.account = { id: String(account.id), username: String(account.username), token: String(token || "") };
  saveStoredAccount(appState.account);
  historyPulled = false;
  appState.sessions = [];
  appState.currentId = null;
  renderAccountState();
  // Read the account's stored chats before the browser copy can be written
  // back, or an empty local list would replace the account's history.
  if (historyDatabase) {
    await pullHistory().catch(err => console.warn("Account history:", err));
  }
  loadLocal();
  renderAccountState();
  hideLanding();
}

/** Sign in or create the account from the landing card. */
async function submitLanding(event, creating) {
  event?.preventDefault();
  setAccountError("");
  const form = creating ? $("authSignupForm") : $("authLoginForm");
  const userEl = $(creating ? "authSignupUser" : "authLoginUser");
  const passEl = $(creating ? "authSignupPassword" : "authLoginPassword");
  let creds;
  try {
    creds = validateAccountCredentials(userEl?.value, passEl?.value, { creating });
  } catch (err) {
    setAccountError(err.message);
    return;
  }
  const btn = form?.querySelector(".auth-landing__submit");
  const label = btn?.textContent || "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = creating ? "Creating…" : "Signing in…";
  }
  try {
    const data = await accountPost(creating ? "/auth/signup" : "/auth/login", creds);
    if (!data || !data.account || !data.token) throw new Error("The backend sent an unexpected reply");
    if (passEl) passEl.value = "";
    await activateAccount(data.account, data.token);
    hideLanding();
    showNotice(creating ? `Account ${data.account.username} created` : `Signed in as ${data.account.username}`, 4000);
  } catch (err) {
    setAccountError(err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = label;
    }
  }
}

async function signOutAccount() {
  const account = appState.account;
  if (!account) return;
  try {
    await accountPost("/auth/logout", {}, { token: account.token });
  } catch (err) {
    // The local session still ends; the server token expires on its own.
    console.warn("Sign out:", err);
  }
  appState.account = null;
  saveStoredAccount(null);
  historyPulled = false;
  appState.sessions = [];
  appState.currentId = null;
  renderAccountState();
  loadLocal();
  showLanding();
  showNotice("Signed out — chats are back in guest mode", 4000);
}

function renderAccountState() {
  const account = appState.account;
  const nameEl = $("userEmailDisplay");
  const statusEl = $("syncStatusDisplay");
  const btn = $("authActionBtn");
  if (account) {
    if (nameEl) nameEl.textContent = account.username;
    if (statusEl) {
      statusEl.textContent = historyDatabase ? "Account synced" : "Saved on this device";
      statusEl.classList.toggle("offline", !historyDatabase);
    }
    if (btn) btn.textContent = "Log out";
    return;
  }
  const firebase = appState.user;
  if (nameEl) nameEl.textContent = firebase?.email || "Guest mode";
  if (statusEl) {
    if (firebase) statusEl.textContent = "Cloud synced";
    else if (historyDatabase) statusEl.textContent = "Guest · saved to database";
    else statusEl.textContent = resolvedConfig ? "Sign in to sync" : "Local storage";
    statusEl.classList.toggle("offline", !firebase && !historyDatabase);
  }
  if (btn) btn.textContent = firebase ? "Logout" : "Sign in";
}

/** The landing card is the app's front door; this is what opens it. */
function updateLandingHint() {
  const hint = $("authLandingHint");
  if (!hint) return;
  hint.textContent = accountBackendUrl()
    ? ""
    : "No backend connected yet. Continue as a guest, then add your Colab tunnel in the sidebar to sign in.";
}

function showLanding() {
  const landing = $("authLanding");
  if (!landing) return;
  landing.hidden = false;
  document.body.classList.add("landing-open");
  // The app is behind the card: keep Tab and clicks out of it.
  const shell = document.querySelector(".app-shell");
  if (shell) shell.inert = true;
  const toggle = $("authRegToggle");
  if (toggle) toggle.checked = false;
  setAccountError("");
  updateLandingHint();
  syncLandingLogo();
  destroyLogo?.setPaused?.(true);
  setTimeout(() => $("authLoginUser")?.focus(), 60);
}

function hideLanding() {
  const landing = $("authLanding");
  if (landing) landing.hidden = true;
  document.body.classList.remove("landing-open");
  const shell = document.querySelector(".app-shell");
  if (shell) shell.inert = false;
  // Keep the canvas and its uploaded image: freeze it instead of rebuilding,
  // and let the hero animate again now that it is visible.
  destroyLandingLogo?.setPaused?.(true);
  destroyLogo?.setPaused?.(false);
  setAccountError("");
}

/* ---------- Firebase: config, accounts, cloud threads ---------- */
const FIREBASE_SDK_VERSION = "10.14.1";
const FIREBASE_SDK = {
  app: `https://www.gstatic.com/firebasejs/${FIREBASE_SDK_VERSION}/firebase-app.js`,
  auth: `https://www.gstatic.com/firebasejs/${FIREBASE_SDK_VERSION}/firebase-auth.js`,
  firestore: `https://www.gstatic.com/firebasejs/${FIREBASE_SDK_VERSION}/firebase-firestore.js`
};

function setSyncStatus(text, online) {
  const el = $("syncStatusDisplay");
  if (!el) return;
  el.textContent = text;
  el.classList.toggle("offline", !online);
}

function setAuthError(text) {
  const el = $("authError");
  if (el) el.textContent = text ? String(text) : "";
}

function authBusy(busy) {
  ["loginBtn", "signupBtn", "resetPasswordBtn", "saveFirebaseConfigBtn"].forEach(id => {
    const btn = $(id);
    if (btn) btn.disabled = !!busy;
  });
}

async function loadFirebaseSdk(config) {
  if (auth && db && fbMod) return true;
  if (!firebaseLoading) {
    firebaseLoading = Promise.all([
      import(FIREBASE_SDK.app),
      import(FIREBASE_SDK.auth),
      import(FIREBASE_SDK.firestore)
    ])
      .then(([appSdk, authSdk, fsSdk]) => ({ appSdk, authSdk, fsSdk }))
      .catch(err => {
        firebaseLoading = null;
        throw err;
      });
  }
  const { appSdk, authSdk, fsSdk } = await firebaseLoading;
  fbMod = { ...authSdk, ...fsSdk };
  // A named app per project, so switching projects never hits duplicate-app.
  const name = `tesseract-${config.projectId || "default"}`;
  const firebaseApp = appSdk.getApps().some(a => a.name === name)
    ? appSdk.getApp(name)
    : appSdk.initializeApp(config, name);
  auth = authSdk.getAuth(firebaseApp);
  try {
    // Offline queue: a chat written without a connection lands when it returns.
    db = fsSdk.initializeFirestore(firebaseApp, {
      localCache: fsSdk.persistentLocalCache({ tabManager: fsSdk.persistentMultipleTabManager() })
    });
  } catch {
    db = fsSdk.getFirestore(firebaseApp);
  }
  return true;
}

/* The account document: who signed in and when. Firebase Authentication holds
   the password; nothing here ever contains one. */
async function writeProfile(user) {
  if (!db || !fbMod || !user) return;
  try {
    const ref = fbMod.doc(db, "users", user.uid);
    const snap = await fbMod.getDoc(ref);
    await fbMod.setDoc(ref, profilePayload(user, { created: !snap.exists() }), { merge: true });
  } catch (err) {
    // Bookkeeping only: threads still sync when the profile write is refused.
    console.warn("Cloud profile not saved:", err);
  }
}

async function applyAuthState(user) {
  appState.user = user;
  if (user) {
    renderAccountState();
    hideLanding();
    $("authModal")?.classList.remove("open");
    setAuthError("");
    await writeProfile(user);
    try {
      await uploadLocalSessionsOnce(user.uid);
    } catch (err) {
      // No readable cloud (rules not published, or offline): stay useful with
      // the local chats instead of showing an empty sidebar.
      console.warn("Cloud sync unavailable:", err);
      setSyncStatus("Signed in — cloud unreachable", true);
      showNotice(authErrorMessage(err), 6000);
      loadLocal();
      return;
    }
    // Signing out while the upload ran must not attach a listener for it.
    if (appState.user !== user) return;
    listenToFirestore(user.uid);
  } else {
    if (unsubCloud) {
      unsubCloud();
      unsubCloud = null;
    }
    renderAccountState();
    loadLocal();
  }
}

async function startFirebase() {
  const config = await loadActiveConfig();
  if (!config) {
    setSyncStatus("Local storage", false);
    loadLocal();
    return false;
  }
  try {
    await loadFirebaseSdk(config);
  } catch (err) {
    console.warn("Firebase SDK unavailable:", err);
    setSyncStatus("Offline — local chats", false);
    showNotice("Couldn't load Firebase, so chats stay in this browser", 5000);
    loadLocal();
    return false;
  }
  if (!firebaseWatching) {
    firebaseWatching = true;
    fbMod.onAuthStateChanged(auth, user => {
      applyAuthState(user).catch(err => console.warn("Auth state failed:", err));
    });
  }
  return true;
}

async function prepareAuthModal() {
  const config = await loadActiveConfig();
  const setup = $("firebaseSetup");
  const credentials = $("authCredentials");
  if (setup) setup.hidden = !!config;
  if (credentials) credentials.hidden = !config;
  setAuthError("");
  const note = $("firebaseProjectNote");
  if (note) {
    note.textContent = config
      ? `Project: ${describeConfig(config)}${resolvedConfigSource ? ` \u00b7 from ${resolvedConfigSource}` : ""}`
      : "";
  }
  if (!config) {
    const input = $("firebaseConfigInput");
    if (input && !input.value.trim()) {
      try {
        const raw = localStorage.getItem(CONFIG_KEY);
        if (raw) input.value = JSON.stringify(JSON.parse(raw), null, 2);
      } catch {}
    }
  }
}

function fetchWithTimeout(url, ms = 5000, options = {}) {
  if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
    return fetch(url, { ...options, signal: AbortSignal.timeout(ms) });
  }
  const ctrl = new AbortController();
  const id = setTimeout(() => ctrl.abort(), ms);
  return fetch(url, { ...options, signal: ctrl.signal }).finally(() => clearTimeout(id));
}

function normalizeTunnelUrl(raw) {
  let v = String(raw ?? "").replace(/\s+/g, "");
  if (!v) return "";
  if (!/^https?:\/\//i.test(v)) v = `https://${v}`;
  try {
    const u = new URL(v);
    const host = u.hostname;
    if (host !== "localhost" && !host.includes(".")) return "";
    const path = u.pathname.replace(/\/+$/, "").replace(/\/(chat|health)$/i, "");
    return `${u.origin}${path}`;
  } catch {
    return "";
  }
}

let healthSeq = 0;

function setBackendStatus(online, text) {
  $("statusDot")?.classList.toggle("offline", !online);
  if ($("statusText")) $("statusText").textContent = text;
}

async function checkBackendHealth(explicitUrl = "") {
  const seq = ++healthSeq;
  const base = normalizeTunnelUrl(explicitUrl || appState.deployedTunnelUrl || $("tunnelUrl")?.value);
  if (!base) {
    setBackendStatus(false, "Offline");
    return false;
  }
  setBackendStatus(false, "Connecting…");
  try {
    const res = await fetchWithTimeout(`${base}/health`, 5000);
    if (seq !== healthSeq) return false;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json().catch(() => ({}));
    setBackendStatus(true, "Online");
    if (data.model) {
      const short = String(data.model).split("/").pop().replace(/-Instruct$/i, "");
      if ($("statusModel")) $("statusModel").textContent = short;
    }
    appState.tokenRequired = !!data.token_required;
    historyDatabase = !!data.database;
    renderAccountState();
    updateLandingHint();
    if (historyDatabase) pullHistory().catch(err => console.warn("Database sync:", err));
    if (appState.tokenRequired && !getAccessToken()) {
      showNotice("This backend needs an access token — add it in the sidebar", 6000);
    }
    return true;
  } catch (err) {
    if (seq !== healthSeq) return false;
    setBackendStatus(false, err?.name === "AbortError" || err?.name === "TimeoutError" ? "Timed out" : "Offline");
    return false;
  }
}

async function connectTunnel(raw, { rewriteInput = false } = {}) {
  const url = normalizeTunnelUrl(raw);
  if (!url) {
    healthSeq++;
    appState.deployedTunnelUrl = "";
    try { localStorage.removeItem(URL_KEY); } catch {}
    setBackendStatus(false, "Offline");
    return false;
  }
  const inputEl = $("tunnelUrl");
  if (rewriteInput && inputEl) inputEl.value = url;
  appState.deployedTunnelUrl = url;
  try { localStorage.setItem(URL_KEY, url); } catch {}
  return await checkBackendHealth(url);
}

async function deployTunnelSignal() {
  const inputEl = $("tunnelUrl");
  const raw = (inputEl?.value || "").trim();
  if (!raw) {
    inputEl?.focus();
    showNotice("Paste a tunnel URL first");
    return false;
  }
  if (!normalizeTunnelUrl(raw)) {
    inputEl?.focus();
    showNotice("That URL doesn't look valid");
    return false;
  }
  return await connectTunnel(raw, { rewriteInput: true });
}

function historyGroupLabel(ts) {
  const t = Number(ts);
  if (!Number.isFinite(t) || t <= 0) return "Earlier";
  const startOfDay = d => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const today = startOfDay(new Date());
  const day = 86400000;
  if (t >= today) return "Today";
  if (t >= today - day) return "Yesterday";
  if (t >= today - 7 * day) return "Previous 7 days";
  return "Older";
}

function renderHistory() {
  const list = $("historyList");
  if (!list) return;
  list.innerHTML = "";
  let lastLabel = null;
  [...appState.sessions].sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0)).forEach(s => {
    const label = historyGroupLabel(s.updatedAt ?? s.createdAt ?? s.id);
    if (label !== lastLabel) {
      const head = document.createElement("div");
      head.className = "history-group-label";
      head.textContent = label;
      list.appendChild(head);
      lastLabel = label;
    }
    const item = document.createElement("div");
    item.className = `history-item ${s.id === appState.currentId ? "active" : ""}`;
    item.onclick = () => {
      appState.currentId = s.id;
      renderHistory();
      renderMessages();
      closeDrawer();
    };
    const title = document.createElement("span");
    title.textContent = s.title;
    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-del-chat";
    del.setAttribute("aria-label", "Delete chat");
    del.innerHTML = "&times;";
    del.onclick = e => removeSession(s.id, e);
    item.append(title, del);
    list.appendChild(item);
  });
}

function renderMessages() {
  const sess = getActiveSession();
  const hero = $("heroScreen");
  const feed = $("chatFeed");
  if (!hero || !feed) return;

  if (!sess || sess.messages.length === 0) {
    hero.style.display = "flex";
    feed.style.display = "none";
    feed.innerHTML = "";
    return;
  }

  hero.style.display = "none";
  feed.style.display = "flex";
  feed.innerHTML = "";

  sess.messages.forEach((m, idx) => {
    const group = document.createElement("div");
    group.className = `msg-group ${m.role}`;

    const fileNames = m.role === "user" ? (Array.isArray(m.files) ? m.files : m.fileName ? [m.fileName] : []) : [];
    if (fileNames.length) {
      const tags = document.createElement("div");
      tags.className = "msg-files";
      for (const fileName of fileNames) {
        const tag = document.createElement("div");
        tag.className = "msg-file-tag";
        tag.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>';
        const label = document.createElement("span");
        label.textContent = fileName;
        tag.appendChild(label);
        tags.appendChild(tag);
      }
      group.appendChild(tags);
    }

    if (m.role === "assistant" && m.thought) {
      group.appendChild(createStatusLine({ working: false, elapsedSec: m.thought.elapsedSec || 0 }).element);
    }

    const formatted = formatText(m.content);
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    bubble.innerHTML = formatted.html;
    attachCopyHandlers(bubble, formatted.rawCodeBlocks);
    group.appendChild(bubble);

    if (m.role === "assistant" && Array.isArray(m.sources) && m.sources.length) {
      const box = document.createElement("div");
      box.className = "msg-sources";
      const heading = document.createElement("span");
      heading.className = "msg-sources__label";
      heading.textContent = "Sources";
      box.appendChild(heading);
      const list = document.createElement("ol");
      let n = 0;
      for (const src of m.sources) {
        const li = document.createElement("li");
        const href = src.url ? safeHttpUrl(src.url) : "";
        if (href) {
          n += 1;
          const a = document.createElement("a");
          a.href = href;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.textContent = src.title;
          const host = document.createElement("span");
          host.textContent = ` ${hostOf(href)}`;
          li.append(`[${n}] `, a, host);
        } else {
          li.textContent = `Document: ${src.title}`;
        }
        list.appendChild(li);
      }
      box.appendChild(list);
      group.appendChild(box);
    }

    if (m.role === "assistant" && m.note) {
      const noteEl = document.createElement("div");
      noteEl.className = "msg-note";
      noteEl.textContent = m.note;
      group.appendChild(noteEl);
    }

    if (m.role === "assistant") {
      const footer = document.createElement("div");
      footer.className = "assistant-footer";

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "reaction-chip";
      copyBtn.textContent = "Copy";
      copyBtn.onclick = async () => {
        try {
          await navigator.clipboard.writeText(String(m.content ?? ""));
          copyBtn.textContent = "Copied";
        } catch {
          copyBtn.textContent = "Failed";
        }
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1500);
      };
      footer.appendChild(copyBtn);

      if (idx === sess.messages.length - 1) {
        const retryBtn = document.createElement("button");
        retryBtn.type = "button";
        retryBtn.className = "reaction-chip";
        retryBtn.textContent = "Retry";
        retryBtn.onclick = () => retryLastMessage();
        footer.appendChild(retryBtn);
        if (m.meta) {
          const lat = document.createElement("span");
          lat.className = "latency-pill";
          lat.textContent = m.meta;
          footer.appendChild(lat);
        }
      }
      group.appendChild(footer);
    }

    feed.appendChild(group);
  });

  if ($("stageScroll")) $("stageScroll").scrollTop = $("stageScroll").scrollHeight;
}

/* The backend streams NDJSON events: step, sources, delta, done, error. */
function parseStreamEvent(line) {
  const trimmed = String(line || "").trim();
  if (!trimmed || trimmed === "data: [DONE]") return null;
  const payload = trimmed.startsWith("data:") ? trimmed.slice(5).trim() : trimmed;
  if (!payload || payload === "[DONE]") return null;

  if (payload.startsWith("{") || payload.startsWith("[") || payload.startsWith('"')) {
    try {
      const obj = JSON.parse(payload);
      if (typeof obj === "string") return { type: "delta", text: obj };
      if (obj.type === "delta") return { type: "delta", text: obj.text || obj.delta || "" };
      if (obj.type === "step") return { type: "step", label: obj.label || "" };
      if (obj.type === "sources") return { type: "sources", sources: Array.isArray(obj.sources) ? obj.sources : [] };
      if (obj.type === "done") return { type: "done", ...obj };
      if (obj.type === "error") return { type: "error", message: obj.message || "The model stopped" };
      const legacy = obj.delta ?? obj.token ?? obj.content ?? obj.reply
        ?? obj.choices?.[0]?.delta?.content ?? obj.choices?.[0]?.text;
      return legacy ? { type: "delta", text: legacy } : null;
    } catch {
      return { type: "delta", text: payload };
    }
  }
  return { type: "delta", text: payload };
}

const CHAT_TYPES = [
  { label: "Debug", re: /\b(debug|bug|error|exception|traceback|stack ?trace|not working|doesn'?t work|crash|fix|fails?|undefined|segfault|syntax)\b/i },
  { label: "SQL", re: /\b(sql|mysql|query|select\s.+\sfrom|database|joins?|schema|postgres|sqlite)\b/i },
  { label: "Code", re: /(```|\b(code|function|script|python|javascript|java|c\+\+|html|css|react|node|api|algorithm|regex|class|loop|array|compile|program)\b)/i },
  { label: "ML", re: /\b(machine learning|ml|ai|neural|deep learning|model|dataset|training|regression|classification|nlp|llm|pandas|numpy|data science)\b/i },
  { label: "Math", re: /\b(math|solve|equation|integral|derivative|matrix|probability|calculate|proof|theorem)\b|[0-9]\s*[+\-*/^=]\s*[0-9]/i },
  { label: "Study", re: /\b(explain|what is|what are|how does|difference between|summari[sz]e|notes|exam|unit|syllabus|topic|concept|theory|define)\b/i },
  { label: "Draft", re: /\b(write|draft|email|essay|letter|report|resume|cv|rewrite|paraphrase|proofread|caption|story|poem)\b/i },
  { label: "Plan", re: /\b(plan|schedule|roadmap|timetable|itinerary|ideas?|brainstorm|suggest|recommend)\b/i }
];

const TITLE_STOPWORDS = new Set((
  "a an the and or but if of to in on for with at by from as is are was were be been being do does did can could " +
  "would should will shall may might must i me my we our you your it its this that these those please pls hey hi " +
  "hello help need want like just some any about into out up down over how what why when where which who whom " +
  "give tell show make let get got using use"
).split(" "));

function generateChatTitle(text, file) {
  const raw = String(text || "").replace(/```[\s\S]*?```/g, " ").replace(/\s+/g, " ").trim();
  const fileName = file?.name || "";
  const probe = `${raw} ${fileName}`;

  let type = "Chat";
  for (const t of CHAT_TYPES) {
    if (t.re.test(probe)) { type = t.label; break; }
  }
  if (type === "Chat" && file) type = "File";

  const words = (raw || fileName.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " "))
    .replace(/[^\w\s+#.-]/g, " ")
    .split(/\s+/)
    .filter(w => w && !TITLE_STOPWORDS.has(w.toLowerCase()));

  let topic = words.slice(0, 4).join(" ") || raw.slice(0, 20);
  topic = topic.charAt(0).toUpperCase() + topic.slice(1);

  let title = topic ? `${type}: ${topic}` : type;
  if (title.length > 30) title = title.slice(0, 29).trimEnd() + "…";
  return title;
}

async function retryLastMessage() {
  const sess = getActiveSession();
  if (!sess || appState.isGenerating || sess.messages.length === 0) return;
  let i = sess.messages.length - 1;
  if (sess.messages[i].role === "assistant") i--;
  const lastUser = sess.messages[i];
  if (!lastUser || lastUser.role !== "user") return;
  if (lastUser.hadImage) {
    showNotice("Re-attach the image, then send again", 6000);
    return;
  }
  sess.messages.length = i;
  await sendMessage(lastUser.content, {
    retry: true,
    files: Array.isArray(lastUser.files) ? lastUser.files : lastUser.fileName ? [lastUser.fileName] : []
  });
}

async function sendMessage(rawText, opts = {}) {
  const trimmed = (rawText || "").trim();
  const sess = getActiveSession();
  const retry = !!opts.retry;
  const pendingDocs = retry ? [] : appState.pendingDocs;
  const image = retry ? null : appState.pendingImage;
  if (!sess || appState.isGenerating) return;
  if (pendingDocs.some(d => d.loading)) {
    showNotice("Still reading your files…");
    return;
  }
  if (!trimmed && !pendingDocs.length && !image) return;

  const newDocs = pendingDocs.map(({ id, name, size, kind, chars, chunks }) => ({ id, name, size, kind, chars, chunks }));
  const fileNames = retry ? (opts.files || []) : [...newDocs.map(d => d.name), ...(image ? [image.name] : [])];
  const userPrompt = trimmed || (newDocs.length
    ? `Analyze the attached ${newDocs.length === 1 ? "file" : "files"} (${newDocs.map(d => d.name).join(", ")}).`
    : "Describe this image in detail.");

  appState.isGenerating = true;
  promptBarApi?.setBusy(true);
  activeAbortController = new AbortController();

  if (newDocs.length) {
    // Attachments stay attached, so only store the ones not saved already.
    const storedDocs = await getSessionDocs(sess.id);
    const known = new Set(storedDocs.map(d => d.id));
    const fresh = newDocs.filter(d => !known.has(d.id));
    if (fresh.length) await saveSessionDocs(sess.id, [...storedDocs, ...fresh]);
  }

  if (sess.messages.length === 0) {
    sess.title = generateChatTitle(trimmed, fileNames[0] ? { name: fileNames[0] } : null);
    renderHistory();
  }

  sess.messages.push({
    role: "user",
    content: userPrompt,
    files: fileNames,
    hadImage: !!image
  });

  const attachedImage = image ? { dataUrl: image.dataUrl, name: image.name } : null;
  renderMessages();

  const feed = $("chatFeed");
  const streamGroup = document.createElement("div");
  streamGroup.className = "msg-group assistant";
  streamGroup.id = "typingNode";

  const thought = createStatusLine({ working: true });
  streamGroup.appendChild(thought.element);

  const liveBubble = document.createElement("div");
  liveBubble.className = "chat-bubble";
  liveBubble.style.display = "none";
  streamGroup.appendChild(liveBubble);

  feed?.appendChild(streamGroup);
  if ($("stageScroll")) $("stageScroll").scrollTop = $("stageScroll").scrollHeight;

  let accumulatedReply = "";
  let serverLatency = null;
  let serverSources = [];
  let sources = [];
  let note = "";

  try {
    const base = normalizeTunnelUrl(appState.deployedTunnelUrl || $("tunnelUrl")?.value);
    if (!base) throw new Error("No tunnel URL connected");
    const signal = activeAbortController.signal;

    const docs = await getSessionDocs(sess.id);
    const asked = expandSlashCommand(userPrompt);

    // Index anything the backend has not embedded yet, then embed the question,
    // so ranking can use meaning as well as shared words.
    await indexSessionDocs(sess.id, docs);
    const embeddedQuery = docs.some(d => Array.isArray(d.vectors) && d.vectors.length)
      ? await questionVector(userPrompt)
      : null;

    // Web search is decided and performed by the backend; the stream reports it.
    const justAttached = newDocs.length > 0 || (retry && fileNames.length > 0);
    const docCtx = retrieveDocContext(docs, userPrompt, DOC_CONTEXT_CHARS, justAttached, embeddedQuery);
    const payloadContent = buildPrompt({ question: asked, docText: docCtx.text });
    sources = docCtx.used.map(name => ({ title: name, doc: true }));

    const history = sess.messages.slice(0, -1).slice(-HISTORY_TURNS).map(m => ({
      role: m.role,
      content: clip(m.role === "user" ? expandSlashCommand(m.content) : m.content, HISTORY_CHARS)
    }));
    const apiMessages = [...history, { role: "user", content: payloadContent }];

    const bodyPayload = {
      app_name: "default",
      model: "auto",
      stream: true,
      max_new_tokens: 512,
      messages: apiMessages
    };

    if (attachedImage) {
      bodyPayload.image_base64 = attachedImage.dataUrl;
      bodyPayload.image_name = attachedImage.name;
    }

    const res = await fetch(`${base}/chat`, {
      method: "POST",
      headers: requestHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(bodyPayload),
      signal
    });

    if (!res.ok) {
      throw new Error(res.status === 401 ? "the access token is missing or wrong" : `HTTP ${res.status}`);
    }

    let streamError = "";
    let sawDone = false;
    const applyEvent = line => {
      const event = parseStreamEvent(line);
      if (!event) return;
      if (event.type === "step" && event.label) {
        thought.setLabel(event.label);
      } else if (event.type === "sources") {
        serverSources = event.sources;
      } else if (event.type === "delta" && event.text) {
        accumulatedReply += event.text;
        liveBubble.style.display = "block";
        const formatted = formatText(accumulatedReply);
        liveBubble.innerHTML = formatted.html;
        attachCopyHandlers(liveBubble, formatted.rawCodeBlocks);
        if ($("stageScroll")) $("stageScroll").scrollTop = $("stageScroll").scrollHeight;
      } else if (event.type === "done") {
        sawDone = true;
        if (event.latency_sec != null) serverLatency = Number(event.latency_sec);
        if (Array.isArray(event.sources) && event.sources.length) serverSources = event.sources;
      } else if (event.type === "error") {
        streamError = event.message || "The model stopped";
      }
    };

    const contentType = res.headers.get("content-type") || "";
    if (res.body && !contentType.includes("application/json")) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";
        lines.forEach(applyEvent);
      }
      if (buffer.trim()) applyEvent(buffer);
    } else {
      const data = await res.json();
      accumulatedReply = data.reply ?? "";
      if (data.latency_sec != null) serverLatency = Number(data.latency_sec);
      if (Array.isArray(data.sources) && data.sources.length) serverSources = data.sources;
      sawDone = true;
    }

    // A stream that ends without a done event, or with an error after text,
    // is truncated: say so instead of passing it off as a finished answer.
    if (streamError && !accumulatedReply) throw new Error(streamError);
    if (streamError) note = "This answer was cut off before it finished.";
    else if (!sawDone && accumulatedReply) note = "The connection dropped before the answer finished.";

    sources = [...serverSources, ...sources];

    const finalElapsed = serverLatency && !Number.isNaN(serverLatency) ? serverLatency : thought.getElapsed();
    thought.settle(finalElapsed);

    sess.messages.push({
      role: "assistant",
      content: accumulatedReply.trim() || "(Empty response)",
      meta: `${finalElapsed.toFixed(1)}s`,
      thought: { elapsedSec: finalElapsed },
      sources,
      note
    });
    await persistSession(sess);
  } catch (err) {
    const elapsed = thought.getElapsed();
    thought.settle(elapsed);
    const isAborted = err.name === "AbortError";
    const fallbackMsg = isAborted
      ? (accumulatedReply ? `${accumulatedReply}\n\n*(Stopped)*` : "Stopped response.")
      : /token/i.test(err.message)
        ? "The backend rejected the access token. Paste the token your Colab set as TESSERACT_TOKEN into the Access token field in the sidebar, then send again."
        : `Couldn't reach the backend (${err.message}). Check your Colab tunnel URL in the sidebar and press Connect.`;

    sess.messages.push({
      role: "assistant",
      content: fallbackMsg,
      thought: { elapsedSec: elapsed },
      sources: [],
      note
    });
    await persistSession(sess);
  } finally {
    $("typingNode")?.remove();
    activeAbortController = null;
    appState.isGenerating = false;
    promptBarApi?.setBusy(false);
    renderMessages();
  }
}

function bindEvents() {
  if ($("menuToggleBtn")) {
    $("menuToggleBtn").onclick = () => {
      if ($("sidebar")?.classList.contains("open")) closeDrawer();
      else openDrawer();
    };
  }
  if ($("closeDrawerBtn")) $("closeDrawerBtn").onclick = closeDrawer;
  if ($("drawerBackdrop")) $("drawerBackdrop").onclick = closeDrawer;
  if ($("newChatBtn")) $("newChatBtn").onclick = createNewSession;

  if ($("fileInput")) $("fileInput").onchange = e => handleImageSelected(e.target.files?.[0]);
  if ($("docInput")) $("docInput").onchange = e => handleDocsSelected(e.target.files);

  let tunnelTimer = 0;
  $("tunnelUrl")?.addEventListener("input", e => {
    clearTimeout(tunnelTimer);
    if (e.inputType === "insertFromPaste" || e.inputType === "insertFromDrop") {
      connectTunnel(e.target.value, { rewriteInput: true });
      return;
    }
    tunnelTimer = setTimeout(() => connectTunnel(e.target.value), 700);
  });

  $("tunnelUrl")?.addEventListener("change", e => {
    clearTimeout(tunnelTimer);
    const url = normalizeTunnelUrl(e.target.value);
    if (url && url !== appState.deployedTunnelUrl) connectTunnel(url, { rewriteInput: true });
    else if (url) e.target.value = url;
  });

  $("tunnelUrl")?.addEventListener("keydown", e => {
    if (e.key === "Enter") {
      e.preventDefault();
      deployTunnelSignal();
    }
  });

  $("deployTunnelBtn")?.addEventListener("click", deployTunnelSignal);
  $("themeToggleBtn")?.addEventListener("click", toggleTheme);

  const appearanceToggle = $("appearanceToggle");
  const appearancePanel = $("appearancePanel");
  if (appearanceToggle && appearancePanel) {
    appearanceToggle.onclick = () => {
      const open = appearancePanel.hidden;
      appearancePanel.hidden = !open;
      appearanceToggle.setAttribute("aria-expanded", String(open));
      $("appearanceSection")?.classList.toggle("open", open);
    };
  }

  document.querySelectorAll("[data-mode-choice]").forEach(btn => {
    btn.onclick = () => {
      applyTheme(btn.dataset.modeChoice, { persist: true });
      mountHeroLogo();
    };
  });
  document.querySelectorAll("[data-accent-choice]").forEach(btn => {
    btn.onclick = () => applyAccent(btn.dataset.accentChoice, { persist: true });
  });

  if ($("accessToken")) {
    $("accessToken").value = getAccessToken();
    $("accessToken").addEventListener("input", e => {
      try {
        const value = e.target.value.trim();
        if (value) localStorage.setItem(TOKEN_KEY, value);
        else localStorage.removeItem(TOKEN_KEY);
      } catch {}
    });
  }

  const SUGGESTIONS = {
    debug: { text: "Here is my code. Find the bug and suggest a fix:\n\n" },
    explain: { text: "Explain this CSE topic step by step: " },
    docs: { attach: "docs" },
    image: { attach: "image" }
  };
  document.querySelectorAll(".suggestion-card[data-action]").forEach(card => {
    card.onclick = () => {
      const spec = SUGGESTIONS[card.dataset.action];
      if (!spec) return;
      if (spec.attach === "docs") $("docInput")?.click();
      else if (spec.attach === "image") $("fileInput")?.click();
      else promptBarApi?.setText(spec.text);
    };
  });

  const submitAuth = async creating => {
    setAuthError("");
    if (!auth || !fbMod) {
      setAuthError("Connect a Firebase project first.");
      return;
    }
    let creds;
    try {
      creds = validateCredentials($("authEmail")?.value, $("authPassword")?.value, { creating });
    } catch (err) {
      setAuthError(err.message);
      return;
    }
    authBusy(true);
    try {
      if (creating) await fbMod.createUserWithEmailAndPassword(auth, creds.email, creds.password);
      else await fbMod.signInWithEmailAndPassword(auth, creds.email, creds.password);
      if ($("authPassword")) $("authPassword").value = "";
      setAuthError("");
    } catch (err) {
      setAuthError(authErrorMessage(err));
    } finally {
      authBusy(false);
    }
  };

  if ($("authActionBtn")) {
    $("authActionBtn").onclick = async () => {
      if (appState.account) {
        await signOutAccount();
        return;
      }
      if (appState.user && auth && fbMod) {
        fbMod.signOut(auth).catch(err => showNotice(authErrorMessage(err)));
        return;
      }
      showLanding();
    };
  }
  if ($("closeAuthModal")) $("closeAuthModal").onclick = () => $("authModal")?.classList.remove("open");

  if ($("authLoginForm")) $("authLoginForm").addEventListener("submit", e => submitLanding(e, false));
  if ($("authSignupForm")) $("authSignupForm").addEventListener("submit", e => submitLanding(e, true));
  if ($("authGuestBtn")) $("authGuestBtn").onclick = () => hideLanding();
  if ($("authFirebaseBtn")) {
    $("authFirebaseBtn").onclick = async () => {
      hideLanding();
      $("authModal")?.classList.add("open");
      await prepareAuthModal();
    };
  }
  if ($("authRegToggle")) {
    $("authRegToggle").addEventListener("change", () => {
      setAccountError("");
      const creating = !!$("authRegToggle").checked;
      setTimeout(() => $(creating ? "authSignupUser" : "authLoginUser")?.focus(), 60);
    });
  }

  if ($("saveFirebaseConfigBtn")) {
    $("saveFirebaseConfigBtn").onclick = async () => {
      setAuthError("");
      let config;
      try {
        config = parseFirebaseConfig($("firebaseConfigInput")?.value);
      } catch (err) {
        setAuthError(err.message);
        return;
      }
      try {
        localStorage.setItem(CONFIG_KEY, JSON.stringify(config));
      } catch {
        setAuthError("This browser wouldn't save the config (storage blocked).");
        return;
      }
      authBusy(true);
      try {
        // Drop any previous project's SDK state before starting the new one.
        if (unsubCloud) {
          unsubCloud();
          unsubCloud = null;
        }
        auth = null;
        db = null;
        fbMod = null;
        firebaseLoading = null;
        firebaseWatching = false;
        forgetLoadedConfig();
        const ready = await startFirebase();
        if (!ready) {
          setAuthError("Saved, but Firebase didn't start. Check the config and save it again.");
          return;
        }
        await prepareAuthModal();
        showNotice(`Connected to ${describeConfig(config)}`, 4000);
      } finally {
        authBusy(false);
      }
    };
  }

  if ($("changeFirebaseProjectBtn")) {
    $("changeFirebaseProjectBtn").onclick = async () => {
      try { localStorage.removeItem(CONFIG_KEY); } catch {}
      if (appState.user && auth && fbMod) {
        try { await fbMod.signOut(auth); } catch {}
      }
      if (unsubCloud) {
        unsubCloud();
        unsubCloud = null;
      }
      auth = null;
      db = null;
      fbMod = null;
      firebaseLoading = null;
      firebaseWatching = false;
      forgetLoadedConfig();
      if ($("firebaseConfigInput")) $("firebaseConfigInput").value = "";
      // Reveals firebase-config.js again when the site ships one.
      await startFirebase();
      await prepareAuthModal();
    };
  }

  if ($("downloadFirebaseConfigBtn")) {
    $("downloadFirebaseConfigBtn").onclick = async () => {
      const config = await loadActiveConfig();
      if (!config) {
        setAuthError("Connect a Firebase project first.");
        return;
      }
      // The file that lets the next device skip the paste entirely.
      const blob = new Blob([configModuleSource(config)], { type: "text/javascript" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "firebase-config.js";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      showNotice("Saved firebase-config.js — put it next to index.html", 6000);
    };
  }

  if ($("loginBtn")) $("loginBtn").onclick = () => submitAuth(false);
  if ($("signupBtn")) $("signupBtn").onclick = () => submitAuth(true);

  if ($("resetPasswordBtn")) {
    $("resetPasswordBtn").onclick = async () => {
      setAuthError("");
      if (!auth || !fbMod) {
        setAuthError("Connect a Firebase project first.");
        return;
      }
      const email = String($("authEmail")?.value ?? "").trim();
      if (!/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(email)) {
        setAuthError("Type your email address, then press Forgot password.");
        return;
      }
      try {
        await fbMod.sendPasswordResetEmail(auth, email);
        showNotice(`Password reset link sent to ${email}`, 5000);
      } catch (err) {
        setAuthError(authErrorMessage(err));
      }
    };
  }

  ["authEmail", "authPassword"].forEach(id => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("keydown", e => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      submitAuth(false);
    });
  });

  document.addEventListener("keydown", e => {
    if (e.key !== "Escape") return;
    if ($("sidebar")?.classList.contains("open")) closeDrawer();
  });

  // Quick tunnels die while the tab is in the background, so the pill would keep
  // claiming Online. Re-check whenever the tab comes back into view.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState !== "visible") return;
    if (appState.isGenerating) return;
    if (appState.deployedTunnelUrl) checkBackendHealth(appState.deployedTunnelUrl);
  });
}

const THEME_KEY = "tesseract_theme";
let destroyLogo = null;
let destroyLandingLogo = null;

function currentTheme() {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

function mountHeroLogo() {
  try { destroyLogo?.(); } catch {}
  destroyLogo = null;
  const light = currentTheme() === "light";
  try {
    destroyLogo = mountMetallicPaint($("electricLogoMount"), {
      imageSrc: "./logo.png",
      color: light ? "#374151" : "#e5e7eb",
      backgroundColor: "transparent",
      lightMode: light,
      density: 2.2,
      softness: 0.12,
      dispersion: 0.35,
      distortion: 0.08,
      edgeBend: 0.65,
      angle: 70,
      speed: 1.2,
      scale: 0.95,
      rotation: 0,
      mouseTilt: 0.65,
      intro: true
    });
  } catch (err) {
    console.warn("MetallicPaint skipped:", err);
  }
  // The landing covers the hero while it is open: freeze the hidden one.
  if (!$("authLanding")?.hidden) destroyLogo?.setPaused?.(true);
}

/** The hero's metallic logo, sized for the landing card's header.

  Mounted once and then only paused or resumed: re-mounting on every sign-out
  would build a new canvas each time (and make the mark pop in late while the
  image is processed again). */
function syncLandingLogo() {
  const mount = $("landingLogoMount");
  if (!mount) return;
  if (!destroyLandingLogo) {
    // The card keeps its dark Uiverse surface in either theme, so the logo
    // keeps the light tint the hero uses on a dark background.
    try {
      destroyLandingLogo = mountMetallicPaint(mount, {
        imageSrc: "./logo.png",
        color: "#e5e7eb",
        backgroundColor: "transparent",
        lightMode: false,
        density: 2.2,
        softness: 0.12,
        dispersion: 0.35,
        distortion: 0.08,
        edgeBend: 0.65,
        angle: 70,
        speed: 1.2,
        scale: 0.95,
        rotation: 0,
        mouseTilt: 0.35,
        // The card already animates in; no second reveal on the mark, so it is
        // fully drawn the moment the card is on screen.
        intro: false
      });
    } catch (err) {
      console.warn("Landing logo skipped:", err);
      return;
    }
  }
  destroyLandingLogo?.setPaused?.(!!$("authLanding")?.hidden);
}

function applyTheme(theme, { persist = false } = {}) {
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "light" ? "#f6f5f2" : "#121315");
  const btn = $("themeToggleBtn");
  if (btn) {
    btn.setAttribute("aria-checked", String(theme === "dark"));
    btn.setAttribute("aria-label", "Dark mode");
    btn.title = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
  }
  document.querySelectorAll("[data-mode-choice]").forEach(option =>
    option.setAttribute("aria-pressed", String(option.dataset.modeChoice === theme)));
  if (persist) {
    try { localStorage.setItem(THEME_KEY, theme); } catch {}
  }
}

function applyAccent(accent, { persist = false } = {}) {
  const next = ACCENTS.includes(accent) ? accent : "ice";
  if (next === "ice") document.documentElement.removeAttribute("data-accent");
  else document.documentElement.setAttribute("data-accent", next);
  document.querySelectorAll("[data-accent-choice]").forEach(option =>
    option.setAttribute("aria-pressed", String(option.dataset.accentChoice === next)));
  if (persist) {
    try { localStorage.setItem(ACCENT_KEY, next); } catch {}
  }
}

function toggleTheme() {
  applyTheme(currentTheme() === "dark" ? "light" : "dark", { persist: true });
  mountHeroLogo();
}

function initTheme() {
  let savedAccent = null;
  try { savedAccent = localStorage.getItem(ACCENT_KEY); } catch {}
  applyAccent(ACCENTS.includes(savedAccent) ? savedAccent : "ice");

  let saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch {}
  const prefersLight = window.matchMedia?.("(prefers-color-scheme: light)").matches;
  applyTheme(saved === "light" || saved === "dark" ? saved : prefersLight ? "light" : "dark");
  mountHeroLogo();
  window.matchMedia?.("(prefers-color-scheme: light)").addEventListener?.("change", e => {
    let chosen = null;
    try { chosen = localStorage.getItem(THEME_KEY); } catch {}
    if (chosen) return;
    applyTheme(e.matches ? "light" : "dark");
    mountHeroLogo();
  });
}

window.tesseractUI = {
  openDrawer,
  closeDrawer,
  createNewSession,
  deployTunnelSignal,
  openAuthModal: async () => {
    $("authModal")?.classList.add("open");
    await prepareAuthModal();
  },
  closeAuthModal: () => $("authModal")?.classList.remove("open")
};

function init() {
  const tunnelEl = $("tunnelUrl");
  if (tunnelEl) {
    const savedUrl = normalizeTunnelUrl(localStorage.getItem(URL_KEY));
    if (savedUrl) {
      tunnelEl.value = savedUrl;
      appState.deployedTunnelUrl = savedUrl;
    }
  }
  appState.account = loadStoredAccount();
  renderAccountState();
  if (!appState.account) showLanding();
  closeDrawer();
  bindEvents();

  try {
    promptBarApi = mountPromptBar($("promptBarMount"), {
      onSend: text => sendMessage(text),
      onStop: () => {
        const base = normalizeTunnelUrl(appState.deployedTunnelUrl || $("tunnelUrl")?.value);
        if (base) {
          // Fire and forget: the Colab stops its model thread and frees the GPU,
          // which dropping the fetch on its own does not do.
          fetch(`${base}/stop`, {
            method: "POST",
            headers: requestHeaders(),
            keepalive: true
          }).catch(() => {});
        }
        activeAbortController?.abort();
      },
      onAttach: kind => $(kind === "docs" ? "docInput" : "fileInput")?.click(),
      onMic: isListening => (isListening ? stopVoiceCapture("end") : startVoiceCapture())
    });
  } catch (err) {
    console.warn("PromptBar skipped:", err);
  }

  initTheme();
  // Warm the landing mark once so every later sign-out shows it immediately.
  syncLandingLogo();

  startFirebase();

  if (appState.deployedTunnelUrl) checkBackendHealth(appState.deployedTunnelUrl);
}

init();
