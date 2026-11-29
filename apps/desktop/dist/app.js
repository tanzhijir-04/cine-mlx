// ============================================================================
// Cine-Upscale Desktop App (Tauri v2 + Native Zero-Copy Engine)
// Preserves Apple Fluid Spring Physics from cine-upscale-prototype.html
// Adds: Arbitrary Target FPS, Multi-Threaded Model Manager, Resource Monitor
// ============================================================================

const tauriCore = window.__TAURI__?.core;
const tauriEvent = window.__TAURI__?.event;
const tauriDialog = window.__TAURI__?.dialog;
const IS_TAURI = Boolean(tauriCore && tauriEvent);

async function invokeCmd(cmd, args = {}) {
  if (!IS_TAURI) throw new Error('Tauri runtime not available');
  return tauriCore.invoke(cmd, args);
}

// ============================================================================
// 1. APPLE FLUID SPRING PHYSICS
// ============================================================================
const prefersReducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const projectMomentum = (v, d = 0.992) => (v / 1000) * d / (1 - d);
const rubberband = (x, dim, c = 0.55) => (x * dim * c) / (dim + c * Math.abs(x));

class Spring1D {
  constructor(initial = 0, { damping = 1.0, response = 0.34 } = {}) {
    this.value = initial;
    this.target = initial;
    this.velocity = 0;
    this.damping = damping;
    this.response = response;
    this.resting = true;
  }
  setTarget(target, { velocity = null, damping = null, response = null } = {}) {
    this.target = target;
    if (velocity !== null) this.velocity = velocity;
    if (damping !== null) this.damping = damping;
    if (response !== null) this.response = response;
    if (prefersReducedMotion()) { this.snap(target); } else { this.resting = false; }
  }
  snap(v) { this.value = v; this.target = v; this.velocity = 0; this.resting = true; }
  step(dt) {
    if (this.resting) return this.value;
    // Unconditionally stable 8-substep semi-implicit integration (never bounces on slow frames!)
    const total = Math.min(dt, 0.032);
    const substeps = 8;
    const h = total / substeps;
    const w = (2 * Math.PI) / Math.max(this.response, 0.08);
    for (let i = 0; i < substeps; i++) {
      const a = -(w * w) * (this.value - this.target) - (2 * this.damping * w) * this.velocity;
      this.velocity += a * h;
      this.value += this.velocity * h;
    }
    if (Math.abs(this.value - this.target) < 0.0008 && Math.abs(this.velocity) < 0.01) {
      this.snap(this.target);
    }
    return this.value;
  }
}

// ============================================================================
// 2. APPLICATION STATE (Modular Switches + GMNet AI ITM + DaVinci Deliver)
// ============================================================================
const config = {
  // Independent module switches
  enableColor: true,
  enableVsr: true,
  enableVfi: false,

  // Module 1: Color & Neural ITM (709 -> Log / HDR)
  color: 'apple-log',              // apple-log | davinci-wg | hdr10-pq | hdr-hlg
  itmEngine: 'gmnet-fast',         // gmnet-fast | gmnet-fine | metal
  itmModelId: 'gmnet-realworld',   // gmnet-realworld | gmnet-cinema
  highlight: 85,
  grain: 6,

  // Module 2: VSR
  resolution: '1080p',
  modelId: 'realesrgan-general-x4v3',

  // Module 3: VFI
  fpsPreset: '60',                 // '30' | '50' | '60' | '90' | '120' | 'custom'
  customFps: 48,
  vfiModelId: 'metal-pyramid4-vfi',

  // Module 4: DaVinci-style Deliver Settings
  deliverPreset: 'davinci-master', // davinci-master | fcpx-prores | compact-log | web-hdr10 | sdr-share | custom
  container: 'mov',                // mov | mp4
  format: 'hevc',                  // hevc | prores-422 | prores-lt | prores | h264
  chroma: '422',                   // 420 | 422
  rateMode: 'bitrate',             // auto | bitrate
  quality: 72,
  bitrateMbps: 45,
  keyframeSec: 1,                  // 0 | 1 | 0.5
  audioMode: 'passthrough',        // passthrough | aac | none
};

const DELIVER_PRESETS = {
  'davinci-master': {
    label: '达芬奇精调',
    enableColor: true, color: 'apple-log', itmEngine: 'gmnet-fast',
    container: 'mov', format: 'hevc', chroma: '422', rateMode: 'bitrate', bitrateMbps: 45, quality: 78, keyframeSec: 1, audioMode: 'passthrough',
  },
  'fcpx-prores': {
    label: 'FCPX ProRes',
    enableColor: true, color: 'apple-log', itmEngine: 'gmnet-fast',
    container: 'mov', format: 'prores', chroma: '422', rateMode: 'auto', bitrateMbps: 180, quality: 90, keyframeSec: 0, audioMode: 'passthrough',
  },
  'compact-log': {
    label: '紧凑 10-bit',
    enableColor: true, color: 'apple-log', itmEngine: 'gmnet-fast',
    container: 'mov', format: 'hevc', chroma: '420', rateMode: 'auto', bitrateMbps: 24, quality: 70, keyframeSec: 1, audioMode: 'passthrough',
  },
  'web-hdr10': {
    label: 'HDR10 直出',
    enableColor: true, color: 'hdr10-pq', itmEngine: 'gmnet-fast',
    container: 'mp4', format: 'hevc', chroma: '420', rateMode: 'bitrate', bitrateMbps: 35, quality: 76, keyframeSec: 1, audioMode: 'aac',
  },
  'sdr-share': {
    label: 'SDR 通用',
    enableColor: false,
    container: 'mp4', format: 'h264', chroma: '420', rateMode: 'bitrate', bitrateMbps: 20, quality: 72, keyframeSec: 1, audioMode: 'aac',
  },
};

const session = {
  loaded: false,
  filePath: null,
  fileName: 'IMG_0482.MOV',
  customMedia: null,
  sourceW: 854,
  sourceH: 480,
  sourceFps: 24,
  durationSec: 12.0,
  timeSec: 0.0,
  playing: false,       // Start paused on real AI-rendered frame so user sees true VSR + HDR immediately!
  viewMode: 'lut',
  zoom200: false,
  scopeOpen: false,
  exporting: false,
  paused: false,
  progressPct: 0,
  lastExportPath: null,
  modelFilter: 'all',
  // Real MLX + Metal GPU rendered preview canvases (direct binary IPC, zero disk I/O)
  aiBeforeCanvas: null,
  aiAfterCanvas: null,
  aiFrameStale: true,
  aiRendering: false,
  aiPreviewMeta: null,
};

let modelsCatalog = [];
const activeDownloads = {}; // model_id -> DownloadProgressEvent

const RES_META = {
  '1080p': { w: 1920, h: 1080, px: 1.0 },
  '2k':    { w: 2560, h: 1440, px: 1.75 },
  '4k':    { w: 3840, h: 2160, px: 3.4 },
  '6k':    { w: 6144, h: 3456, px: 7.2 },
};

const FORMAT_META = {
  'hevc':       { mbps: 18.0,  isProRes: false, bitDepth: '10-bit', hint: '10-bit HEVC 硬件' },
  'prores-422': { mbps: 147.0, isProRes: true,  bitDepth: '10-bit', hint: 'ProRes 422 剪辑标准' },
  'prores-lt':  { mbps: 102.0, isProRes: true,  bitDepth: '10-bit', hint: 'ProRes LT 轻量 4:2:2' },
  'prores':     { mbps: 220.0, isProRes: true,  bitDepth: '10-bit', hint: 'ProRes HQ 母版级' },
  'h264':       { mbps: 20.0,  isProRes: false, bitDepth: '8-bit',  hint: 'H.264 通用兼容' },
};

function getTargetFps() {
  if (!config.enableVfi) {
    return Math.round(session.sourceFps * 100) / 100 || 24;
  }
  if (config.fpsPreset === 'custom') {
    const v = Number(config.customFps);
    return Number.isFinite(v) && v >= 1 ? Math.min(240, Math.max(1, v)) : 60;
  }
  return Number(config.fpsPreset) || 60;
}

function getEffectiveResolution() {
  if (!config.enableVsr) {
    return { w: session.sourceW, h: session.sourceH, px: Math.max(0.25, (session.sourceW * session.sourceH) / (1920 * 1080)) };
  }
  return RES_META[config.resolution] || RES_META['1080p'];
}

// ============================================================================
// 3. COLOR SCIENCE PREVIEW LUT (Matches Metal Shader Curves)
// ============================================================================
const sdrToLinear = (v) => v < 0.081 ? v / 4.5 : Math.pow(Math.max((v + 0.099) / 1.099, 0), 1 / 0.45);
const linearToRec709 = (v) => {
  const x = Math.min(1, Math.max(0, v));
  return x < 0.018 ? 4.5 * x : 1.099 * Math.pow(x, 0.45) - 0.099;
};
const encodeAppleLog = (r) => {
  if (r < -0.05641088) return 0;
  if (r < 0.01) return Math.min(1, Math.max(0, 47.28711236 * Math.pow(Math.max(r + 0.05641088, 0), 2)));
  return Math.min(1, Math.max(0, 0.08550479 * Math.log2(Math.max(r + 0.00964052, 1e-6)) + 0.69336945));
};
const encodeDWG = (x) => x <= 0.00262409
  ? Math.min(1, Math.max(0, x * 10.44426855))
  : Math.min(1, Math.max(0, (Math.log2(Math.max(x + 0.0075, 1e-6)) + 7.0) * 0.07329248));
const encodeACEScct = (x) => x <= 0.0078125
  ? Math.min(1, Math.max(0, 10.54023774 * x + 0.07290553))
  : Math.min(1, Math.max(0, (Math.log2(Math.max(x, 1e-6)) + 9.72) / 17.52));

function buildTransferLUT() {
  const lut = new Uint8ClampedArray(256);
  if (!config.enableColor) {
    for (let i = 0; i < 256; i++) lut[i] = i;
    return lut;
  }
  const isLog = config.color !== 'rec709';
  const str = config.highlight / 100;
  for (let i = 0; i < 256; i++) {
    let lin = sdrToLinear(i / 255);
    if (lin > 0.58) {
      const ex = (lin - 0.58) / 0.42;
      lin += (3.2 * str) * Math.pow(ex, 2.15);
    }
    lin += 0.0025 * str * Math.exp(-lin * 12);
    let out;
    if (!isLog) {
      out = linearToRec709(Math.min(1, (lin / (1 + 0.18 * lin)) * 1.12));
    } else {
      const logVal = config.color === 'apple-log' ? encodeAppleLog(lin)
        : config.color === 'davinci-wg' ? encodeDWG(lin) : encodeACEScct(lin);
      if (session.viewMode === 'raw') {
        out = logVal;
      } else {
        const s = 0.5 + 0.5 * Math.tanh((logVal - 0.42) * 1.62 * 1.48);
        out = Math.min(1, Math.max(0, s * 1.04 - 0.02));
      }
    }
    lut[i] = Math.round(Math.min(1, Math.max(0, out)) * 255);
  }
  return lut;
}

// ============================================================================
// 4. SEGMENTED CONTROLS & 1:1 SLIDERS
// ============================================================================
const segControllers = [];

function initSegmented(id, onChange) {
  const el = document.getElementById(id);
  const thumb = el.querySelector('.seg-thumb');
  const btns = Array.from(el.querySelectorAll('.seg-btn'));
  let ready = false;

  function sync(instant = false) {
    const active = btns.find(b => b.dataset.opt === el.dataset.value) || btns[0];
    btns.forEach(b => {
      const on = b === active;
      b.style.color = el.classList.contains('seg-dark-track')
        ? (on ? '#ffffff' : 'rgba(255,255,255,0.62)')
        : (on ? 'var(--foreground)' : 'var(--muted-foreground)');
    });
    if (!active || !active.offsetWidth) return;
    if (!ready || instant) {
      thumb.classList.add('no-anim');
      thumb.style.transform = `translate3d(${active.offsetLeft}px,0,0)`;
      thumb.style.width = `${active.offsetWidth}px`;
      void thumb.offsetWidth; // flush layout so subsequent clicks animate cleanly
      thumb.classList.remove('no-anim');
      ready = true;
    } else {
      thumb.style.transform = `translate3d(${active.offsetLeft}px,0,0)`;
      thumb.style.width = `${active.offsetWidth}px`;
    }
  }

  btns.forEach(b => b.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    if (el.dataset.value !== b.dataset.opt) {
      el.dataset.value = b.dataset.opt;
      sync(false);
      onChange(b.dataset.opt);
    }
  }));

  const ctrl = {
    el, sync,
    setValue(v, instant = false) { el.dataset.value = String(v); sync(instant); },
    step() {} // Handled smoothly on GPU compositor via CSS transition
  };
  segControllers.push(ctrl);
  return ctrl;
}

function initSlider(id, onInput) {
  const el = document.getElementById(id);
  const fill = el.querySelector('.apple-slider-fill');
  const knob = el.querySelector('.apple-slider-knob');
  const min = +el.dataset.min, max = +el.dataset.max;
  const paint = (v) => {
    const pct = ((v - min) / (max - min)) * 100;
    fill.style.width = `${pct}%`;
    knob.style.left = `${pct}%`;
  };
  paint(+el.dataset.value);

  const move = (e) => {
    const r = el.getBoundingClientRect();
    const v = Math.round(min + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (max - min));
    el.dataset.value = v;
    paint(v);
    onInput(v);
  };
  el.addEventListener('pointerdown', (e) => { el.setPointerCapture(e.pointerId); el.classList.add('dragging'); move(e); });
  el.addEventListener('pointermove', (e) => { if (el.classList.contains('dragging')) move(e); });
  const end = () => el.classList.remove('dragging');
  el.addEventListener('pointerup', end);
  el.addEventListener('pointercancel', end);
  return {
    setValue(v) {
      const clamped = Math.min(max, Math.max(min, v));
      el.dataset.value = clamped;
      paint(clamped);
    },
  };
}

// ============================================================================
// 5. ERROR BANNER, CONFIRM MODAL & TOAST
// ============================================================================
const errorBanner = document.getElementById('errorBanner');
const errorText = document.getElementById('errorText');
const errorActionBtn = document.getElementById('errorActionBtn');
let errorActionHandler = null;

function showError(msg, actionLabel, onAction) {
  errorText.textContent = msg;
  errorActionBtn.textContent = actionLabel || '重试';
  errorActionBtn.classList.toggle('hidden', !actionLabel);
  errorActionHandler = onAction || null;
  errorBanner.classList.remove('hidden');
}
function hideError() { errorBanner.classList.add('hidden'); }
errorActionBtn.addEventListener('pointerdown', () => { hideError(); if (errorActionHandler) errorActionHandler(); });
document.getElementById('errorDismissBtn').addEventListener('pointerdown', hideError);

const confirmModal = document.getElementById('confirmModal');
const confirmTitle = document.getElementById('confirmTitle');
const confirmBody = document.getElementById('confirmBody');
const confirmSecondary = document.getElementById('confirmSecondary');
const confirmPrimary = document.getElementById('confirmPrimary');
let confirmHandlers = { primary: null, secondary: null };

function openConfirm({ title, body, primaryLabel, secondaryLabel, onPrimary, onSecondary }) {
  confirmTitle.textContent = title;
  confirmBody.textContent = body;
  confirmPrimary.textContent = primaryLabel;
  confirmSecondary.textContent = secondaryLabel || '取消';
  confirmHandlers = { primary: onPrimary, secondary: onSecondary };
  confirmModal.classList.remove('closed');
  confirmModal.classList.add('open');
}
function closeConfirm() {
  confirmModal.classList.remove('open');
  confirmModal.classList.add('closed');
}
confirmSecondary.addEventListener('pointerdown', () => { const fn = confirmHandlers.secondary; closeConfirm(); if (fn) fn(); });
confirmPrimary.addEventListener('pointerdown', () => { const fn = confirmHandlers.primary; closeConfirm(); if (fn) fn(); });

const exportToast = document.getElementById('exportToast');
const toastText = document.getElementById('toastText');
const btnRevealFinder = document.getElementById('btnRevealFinder');
let toastTimer = null;

function showToast(text, showReveal = false) {
  toastText.textContent = text;
  btnRevealFinder.classList.toggle('hidden', !showReveal);
  exportToast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => exportToast.classList.remove('visible'), 5200);
}
btnRevealFinder.addEventListener('pointerdown', async () => {
  exportToast.classList.remove('visible');
  if (session.lastExportPath && IS_TAURI) {
    try { await invokeCmd('reveal_in_finder', { path: session.lastExportPath }); } catch {}
  }
});

// ============================================================================
// 6. MEDIA LOADING (Native Tauri Dialog + Asset Protocol)
// ============================================================================
const emptyView = document.getElementById('emptyView');
const workspaceView = document.getElementById('workspaceView');
const fileHeader = document.getElementById('fileHeader');
const fileNameLabel = document.getElementById('fileNameLabel');
const btnZoom = document.getElementById('btnZoom');
const btnScope = document.getElementById('btnScope');
const btnTopOpen = document.getElementById('btnTopOpen');

function enterWorkspace(meta, mediaEl = null) {
  hideError();
  session.loaded = true;
  session.filePath = meta.path || null;
  session.fileName = meta.file_name || 'IMG_0482.MOV';
  session.sourceW = meta.width || 854;
  session.sourceH = meta.height || 480;
  session.sourceFps = meta.fps || 24;
  session.durationSec = Math.max(0.5, meta.duration || 12.0);
  session.timeSec = Math.min(1.0, session.durationSec * 0.15);
  session.playing = false;
  session.customMedia = mediaEl;
  session.aiBeforeCanvas = null;
  session.aiAfterCanvas = null;
  session.aiFrameStale = true;
  if (mediaEl && mediaEl.pause) {
    mediaEl.pause();
    try { mediaEl.currentTime = session.timeSec; } catch {}
  }
  syncPlayIcon();

  fileNameLabel.textContent = session.fileName;
  emptyView.classList.add('hidden');
  workspaceView.classList.remove('hidden');
  fileHeader.classList.remove('hidden');
  btnZoom.classList.remove('hidden');
  btnScope.classList.remove('hidden');
  btnTopOpen.classList.remove('hidden');

  requestAnimationFrame(() => {
    segControllers.forEach(c => c.sync(true));
    positionWipeDOM(splitSpring.value);
    snapPipToCorner(pipCorner, true);
    syncUI();
    updateTimeUI();
    scheduleRealAiPreview(30);
  });
}

async function openVideoByPath(filePath) {
  try {
    const meta = await invokeCmd('probe_media', { path: filePath });
    const srcUrl = tauriCore.convertFileSrc(meta.path);
    const vid = document.createElement('video');
    vid.preload = 'auto';
    vid.src = srcUrl;
    vid.muted = true;
    vid.loop = true;
    vid.playsInline = true;
    vid.crossOrigin = 'anonymous';
    vid.onloadeddata = () => {
      enterWorkspace(meta, vid);
    };
    vid.onerror = () => {
      enterWorkspace(meta, null);
      showToast('已导入素材 · 使用原生硬件解码生成预览帧', false);
    };
  } catch (err) {
    const detail = err ? String(err).replace(/^Error:\s*/i, '') : '';
    showError(detail || '打不开这个视频。它可能已损坏或使用了暂不支持的编码，试试换一个 MP4 或 MOV。', '换一个视频', pickVideoFile);
  }
}

async function pickVideoFile() {
  if (!IS_TAURI || !tauriDialog) return;
  try {
    const selected = await tauriDialog.open({
      multiple: false,
      filters: [{ name: '视频文件', extensions: ['mp4', 'mov', 'm4v', 'mkv', 'avi', 'webm'] }],
    });
    if (selected && typeof selected === 'string') {
      await openVideoByPath(selected);
    }
  } catch (err) {
    showError(`打开文件选择器失败：${err}`, '重试', pickVideoFile);
  }
}

async function openSampleVideo() {
  if (IS_TAURI) {
    try {
      const samplePath = await invokeCmd('get_sample_video_path');
      if (samplePath) {
        await openVideoByPath(samplePath);
        return;
      }
    } catch {}
  }
  enterWorkspace({ path: null, file_name: 'IMG_0482.MOV (内置示例)', width: 854, height: 480, fps: 24, duration: 12.0 }, null);
}

function returnToEmpty() {
  if (session.exporting) {
    promptCancelExport();
    return;
  }
  if (session.customMedia && session.customMedia.pause) session.customMedia.pause();
  session.loaded = false;
  session.filePath = null;
  session.customMedia = null;
  workspaceView.classList.add('hidden');
  emptyView.classList.remove('hidden');
  fileHeader.classList.add('hidden');
  btnZoom.classList.add('hidden');
  btnScope.classList.add('hidden');
  btnTopOpen.classList.add('hidden');
}

document.getElementById('btnEmptyOpen').addEventListener('pointerdown', pickVideoFile);
document.getElementById('btnTopOpen').addEventListener('pointerdown', pickVideoFile);
document.getElementById('btnCloseFile').addEventListener('pointerdown', returnToEmpty);

// Native Tauri drag & drop support
const dropOverlay = document.getElementById('dropOverlay');
if (IS_TAURI && tauriEvent) {
  tauriEvent.listen('tauri://drag-enter', () => { dropOverlay.style.opacity = '1'; });
  tauriEvent.listen('tauri://drag-leave', () => { dropOverlay.style.opacity = '0'; });
  tauriEvent.listen('tauri://drag-drop', (event) => {
    dropOverlay.style.opacity = '0';
    const paths = event.payload?.paths;
    if (Array.isArray(paths) && paths.length > 0) {
      openVideoByPath(paths[0]);
    }
  });
}

// ============================================================================
// 7. MODEL DOWNLOAD MANAGER (Multi-Threaded + UX Writer Copy)
// ============================================================================
const btnModelTrigger = document.getElementById('btnModelTrigger');
const modelTriggerLabel = document.getElementById('modelTriggerLabel');
const selectedModelHint = document.getElementById('selectedModelHint');
const modelMenu = document.getElementById('modelMenu');
const btnVfiModelTrigger = document.getElementById('btnVfiModelTrigger');
const vfiModelTriggerLabel = document.getElementById('vfiModelTriggerLabel');
const selectedVfiModelHint = document.getElementById('selectedVfiModelHint');
const vfiModelMenu = document.getElementById('vfiModelMenu');
const modelModal = document.getElementById('modelModal');
const modelListContainer = document.getElementById('modelListContainer');
const modelStorageSummary = document.getElementById('modelStorageSummary');
const dlBadgeCount = document.getElementById('dlBadgeCount');
const selectThreads = document.getElementById('selectThreads');

function positionMenuPopover(menuEl, triggerEl) {
  if (!menuEl || !triggerEl) return;
  const r = triggerEl.getBoundingClientRect();
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const mw = 300;
  const left = Math.max(12, Math.min(vw - mw - 12, r.right - mw));
  menuEl.style.left = `${left}px`;

  // Measure natural height to decide whether to open downward or flip upward
  const estH = Math.min(menuEl.scrollHeight || 260, Math.min(420, vh * 0.7));
  const spaceBelow = vh - r.bottom - 14;
  if (spaceBelow >= estH || spaceBelow >= r.top - 14) {
    menuEl.style.top = `${r.bottom + 6}px`;
    menuEl.style.bottom = 'auto';
    menuEl.style.transformOrigin = 'top right';
  } else {
    menuEl.style.top = 'auto';
    menuEl.style.bottom = `${vh - r.top + 6}px`;
    menuEl.style.transformOrigin = 'bottom right';
  }
}

function setModelMenuOpen(open) {
  if (open) {
    if (vfiModelMenu) setVfiModelMenuOpen(false);
    positionMenuPopover(modelMenu, btnModelTrigger);
  }
  modelMenu.classList.toggle('open', open);
  modelMenu.classList.toggle('closed', !open);
  btnModelTrigger.setAttribute('aria-expanded', String(open));
}

function setVfiModelMenuOpen(open) {
  if (!vfiModelMenu || !btnVfiModelTrigger) return;
  if (open) {
    setModelMenuOpen(false);
    positionMenuPopover(vfiModelMenu, btnVfiModelTrigger);
  }
  vfiModelMenu.classList.toggle('open', open);
  vfiModelMenu.classList.toggle('closed', !open);
  btnVfiModelTrigger.setAttribute('aria-expanded', String(open));
}

const inspectorScrollEl = document.querySelector('.inspector-scroll');
if (inspectorScrollEl) {
  inspectorScrollEl.addEventListener('scroll', () => {
    setModelMenuOpen(false);
    setVfiModelMenuOpen(false);
  }, { passive: true });
}

function openModelModal() {
  setModelMenuOpen(false);
  setVfiModelMenuOpen(false);
  modelModal.classList.remove('closed');
  modelModal.classList.add('open');
  refreshModels();
}
function closeModelModal() {
  modelModal.classList.remove('open');
  modelModal.classList.add('closed');
}

document.getElementById('btnModelsTop').addEventListener('pointerdown', openModelModal);
document.getElementById('btnCloseModelModal').addEventListener('pointerdown', closeModelModal);
modelModal.addEventListener('pointerdown', (e) => { if (e.target === modelModal) closeModelModal(); });

document.getElementById('modelCatTabs').querySelectorAll('button').forEach(btn => {
  btn.addEventListener('pointerdown', () => {
    session.modelFilter = btn.dataset.cat;
    document.getElementById('modelCatTabs').querySelectorAll('button').forEach(b => b.classList.toggle('active', b === btn));
    renderModelManagerSheet();
  });
});

async function refreshModels() {
  if (!IS_TAURI) return;
  try {
    modelsCatalog = await invokeCmd('list_models');
    // Ensure currently selected model exists & is installed
    const cur = modelsCatalog.find(m => m.id === config.modelId && m.installed);
    if (!cur) {
      const firstInstalled = modelsCatalog.find(m => m.category === 'vsr' && m.installed) || modelsCatalog[0];
      if (firstInstalled) config.modelId = firstInstalled.id;
    }
    syncSelectedModelUI();
    renderModelDropdown();
    renderModelManagerSheet();
  } catch (err) {
    showError(`加载模型列表失败：${err}`, '重试', refreshModels);
  }
}

function syncSelectedModelUI() {
  const m = modelsCatalog.find(x => x.id === config.modelId);
  if (m) {
    modelTriggerLabel.textContent = m.name;
    selectedModelHint.textContent = m.summary;
  }
  const vm = modelsCatalog.find(x => x.id === config.vfiModelId) || modelsCatalog.find(x => x.category === 'vfi');
  if (vm && vfiModelTriggerLabel && selectedVfiModelHint) {
    vfiModelTriggerLabel.textContent = vm.name;
    selectedVfiModelHint.textContent = vm.summary;
  }
}

function updateDownloadBadge() {
  const count = Object.keys(activeDownloads).length;
  dlBadgeCount.textContent = String(count);
  dlBadgeCount.classList.toggle('hidden', count === 0);
}

async function startModelDownload(modelId) {
  const threads = parseInt(selectThreads.value, 10) || 8;
  activeDownloads[modelId] = {
    model_id: modelId,
    status: 'downloading',
    percent: 1,
    speed_mbps: 0,
    threads,
    chunk_percents: new Array(threads).fill(0),
  };
  updateDownloadBadge();
  renderModelDropdown();
  renderModelManagerSheet();

  try {
    await invokeCmd('download_model', { modelId, threads });
  } catch (err) {
    if (!String(err).includes('已取消')) {
      showError(String(err), '重试下载', () => startModelDownload(modelId));
    }
  } finally {
    delete activeDownloads[modelId];
    updateDownloadBadge();
    await refreshModels();
  }
}

async function cancelModelDownload(modelId) {
  try { await invokeCmd('cancel_model_download', { modelId }); } catch {}
}

function confirmDeleteModel(model) {
  openConfirm({
    title: `删除「${model.name}」？`,
    body: `这将从本地移除该权重文件并释放约 ${model.size_label} 空间，之后使用时需要重新下载。`,
    primaryLabel: '删除模型',
    secondaryLabel: '保留模型',
    onPrimary: async () => {
      try {
        await invokeCmd('delete_model', { modelId: model.id });
        showToast(`已删除 ${model.name}`, false);
        await refreshModels();
      } catch (err) {
        showError(`删除模型失败：${err}`, '关闭', null);
      }
    },
  });
}

function renderModelDropdown() {
  const vsrModels = modelsCatalog.filter(m => m.category === 'vsr');
  modelMenu.innerHTML = vsrModels.map(m => {
    const selected = config.modelId === m.id;
    const dl = activeDownloads[m.id];
    let right = '';
    if (dl) {
      right = `<span class="t-mono" style="font-size:11px;color:var(--primary);">${Math.round(dl.percent)}%</span>`;
    } else if (m.installed) {
      right = selected ? `<span style="color:var(--primary);font-weight:700;">✓</span>` : `<span style="font-size:10.5px;color:var(--muted-foreground);">${m.badge}</span>`;
    } else {
      right = `<button data-dl="${m.id}" class="dd-dl-btn pressable" style="padding:3px 8px;border-radius:6px;background:var(--primary);color:#fff;font-size:10.5px;font-weight:600;">下载 ${m.size_label}</button>`;
    }
    const bar = dl
      ? `<div class="progress-rail" style="height:3px;margin-top:6px;"><div class="progress-fill" style="width:${dl.percent}%;"></div></div>`
      : '';
    return `
      <div data-pick="${m.id}" class="model-row">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;">
          <span style="font-weight:600;color:var(--foreground);">${m.name}</span>
          ${right}
        </div>
        <div style="font-size:10.5px;color:var(--muted-foreground);margin-top:3px;line-height:1.35;">${m.summary}</div>
        ${bar}
      </div>
    `;
  }).join('') + `
    <div style="border-top:1px solid var(--border);margin-top:4px;padding-top:4px;">
      <button id="ddOpenManager" class="pressable btn-ghost" style="width:100%;justify-content:center;font-size:11.5px;color:var(--primary);">管理全部模型与多线程下载…</button>
    </div>
  `;

  modelMenu.querySelectorAll('.dd-dl-btn').forEach(btn => {
    btn.addEventListener('pointerdown', (e) => {
      e.stopPropagation();
      startModelDownload(btn.dataset.dl);
    });
  });
  modelMenu.querySelectorAll('.model-row').forEach(row => {
    row.addEventListener('pointerdown', () => {
      const m = modelsCatalog.find(x => x.id === row.dataset.pick);
      if (!m || !m.installed) return;
      config.modelId = m.id;
      syncSelectedModelUI();
      renderModelDropdown();
      setModelMenuOpen(false);
      syncUI();
      scheduleRealAiPreview(40);
    });
  });
  const mgrBtn = document.getElementById('ddOpenManager');
  if (mgrBtn) mgrBtn.addEventListener('pointerdown', (e) => { e.stopPropagation(); openModelModal(); });

  renderVfiModelDropdown();
}

function renderVfiModelDropdown() {
  if (!vfiModelMenu) return;
  const vfiModels = modelsCatalog.filter(m => m.category === 'vfi');
  vfiModelMenu.innerHTML = vfiModels.map(m => {
    const selected = config.vfiModelId === m.id;
    const dl = activeDownloads[m.id];
    let right = '';
    if (dl) {
      right = `<span class="t-mono" style="font-size:11px;color:var(--primary);">${Math.round(dl.percent)}%</span>`;
    } else if (m.installed) {
      right = selected ? `<span style="color:var(--primary);font-weight:700;">✓</span>` : `<span style="font-size:10.5px;color:var(--muted-foreground);">${m.badge}</span>`;
    } else {
      right = `<button data-vfi-dl="${m.id}" class="vfi-dd-dl-btn pressable" style="padding:3px 8px;border-radius:6px;background:var(--primary);color:#fff;font-size:10.5px;font-weight:600;">下载 ${m.size_label}</button>`;
    }
    return `
      <div data-vfi-pick="${m.id}" class="model-row">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;">
          <span style="font-weight:600;color:var(--foreground);">${m.name}</span>
          ${right}
        </div>
        <div style="font-size:10.5px;color:var(--muted-foreground);margin-top:3px;line-height:1.35;">${m.summary}</div>
      </div>
    `;
  }).join('') + `
    <div style="border-top:1px solid var(--border);margin-top:4px;padding-top:4px;">
      <button id="vfiDdOpenManager" class="pressable btn-ghost" style="width:100%;justify-content:center;font-size:11.5px;color:var(--primary);">管理全部模型…</button>
    </div>
  `;

  vfiModelMenu.querySelectorAll('.vfi-dd-dl-btn').forEach(btn => {
    btn.addEventListener('pointerdown', (e) => {
      e.stopPropagation();
      startModelDownload(btn.dataset.vfiDl);
    });
  });
  vfiModelMenu.querySelectorAll('[data-vfi-pick]').forEach(row => {
    row.addEventListener('pointerdown', () => {
      const m = modelsCatalog.find(x => x.id === row.dataset.vfiPick);
      if (!m || !m.installed) return;
      config.vfiModelId = m.id;
      syncSelectedModelUI();
      renderVfiModelDropdown();
      setVfiModelMenuOpen(false);
    });
  });
  const mgrBtn = document.getElementById('vfiDdOpenManager');
  if (mgrBtn) mgrBtn.addEventListener('pointerdown', (e) => { e.stopPropagation(); openModelModal(); });
}

function renderModelManagerSheet() {
  const installedCount = modelsCatalog.filter(m => m.installed).length;
  modelStorageSummary.textContent = `已就绪 ${installedCount} / ${modelsCatalog.length} 个模型`;

  const list = modelsCatalog.filter(m => session.modelFilter === 'all' || m.category === session.modelFilter);
  modelListContainer.innerHTML = list.map(m => {
    const dl = activeDownloads[m.id];
    const isSelected = (m.category === 'vsr' && config.modelId === m.id)
      || (m.category === 'itm' && config.itmModelId === m.id)
      || (m.category === 'vfi' && config.vfiModelId === m.id);
    let actionHtml = '';
    if (dl) {
      actionHtml = `
        <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">
          <span class="t-mono" style="font-size:11.5px;color:var(--primary);font-weight:600;">${Math.round(dl.percent)}% · ${dl.speed_mbps.toFixed(1)} MB/s</span>
          <button data-cancel-dl="${m.id}" class="pressable btn-subtle" style="height:26px;font-size:11px;">取消下载</button>
        </div>`;
    } else if (m.installed) {
      const pickBtn = (m.category === 'vsr' || m.category === 'itm' || m.category === 'vfi')
        ? (isSelected
          ? `<span class="model-tag ready">当前使用中</span>`
          : `<button data-use-model="${m.id}" class="pressable btn-subtle" style="height:28px;font-size:11.5px;">使用模型</button>`)
        : `<span class="model-tag ready">已就绪</span>`;
      const delBtn = !m.builtin
        ? `<button data-del-model="${m.id}" class="pressable btn-ghost" style="height:28px;font-size:11.5px;color:var(--error);">删除</button>`
        : '';
      actionHtml = `<div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">${pickBtn}${delBtn}</div>`;
    } else {
      actionHtml = `<button data-start-dl="${m.id}" class="pressable btn-primary" style="height:30px;padding:0 12px;font-size:11.5px;flex-shrink:0;">下载模型 · ${m.size_label}</button>`;
    }

    let progressBlock = '';
    if (dl) {
      const chunks = (dl.chunk_percents && dl.chunk_percents.length > 0) ? dl.chunk_percents : [dl.percent];
      const cols = `grid-template-columns:repeat(${chunks.length},1fr);`;
      const bars = chunks.map(p => `<div class="thread-bar-slot"><div class="thread-bar-fill" style="width:${Math.round(p)}%;"></div></div>`).join('');
      progressBlock = `
        <div style="margin-top:4px;">
          <div style="display:flex;justify-content:space-between;font-size:10.5px;color:var(--muted-foreground);margin-bottom:4px;">
            <span>${dl.threads} 线程并发分片下载中…</span>
            <span class="t-mono">${(dl.downloaded_bytes / (1024 * 1024)).toFixed(2)} / ${(dl.total_bytes / (1024 * 1024)).toFixed(2)} MB</span>
          </div>
          <div class="thread-bars" style="${cols}">${bars}</div>
        </div>`;
    }

    return `
      <div class="model-card ${isSelected ? 'active-model' : ''}">
        <div class="model-card-top">
          <div style="min-width:0;">
            <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap;">
              <span style="font-size:13.5px;font-weight:600;color:var(--foreground);">${m.name}</span>
              <span class="model-tag accent">${m.badge}</span>
              <span class="model-tag">${m.category_label}</span>
              <span class="t-mono" style="font-size:11px;color:var(--muted-foreground);">${m.size_label}</span>
            </div>
            <p style="margin:6px 0 0;font-size:12px;color:var(--foreground);line-height:1.5;">${m.summary}</p>
            <p style="margin:3px 0 0;font-size:11.5px;color:var(--muted-foreground);line-height:1.45;">${m.detail}</p>
          </div>
          ${actionHtml}
        </div>
        ${progressBlock}
      </div>
    `;
  }).join('');

  modelListContainer.querySelectorAll('[data-start-dl]').forEach(btn => {
    btn.addEventListener('pointerdown', () => startModelDownload(btn.dataset.startDl));
  });
  modelListContainer.querySelectorAll('[data-cancel-dl]').forEach(btn => {
    btn.addEventListener('pointerdown', () => cancelModelDownload(btn.dataset.cancelDl));
  });
  modelListContainer.querySelectorAll('[data-use-model]').forEach(btn => {
    btn.addEventListener('pointerdown', () => {
      const picked = modelsCatalog.find(x => x.id === btn.dataset.useModel);
      if (!picked) return;
      if (picked.category === 'itm') {
        config.itmModelId = picked.id;
        if (config.itmEngine === 'metal') config.itmEngine = 'gmnet-fast';
        if (segItmModelCtrl) segItmModelCtrl.setValue(config.itmModelId, false);
        if (segItmEngineCtrl) segItmEngineCtrl.setValue(config.itmEngine, false);
      } else if (picked.category === 'vfi') {
        config.vfiModelId = picked.id;
        syncSelectedModelUI();
        renderVfiModelDropdown();
      } else {
        config.modelId = picked.id;
        syncSelectedModelUI();
        renderModelDropdown();
      }
      renderModelManagerSheet();
      syncUI();
      scheduleRealAiPreview(40);
      showToast(`已切换为 ${picked.name}`, false);
    });
  });
  modelListContainer.querySelectorAll('[data-del-model]').forEach(btn => {
    btn.addEventListener('pointerdown', () => {
      const m = modelsCatalog.find(x => x.id === btn.dataset.delModel);
      if (m) confirmDeleteModel(m);
    });
  });
}

btnModelTrigger.addEventListener('pointerdown', (e) => {
  e.stopPropagation();
  setModelMenuOpen(!modelMenu.classList.contains('open'));
});
if (btnVfiModelTrigger) {
  btnVfiModelTrigger.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    setVfiModelMenuOpen(!vfiModelMenu.classList.contains('open'));
  });
}
document.addEventListener('pointerdown', (e) => {
  if (!modelMenu.contains(e.target) && !btnModelTrigger.contains(e.target)) setModelMenuOpen(false);
  if (vfiModelMenu && btnVfiModelTrigger && !vfiModelMenu.contains(e.target) && !btnVfiModelTrigger.contains(e.target)) {
    setVfiModelMenuOpen(false);
  }
});

if (IS_TAURI && tauriEvent) {
  tauriEvent.listen('model-download-progress', (ev) => {
    const p = ev.payload;
    if (!p) return;
    if (p.status === 'downloading') {
      activeDownloads[p.model_id] = p;
      updateDownloadBadge();
      renderModelDropdown();
      if (modelModal.classList.contains('open')) renderModelManagerSheet();
    } else {
      delete activeDownloads[p.model_id];
      updateDownloadBadge();
      if (p.status === 'completed') {
        const m = modelsCatalog.find(x => x.id === p.model_id);
        if (m) showToast(`下载完成 · ${m.name} 已就绪`, false);
      }
      refreshModels();
    }
  });
}

// ============================================================================
// 8. PERFORMANCE & RESOURCE MONITOR (Live CPU / Unified Memory / MLX GPU)
// ============================================================================
const monitorModal = document.getElementById('monitorModal');
const resDot = document.getElementById('resDot');
const resPillText = document.getElementById('resPillText');

const histCpu = new Array(48).fill(0);
const histMem = new Array(48).fill(0);
const histMlx = new Array(48).fill(0);

function openMonitor() {
  monitorModal.classList.remove('closed');
  monitorModal.classList.add('open');
  pollResources();
}
function closeMonitor() {
  monitorModal.classList.remove('open');
  monitorModal.classList.add('closed');
}
document.getElementById('btnMonitorPill').addEventListener('pointerdown', openMonitor);
document.getElementById('btnCloseMonitor').addEventListener('pointerdown', closeMonitor);
monitorModal.addEventListener('pointerdown', (e) => { if (e.target === monitorModal) closeMonitor(); });

document.getElementById('btnClearCache').addEventListener('pointerdown', async () => {
  if (!IS_TAURI) return;
  try {
    await invokeCmd('clear_mlx_cache');
    showToast('已释放 MLX 显存缓存', false);
    pollResources();
  } catch {}
});

function drawSparkline(canvasId, data, maxVal, color) {
  const c = document.getElementById(canvasId);
  if (!c) return;
  const g = c.getContext('2d');
  const w = c.width, h = c.height;
  g.clearRect(0, 0, w, h);

  // Subtle horizontal guide lines
  g.strokeStyle = 'rgba(255,255,255,0.07)';
  g.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach(r => {
    g.beginPath(); g.moveTo(0, r * h); g.lineTo(w, r * h); g.stroke();
  });

  const denom = Math.max(maxVal, 1);
  g.beginPath();
  data.forEach((v, idx) => {
    const x = (idx / (data.length - 1)) * w;
    const y = h - 4 - Math.min(1, Math.max(0, v / denom)) * (h - 8);
    if (idx === 0) g.moveTo(x, y); else g.lineTo(x, y);
  });
  g.strokeStyle = color;
  g.lineWidth = 2;
  g.stroke();

  g.lineTo(w, h);
  g.lineTo(0, h);
  g.closePath();
  g.fillStyle = color.replace('1)', '0.16)');
  g.fill();
}

async function pollResources() {
  if (!IS_TAURI) return;
  try {
    const s = await invokeCmd('get_system_resources');
    const cpu = Math.round(s.cpu_percent || 0);
    resPillText.textContent = s.is_exporting
      ? `导出中 ${s.export_fps.toFixed(1)} fps · MLX ${Math.round(s.mlx_active_mb)} MB`
      : `CPU ${cpu}% · 内存 ${s.mem_used_gb.toFixed(1)}G`;
    resDot.classList.toggle('busy', s.is_exporting || s.active_downloads > 0);

    histCpu.push(s.cpu_percent); histCpu.shift();
    histMem.push(s.mem_percent); histMem.shift();
    histMlx.push(s.mlx_active_mb); histMlx.shift();

    if (aboutEnvText && (s.gpu_name || s.cpu_brand)) {
      aboutEnvText.textContent = `${s.gpu_name || s.cpu_brand} · MLX C++ ${s.mlx_version} · ${s.mem_total_gb.toFixed(0)} GB 统一内存`;
    }

    if (monitorModal.classList.contains('open')) {
      document.getElementById('monHardwareSub').textContent =
        `${s.gpu_name || s.cpu_brand} · MLX C++ ${s.mlx_version} · 统一内存 ${s.mem_total_gb.toFixed(0)} GB`;
      document.getElementById('monCpuCores').textContent = `${s.cpu_cores} 核心`;
      document.getElementById('monCpuVal').textContent = `${cpu}%`;
      document.getElementById('monMemPct').textContent = `${s.mem_percent.toFixed(0)}%`;
      document.getElementById('monMemVal').textContent = `${s.mem_used_gb.toFixed(1)} / ${s.mem_total_gb.toFixed(0)} GB`;
      document.getElementById('monAppRss').textContent = `本应用进程占用：${s.app_rss_mb.toFixed(0)} MB`;
      document.getElementById('monGpuMax').textContent = `工作集上限 ${s.gpu_working_set_gb.toFixed(1)} GB`;
      document.getElementById('monMlxActive').textContent = `${s.mlx_active_mb.toFixed(0)} MB`;
      document.getElementById('monMlxDetail').textContent =
        `峰值 ${s.mlx_peak_mb.toFixed(0)} MB · 显存池缓存 ${s.mlx_cache_mb.toFixed(0)} MB`;

      const badge = document.getElementById('monEngineBadge');
      if (s.is_exporting) {
        badge.textContent = s.is_paused ? '已暂停' : '零拷贝渲染中';
        badge.className = 'model-tag accent';
      } else {
        badge.textContent = '待机中';
        badge.className = 'model-tag ready';
      }
      document.getElementById('monExportFps').textContent = `${s.export_fps.toFixed(1)} fps`;
      const epct = s.frames_total > 0 ? Math.min(100, (s.frames_done / s.frames_total) * 100) : 0;
      document.getElementById('monExportRail').style.width = `${epct.toFixed(1)}%`;
      document.getElementById('monExportDetail').textContent =
        `帧进度 ${s.frames_done} / ${s.frames_total} · 活跃下载 ${s.active_downloads} 项`;

      // Per-core CPU mini bars
      const coreEl = document.getElementById('monCoreBars');
      if (coreEl.children.length !== s.per_core_cpu.length) {
        coreEl.innerHTML = s.per_core_cpu
          .map(() => `<div class="core-bar-col"><div class="core-bar-fill" style="height:4%;"></div></div>`)
          .join('');
      }
      s.per_core_cpu.forEach((pct, idx) => {
        const fill = coreEl.children[idx]?.firstElementChild;
        if (fill) fill.style.height = `${Math.max(4, Math.min(100, pct)).toFixed(0)}%`;
      });

      drawSparkline('sparkCpu', histCpu, 100, 'rgba(10, 132, 255, 1)');
      drawSparkline('sparkMem', histMem, 100, 'rgba(48, 209, 88, 1)');
      const mlxScale = Math.max(512, ...histMlx, s.mlx_peak_mb * 1.15);
      drawSparkline('sparkMlx', histMlx, mlxScale, 'rgba(255, 159, 10, 1)');
    }
  } catch {}
}
setInterval(pollResources, 500);

// ============================================================================
// 9. SPLIT WIPE & PiP WAVEFORM PHYSICS
// ============================================================================
const stageContainer = document.getElementById('stageContainer');
const wipeLine = document.getElementById('wipeLine');
const wipeHit = document.getElementById('wipeHit');
const splitSpring = new Spring1D(0.5, { damping: 1.0, response: 0.34 });
let wipeDragging = false, wipeGrabOffset = 0, wipeHist = [];

function positionWipeDOM(ratio) {
  const x = ratio * (stageContainer.clientWidth || 1);
  wipeLine.style.transform = `translate3d(${x.toFixed(2)}px,0,0)`;
  wipeHit.style.transform = `translate3d(${x.toFixed(2)}px,0,0)`;
}

wipeHit.addEventListener('pointerdown', (e) => {
  e.preventDefault();
  wipeHit.setPointerCapture(e.pointerId);
  wipeHit.classList.add('dragging');
  wipeDragging = true;
  const r = stageContainer.getBoundingClientRect();
  wipeGrabOffset = (e.clientX - r.left) - splitSpring.value * r.width;
  splitSpring.snap(splitSpring.value);
  wipeHist = [{ x: e.clientX, t: performance.now() }];
});
wipeHit.addEventListener('pointermove', (e) => {
  if (!wipeDragging) return;
  const r = stageContainer.getBoundingClientRect();
  let x = (e.clientX - r.left) - wipeGrabOffset;
  if (x < 16) x = 16 - rubberband(16 - x, r.width * 0.25, 0.5);
  else if (x > r.width - 16) x = (r.width - 16) + rubberband(x - (r.width - 16), r.width * 0.25, 0.5);
  const ratio = x / r.width;
  splitSpring.snap(ratio);
  positionWipeDOM(ratio);
  wipeHist.push({ x: e.clientX, t: performance.now() });
  if (wipeHist.length > 6) wipeHist.shift();
});
const releaseWipe = () => {
  if (!wipeDragging) return;
  wipeDragging = false;
  wipeHit.classList.remove('dragging');
  const r = stageContainer.getBoundingClientRect();
  let v = 0;
  if (wipeHist.length >= 2) {
    const dt = (wipeHist[wipeHist.length - 1].t - wipeHist[0].t) / 1000;
    if (dt > 0.004 && dt < 0.25) v = (wipeHist[wipeHist.length - 1].x - wipeHist[0].x) / dt;
  }
  const targetPx = Math.min(r.width - 28, Math.max(28, splitSpring.value * r.width + projectMomentum(v, 0.99)));
  const flick = Math.abs(v) > 420;
  splitSpring.setTarget(targetPx / r.width, { velocity: v / r.width, damping: flick ? 0.84 : 1.0, response: 0.34 });
};
wipeHit.addEventListener('pointerup', releaseWipe);
wipeHit.addEventListener('pointercancel', releaseWipe);
wipeHit.addEventListener('dblclick', () => splitSpring.setTarget(0.5, { damping: 0.88, response: 0.34 }));

// PiP Waveform Scope
const pipScope = document.getElementById('pipScope');
const pipX = new Spring1D(16, { damping: 1.0, response: 0.4 });
const pipY = new Spring1D(52, { damping: 1.0, response: 0.4 });
let pipCorner = 'bl', pipDragging = false, pipGX = 0, pipGY = 0, pipHist = [];

function getPipCorners() {
  const w = stageContainer.clientWidth || 720, h = stageContainer.clientHeight || 480;
  const pw = pipScope.offsetWidth || 224, ph = pipScope.offsetHeight || 100;
  return {
    tl: { x: 16, y: 52 },
    tr: { x: Math.max(16, w - pw - 16), y: 52 },
    bl: { x: 16, y: Math.max(52, h - ph - 66) },
    br: { x: Math.max(16, w - pw - 16), y: Math.max(52, h - ph - 66) },
  };
}
function snapPipToCorner(key, instant = false, vx = 0, vy = 0) {
  pipCorner = key;
  const c = getPipCorners()[key];
  if (instant) {
    pipX.snap(c.x); pipY.snap(c.y);
    pipScope.style.transform = `translate3d(${c.x}px,${c.y}px,0)`;
  } else {
    pipX.setTarget(c.x, { velocity: vx, damping: 1.0, response: 0.4 });
    pipY.setTarget(c.y, { velocity: vy, damping: 1.0, response: 0.4 });
  }
}
pipScope.addEventListener('pointerdown', (e) => {
  pipScope.setPointerCapture(e.pointerId);
  pipScope.classList.add('dragging');
  pipDragging = true;
  const r = stageContainer.getBoundingClientRect();
  pipGX = (e.clientX - r.left) - pipX.value;
  pipGY = (e.clientY - r.top) - pipY.value;
  pipX.snap(pipX.value); pipY.snap(pipY.value);
  pipHist = [{ x: e.clientX, y: e.clientY, t: performance.now() }];
});
pipScope.addEventListener('pointermove', (e) => {
  if (!pipDragging) return;
  const r = stageContainer.getBoundingClientRect();
  const nx = (e.clientX - r.left) - pipGX, ny = (e.clientY - r.top) - pipGY;
  pipX.snap(nx); pipY.snap(ny);
  pipScope.style.transform = `translate3d(${nx.toFixed(1)}px,${ny.toFixed(1)}px,0)`;
  pipHist.push({ x: e.clientX, y: e.clientY, t: performance.now() });
  if (pipHist.length > 6) pipHist.shift();
});
const releasePip = () => {
  if (!pipDragging) return;
  pipDragging = false;
  pipScope.classList.remove('dragging');
  let vx = 0, vy = 0;
  if (pipHist.length >= 2) {
    const dt = (pipHist[pipHist.length - 1].t - pipHist[0].t) / 1000;
    if (dt > 0.004 && dt < 0.25) {
      vx = (pipHist[pipHist.length - 1].x - pipHist[0].x) / dt;
      vy = (pipHist[pipHist.length - 1].y - pipHist[0].y) / dt;
    }
  }
  const px = pipX.value + projectMomentum(vx, 0.996), py = pipY.value + projectMomentum(vy, 0.996);
  let best = 'bl', bestD = Infinity;
  for (const [k, pt] of Object.entries(getPipCorners())) {
    const d = Math.hypot(pt.x - px, pt.y - py);
    if (d < bestD) { bestD = d; best = k; }
  }
  snapPipToCorner(best, false, vx, vy);
};
pipScope.addEventListener('pointerup', releasePip);
pipScope.addEventListener('pointercancel', releasePip);

// ============================================================================
// 10. VIEWPORT RENDERER (Real Video Frame + Procedural Fallback + Log/LUT)
// ============================================================================
const stageCanvas = document.getElementById('stageCanvas');
const ctx = stageCanvas.getContext('2d', { willReadFrequently: true });
const scopeCanvas = document.getElementById('scopeCanvas');
const sctx = scopeCanvas.getContext('2d');
const bufLow = document.createElement('canvas'), ctxLow = bufLow.getContext('2d');
const bufHigh = document.createElement('canvas'), ctxHigh = bufHigh.getContext('2d', { willReadFrequently: true });
const bufSample = document.createElement('canvas'); bufSample.width = 80; bufSample.height = 84;
const ctxSample = bufSample.getContext('2d', { willReadFrequently: true });
const zoomSpring = new Spring1D(1.0, { damping: 1.0, response: 0.34 });

function drawScene(c, w, h, t, hi) {
  c.save();
  if (session.customMedia && session.customMedia.readyState >= 2) {
    const mw = session.customMedia.videoWidth || w;
    const mh = session.customMedia.videoHeight || h;
    const s = Math.min(w / mw, h / mh);
    c.fillStyle = '#090a0d';
    c.fillRect(0, 0, w, h);
    c.drawImage(session.customMedia, (w - mw * s) / 2, (h - mh * s) / 2, mw * s, mh * s);
    c.restore();
    return;
  }

  // Fallback neon rainy night street scene (from prototype)
  const sky = c.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, '#070b17'); sky.addColorStop(0.55, '#131d36'); sky.addColorStop(1, '#090b10');
  c.fillStyle = sky; c.fillRect(0, 0, w, h);

  const glow = c.createRadialGradient(w * 0.55, h * 0.38, 8, w * 0.55, h * 0.38, w * 0.44);
  glow.addColorStop(0, 'rgba(255, 230, 186, 0.96)');
  glow.addColorStop(0.26, 'rgba(255, 96, 140, 0.42)');
  glow.addColorStop(0.64, 'rgba(42, 132, 255, 0.14)');
  glow.addColorStop(1, 'rgba(0,0,0,0)');
  c.fillStyle = glow; c.fillRect(0, 0, w, h);

  [
    { x: 0.0, bw: 0.22, bh: 0.86, col: '#0c111f' },
    { x: 0.18, bw: 0.16, bh: 0.72, col: '#101729' },
    { x: 0.68, bw: 0.17, bh: 0.78, col: '#101626' },
    { x: 0.80, bw: 0.22, bh: 0.90, col: '#0b0f1b' },
  ].forEach((b, bi) => {
    const bx = b.x * w, by = h * (1 - b.bh), bw = b.bw * w, bh = b.bh * h;
    c.fillStyle = b.col; c.fillRect(bx, by, bw, bh);
    const cols = hi ? 6 : 4, rows = hi ? 14 : 8;
    for (let r = 1; r < rows; r++) {
      for (let col = 1; col < cols; col++) {
        const seed = Math.sin((bi + 1) * 19.3 + r * 7.1 + col * 13.7);
        if (seed > 0.18) {
          c.fillStyle = seed > 0.72 ? 'rgba(255,238,195,0.88)' : 'rgba(130,196,255,0.45)';
          c.fillRect(bx + (col / cols) * bw, by + (r / rows) * bh * 0.75, bw * 0.09, bh * 0.024);
        }
      }
    }
  });

  const roadY = h * 0.66;
  const road = c.createLinearGradient(0, roadY, 0, h);
  road.addColorStop(0, '#101521'); road.addColorStop(1, '#05060a');
  c.fillStyle = road; c.fillRect(0, roadY, w, h - roadY);

  [
    { x: 0.21, y: 0.26, sw: 0.055, sh: 0.28, color: '#ff3b7f', label: '映' },
    { x: 0.72, y: 0.22, sw: 0.06, sh: 0.30, color: '#38d9ff', label: '光' },
    { x: 0.62, y: 0.36, sw: 0.048, sh: 0.18, color: '#ff9f1c', label: '夜' },
  ].forEach(s => {
    const sx = s.x * w, sy = s.y * h, sw = s.sw * w, sh = s.sh * h;
    c.save();
    c.shadowColor = s.color; c.shadowBlur = hi ? 22 : 10;
    c.fillStyle = '#0d1018'; c.strokeStyle = s.color; c.lineWidth = hi ? 2.4 : 1.4;
    c.fillRect(sx, sy, sw, sh); c.strokeRect(sx, sy, sw, sh);
    c.fillStyle = '#ffffff';
    c.font = `700 ${Math.round(sw * 0.66)}px "PingFang SC", sans-serif`;
    c.textAlign = 'center'; c.textBaseline = 'middle';
    c.fillText(s.label, sx + sw / 2, sy + sh * 0.5);
    c.restore();
  });
  c.restore();
}

// ============================================================================
// REAL MLX NEURAL VSR + 2-PASS METAL SDR-TO-HDR LIVE PREVIEW ENGINE
// Direct binary IPC ArrayBuffer -> Offscreen Canvas (0 disk I/O, 0 cache bugs!)
// ============================================================================
const aiPreviewDot = document.getElementById('aiPreviewDot');
const aiPreviewText = document.getElementById('aiPreviewText');
let aiPreviewTimer = null;
let aiReqCounter = 0;
let lastFastScrubTs = 0;

function ensureOffscreenCanvas(existing, w, h) {
  const c = existing || document.createElement('canvas');
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
  }
  return c;
}

function scheduleRealAiPreview(delayMs = 120) {
  if (!IS_TAURI || !session.loaded || !session.filePath || session.exporting) return;
  clearTimeout(aiPreviewTimer);
  aiPreviewTimer = setTimeout(() => runRealAiPreview(false), delayMs);
}

async function runRealAiPreview(fastScrub = false) {
  if (!IS_TAURI || !session.loaded || !session.filePath || session.exporting) return;
  const reqId = ++aiReqCounter;
  session.aiRendering = true;
  if (!fastScrub) {
    if (aiPreviewDot) aiPreviewDot.style.background = 'var(--primary)';
    if (aiPreviewText) aiPreviewText.textContent = '正在生成实时对比帧…';
  }

  const curModel = modelsCatalog.find(m => m.id === config.modelId);
  const curItmModel = modelsCatalog.find(m => m.id === config.itmModelId);
  try {
    const rawBuf = await invokeCmd('render_preview_frame', {
      req: {
        input_path: session.filePath,
        time_sec: session.timeSec,
        enable_vsr: config.enableVsr,
        enable_color: config.enableColor,
        model_id: config.modelId,
        weights_path: curModel?.local_path || null,
        itm_engine: config.itmEngine,
        itm_model_id: config.itmModelId,
        itm_weights_path: curItmModel?.local_path || null,
        color_space: config.color,
        view_mode: session.viewMode,
        highlight: config.highlight,
        grain: config.grain,
        fast_scrub: fastScrub,
      },
    });
    if (reqId !== aiReqCounter) return; // superseded by newer slider/scrub

    const ab = rawBuf instanceof ArrayBuffer ? rawBuf : rawBuf.buffer;
    const dv = new DataView(ab);
    const jsonLen = dv.getUint32(0, true);
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 4, jsonLen)));
    const rgbaLen = meta.width * meta.height * 4;
    const beforeSlice = new Uint8ClampedArray(ab, 4 + jsonLen, rgbaLen);
    const afterSlice = new Uint8ClampedArray(ab, 4 + jsonLen + rgbaLen, rgbaLen);

    const bCan = ensureOffscreenCanvas(session.aiBeforeCanvas, meta.width, meta.height);
    const aCan = ensureOffscreenCanvas(session.aiAfterCanvas, meta.width, meta.height);
    bCan.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(beforeSlice), meta.width, meta.height), 0, 0);
    aCan.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(afterSlice), meta.width, meta.height), 0, 0);

    session.aiBeforeCanvas = bCan;
    session.aiAfterCanvas = aCan;
    session.aiFrameStale = false;
    session.aiPreviewMeta = meta;

    if (aiPreviewDot) aiPreviewDot.style.background = fastScrub ? 'var(--warning)' : 'var(--success)';
    if (aiPreviewText) {
      if (fastScrub) {
        aiPreviewText.textContent = `快速定位中 · ${Math.round(meta.elapsed_ms)}ms`;
      } else {
        const hitTag = meta.cache_hit ? '秒刷' : `${Math.round(meta.elapsed_ms)}ms`;
        const parts = [];
        if (config.enableColor) {
          if (meta.itm_used && meta.itm_used.includes('gmnet')) {
            const evTxt = meta.ai_peak_ev > 0.05 ? ` +${meta.ai_peak_ev.toFixed(2)} EV` : '';
            parts.push(`GMNet AI${evTxt}`);
          } else {
            parts.push('Metal 算法');
          }
        }
        if (config.enableVsr) {
          const vsrLabel = (meta.vsr_used || '').includes('rrdb')
            ? 'Real-ESRGAN 精细'
            : (meta.vsr_used || '').includes('realesrgan')
              ? 'Real-ESRGAN 超分'
              : 'Metal 锐化';
          parts.push(`${vsrLabel} ${meta.sr_width}×${meta.sr_height}`);
        }
        if (parts.length === 0) parts.push('原片直通（全部增强已关闭）');
        aiPreviewText.textContent = `${parts.join(' · ')} · ${hitTag}`;
      }
    }
  } catch (err) {
    if (reqId !== aiReqCounter) return;
    if (aiPreviewDot) aiPreviewDot.style.background = 'var(--warning)';
    if (aiPreviewText) aiPreviewText.textContent = '预览帧更新失败，拖动进度条或切换参数可重试';
  } finally {
    if (reqId === aiReqCounter) session.aiRendering = false;
  }
}

function renderFrame() {
  if (!session.loaded) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = stageContainer.clientWidth || 720, ch = stageContainer.clientHeight || 480;
  const tw = Math.round(cw * dpr), th = Math.round(ch * dpr);
  if (stageCanvas.width !== tw || stageCanvas.height !== th) { stageCanvas.width = tw; stageCanvas.height = th; }

  const zoom = zoomSpring.value;
  const splitX = splitSpring.value * cw;

  // WHEN PAUSED & NOT SCRUBBING & FRESH AI PREVIEW READY -> RENDER PIXEL-EXACT MLX VSR + SDR-TO-HDR!
  const useAiCanvas = (!session.playing && !scrubbing && !session.aiFrameStale && session.aiBeforeCanvas && session.aiAfterCanvas)
    || (!session.customMedia && session.aiBeforeCanvas && session.aiAfterCanvas);

  if (useAiCanvas) {
    const mw = session.aiAfterCanvas.width || cw;
    const mh = session.aiAfterCanvas.height || ch;
    const s = Math.min(cw / mw, ch / mh);
    const dw = mw * s, dh = mh * s;
    const dx = (cw - dw) / 2, dy = (ch - dh) / 2;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#090a0d';
    ctx.fillRect(0, 0, cw, ch);

    ctx.save();
    ctx.beginPath(); ctx.rect(0, 0, Math.max(0, splitX), ch); ctx.clip();
    ctx.translate(cw / 2, ch / 2); ctx.scale(zoom, zoom); ctx.translate(-cw / 2, -ch / 2);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(session.aiBeforeCanvas, dx, dy, dw, dh);
    ctx.restore();

    ctx.save();
    ctx.beginPath(); ctx.rect(Math.max(0, splitX), 0, Math.max(0, cw - splitX), ch); ctx.clip();
    ctx.translate(cw / 2, ch / 2); ctx.scale(zoom, zoom); ctx.translate(-cw / 2, -ch / 2);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(session.aiAfterCanvas, dx, dy, dw, dh);
    ctx.restore();
    ctx.restore();

    if (session.scopeOpen) {
      if (bufLow.width !== 160 || bufLow.height !== 90) { bufLow.width = 160; bufLow.height = 90; }
      if (bufHigh.width !== 160 || bufHigh.height !== 90) { bufHigh.width = 160; bufHigh.height = 90; }
      ctxLow.drawImage(session.aiBeforeCanvas, 0, 0, 160, 90);
      ctxHigh.drawImage(session.aiAfterCanvas, 0, 0, 160, 90);
      renderScope();
    }
    return;
  }

  // Smooth real-time playback fallback while playing video
  const beforeT = Math.floor(session.timeSec * session.sourceFps) / session.sourceFps;
  const afterFps = getTargetFps();
  const afterT = Math.floor(session.timeSec * afterFps) / afterFps;

  const lowScale = config.resolution === '6k' ? 0.25 : config.resolution === '4k' ? 0.3 : 0.4;
  const lw = Math.max(180, Math.round(cw * lowScale)), lh = Math.max(100, Math.round(ch * lowScale));
  if (bufLow.width !== lw || bufLow.height !== lh) { bufLow.width = lw; bufLow.height = lh; }
  drawScene(ctxLow, lw, lh, beforeT, false);

  const hw = Math.min(860, Math.max(480, Math.round(cw * 1.0)));
  const hh = Math.round(hw * (ch / cw));
  if (bufHigh.width !== hw || bufHigh.height !== hh) { bufHigh.width = hw; bufHigh.height = hh; }
  drawScene(ctxHigh, hw, hh, afterT, true);

  const img = ctxHigh.getImageData(0, 0, hw, hh);
  const d = img.data;
  const lut = buildTransferLUT();
  const grainAmp = (config.grain / 100) * 44;
  const isRawLog = (config.color === 'apple-log' || config.color === 'davinci-wg') && session.viewMode === 'raw';
  let seed = (Math.floor(afterT * 1000) * 1664525 + 1013904223) >>> 0;

  for (let i = 0; i < d.length; i += 4) {
    let r = lut[d[i]], g = lut[d[i + 1]], b = lut[d[i + 2]];
    if (isRawLog) {
      const luma = 0.2627 * r + 0.6780 * g + 0.0593 * b;
      const desat = config.color === 'davinci-wg' ? 0.42 : 0.36;
      r = r * (1 - desat) + luma * desat;
      g = g * (1 - desat) + luma * desat;
      b = b * (1 - desat) + luma * desat;
    }
    if (grainAmp > 0.3) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const gn = (((seed >>> 24) / 255) - 0.5) * grainAmp * (0.35 + 0.65 * 4 * (g / 255) * (1 - g / 255));
      r += gn; g += gn; b += gn;
    }
    d[i] = r; d[i + 1] = g; d[i + 2] = b;
  }
  ctxHigh.putImageData(img, 0, 0);

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.save();
  ctx.beginPath(); ctx.rect(0, 0, Math.max(0, splitX), ch); ctx.clip();
  ctx.translate(cw / 2, ch / 2); ctx.scale(zoom, zoom); ctx.translate(-cw / 2, -ch / 2);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'low';
  ctx.drawImage(bufLow, 0, 0, cw, ch);
  ctx.restore();

  ctx.save();
  ctx.beginPath(); ctx.rect(Math.max(0, splitX), 0, Math.max(0, cw - splitX), ch); ctx.clip();
  ctx.translate(cw / 2, ch / 2); ctx.scale(zoom, zoom); ctx.translate(-cw / 2, -ch / 2);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bufHigh, 0, 0, cw, ch);
  ctx.restore();
  ctx.restore();

  if (session.scopeOpen) renderScope();
}

function renderScope() {
  const sw = scopeCanvas.width, sh = scopeCanvas.height, half = sw / 2;
  sctx.clearRect(0, 0, sw, sh);
  sctx.strokeStyle = 'rgba(255,255,255,0.1)';
  [0.2, 0.5, 0.8].forEach(y => { sctx.beginPath(); sctx.moveTo(0, y * sh); sctx.lineTo(sw, y * sh); sctx.stroke(); });
  sctx.strokeStyle = 'rgba(255,255,255,0.22)';
  sctx.beginPath(); sctx.moveTo(half, 0); sctx.lineTo(half, sh); sctx.stroke();

  ctxSample.drawImage(bufLow, 0, 0, 80, 84);
  const lo = ctxSample.getImageData(0, 0, 80, 84).data;
  ctxSample.drawImage(bufHigh, 0, 0, 80, 84);
  const hi = ctxSample.getImageData(0, 0, 80, 84).data;

  sctx.fillStyle = 'rgba(255, 214, 150, 0.28)';
  for (let x = 0; x < 80; x++) {
    const px = (x / 80) * (half - 2);
    for (let y = 0; y < 84; y += 2) {
      const i = (y * 80 + x) * 4;
      const l = (0.2126 * lo[i] + 0.7152 * lo[i + 1] + 0.0722 * lo[i + 2]) / 255;
      sctx.fillRect(px, sh - 3 - l * (sh - 6), 1.4, 1.4);
    }
  }
  sctx.fillStyle = 'rgba(48, 209, 88, 0.34)';
  for (let x = 0; x < 80; x++) {
    const px = half + 2 + (x / 80) * (half - 4);
    for (let y = 0; y < 84; y += 2) {
      const i = (y * 80 + x) * 4;
      const l = (0.2627 * hi[i] + 0.6780 * hi[i + 1] + 0.0593 * hi[i + 2]) / 255;
      sctx.fillRect(px, sh - 3 - l * (sh - 6), 1.4, 1.4);
    }
  }
}

// ============================================================================
// 11. MODULAR SWITCHES, DAVINCI DELIVER PRESETS & REAL ZERO-COPY EXPORT
// ============================================================================
const lutBarWrap = document.getElementById('lutBarWrap');
const qualityCollapse = document.getElementById('qualityCollapse');
const customFpsCollapse = document.getElementById('customFpsCollapse');
const inputCustomFps = document.getElementById('inputCustomFps');
const resReadout = document.getElementById('resReadout');
const fpsReadout = document.getElementById('fpsReadout');
const colorSubStatus = document.getElementById('colorSubStatus');
const formatHint = document.getElementById('formatHint');
const afterCornerTag = document.getElementById('afterCornerTag');
const exportSummary = document.getElementById('exportSummary');

const toggleColor = document.getElementById('toggleColor');
const toggleVsr = document.getElementById('toggleVsr');
const toggleVfi = document.getElementById('toggleVfi');
const cardColor = document.getElementById('cardColor');
const cardVsr = document.getElementById('cardVsr');
const cardVfi = document.getElementById('cardVfi');
const collapseColor = document.getElementById('collapseColor');
const collapseVsr = document.getElementById('collapseVsr');
const collapseVfi = document.getElementById('collapseVfi');
const collapseItmModel = document.getElementById('collapseItmModel');

const deliverPresetLabel = document.getElementById('deliverPresetLabel');
const selContainer = document.getElementById('selContainer');
const selCodec = document.getElementById('selCodec');
const selChroma = document.getElementById('selChroma');
const selKeyframe = document.getElementById('selKeyframe');
const selAudio = document.getElementById('selAudio');
const rateAutoBox = document.getElementById('rateAutoBox');
const rateBitrateBox = document.getElementById('rateBitrateBox');

function estimateExport() {
  const r = getEffectiveResolution();
  const f = FORMAT_META[config.format] || FORMAT_META['hevc'];
  const tfps = getTargetFps();
  const fpsRatio = tfps / Math.max(1, session.sourceFps);
  let mbps;
  if (f.isProRes) {
    mbps = f.mbps * Math.pow(r.px, 0.85) * Math.pow(Math.max(0.5, fpsRatio), 0.75);
  } else if (config.rateMode === 'bitrate') {
    mbps = config.bitrateMbps;
  } else {
    const qFactor = Math.pow(1.032, config.quality - 68);
    mbps = f.mbps * Math.pow(r.px, 0.72) * Math.pow(Math.max(0.5, fpsRatio), 0.55) * qFactor;
  }
  const mb = (mbps * session.durationSec) / 8;
  return {
    sizeStr: mb >= 1000 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(1)} MB`,
  };
}

let segLutCtrl = null;
let segColorCtrl = null;
let segItmEngineCtrl = null;
let segItmModelCtrl = null;
let segRateModeCtrl = null;
let sliderQualityCtrl = null;
let sliderBitrateCtrl = null;

function markDeliverCustom() {
  config.deliverPreset = 'custom';
  document.querySelectorAll('#deliverPresets .preset-pill').forEach(b => b.classList.remove('active'));
}

function applyDeliverPreset(presetId) {
  const p = DELIVER_PRESETS[presetId];
  if (!p) return;
  config.deliverPreset = presetId;
  if (typeof p.enableColor === 'boolean') {
    config.enableColor = p.enableColor;
    toggleColor.checked = p.enableColor;
  }
  if (p.color) {
    config.color = p.color;
    if (segColorCtrl) segColorCtrl.setValue(p.color, false);
  }
  if (p.itmEngine) {
    config.itmEngine = p.itmEngine;
    if (segItmEngineCtrl) segItmEngineCtrl.setValue(p.itmEngine, false);
  }
  config.container = p.container;
  config.format = p.format;
  config.chroma = p.chroma;
  config.rateMode = p.rateMode;
  config.bitrateMbps = p.bitrateMbps;
  config.quality = p.quality;
  config.keyframeSec = p.keyframeSec;
  config.audioMode = p.audioMode;

  selContainer.value = config.container;
  selCodec.value = config.format;
  selChroma.value = config.chroma;
  selKeyframe.value = String(config.keyframeSec);
  selAudio.value = config.audioMode;
  if (segRateModeCtrl) segRateModeCtrl.setValue(config.rateMode, false);
  if (sliderQualityCtrl) sliderQualityCtrl.setValue(config.quality);
  if (sliderBitrateCtrl) sliderBitrateCtrl.setValue(config.bitrateMbps);
  document.getElementById('valQuality').textContent = String(config.quality);
  document.getElementById('valBitrate').textContent = `${config.bitrateMbps} Mbps`;

  document.querySelectorAll('#deliverPresets .preset-pill').forEach(b => {
    b.classList.toggle('active', b.dataset.preset === presetId);
  });

  syncUI();
  scheduleRealAiPreview(40);
}

function syncUI() {
  const r = getEffectiveResolution();
  const tfps = getTargetFps();

  // Module 1: Color / Log
  cardColor.classList.toggle('is-off', !config.enableColor);
  collapseColor.classList.toggle('collapsed', !config.enableColor);
  collapseItmModel.classList.toggle('collapsed', config.itmEngine === 'metal');

  const colorLabels = {
    'hdr10-pq':   { tag: 'HDR10 1000nit', hint: '10-bit PQ · 1000 nit 直出' },
    'hdr-hlg':    { tag: 'HDR HLG',       hint: '10-bit BT.2100 广电 HDR' },
    'apple-log':  { tag: 'Apple Log',     hint: '10-bit 调色灰片 · 适配达芬奇 / FCPX' },
    'davinci-wg': { tag: 'DWG Log',       hint: '10-bit 达芬奇宽色域工作流' },
  };
  const cm = colorLabels[config.color] || colorLabels['apple-log'];
  const engineLabel = config.itmEngine === 'metal'
    ? 'Metal 极速'
    : (config.itmEngine === 'gmnet-fine' ? 'GMNet AI 精修' : 'GMNet AI 极速');
  colorSubStatus.textContent = config.enableColor ? `${cm.tag} · ${engineLabel}` : '已关闭 · 保留原片 Rec.709 色彩';

  const ch = document.getElementById('colorHint');
  if (ch) ch.textContent = cm.hint;
  const ieh = document.getElementById('itmEngineHint');
  if (ieh) {
    ieh.textContent = config.itmEngine === 'metal'
      ? '纯 GPU 物理曲线 · 极速导出'
      : (config.itmEngine === 'gmnet-fine' ? 'AI 高精度高光重建 · 边缘更细腻' : 'AI 语义找光源 · 兼顾速度与质感');
  }
  const imh = document.getElementById('itmModelHint');
  if (imh) imh.textContent = config.itmModelId === 'gmnet-cinema' ? '电影母版 · +3.0 EV' : '真实实拍 · 1015 nit';

  // Module 2: VSR
  cardVsr.classList.toggle('is-off', !config.enableVsr);
  collapseVsr.classList.toggle('collapsed', !config.enableVsr);
  resReadout.textContent = config.enableVsr
    ? `${r.w} × ${r.h}`
    : `已关闭 · 保持原分辨率 (${session.sourceW}×${session.sourceH})`;

  // Module 3: VFI
  cardVfi.classList.toggle('is-off', !config.enableVfi);
  collapseVfi.classList.toggle('collapsed', !config.enableVfi);
  fpsReadout.textContent = config.enableVfi
    ? `${Math.round(session.sourceFps)} → ${tfps} fps`
    : `已关闭 · 保持原片 (${Math.round(session.sourceFps)} fps)`;
  customFpsCollapse.classList.toggle('collapsed', !config.enableVfi || config.fpsPreset !== 'custom');

  // Corner tag
  const tagParts = [];
  tagParts.push(config.enableVsr ? config.resolution.toUpperCase() : '原分');
  tagParts.push(config.enableVfi ? `${tfps}fps` : `${Math.round(session.sourceFps)}fps`);
  tagParts.push(config.enableColor ? cm.tag : 'Rec.709');
  afterCornerTag.textContent = `成片 · ${tagParts.join(' · ')}`;

  // Show Log/LUT toggle only when Color is ON and Log grading space selected
  const isLog = config.enableColor && (config.color === 'apple-log' || config.color === 'davinci-wg');
  lutBarWrap.style.opacity = isLog ? '1' : '0';
  lutBarWrap.style.pointerEvents = isLog ? 'auto' : 'none';
  if (!isLog) {
    session.viewMode = 'lut';
    if (segLutCtrl) segLutCtrl.setValue('lut', true);
  } else if (segLutCtrl) {
    segLutCtrl.sync(true);
  }

  // Module 4: DaVinci Deliver constraints
  const fm = FORMAT_META[config.format] || FORMAT_META['hevc'];
  formatHint.textContent = fm.hint;
  deliverPresetLabel.textContent = config.deliverPreset === 'custom'
    ? '自定义交付参数'
    : `预设 · ${DELIVER_PRESETS[config.deliverPreset]?.label || '自定义'}`;

  if (fm.isProRes) {
    config.container = 'mov';
    config.chroma = '422';
    selContainer.value = 'mov';
    selContainer.disabled = true;
    selChroma.value = '422';
    selChroma.disabled = true;
  } else if (config.format === 'h264') {
    selContainer.disabled = false;
    config.chroma = '420';
    selChroma.value = '420';
    selChroma.disabled = true;
  } else {
    selContainer.disabled = false;
    selChroma.disabled = false;
  }
  qualityCollapse.classList.toggle('collapsed', fm.isProRes);
  rateAutoBox.classList.toggle('hidden', config.rateMode !== 'auto');
  rateBitrateBox.classList.toggle('hidden', config.rateMode !== 'bitrate');

  const est = estimateExport();
  const activeStages = [];
  if (config.enableColor) activeStages.push(config.itmEngine === 'metal' ? 'Metal HDR' : 'GMNet AI');
  if (config.enableVsr) activeStages.push('超分');
  if (config.enableVfi) activeStages.push('补帧');
  const stageStr = activeStages.length > 0 ? activeStages.join('+') : '直通转码';
  exportSummary.textContent = `约 ${est.sizeStr} · ${stageStr} · .${config.container.toUpperCase()}`;

  // Sync segmented thumbs cleanly after any collapse visibility change
  requestAnimationFrame(() => segControllers.forEach(c => c.sync(true)));
}

// Wire Module Toggle Switches
toggleColor.addEventListener('change', () => {
  config.enableColor = toggleColor.checked;
  markDeliverCustom();
  syncUI();
  scheduleRealAiPreview(40);
});
toggleVsr.addEventListener('change', () => {
  config.enableVsr = toggleVsr.checked;
  syncUI();
  scheduleRealAiPreview(40);
});
toggleVfi.addEventListener('change', () => {
  config.enableVfi = toggleVfi.checked;
  syncUI();
});

// Wire Segmented Controls
initSegmented('segResolution', (v) => { config.resolution = v; syncUI(); });
initSegmented('segFps', (v) => {
  config.fpsPreset = v;
  syncUI();
  if (v === 'custom') setTimeout(() => inputCustomFps.focus(), 120);
});
segColorCtrl = initSegmented('segColor', (v) => { config.color = v; markDeliverCustom(); syncUI(); scheduleRealAiPreview(40); });
segItmEngineCtrl = initSegmented('segItmEngine', (v) => { config.itmEngine = v; markDeliverCustom(); syncUI(); scheduleRealAiPreview(40); });
segItmModelCtrl = initSegmented('segItmModel', (v) => { config.itmModelId = v; syncUI(); scheduleRealAiPreview(40); });
segRateModeCtrl = initSegmented('segRateMode', (v) => { config.rateMode = v; markDeliverCustom(); syncUI(); });
segLutCtrl = initSegmented('segLut', (v) => { session.viewMode = v; scheduleRealAiPreview(40); });

// Wire Deliver Preset Pills & Selects
document.querySelectorAll('#deliverPresets .preset-pill').forEach(btn => {
  btn.addEventListener('pointerdown', () => applyDeliverPreset(btn.dataset.preset));
});
selContainer.addEventListener('change', () => { config.container = selContainer.value; markDeliverCustom(); syncUI(); });
selCodec.addEventListener('change', () => { config.format = selCodec.value; markDeliverCustom(); syncUI(); });
selChroma.addEventListener('change', () => { config.chroma = selChroma.value; markDeliverCustom(); syncUI(); });
selKeyframe.addEventListener('change', () => { config.keyframeSec = parseFloat(selKeyframe.value) || 0; markDeliverCustom(); syncUI(); });
selAudio.addEventListener('change', () => { config.audioMode = selAudio.value; markDeliverCustom(); syncUI(); });

inputCustomFps.addEventListener('input', () => {
  const v = parseInt(inputCustomFps.value, 10);
  if (Number.isFinite(v) && v >= 1 && v <= 240) {
    config.customFps = v;
    syncUI();
  }
});
inputCustomFps.addEventListener('blur', () => {
  const v = Math.min(240, Math.max(1, parseInt(inputCustomFps.value, 10) || 60));
  config.customFps = v;
  inputCustomFps.value = String(v);
  syncUI();
});

initSlider('sliderHighlight', (v) => { config.highlight = v; document.getElementById('valHighlight').textContent = `${v}%`; scheduleRealAiPreview(50); });
initSlider('sliderGrain', (v) => { config.grain = v; document.getElementById('valGrain').textContent = `${v}%`; scheduleRealAiPreview(50); });
sliderQualityCtrl = initSlider('sliderQuality', (v) => { config.quality = v; document.getElementById('valQuality').textContent = `${v}`; markDeliverCustom(); syncUI(); });
sliderBitrateCtrl = initSlider('sliderBitrate', (v) => { config.bitrateMbps = v; document.getElementById('valBitrate').textContent = `${v} Mbps`; markDeliverCustom(); syncUI(); });

// Zoom & Scope toggles
function toggleZoom() {
  session.zoom200 = !session.zoom200;
  zoomSpring.setTarget(session.zoom200 ? 2.0 : 1.0, { damping: 1.0, response: 0.34 });
  btnZoom.textContent = session.zoom200 ? '200%' : '100%';
  btnZoom.classList.toggle('active', session.zoom200);
}
btnZoom.addEventListener('pointerdown', toggleZoom);

function toggleScope() {
  session.scopeOpen = !session.scopeOpen;
  pipScope.classList.toggle('hidden-pip', !session.scopeOpen);
  btnScope.classList.toggle('active', session.scopeOpen);
  if (session.scopeOpen) snapPipToCorner(pipCorner, true);
}
btnScope.addEventListener('pointerdown', toggleScope);

// Timeline playback & scrubbing
const btnPlay = document.getElementById('btnPlay');
const iconPlay = document.getElementById('iconPlay');
const iconPause = document.getElementById('iconPause');
const timelineTrack = document.getElementById('timelineTrack');
const timelinePlayed = document.getElementById('timelinePlayed');
const playhead = document.getElementById('playhead');
const timecodeDisplay = document.getElementById('timecodeDisplay');
let scrubbing = false;

const fmtSec = (s) => {
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`;
};
const syncPlayIcon = () => {
  iconPlay.classList.toggle('hidden', session.playing);
  iconPause.classList.toggle('hidden', !session.playing);
};
btnPlay.addEventListener('pointerdown', () => {
  session.playing = !session.playing;
  if (session.customMedia) {
    if (session.playing) {
      session.customMedia.play().catch(() => {});
      if (aiPreviewDot) aiPreviewDot.style.background = 'var(--warning)';
      if (aiPreviewText) aiPreviewText.textContent = '播放原片中 · 暂停可对比 AI 细节';
    } else {
      session.customMedia.pause();
      session.timeSec = session.customMedia.currentTime || session.timeSec;
      scheduleRealAiPreview(30);
    }
  } else if (!session.playing) {
    scheduleRealAiPreview(30);
  }
  syncPlayIcon();
});
syncPlayIcon();

function updateTimeUI() {
  const pct = Math.min(100, Math.max(0, (session.timeSec / Math.max(0.1, session.durationSec)) * 100));
  timelinePlayed.style.width = `${pct}%`;
  playhead.style.left = `${pct}%`;
  timecodeDisplay.textContent = `${fmtSec(session.timeSec)} / ${fmtSec(session.durationSec)}`;
}
const scrub = (e) => {
  const r = timelineTrack.getBoundingClientRect();
  session.timeSec = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * session.durationSec;
  session.aiFrameStale = true;
  if (session.customMedia && Number.isFinite(session.customMedia.duration)) {
    if (Math.abs(session.customMedia.currentTime - session.timeSec) > 0.015) {
      session.customMedia.currentTime = session.timeSec;
    }
  } else {
    // Fallback for codecs WebKit <video> can't decode: fast 8ms native VideoToolbox frame scrub!
    const now = performance.now();
    if (now - lastFastScrubTs > 90 && !session.aiRendering) {
      lastFastScrubTs = now;
      runRealAiPreview(true);
    }
  }
  updateTimeUI();
};
timelineTrack.addEventListener('pointerdown', (e) => {
  timelineTrack.setPointerCapture(e.pointerId);
  scrubbing = true;
  session.aiFrameStale = true;
  if (session.playing) {
    session.playing = false;
    if (session.customMedia) session.customMedia.pause();
    syncPlayIcon();
  }
  scrub(e);
});
timelineTrack.addEventListener('pointermove', (e) => { if (scrubbing) scrub(e); });
timelineTrack.addEventListener('pointerup', () => { scrubbing = false; scheduleRealAiPreview(40); });
timelineTrack.addEventListener('pointercancel', () => { scrubbing = false; scheduleRealAiPreview(40); });

// Real Native Zero-Copy Export Flow
const idleFooter = document.getElementById('idleFooter');
const activeFooter = document.getElementById('activeFooter');
const exportStatusText = document.getElementById('exportStatusText');
const exportBar = document.getElementById('exportBar');
const btnPause = document.getElementById('btnPause');

document.getElementById('btnExport').addEventListener('pointerdown', async () => {
  if (!session.filePath) {
    showError('还没导入本地视频，先选一段素材再导出。', '导入视频', pickVideoFile);
    return;
  }
  const stem = session.fileName.replace(/\.[^.]+$/, '');
  const tfps = getTargetFps();
  const ext = config.container === 'mp4' ? 'mp4' : 'mov';
  const tags = [];
  if (config.enableVsr) tags.push(config.resolution);
  if (config.enableVfi) tags.push(`${Math.round(tfps)}fps`);
  if (config.enableColor) {
    tags.push(config.itmEngine === 'metal' ? config.color : `GMNet_${config.color}`);
  } else {
    tags.push('rec709');
  }
  const defaultName = `${stem}_${tags.join('_')}.${ext}`;

  let outPath = null;
  if (IS_TAURI && tauriDialog) {
    outPath = await tauriDialog.save({
      defaultPath: defaultName,
      filters: [
        ext === 'mp4'
          ? { name: 'MPEG-4 视频 (.mp4)', extensions: ['mp4'] }
          : { name: 'QuickTime 视频 (.mov)', extensions: ['mov'] },
      ],
    });
    if (!outPath) return;
  }

  session.exporting = true;
  session.paused = false;
  session.progressPct = 0;
  idleFooter.classList.add('hidden');
  activeFooter.classList.remove('hidden');
  exportBar.style.width = '2%';
  exportStatusText.textContent = '正在启动零拷贝 GPU 管线…';
  btnPause.textContent = '暂停导出';

  const curModel = modelsCatalog.find(m => m.id === config.modelId);
  const curItmModel = modelsCatalog.find(m => m.id === config.itmModelId);
  try {
    await invokeCmd('start_export', {
      req: {
        input_path: session.filePath,
        output_path: outPath,
        enable_vsr: config.enableVsr,
        enable_vfi: config.enableVfi,
        enable_color: config.enableColor,
        resolution: config.resolution,
        target_fps: tfps,
        model_id: config.modelId,
        weights_path: curModel?.local_path || null,
        itm_engine: config.itmEngine,
        itm_model_id: config.itmModelId,
        itm_weights_path: curItmModel?.local_path || null,
        color_space: config.color,
        highlight: config.highlight,
        grain: config.grain,
        container: config.container,
        format: config.format,
        chroma: config.chroma,
        quality: config.quality,
        bitrate_mbps: config.rateMode === 'bitrate' ? config.bitrateMbps : 0,
        keyframe_sec: config.keyframeSec,
        audio_mode: config.audioMode,
        batch_size: 4,
      },
    });
  } catch (err) {
    session.exporting = false;
    activeFooter.classList.add('hidden');
    idleFooter.classList.remove('hidden');
    showError(`无法启动导出：${err}`, '重试', null);
  }
});

btnPause.addEventListener('pointerdown', async () => {
  session.paused = !session.paused;
  btnPause.textContent = session.paused ? '继续导出' : '暂停导出';
  if (session.paused) {
    exportStatusText.textContent = `已暂停 · ${Math.round(session.progressPct)}%`;
  }
  try { await invokeCmd('pause_export', { paused: session.paused }); } catch {}
});

function promptCancelExport() {
  openConfirm({
    title: '放弃这次导出？',
    body: `已渲染的 ${Math.round(session.progressPct)}% 进度不会被保存。你可以先暂停，稍后再继续。`,
    primaryLabel: '放弃导出',
    secondaryLabel: '继续导出',
    onPrimary: async () => {
      try { await invokeCmd('cancel_export'); } catch {}
    },
  });
}
document.getElementById('btnCancel').addEventListener('pointerdown', promptCancelExport);

if (IS_TAURI && tauriEvent) {
  tauriEvent.listen('export-progress', (ev) => {
    const p = ev.payload;
    if (!p || !session.exporting) return;
    session.progressPct = p.percent;
    exportBar.style.width = `${p.percent.toFixed(1)}%`;
    if (!session.paused) {
      const rem = p.eta_sec > 0.5 ? ` · 剩余约 ${Math.ceil(p.eta_sec)} 秒` : '';
      exportStatusText.textContent = `正在导出 ${Math.round(p.percent)}% · ${p.proc_fps.toFixed(1)} fps${rem}`;
    }
  });

  tauriEvent.listen('export-finished', (ev) => {
    const r = ev.payload;
    session.exporting = false;
    session.paused = false;
    activeFooter.classList.add('hidden');
    idleFooter.classList.remove('hidden');
    exportBar.style.width = '0%';

    if (r?.cancelled) {
      showToast('已取消导出', false);
      return;
    }
    if (r?.ok) {
      session.lastExportPath = r.output_path;
      const mb = (r.file_size_bytes / (1024 * 1024)).toFixed(2);
      showToast(`导出完成 · ${r.file_name}（${mb} MB · ${r.avg_fps.toFixed(1)} fps）`, true);
    } else {
      showError(r?.error || '导出未能完成，请重试', '重试', null);
    }
  });
}

const aboutModal = document.getElementById('aboutModal');
const aboutEnvText = document.getElementById('aboutEnvText');

function openAboutModal() {
  setModelMenuOpen(false);
  aboutModal.classList.remove('closed');
  aboutModal.classList.add('open');
  pollResources();
}
function closeAboutModal() {
  aboutModal.classList.remove('open');
  aboutModal.classList.add('closed');
}
async function openExternalUrl(url) {
  if (!url) return;
  if (IS_TAURI) {
    try { await invokeCmd('open_external_url', { url }); return; } catch {}
  }
  window.open(url, '_blank', 'noopener,noreferrer');
}

document.getElementById('btnAboutTop').addEventListener('pointerdown', openAboutModal);
document.getElementById('btnCloseAbout').addEventListener('pointerdown', closeAboutModal);
aboutModal.addEventListener('pointerdown', (e) => { if (e.target === aboutModal) closeAboutModal(); });
document.querySelectorAll('[data-open-about]').forEach(el => {
  el.addEventListener('pointerdown', openAboutModal);
});
document.querySelectorAll('[data-open-url]').forEach(el => {
  el.addEventListener('pointerdown', () => openExternalUrl(el.dataset.openUrl));
});
const btnCopyRepo = document.getElementById('btnCopyRepo');
if (btnCopyRepo) {
  btnCopyRepo.addEventListener('pointerdown', async () => {
    const repoUrl = 'https://github.com/tanzhijir-04/cine-mlx';
    try {
      await navigator.clipboard.writeText(repoUrl);
      btnCopyRepo.textContent = '已复制 ✓';
      setTimeout(() => { btnCopyRepo.textContent = '复制'; }, 1800);
      showToast('已复制仓库地址到剪贴板', false);
    } catch {
      openExternalUrl(repoUrl);
    }
  });
}

// ============================================================================
// 11.5 SILENT STARTUP UPDATE CHECK & IN-PLACE HOT UPDATER (User Can Decline)
// ============================================================================
const SKIPPED_VER_KEY = 'cine_upscale_skipped_version';
const updateModal = document.getElementById('updateModal');
const aboutUpdateDot = document.getElementById('aboutUpdateDot');
const aboutUpdateStatus = document.getElementById('aboutUpdateStatus');
const btnCheckUpdate = document.getElementById('btnCheckUpdate');
const updateVersionBadge = document.getElementById('updateVersionBadge');
const updateSubLine = document.getElementById('updateSubLine');
const updateNotesBox = document.getElementById('updateNotesBox');
const updateProgressBox = document.getElementById('updateProgressBox');
const updateProgressText = document.getElementById('updateProgressText');
const updateProgressMeta = document.getElementById('updateProgressMeta');
const updateProgressBar = document.getElementById('updateProgressBar');
const updateIdleActions = document.getElementById('updateIdleActions');
const updateBusyActions = document.getElementById('updateBusyActions');
const btnStartUpdate = document.getElementById('btnStartUpdate');

let latestUpdateInfo = null;
let updateInProgress = false;

function openUpdateModal(info) {
  if (!info) return;
  latestUpdateInfo = info;
  updateVersionBadge.textContent = `v${info.latest_version}`;
  const sizeStr = info.dmg_size_bytes > 0
    ? ` · 安装包约 ${(info.dmg_size_bytes / (1024 * 1024)).toFixed(0)} MB`
    : '';
  updateSubLine.textContent = info.dmg_url
    ? `当前 v${info.current_version}${sizeStr} · 下载后自动替换并重启`
    : `当前 v${info.current_version} · 点击前往 GitHub 下载新版`;
  const notes = (info.release_notes || '').trim();
  updateNotesBox.textContent = notes || '本次更新包含性能优化与体验改进。';
  btnStartUpdate.textContent = info.dmg_url ? '立即更新并重启' : '前往下载页';

  updateProgressBox.classList.add('hidden');
  updateBusyActions.classList.add('hidden');
  updateIdleActions.classList.remove('hidden');
  updateProgressBar.style.width = '0%';

  closeAboutModal();
  updateModal.classList.remove('closed');
  updateModal.classList.add('open');
}

function closeUpdateModal() {
  if (updateInProgress) return;
  updateModal.classList.remove('open');
  updateModal.classList.add('closed');
}

async function runUpdateCheck(silent = true) {
  if (!IS_TAURI) return;
  if (!silent && btnCheckUpdate) {
    btnCheckUpdate.disabled = true;
    btnCheckUpdate.textContent = '检查中…';
    if (aboutUpdateStatus) aboutUpdateStatus.textContent = '正在连接 GitHub…';
  }
  try {
    const info = await invokeCmd('check_app_update');
    if (info.has_update) {
      latestUpdateInfo = info;
      if (aboutUpdateDot) aboutUpdateDot.classList.remove('hidden');
      if (aboutUpdateStatus) aboutUpdateStatus.textContent = `发现新版本 v${info.latest_version}`;
      const skipped = localStorage.getItem(SKIPPED_VER_KEY);
      if (!silent || skipped !== info.latest_version) {
        openUpdateModal(info);
      }
    } else {
      if (aboutUpdateDot) aboutUpdateDot.classList.add('hidden');
      if (aboutUpdateStatus) aboutUpdateStatus.textContent = `已是最新版本 (v${info.current_version})`;
      if (!silent) {
        showToast(`当前已是最新版本（v${info.current_version}）`, false);
      }
    }
  } catch (err) {
    if (!silent) {
      if (aboutUpdateStatus) aboutUpdateStatus.textContent = '暂时连不上更新服务器';
      showError('暂时连不上 GitHub 更新服务器。请检查网络或稍后再试。', '重试', () => runUpdateCheck(false));
    }
  } finally {
    if (!silent && btnCheckUpdate) {
      btnCheckUpdate.disabled = false;
      btnCheckUpdate.textContent = '检查更新';
    }
  }
}

if (btnCheckUpdate) {
  btnCheckUpdate.addEventListener('pointerdown', () => runUpdateCheck(false));
}
document.getElementById('btnCloseUpdate')?.addEventListener('pointerdown', closeUpdateModal);
document.getElementById('btnLaterUpdate')?.addEventListener('pointerdown', closeUpdateModal);
document.getElementById('btnSkipVersion')?.addEventListener('pointerdown', () => {
  if (latestUpdateInfo?.latest_version) {
    localStorage.setItem(SKIPPED_VER_KEY, latestUpdateInfo.latest_version);
    showToast(`已跳过 v${latestUpdateInfo.latest_version}，之后可在「关于」中手动更新`, false);
  }
  closeUpdateModal();
});
updateModal?.addEventListener('pointerdown', (e) => {
  if (e.target === updateModal && !updateInProgress) closeUpdateModal();
});

btnStartUpdate?.addEventListener('pointerdown', async () => {
  if (!latestUpdateInfo || updateInProgress) return;
  if (!latestUpdateInfo.dmg_url) {
    openExternalUrl(latestUpdateInfo.release_url);
    closeUpdateModal();
    return;
  }
  updateInProgress = true;
  updateIdleActions.classList.add('hidden');
  updateProgressBox.classList.remove('hidden');
  updateBusyActions.classList.remove('hidden');
  updateProgressText.textContent = '正在连接更新服务器…';
  updateProgressMeta.textContent = '0%';
  updateProgressBar.style.width = '2%';

  try {
    await invokeCmd('start_app_update', {
      dmgUrl: latestUpdateInfo.dmg_url,
      version: latestUpdateInfo.latest_version,
    });
  } catch (err) {
    updateInProgress = false;
    updateProgressBox.classList.add('hidden');
    updateBusyActions.classList.add('hidden');
    updateIdleActions.classList.remove('hidden');
    showError(`自动更新未能完成：${err}。你可以重试或前往 GitHub 手动下载。`, '前往下载页', () => openExternalUrl(latestUpdateInfo.release_url));
  }
});

document.getElementById('btnCancelUpdate')?.addEventListener('pointerdown', async () => {
  try { await invokeCmd('cancel_app_update'); } catch {}
});

if (IS_TAURI && tauriEvent) {
  tauriEvent.listen('update-progress', (ev) => {
    const p = ev.payload;
    if (!p) return;
    if (p.stage === 'cancelled') {
      updateInProgress = false;
      updateProgressBox.classList.add('hidden');
      updateBusyActions.classList.add('hidden');
      updateIdleActions.classList.remove('hidden');
      showToast('已取消软件更新', false);
      return;
    }
    updateProgressBar.style.width = `${Math.min(100, Math.max(2, p.percent)).toFixed(1)}%`;
    updateProgressText.textContent = p.message;
    updateProgressMeta.textContent = p.stage === 'downloading' && p.speed_mbps > 0.05
      ? `${Math.round(p.percent)}% · ${p.speed_mbps.toFixed(1)} MB/s`
      : `${Math.round(p.percent)}%`;
  });
}

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT')) return;
  if (e.key === 'Escape') { closeConfirm(); closeModelModal(); closeMonitor(); closeAboutModal(); closeUpdateModal(); setModelMenuOpen(false); setVfiModelMenuOpen(false); return; }
  if (e.key === 'm' || e.key === 'M') {
    monitorModal.classList.contains('open') ? closeMonitor() : openMonitor();
    return;
  }
  if (!session.loaded) return;
  if (e.code === 'Space') { e.preventDefault(); btnPlay.dispatchEvent(new PointerEvent('pointerdown')); }
  else if (e.key === 'z' || e.key === 'Z') toggleZoom();
  else if (e.key === 'w' || e.key === 'W') toggleScope();
  else if (e.key === '0') splitSpring.setTarget(0.5, { damping: 0.88, response: 0.34 });
});

// ============================================================================
// 12. DISPLAY-SYNCED RENDER LOOP
// ============================================================================
let lastTs = performance.now();
function tick(now) {
  const dt = Math.min((now - lastTs) / 1000, 0.05);
  lastTs = now;

  segControllers.forEach(c => c.step(dt));
  zoomSpring.step(dt);
  if (session.loaded) {
    if (!wipeDragging && !splitSpring.resting) positionWipeDOM(splitSpring.step(dt));
    if (!pipDragging && (!pipX.resting || !pipY.resting)) {
      pipScope.style.transform = `translate3d(${pipX.step(dt).toFixed(1)}px,${pipY.step(dt).toFixed(1)}px,0)`;
    }
    if (session.playing && !scrubbing) {
      if (session.customMedia && !session.customMedia.paused) {
        session.timeSec = session.customMedia.currentTime || 0;
      } else {
        session.timeSec = (session.timeSec + dt) % session.durationSec;
      }
      updateTimeUI();
    }
    renderFrame();
  }
  requestAnimationFrame(tick);
}

window.addEventListener('resize', () => {
  if (!session.loaded) return;
  positionWipeDOM(splitSpring.value);
  snapPipToCorner(pipCorner, true);
  segControllers.forEach(c => c.sync(true));
});

// Boot
refreshModels();
pollResources();
setTimeout(() => runUpdateCheck(true), 2500);
requestAnimationFrame(tick);
