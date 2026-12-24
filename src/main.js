import './style.css';
import { MODELS, getCachedIds, loadModel, addCustomModel, listCustomModels, removeModel, clearCache } from './modelManager.js';
import { Stylizer } from './aiStylizer.js';
import { AsciiRenderer } from './asciiRenderer.js';
import { outputSize, exportMp4 } from './videoExporter.js';

const $ = (id) => document.getElementById(id);
const el = Object.fromEntries(
  ['preview', 'scrub', 'playBtn', 'replayBtn', 'fileInput', 'dropZone', 'demoBtn', 'srcLabel', 'timeLabel', 'status',
    'modelSelect', 'modelBtn', 'modelDrawer', 'closeDrawer', 'modelList', 'dlWrap', 'dlBar', 'dlLabel',
    'blend', 'blendOut', 'contrast', 'contrastOut', 'renderAscii', 'asciiControls', 'charset', 'cols', 'colsOut', 'colorMode', 'customColors', 'fg', 'bg',
    'introDur', 'fps', 'fpsOut', 'res', 'exportBtn', 'cancelBtn', 'exportStatus', 'exportBar', 'exportLabel',
    'customFile', 'customUrl', 'customNorm', 'customAdd', 'clearCache', 'drawerMsg', 'result', 'resultVideo', 'resultLink'].map((id) => [id, $(id)]),
);

const stylizer = new Stylizer();
let ascii;
try {
  ascii = new AsciiRenderer(el.preview);
} catch (e) {
  setStatus(`${e.message}. Use a recent Chrome or Edge.`, true);
  throw e;
}

const state = {
  src: null,
  modelId: null,
  modelName: '',
  exporting: false,
  abort: null,
  styleGen: 0, // bumps whenever a cached stylized frame stops being valid
};

function setStatus(msg, isError = false) {
  el.status.textContent = msg;
  el.status.classList.toggle('error', isError);
}

// ---- Sources ----------------------------------------------------------------------------------

const DEMO_LEN = 6; // seconds; every motion below completes whole cycles per loop so it repeats seamlessly

function drawDemo(ctx, t, w, h) {
  const a = (t / DEMO_LEN) * Math.PI * 2;
  const sky = ctx.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, `hsl(${Math.round(215 + 35 * Math.sin(a))} 80% 52%)`);
  sky.addColorStop(1, `hsl(${Math.round(335 + 25 * Math.cos(a))} 85% 72%)`);
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = 'rgba(255,255,255,0.12)'; // scrolling stripes (40px period)
  const off = (t / DEMO_LEN) * 40;
  for (let x = -h; x < w + h; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x + off, 0); ctx.lineTo(x + off + 14, 0); ctx.lineTo(x + off + 14 - h, h); ctx.lineTo(x + off - h, h);
    ctx.fill();
  }

  const sx = w * (0.5 + 0.3 * Math.cos(a)), sy = h * (0.4 - 0.12 * Math.sin(a));
  const sun = ctx.createRadialGradient(sx, sy, 10, sx, sy, h * 0.2);
  sun.addColorStop(0, '#fff6c2'); sun.addColorStop(0.5, '#ffd24a'); sun.addColorStop(1, 'rgba(255,170,60,0)');
  ctx.fillStyle = sun;
  ctx.beginPath(); ctx.arc(sx, sy, h * 0.2, 0, 7); ctx.fill();

  [['#1c2b5a', 0.78, 1, 70], ['#0f1a3a', 0.88, 2, 50]].forEach(([c, base, k, amp]) => {
    ctx.fillStyle = c;
    ctx.beginPath(); ctx.moveTo(0, h);
    for (let x = 0; x <= w; x += 8) ctx.lineTo(x, h * base + amp * Math.sin(x / (110 + 40 * k) + a * k) * 0.6);
    ctx.lineTo(w, h); ctx.fill();
  });

  ['#ff4d6d', '#3dffa0', '#3ac7ff'].forEach((c, i) => {
    const bx = w * (0.2 + 0.3 * i) + 50 * Math.sin(a * (i + 1) + i), by = h * 0.6 - Math.abs(Math.sin(a * 2 + i * 1.3)) * h * 0.28;
    ctx.fillStyle = c;
    ctx.beginPath(); ctx.arc(bx, by, 38 + 6 * i, 0, 7); ctx.fill();
    ctx.fillStyle = 'rgba(255,255,255,0.55)';
    ctx.beginPath(); ctx.arc(bx - 12, by - 14, 11, 0, 7); ctx.fill();
  });

  ctx.save(); // spinning card
  ctx.translate(w * 0.5, h * 0.32); ctx.rotate(a * 2);
  ctx.fillStyle = 'rgba(255,255,255,0.88)';
  ctx.beginPath(); ctx.roundRect(-70, -70, 140, 140, 24); ctx.fill();
  ctx.fillStyle = '#ff4d6d';
  ctx.beginPath(); ctx.roundRect(-40, -40, 80, 80, 14); ctx.fill();
  ctx.restore();

  ctx.font = 'bold 110px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillStyle = '#fff';
  ctx.strokeStyle = 'rgba(0,0,0,0.35)'; ctx.lineWidth = 8;
  const ty = h * 0.9 + 8 * Math.sin(a * 3);
  ctx.strokeText('ASCII·AI', w / 2, ty); ctx.fillText('ASCII·AI', w / 2, ty);
}

function makeDemoSource() {
  const canvas = Object.assign(document.createElement('canvas'), { width: 960, height: 540 });
  const ctx = canvas.getContext('2d');
  let playing = true, base = 0, since = performance.now();
  const time = () => (playing ? (base + (performance.now() - since) / 1000) % DEMO_LEN : base);
  const draw = (t) => drawDemo(ctx, t, canvas.width, canvas.height);
  return {
    kind: 'demo', label: 'Synthetic demo loop', duration: DEMO_LEN, width: canvas.width, height: canvas.height,
    get frame() { draw(time()); return canvas; },
    get playing() { return playing; },
    time,
    play() { if (!playing) { playing = true; since = performance.now(); } },
    pause() { if (playing) { base = time(); playing = false; } },
    async seek(t) { base = Math.max(0, Math.min(DEMO_LEN, t)); since = performance.now(); },
  };
}

function makeVideoSource(video, url, name, audioBuffer = null) {
  const dur = () => video.duration;
  return {
    kind: 'video', label: name, duration: dur(), width: video.videoWidth, height: video.videoHeight,
    frame: video,
    audioBuffer,
    get playing() { return !video.paused && !video.ended; },
    time: () => video.currentTime,
    play() { video.play().catch(() => {}); },
    pause() { video.pause(); },
    seek(t) {
      const target = Math.max(0, Math.min(t, dur() - 0.001));
      if (Math.abs(video.currentTime - target) < 1e-4 && !video.seeking) return Promise.resolve();
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => { cleanup(); reject(new Error('Video seek timed out')); }, 8000);
        const onSeeked = () => { cleanup(); resolve(); };
        const cleanup = () => { clearTimeout(timer); video.removeEventListener('seeked', onSeeked); };
        video.addEventListener('seeked', onSeeked);
        video.currentTime = target;
      });
    },
    dispose() { video.pause(); video.removeAttribute('src'); video.load(); URL.revokeObjectURL(url); },
  };
}

function setSource(src) {
  state.src?.dispose?.();
  state.src = src;
  el.srcLabel.textContent = src.label;
  const origOpt = el.res.querySelector('option[value="original"]');
  if (origOpt) origOpt.textContent = `Original source (${src.width}×${src.height})`;
  syncSize();
  src.play();
}

async function loadVideoFile(file) {
  if (state.exporting) return;
  if (!/\.(mp4|webm|mov)$/i.test(file.name) && !file.type.startsWith('video/')) {
    setStatus('Please choose a .mp4, .webm or .mov file.', true);
    return;
  }
  const url = URL.createObjectURL(file);
  const video = Object.assign(document.createElement('video'), { muted: true, loop: true, playsInline: true, preload: 'auto' });
  let audioBuffer = null;
  try {
    const arrayBuffer = await file.arrayBuffer();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      const audioCtx = new AudioCtx();
      audioBuffer = await audioCtx.decodeAudioData(arrayBuffer.slice(0)).catch(() => null);
      audioCtx.close().catch(() => {});
    }
  } catch (e) {
    console.warn('Could not extract/decode audio track:', e);
  }
  try {
    await new Promise((resolve, reject) => {
      video.addEventListener('loadeddata', resolve, { once: true });
      video.addEventListener('error', () => reject(new Error("This browser can't decode that video. Try an H.264 .mp4 or a .webm.")), { once: true });
      video.src = url;
    });
    if (video.duration === Infinity) {
      // MediaRecorder / screen-capture WebMs have no duration header: seeking far past the end makes Chrome compute it.
      await new Promise((resolve) => {
        video.addEventListener('durationchange', () => { if (Number.isFinite(video.duration)) resolve(); });
        setTimeout(resolve, 5000);
        video.currentTime = 1e101;
      });
      video.currentTime = 0;
    }
    if (!video.videoWidth || !Number.isFinite(video.duration) || video.duration <= 0) {
      throw new Error('That video has no readable size or duration.');
    }
  } catch (e) {
    URL.revokeObjectURL(url);
    setStatus(e.message, true);
    return;
  }
  setSource(makeVideoSource(video, url, file.name, audioBuffer));
  setStatus(`Loaded ${file.name}${audioBuffer ? ' (with audio)' : ''}`);
}

// ---- Settings -> renderer ---------------------------------------------------------------------

const effectiveIntro = () => Math.min(+el.introDur.value, state.src?.duration ?? 0);
const outSize = () => outputSize(state.src.width, state.src.height, el.res.value);

function syncSize() {
  const { width, height } = outSize();
  ascii.resize(width, height);
  state.styleGen++;
}

function syncOptions() {
  ascii.setOptions({
    renderAscii: el.renderAscii.checked,
    charset: el.charset.value,
    cols: +el.cols.value,
    colorMode: el.colorMode.value,
    fg: el.fg.value,
    bg: el.bg.value,
    blend: +el.blend.value / 100,
    contrast: +el.contrast.value,
    introDuration: effectiveIntro(),
  });
}

function bindOutputs() {
  const upd = () => {
    el.blendOut.textContent = `${el.blend.value}%`;
    el.contrastOut.textContent = (+el.contrast.value).toFixed(2);
    el.colsOut.textContent = el.cols.value;
    el.fpsOut.textContent = `${el.fps.value} fps`;
    el.customColors.hidden = el.colorMode.value !== 'custom';
    el.asciiControls.hidden = !el.renderAscii.checked;
  };
  for (const id of ['blend', 'contrast', 'cols', 'fps', 'colorMode', 'renderAscii']) el[id].addEventListener('input', upd);
  el.renderAscii.addEventListener('change', upd);
  upd();
}

// ---- Preview loop -----------------------------------------------------------------------------

const fmt = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`;
let styled = null; // latest stylized canvas (preview only; export awaits inference per frame)
let busy = false;
let lastKey = '';
let scrubbing = false;

function previewFrame() {
  requestAnimationFrame(previewFrame);
  const src = state.src;
  if (!src || state.exporting) return;
  const t = src.time();
  if (!scrubbing) el.scrub.value = String(Math.round((t / src.duration) * 1000));
  el.timeLabel.textContent = `${fmt(t)} / ${fmt(src.duration)}`;
  el.playBtn.textContent = src.playing ? 'Pause' : 'Play';

  syncOptions();
  const frame = src.frame;
  const { width, height } = ascii.canvas;
  if (stylizer.mode === 'none') {
    ascii.render(frame, null, t);
  } else {
    const key = `${state.styleGen}|${t.toFixed(3)}|${stylizer.mode}|${stylizer.backend}|${width}x${height}`;
    if (!busy && key !== lastKey) {
      busy = true;
      lastKey = key;
      stylizer.stylize(frame, width, height).then((c) => { styled = c; }).finally(() => { busy = false; });
    }
    ascii.render(frame, styled, t);
  }
}

el.playBtn.addEventListener('click', () => (state.src.playing ? state.src.pause() : state.src.play()));
el.replayBtn.addEventListener('click', async () => {
  await state.src.seek(0);
  state.src.play();
});
el.scrub.addEventListener('pointerdown', () => { scrubbing = true; });
el.scrub.addEventListener('pointerup', () => { scrubbing = false; });
el.scrub.addEventListener('input', () => state.src.seek((+el.scrub.value / 1000) * state.src.duration));
for (const id of ['res']) el[id].addEventListener('change', syncSize);
el.demoBtn.addEventListener('click', () => { if (!state.exporting) setSource(makeDemoSource()); });
el.fileInput.addEventListener('change', () => { const f = el.fileInput.files[0]; el.fileInput.value = ''; if (f) loadVideoFile(f); });

for (const ev of ['dragenter', 'dragover']) window.addEventListener(ev, (e) => { e.preventDefault(); el.dropZone.classList.add('dragover'); });
for (const ev of ['dragleave', 'drop']) window.addEventListener(ev, (e) => { e.preventDefault(); if (ev === 'drop' || e.target === document.documentElement) el.dropZone.classList.remove('dragover'); });
window.addEventListener('drop', (e) => { const f = e.dataTransfer?.files?.[0]; if (f) loadVideoFile(f); });

// ---- Models -----------------------------------------------------------------------------------

let activation = 0;

function showDownload(label, loaded, total) {
  el.dlWrap.hidden = false;
  el.dlLabel.textContent = label;
  el.dlBar.value = total ? (loaded / total) * 100 : 0;
  if (!total) el.dlBar.removeAttribute('value');
}

async function allModels() {
  return [...MODELS, ...(await listCustomModels())];
}

async function refreshModelSelect() {
  const models = await allModels();
  el.modelSelect.replaceChildren(...models.map((m) => Object.assign(document.createElement('option'), { value: m.id, textContent: m.name })));
  if (state.modelId) el.modelSelect.value = state.modelId;
}

async function activateModel(id) {
  const token = ++activation;
  const meta = (await allModels()).find((m) => m.id === id);
  if (!meta) return;
  if (id === 'none') {
    stylizer.useNone();
    state.modelId = 'none';
    state.modelName = meta.name;
    state.styleGen++;
    styled = null;
    setStatus('Realtime 60 FPS ASCII rendering active.');
    await refreshModelSelect();
    await renderModelList();
    return;
  }
  const rowBar = () => el.modelList.querySelector(`li[data-id="${CSS.escape(id)}"] progress`);
  try {
    setStatus(`Loading ${meta.name}…`);
    const { buffer, normalization } = await loadModel(id, (l, t) => {
      if (token !== activation) return;
      const mb = (n) => (n / 1048576).toFixed(1);
      showDownload(`${meta.name}: ${mb(l)}${t ? ` / ${mb(t)}` : ''} MB`, l, t);
      const bar = rowBar();
      if (bar) { bar.hidden = false; bar.value = t ? (l / t) * 100 : 0; }
    });
    if (token !== activation) return;
    setStatus(`Starting neural engine for ${meta.name}…`);
    const { backend } = await stylizer.useModel(buffer, normalization);
    if (token !== activation) return;
    state.modelId = id;
    state.modelName = meta.name;
    state.styleGen++;
    setStatus(`AI style: ${meta.name} (${backend === 'webgpu' ? 'WebGPU' : 'WASM'})`);
  } catch (e) {
    if (token !== activation) return;
    if (id.startsWith('custom:')) await removeModel(id).catch(() => {}); // not a usable style model: don't keep it
    const using = stylizer.mode === 'neural' ? state.modelName : 'the built-in cel-shader';
    setStatus(`${meta.name} failed: ${e.message ?? e}. Using ${using}.`, true);
    el.drawerMsg.textContent = String(e.message ?? e);
  } finally {
    if (token === activation) el.dlWrap.hidden = true;
    await refreshModelSelect();
    await renderModelList();
  }
}

async function renderModelList() {
  const [models, cached] = await Promise.all([allModels(), getCachedIds()]);
  el.modelList.replaceChildren(...models.map((m) => {
    const isCached = cached.has(m.id);
    const make = (tag, props) => Object.assign(document.createElement(tag), props);
    const li = make('li', { className: m.id === state.modelId ? 'active' : '' });
    li.dataset.id = m.id;
    const btn = make('button', {
      type: 'button',
      textContent: m.id === state.modelId ? 'In use' : isCached ? 'Use' : 'Download & use',
      disabled: m.id === state.modelId,
    });
    btn.addEventListener('click', () => activateModel(m.id));
    const top = make('div', { className: 'top' });
    top.append(
      make('span', { className: 'name', textContent: m.name }),
      make('span', { className: 'size', textContent: `~${Number(m.sizeMB) || 0} MB` }),
      make('span', { className: isCached ? 'badge cached' : 'badge', textContent: isCached ? 'Cached ✓' : 'Download' }),
      btn,
    );
    li.append(top, make('progress', { max: 100, value: 0, hidden: true }));
    return li;
  }));
}

el.modelBtn.addEventListener('click', async () => { el.drawerMsg.textContent = ''; await renderModelList(); el.modelDrawer.showModal(); });
el.closeDrawer.addEventListener('click', () => el.modelDrawer.close());
el.modelSelect.addEventListener('change', () => activateModel(el.modelSelect.value));

el.customAdd.addEventListener('click', async () => {
  const file = el.customFile.files[0];
  const url = el.customUrl.value.trim();
  if (!file && !url) { el.drawerMsg.textContent = 'Choose a .onnx file or paste a direct URL first.'; return; }
  el.customAdd.disabled = true;
  try {
    el.drawerMsg.textContent = 'Saving model…';
    const info = await addCustomModel(file ?? url, el.customNorm.value, (l, t) => showDownload(`Downloading custom model: ${(l / 1048576).toFixed(1)} MB`, l, t));
    el.dlWrap.hidden = true;
    el.customFile.value = '';
    el.customUrl.value = '';
    el.drawerMsg.textContent = '';
    await refreshModelSelect();
    await activateModel(info.id);
  } catch (e) {
    el.dlWrap.hidden = true;
    el.drawerMsg.textContent = `Could not add model: ${e.message ?? e}`;
  } finally {
    el.customAdd.disabled = false;
  }
});

el.clearCache.addEventListener('click', async () => {
  try {
    await clearCache();
    el.drawerMsg.textContent = 'Cache cleared. The active model keeps running until you reload.';
    await refreshModelSelect();
    await renderModelList();
  } catch (e) {
    el.drawerMsg.textContent = `Could not clear cache: ${e.message ?? e}`;
  }
});

// ---- Export -----------------------------------------------------------------------------------

function setLocked(locked) {
  for (const c of document.querySelectorAll('button, input, select')) {
    if (!c.hasAttribute('data-keep')) c.disabled = locked;
  }
}

el.exportBtn.addEventListener('click', async () => {
  const src = state.src;
  if (state.exporting || !src) return;
  const fps = +el.fps.value;
  const { width, height } = outSize();
  const wasPlaying = src.playing;
  state.exporting = true;
  state.abort = new AbortController();
  el.modelDrawer.close();
  setLocked(true);
  el.exportStatus.hidden = false;
  el.exportBar.value = 0;
  el.exportLabel.textContent = 'Preparing…';
  src.pause();
  syncOptions();
  try {
    const blob = await exportMp4({
      duration: src.duration,
      fps,
      width,
      height,
      audioBuffer: src.audioBuffer,
      signal: state.abort.signal,
      onProgress: (i, n) => {
        el.exportBar.value = (i / n) * 100;
        el.exportLabel.textContent = `${Math.round((i / n) * 100)}% · frame ${i} / ${n}`;
      },
      renderFrame: async (t) => {
        await src.seek(t);
        const frame = src.frame;
        const stylizedFrame = await stylizer.stylize(frame, width, height);
        ascii.render(frame, stylizedFrame, t);
        return ascii.canvas;
      },
    });
    // Keep the result on the page: a player to check it, and a permanent link in case the auto-download is
    // blocked or saved without its name (blob: downloads can be, e.g. inside IDE webviews).
    if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
    state.resultUrl = URL.createObjectURL(blob);
    el.resultVideo.src = state.resultUrl;
    el.resultLink.href = state.resultUrl;
    el.result.hidden = false;
    el.resultLink.click();
    setStatus(`Exported ascii-ai-output.mp4 (${(blob.size / 1048576).toFixed(1)} MB)`);
  } catch (e) {
    setStatus(e.name === 'AbortError' ? 'Export cancelled.' : `Export failed: ${e.message ?? e}`, e.name !== 'AbortError');
  } finally {
    state.exporting = false;
    state.abort = null;
    el.exportStatus.hidden = true;
    setLocked(false);
    state.styleGen++;
    if (wasPlaying) src.play();
  }
});
el.cancelBtn.addEventListener('click', () => state.abort?.abort());

// ---- Start ------------------------------------------------------------------------------------

bindOutputs();
setSource(makeDemoSource());
requestAnimationFrame(previewFrame);
refreshModelSelect().then(() => {
  return activateModel('none');
});

// Dev/test hook: lets a browser test drive the same objects the UI uses.
window.__studio = { state, stylizer, ascii };
