// Model registry + IndexedDB cache. Downloads are only cached once complete, so a failed or
// aborted download never leaves a partial entry behind.

const HF = 'https://huggingface.co/onnxmodelzoo';
const zoo = (slug) => `${HF}/${slug}-9/resolve/main/${slug}-9.onnx`;

export const MODELS = [
  { id: 'none', name: 'None (Pure Realtime ASCII - 60 FPS)', url: null, sizeMB: 0, isDefault: true },
  { id: 'candy', name: 'Candy Vibrant (AI)', url: zoo('candy'), sizeMB: 6.6, normalization: '0_to_255' },
  { id: 'mosaic', name: 'Mosaic Stained Glass (AI)', url: zoo('mosaic'), sizeMB: 6.6, normalization: '0_to_255' },
  { id: 'rain-princess', name: 'Rain Princess Painterly (AI)', url: zoo('rain-princess'), sizeMB: 6.6, normalization: '0_to_255' },
  { id: 'udnie', name: 'Udnie Abstract Cubism (AI)', url: zoo('udnie'), sizeMB: 6.6, normalization: '0_to_255' },
  { id: 'pointilism', name: 'Pointilism Art (AI)', url: zoo('pointilism'), sizeMB: 6.6, normalization: '0_to_255' },
  {
    id: 'animegan',
    name: 'AnimeGANv3 Portrait Sketch (AI HQ)',
    url: 'https://huggingface.co/vumichien/AnimeGANv3_PortraitSketch/resolve/main/AnimeGANv3_PortraitSketch.onnx',
    sizeMB: 4.3,
    normalization: 'minus1_to_1',
  },
];

const DB_NAME = 'ascii-studio';
const BUFFERS = 'models'; // id -> { id, buffer }
const META = 'meta'; // id -> { id, name, normalization, sizeMB }  (custom models only)

let dbPromise = null;
function openDb() {
  dbPromise ??= new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore(BUFFERS, { keyPath: 'id' });
      req.result.createObjectStore(META, { keyPath: 'id' });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => {
      dbPromise = null;
      reject(req.error ?? new Error('IndexedDB unavailable'));
    };
  });
  return dbPromise;
}

const req =(r) => new Promise((resolve, reject) => {
  r.onsuccess = () => resolve(r.result);
  r.onerror = () => reject(r.error);
});

export async function getCachedIds() {
  try {
    const db = await openDb();
    const keys = await req(db.transaction(BUFFERS).objectStore(BUFFERS).getAllKeys());
    return new Set(keys);
  } catch {
    return new Set(); // private mode etc: behave as "nothing cached"
  }
}

async function readBuffer(id) {
  try {
    const db = await openDb();
    const row = await req(db.transaction(BUFFERS).objectStore(BUFFERS).get(id));
    return row?.buffer ?? null;
  } catch {
    return null;
  }
}

async function writeBuffer(id, buffer) {
  try {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const t = db.transaction(BUFFERS, 'readwrite');
      t.objectStore(BUFFERS).put({ id, buffer });
      t.oncomplete = resolve;
      t.onerror = () => reject(t.error);
      t.onabort = () => reject(t.error);
    });
  } catch (e) {
    // Quota or private mode: the model still works for this session, it just won't persist.
    console.warn('Could not cache model', id, e);
  }
}

/** Stream a URL into one ArrayBuffer, reporting progress. Throws on HTTP errors and short reads. */
async function download(url, onProgress, signal) {
  const res = await fetch(url, { signal, mode: 'cors' });
  if (!res.ok) throw new Error(`Download failed: HTTP ${res.status} for ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress?.(loaded, total);
  }
  if (loaded === 0) throw new Error('Download returned an empty file');
  if (total && loaded !== total) throw new Error(`Download incomplete (${loaded} of ${total} bytes)`);
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  onProgress?.(loaded, total || loaded);
  return out.buffer;
}

/** Returns the cached model, or downloads it, caches it and returns it. */
export async function loadModel(id, onProgress, signal) {
  if (id === 'none') {
    return { buffer: null, normalization: '0_to_255' };
  }
  const meta = await findMeta(id);
  if (!meta) throw new Error(`Unknown model: ${id}`);
  const cached = await readBuffer(id);
  if (cached) {
    onProgress?.(cached.byteLength, cached.byteLength);
    return { buffer: cached, normalization: meta.normalization };
  }
  if (!meta.url) throw new Error(`Model "${meta.name}" is not cached and has no download URL`);
  const buffer = await download(meta.url, onProgress, signal);
  await writeBuffer(id, buffer);
  return { buffer, normalization: meta.normalization };
}

async function findMeta(id) {
  const builtin = MODELS.find((m) => m.id === id);
  if (builtin) return builtin;
  try {
    const db = await openDb();
    return (await req(db.transaction(META).objectStore(META).get(id))) ?? null;
  } catch {
    return null;
  }
}

/** src is a File from <input type=file>, or a direct .onnx URL string. */
export async function addCustomModel(src, normalization, onProgress) {
  let name;
  let buffer;
  if (typeof src === 'string') {
    const url = new URL(src); // throws on a malformed URL
    name = decodeURIComponent(url.pathname.split('/').pop() || 'model.onnx');
    buffer = await download(src, onProgress);
  } else {
    name = src.name;
    buffer = await src.arrayBuffer();
    if (!buffer.byteLength) throw new Error('That file is empty');
    onProgress?.(buffer.byteLength, buffer.byteLength);
  }
  const info = {
    id: `custom:${name}`,
    name,
    normalization,
    sizeMB: Math.round((buffer.byteLength / 1048576) * 10) / 10,
  };
  await writeBuffer(info.id, buffer);
  const db = await openDb();
  await new Promise((resolve, reject) => {
    const t = db.transaction(META, 'readwrite');
    t.objectStore(META).put(info);
    t.oncomplete = resolve;
    t.onerror = () => reject(t.error);
  });
  return info;
}

export async function listCustomModels() {
  try {
    const db = await openDb();
    return await req(db.transaction(META).objectStore(META).getAll());
  } catch {
    return [];
  }
}

/** Drop one cached model (used when a custom upload turns out not to be a usable style model). */
export async function removeModel(id) {
  const db = await openDb();
  await new Promise((resolve, reject) => {
    const t = db.transaction([BUFFERS, META], 'readwrite');
    t.objectStore(BUFFERS).delete(id);
    t.objectStore(META).delete(id);
    t.oncomplete = resolve;
    t.onerror = () => reject(t.error);
  });
}

export async function clearCache() {
  const db = await openDb();
  await new Promise((resolve, reject) => {
    const t = db.transaction([BUFFERS, META], 'readwrite');
    t.objectStore(BUFFERS).clear();
    t.objectStore(META).clear();
    t.oncomplete = resolve;
    t.onerror = () => reject(t.error);
  });
}
