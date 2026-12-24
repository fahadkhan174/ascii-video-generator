// AI stylizer: ONNX Runtime Web (WebGPU -> WASM) with a WebGL2 cel-shader fallback.
// Pure helpers (planInput / toTensorData / fromTensorData) have no DOM or ORT dependency so they run under node --test.

const DYNAMIC_MAX_SIDE = 512; // long-side cap for models with free H/W (keeps CPU/WASM inference usable)
const SNAP = 32; // dynamic sizes snap to multiples of this (most conv nets downsample 8x-16x)

/**
 * Decide the tensor layout and size for a model input.
 * meta: { shape: (number|string)[], type: string } from session.inputMetadata.
 * Fixed numeric dims (e.g. 224x224) are honoured; dynamic dims follow the source aspect.
 */
export function planInput(meta, srcW, srcH) {
  const shape = meta?.shape;
  if (!Array.isArray(shape) || shape.length !== 4) {
    throw new Error(`Model input must be 4-D, got ${Array.isArray(shape) ? shape.length + '-D' : 'a non-tensor'}`);
  }
  if (meta.type !== 'float32') throw new Error(`Model input must be float32, got ${meta.type}`);
  const nchw = shape[1] === 3;
  const nhwc = shape[3] === 3;
  if (nchw === nhwc) throw new Error('Model input is not RGB: exactly one of the channel dims must be 3');

  const [fh, fw] = nchw ? [shape[2], shape[3]] : [shape[1], shape[2]];
  const fixed = (d) => typeof d === 'number' && d > 0;
  const scale = Math.min(1, DYNAMIC_MAX_SIDE / Math.max(srcW, srcH));
  const snap = (v) => Math.max(SNAP, Math.round(v / SNAP) * SNAP);
  return {
    layout: nchw ? 'NCHW' : 'NHWC',
    width: fixed(fw) ? fw : snap(srcW * scale),
    height: fixed(fh) ? fh : snap(srcH * scale),
  };
}

const NORM = {
  '0_to_255': { mul: 1, add: 0 },
  minus1_to_1: { mul: 1 / 127.5, add: -1 },
};
function normOf(norm) {
  const n = NORM[norm];
  if (!n) throw new Error(`Unknown normalization: ${norm}`);
  return n;
}

/** RGBA bytes -> Float32Array in the model's layout and value range. */
export function toTensorData(rgba, w, h, layout, norm) {
  const { mul, add } = normOf(norm);
  const n = w * h;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4] * mul + add;
    const g = rgba[i * 4 + 1] * mul + add;
    const b = rgba[i * 4 + 2] * mul + add;
    if (layout === 'NCHW') { out[i] = r; out[n + i] = g; out[2 * n + i] = b; }
    else { out[i * 3] = r; out[i * 3 + 1] = g; out[i * 3 + 2] = b; }
  }
  return out;
}

/** Model output tensor data -> RGBA bytes (clamped, alpha 255). */
export function fromTensorData(data, w, h, layout, norm) {
  const { mul, add } = normOf(norm);
  const n = w * h;
  const out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const r = layout === 'NCHW' ? data[i] : data[i * 3];
    const g = layout === 'NCHW' ? data[n + i] : data[i * 3 + 1];
    const b = layout === 'NCHW' ? data[2 * n + i] : data[i * 3 + 2];
    out[i * 4] = (r - add) / mul;
    out[i * 4 + 1] = (g - add) / mul;
    out[i * 4 + 2] = (b - add) / mul;
    out[i * 4 + 3] = 255;
  }
  return out;
}

// ---- WebGL helpers (shared with asciiRenderer) ------------------------------------------------

/** Full-screen triangle from gl_VertexID, v_uv in 0..1 with (0,0) at bottom-left. No buffers needed. */
export const FULLSCREEN_VS = `#version 300 es
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

export function compileProgram(gl, vsSrc, fsSrc) {
  const make = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('Shader compile failed: ' + gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, make(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, make(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('Program link failed: ' + gl.getProgramInfoLog(p));
  return p;
}

// ---- Fallback: cel-shaded look (posterize + saturate + Sobel ink lines) -----------------------

const CEL_FS = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform vec2 u_px;
in vec2 v_uv;
out vec4 o;
float lum(vec2 uv) { return dot(texture(u_tex, uv).rgb, vec3(0.299, 0.587, 0.114)); }
void main() {
  vec3 c = texture(u_tex, v_uv).rgb;
  float tl = lum(v_uv + u_px * vec2(-1.0, 1.0)), t = lum(v_uv + u_px * vec2(0.0, 1.0)), tr = lum(v_uv + u_px * vec2(1.0, 1.0));
  float l = lum(v_uv + u_px * vec2(-1.0, 0.0)), r = lum(v_uv + u_px * vec2(1.0, 0.0));
  float bl = lum(v_uv + u_px * vec2(-1.0, -1.0)), b = lum(v_uv + u_px * vec2(0.0, -1.0)), br = lum(v_uv + u_px * vec2(1.0, -1.0));
  float gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
  float gy = (tl + 2.0 * t + tr) - (bl + 2.0 * b + br);
  float edge = smoothstep(0.18, 0.5, length(vec2(gx, gy)));
  float y = dot(c, vec3(0.299, 0.587, 0.114));
  vec3 sat = clamp(mix(vec3(y), c, 1.6), 0.0, 1.0);
  vec3 q = floor(sat * 5.0 + 0.5) / 5.0;
  o = vec4(mix(q, vec3(0.05, 0.03, 0.09), edge), 1.0);
}`;

class CelShader {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.gl = this.canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!this.gl) throw new Error('WebGL2 is not available');
    const gl = this.gl;
    this.prog = compileProgram(gl, FULLSCREEN_VS, CEL_FS);
    this.uTex = gl.getUniformLocation(this.prog, 'u_tex');
    this.uPx = gl.getUniformLocation(this.prog, 'u_px');
    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  }

  run(src, w, h) {
    const gl = this.gl;
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.useProgram(this.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    gl.uniform1i(this.uTex, 0);
    gl.uniform2f(this.uPx, 1 / w, 1 / h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return this.canvas;
  }
}

// ---- ORT loading ------------------------------------------------------------------------------

let ortPromise = null;
/** Lazy so the pure helpers above load in Node, and so the page paints before the 600 KB bundle parses. */
function loadOrt() {
  ortPromise ??= (async () => {
    const [ort, mjs, wasm] = await Promise.all([
      import('onnxruntime-web'),
      import('onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url'),
      import('onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url'),
    ]);
    const abs = (u) => new URL(u, location.href).href;
    ort.env.wasm.numThreads = 1; // no SharedArrayBuffer => no COOP/COEP requirement
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = { mjs: abs(mjs.default), wasm: abs(wasm.default) };
    ort.env.logLevel = 'error';
    return ort;
  })();
  ortPromise.catch(() => { ortPromise = null; });
  return ortPromise;
}

const inputMeta = (session, name) => {
  const m = session.inputMetadata;
  return Array.isArray(m) ? m.find((x) => x.name === name) ?? m[0] : m[name];
};

// ---- Stylizer ---------------------------------------------------------------------------------

export class Stylizer {
  constructor() {
    this.mode = 'none'; // 'none' for realtime 60fps pure ASCII, 'neural' once a model is active, 'fallback' for cel-shader
    this.backend = 'none';
    this.error = null;
    this._model = null;
    this._chain = Promise.resolve(); // ORT sessions are not re-entrant: serialize runs
    this._cel = null;
    this._in = null;
    this._tmp = null;
    this._out = null;
  }

  useNone() {
    this.mode = 'none';
    this.backend = 'none';
  }

  useFallback() {
    this.mode = 'fallback';
    this.backend = 'cel-shader';
  }

  /** Load a model buffer; resolves { backend } or throws a user-readable Error (fallback stays active). */
  async useModel(buffer, norm) {
    normOf(norm);
    const ort = await loadOrt();
    const bytes = new Uint8Array(buffer);
    const providers = typeof navigator !== 'undefined' && navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'];
    let lastErr = null;
    for (const ep of providers) {
      let session = null;
      try {
        session = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all', logSeverityLevel: 3 });
      } catch (e) {
        lastErr = e;
        continue;
      }
      const name = session.inputNames[0];
      const meta = inputMeta(session, name);
      try {
        planInput(meta, 128, 128); // bad shapes are a model problem, not a backend problem: fail fast
      } catch (e) {
        session.release?.();
        throw e;
      }
      const model = { ort, session, name, meta, norm, ep };
      try {
        const probe = document.createElement('canvas');
        probe.width = probe.height = 128;
        await this._infer(model, probe, 128, 128); // warm-up doubles as a runtime check of this backend
      } catch (e) {
        lastErr = e;
        session.release?.();
        continue;
      }
      await this._chain;
      const old = this._model;
      this._model = model;
      this.mode = 'neural';
      this.backend = ep;
      this.error = null;
      old?.session.release?.();
      return { backend: ep };
    }
    throw new Error(`Could not run this model: ${lastErr?.message ?? lastErr}`);
  }

  /** Stylize src (video/canvas) into a w x h canvas. Never rejects: falls back to the cel shader. */
  stylize(src, w, h) {
    const p = this._chain.then(() => this._stylize(src, w, h));
    this._chain = p.catch(() => {});
    return p;
  }

  async _stylize(src, w, h) {
    if (this.mode === 'none') {
      return null;
    }
    const model = this._model;
    if (this.mode === 'neural' && model) {
      try {
        return await this._infer(model, src, w, h);
      } catch (e) {
        console.warn('Neural inference failed, using fallback shader', e);
        this.error = String(e?.message ?? e);
        this.useFallback();
      }
    }
    this._cel ??= new CelShader();
    return this._cel.run(src, w, h);
  }

  async _infer({ ort, session, name, meta, norm }, src, w, h) {
    const plan = planInput(meta, w, h);
    this._in ??= Object.assign(document.createElement('canvas'), {});
    const cin = this._in;
    if (cin.width !== plan.width || cin.height !== plan.height) { cin.width = plan.width; cin.height = plan.height; }
    const ictx = (cin._ctx ??= cin.getContext('2d', { willReadFrequently: true }));
    ictx.imageSmoothingQuality = 'high';
    ictx.drawImage(src, 0, 0, plan.width, plan.height);
    const rgba = ictx.getImageData(0, 0, plan.width, plan.height).data;

    const dims = plan.layout === 'NCHW' ? [1, 3, plan.height, plan.width] : [1, plan.height, plan.width, 3];
    const input = new ort.Tensor('float32', toTensorData(rgba, plan.width, plan.height, plan.layout, norm), dims);
    const results = await session.run({ [name]: input });
    const out = results[session.outputNames[0]];

    let d = Array.from(out.dims);
    if (d.length === 3) d = [1, ...d];
    if (d.length !== 4 || !(out.data instanceof Float32Array)) throw new Error(`Unexpected model output (dims ${out.dims}, ${out.type})`);
    const nhwc = d[3] === 3 && d[1] !== 3;
    if (!nhwc && d[1] !== 3) throw new Error(`Unexpected model output shape [${d}]`);
    const [oh, ow] = nhwc ? [d[1], d[2]] : [d[2], d[3]];
    const pixels = fromTensorData(out.data, ow, oh, nhwc ? 'NHWC' : 'NCHW', norm);

    this._tmp ??= document.createElement('canvas');
    if (this._tmp.width !== ow || this._tmp.height !== oh) { this._tmp.width = ow; this._tmp.height = oh; }
    this._tmp.getContext('2d').putImageData(new ImageData(pixels, ow, oh), 0, 0);

    this._out ??= document.createElement('canvas');
    if (this._out.width !== w || this._out.height !== h) { this._out.width = w; this._out.height = h; }
    const octx = this._out.getContext('2d');
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(this._tmp, 0, 0, w, h); // resize back to the video's aspect
    return this._out;
  }
}
