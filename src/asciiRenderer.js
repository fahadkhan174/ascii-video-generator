// WebGL2 ASCII engine + intro transition. One fragment shader composites the original frame,
// the AI-stylized frame and the ASCII grid, driven by the intro phase uniforms.
import { FULLSCREEN_VS, compileProgram } from './aiStylizer.js';

export const CHARSETS = {
  standard: ' .:-=+*#%@',
  dense: ' .\'`^",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$',
  blocks: ' ░▒▓█',
  binary: ' 01',
};

const PHASE_1_END = 0.35; // fraction of the intro: original video
const PHASE_2_END = 0.7; // scanline wipe to AI; the rest is the grid cascade into ASCII

/**
 * Where we are in the intro. phase 0 = full ASCII (intro off, finished, or unusable input);
 * phases 1-3 carry p in 0..1 within their own span. Boundaries compare against duration*fraction
 * (not t/duration) so they are exact in floating point.
 */
export function introState(t, duration) {
  if (!(duration > 0) || !Number.isFinite(t)) return { phase: 0, p: 0 };
  t = Math.max(0, t);
  if (t >= duration) return { phase: 0, p: 0 };
  const a = duration * PHASE_1_END;
  const b = duration * PHASE_2_END;
  if (t < a) return { phase: 1, p: t / a };
  if (t < b) return { phase: 2, p: (t - a) / (b - a) };
  return { phase: 3, p: (t - b) / (duration - b) };
}

export function parseHex(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex ?? '');
  const n = m ? parseInt(m[1], 16) : 0xffffff;
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => v / 255);
}

// Atlas glyph cell is 1:2, which is what keeps monospace characters from stretching on screen.
const GLYPH_W = 32;
const GLYPH_H = 64;
const SHADE_ALPHA = { '░': 0.25, '▒': 0.5, '▓': 0.75, '█': 1 };

/** Single-row glyph atlas, white-on-black, coverage in the red channel. */
function buildAtlas(chars) {
  const c = document.createElement('canvas');
  c.width = GLYPH_W * chars.length;
  c.height = GLYPH_H;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.font = `bold 52px Consolas, "Cascadia Mono", "Courier New", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  [...chars].forEach((ch, i) => {
    const a = SHADE_ALPHA[ch];
    if (a) {
      // shortcut: shade blocks are flat fills, not the font's dither patterns, so cells tile without gaps
      ctx.fillStyle = `rgba(255,255,255,${a})`;
      ctx.fillRect(i * GLYPH_W, 0, GLYPH_W, GLYPH_H);
    } else if (ch !== ' ') {
      ctx.fillStyle = '#fff';
      ctx.fillText(ch, i * GLYPH_W + GLYPH_W / 2, GLYPH_H / 2 + 3);
    }
  });
  return c;
}

const FS = `#version 300 es
precision highp float;
uniform sampler2D u_orig, u_ai, u_atlas;
uniform vec2 u_out, u_origSize, u_aiSize;
uniform float u_cols, u_glyphs, u_blend, u_contrast, u_p, u_time;
uniform int u_colorMode, u_phase, u_renderAscii;
uniform vec3 u_fg, u_bg;
in vec2 v_uv;
out vec4 o;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void main() {
  // Full-resolution layers
  vec3 of = texture(u_orig, v_uv).rgb;
  vec3 af = mix(of, texture(u_ai, v_uv).rgb, u_blend);

  // Grid: cells are 1:2 in output pixels; origin is the top-left corner.
  vec2 frag = vec2(gl_FragCoord.x, u_out.y - gl_FragCoord.y);
  vec2 cell = vec2(u_out.x / u_cols, 2.0 * u_out.x / u_cols);
  float rows = u_out.y / cell.y;
  vec2 idx = floor(frag / cell);
  vec2 f = frag / cell - idx;
  vec2 cuv = min((idx + 0.5) * cell / u_out, vec2(0.999));
  vec2 suv = vec2(cuv.x, 1.0 - cuv.y);

  // Super-fast multi-tap cell averaging without expensive CPU/GPU mipmap generation
  vec2 d_uv = (cell / u_out) * 0.25;
  vec3 oc = (texture(u_orig, suv).rgb * 2.0 +
             texture(u_orig, suv + vec2(d_uv.x, d_uv.y)).rgb +
             texture(u_orig, suv + vec2(-d_uv.x, d_uv.y)).rgb +
             texture(u_orig, suv + vec2(d_uv.x, -d_uv.y)).rgb +
             texture(u_orig, suv + vec2(-d_uv.x, -d_uv.y)).rgb) / 6.0;
  vec3 ac = (texture(u_ai, suv).rgb * 2.0 +
             texture(u_ai, suv + vec2(d_uv.x, d_uv.y)).rgb +
             texture(u_ai, suv + vec2(-d_uv.x, d_uv.y)).rgb +
             texture(u_ai, suv + vec2(d_uv.x, -d_uv.y)).rgb +
             texture(u_ai, suv + vec2(-d_uv.x, -d_uv.y)).rgb) / 6.0;

  vec3 style = clamp((mix(oc, ac, u_blend) - 0.5) * u_contrast + 0.5, 0.0, 1.0);
  oc = clamp((oc - 0.5) * u_contrast + 0.5, 0.0, 1.0);
  float l = dot(style, vec3(0.299, 0.587, 0.114));

  // Glyph lookup.
  float gi = floor(l * (u_glyphs - 1.0) + 0.5);
  vec2 auv = vec2((gi + mix(0.06, 0.94, f.x)) / u_glyphs, f.y);
  float cov = textureGrad(u_atlas, auv, vec2(0.88 / (cell.x * u_glyphs), 0.0), vec2(0.0, 1.0 / cell.y)).r;

  vec3 fg, bg = vec3(0.0);
  if (u_colorMode == 0) { fg = style / max(max(style.r, max(style.g, style.b)), 0.3); }
  else if (u_colorMode == 1) { fg = oc / max(max(oc.r, max(oc.g, oc.b)), 0.3); }
  else if (u_colorMode == 2) { fg = vec3(0.0, 1.0, 0.2549) * (0.45 + 0.55 * l); }
  else if (u_colorMode == 3) { fg = vec3(1.0, 0.69, 0.0) * (0.45 + 0.55 * l); bg = vec3(0.04, 0.02, 0.0); }
  else if (u_colorMode == 4) { fg = vec3(1.0); bg = vec3(0.0); }
  else { fg = u_fg; bg = u_bg; }
  vec3 ascii = mix(bg, fg, cov);

  vec3 target = (u_renderAscii != 0) ? ascii : af;

  vec3 col;
  if (u_phase == 0) {
    col = target;
  } else if (u_phase == 1) {
    col = of;
  } else if (u_phase == 2) {
    // Glowing scanline sweeping top to bottom; above it the AI layer is revealed.
    float y = 1.0 - v_uv.y;
    float pos = mix(-0.05, 1.05, u_p);
    float m = 1.0 - smoothstep(pos - 0.004, pos + 0.004, y);
    float d = abs(y - pos);
    col = mix(of, af, m);
    col -= 0.05 * m * exp(-d * 6.0) * step(0.5, fract(frag.y * 0.25));
    col += vec3(0.25, 1.0, 0.75) * (0.9 * exp(-d * 70.0) + 0.12 * exp(-d * 12.0));
  } else {
    // Grid cascade: each cell flips from the AI layer to ASCII at its own time, mostly top to bottom.
    float c = hash(idx) * 0.3 + (idx.y / rows) * 0.55 + (idx.x / u_cols) * 0.15;
    float k = clamp((u_p * 1.3 - c) / 0.3, 0.0, 1.0);
    float e = k * k * (3.0 - 2.0 * k);
    float act = 4.0 * k * (1.0 - k);
    vec2 edge = min(f, 1.0 - f) * cell;
    float line = 1.0 - smoothstep(0.0, 1.2, min(edge.x, edge.y));
    col = mix(af, target, e);
    if (u_renderAscii != 0) {
      col += vec3(0.2, 1.0, 0.7) * line * act * 0.8;
      col += 0.18 * act * hash(idx + floor(u_time * 24.0));
    }
  }
  o = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

export const COLOR_MODES = { ai: 0, original: 1, matrix: 2, amber: 3, mono: 4, custom: 5 };

export class AsciiRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 is not available in this browser');
    this.gl = gl;
    this.prog = compileProgram(gl, FULLSCREEN_VS, FS);
    this.u = {};
    for (const n of ['orig', 'ai', 'atlas', 'out', 'origSize', 'aiSize', 'cols', 'glyphs', 'blend', 'contrast', 'p', 'time', 'colorMode', 'phase', 'fg', 'bg', 'renderAscii']) {
      this.u[n] = gl.getUniformLocation(this.prog, 'u_' + n);
    }
    this.tex = [0, 1, 2].map((i) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      // Textures 0 & 1 are realtime dynamic video frames: LINEAR without expensive generateMipmap
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, i === 2 ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    });
    this.opts = { charset: 'standard', cols: 100, colorMode: 'mono', fg: '#7CFFB2', bg: '#000000', blend: 1, contrast: 1.2, introDuration: 3, renderAscii: true };
    this._atlasKey = null;
    this._glyphCount = 1;
  }

  resize(w, h) {
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  setOptions(o) {
    Object.assign(this.opts, o);
  }

  _ensureAtlas() {
    const chars = CHARSETS[this.opts.charset] ?? CHARSETS.standard;
    if (this._atlasKey === chars) return;
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.tex[2]);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, buildAtlas(chars));
    gl.generateMipmap(gl.TEXTURE_2D);
    this._atlasKey = chars;
    this._glyphCount = [...chars].length;
  }

  _upload(unit, src) {
    const w = src.videoWidth || src.width;
    const h = src.videoHeight || src.height;
    if (!w || !h) return null;
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, this.tex[unit]);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    return [w, h];
  }

  /** Draw one frame at time t (seconds). stylized may be null: the original stands in for the AI layer. */
  render(original, stylized, t) {
    const gl = this.gl;
    const o = this.opts;
    const oSize = this._upload(0, original);
    if (!oSize) return; // source not decoded yet: keep the previous frame
    const aSize = (stylized && this._upload(1, stylized)) || this._upload(1, original);
    this._ensureAtlas();

    const { phase, p } = introState(t, o.introDuration);
    const W = this.canvas.width;
    const H = this.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.useProgram(this.prog);
    gl.uniform1i(this.u.orig, 0);
    gl.uniform1i(this.u.ai, 1);
    gl.uniform1i(this.u.atlas, 2);
    gl.uniform2f(this.u.out, W, H);
    gl.uniform2f(this.u.origSize, oSize[0], oSize[1]);
    gl.uniform2f(this.u.aiSize, aSize[0], aSize[1]);
    gl.uniform1f(this.u.cols, o.cols);
    gl.uniform1f(this.u.glyphs, this._glyphCount);
    gl.uniform1f(this.u.blend, o.blend);
    gl.uniform1f(this.u.contrast, o.contrast);
    gl.uniform1f(this.u.p, p);
    gl.uniform1f(this.u.time, t);
    gl.uniform1i(this.u.colorMode, COLOR_MODES[o.colorMode] ?? 0);
    gl.uniform1i(this.u.phase, phase);
    gl.uniform1i(this.u.renderAscii, o.renderAscii !== false ? 1 : 0);
    gl.uniform3fv(this.u.fg, parseHex(o.fg));
    gl.uniform3fv(this.u.bg, parseHex(o.bg));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
