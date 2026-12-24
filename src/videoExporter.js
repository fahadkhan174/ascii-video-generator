// Deterministic MP4 export: the caller renders frame i at time i/fps, we encode and mux it.
// Nothing here depends on wall-clock time, so a slow GPU or model only makes the export slower, never drops frames.
import { Muxer, ArrayBufferTarget } from 'mp4-muxer';

const CODECS = ['avc1.420034', 'avc1.420033', 'avc1.42002a', 'avc1.42001f', 'avc1.42e01f'];
const MAX_SIDE = 4096;
const MAX_QUEUE = 8; // encoder back-pressure: frames waiting before we pause rendering

const even = (n) => Math.max(2, Math.round(n / 2) * 2);

/** Output size: short side = res (or original source resolution if res is 'original'/'source'/0), capped at 4096, both even, aspect kept. */
export function outputSize(srcW, srcH, res) {
  if (!(srcW > 0 && srcH > 0)) throw new Error('Source has no size');
  const targetRes = (res === 'original' || res === 'source' || res === '0' || !res)
    ? Math.min(srcW, srcH)
    : +res;
  let scale = targetRes / Math.min(srcW, srcH);
  scale = Math.min(scale, MAX_SIDE / Math.max(srcW, srcH));
  return { width: even(srcW * scale), height: even(srcH * scale) };
}

/** Timestamps (seconds) of every frame in a clip: i/fps. The epsilon absorbs float noise like 239.99999999999997. */
export function frameTimes(duration, fps) {
  if (!(duration > 0) || !(fps > 0)) return [];
  const n = Math.floor(duration * fps + 1e-6);
  return Array.from({ length: n }, (_, i) => i / fps);
}

const abortError = () => new DOMException('Export cancelled', 'AbortError');

/**
 * renderFrame(t, i) must resolve a canvas that is exactly width x height, showing the frame at time t.
 * Resolves an MP4 Blob. Rejects with an AbortError when signal aborts.
 */
export async function exportMp4({ duration, fps, width, height, audioBuffer, renderFrame, onProgress, signal }) {
  if (typeof VideoEncoder === 'undefined' || typeof VideoFrame === 'undefined') {
    throw new Error('This browser has no WebCodecs support. Use a recent Chrome or Edge.');
  }
  const times = frameTimes(duration, fps);
  if (!times.length) throw new Error('This clip has no duration to export');

  const baseConfig = {
    width,
    height,
    framerate: fps,
    bitrate: Math.round(Math.max(1_500_000, width * height * fps * 0.25)),
    latencyMode: 'quality',
    avc: { format: 'avc' }, // length-prefixed NAL units, which is what MP4 stores
  };
  let config = null;
  for (const codec of CODECS) {
    try {
      const testConfig = { ...baseConfig, codec };
      const support = await VideoEncoder.isConfigSupported(testConfig);
      if (support.supported) {
        config = testConfig;
        break;
      }
    } catch {
      // try next codec candidate
    }
  }
  if (!config) throw new Error(`This browser cannot encode H.264 ${width}x${height} at ${fps} fps.`);

  let audioEncoder = null;
  let audioEncoderError = null;
  let muxerAudioConfig = undefined;

  if (typeof AudioEncoder !== 'undefined' && typeof AudioData !== 'undefined' && audioBuffer && audioBuffer.length > 0) {
    const sampleRate = audioBuffer.sampleRate;
    const numberOfChannels = Math.min(2, audioBuffer.numberOfChannels);
    const aConfig = {
      codec: 'mp4a.40.2',
      sampleRate,
      numberOfChannels,
      bitrate: 128_000,
    };
    try {
      const aSupport = await AudioEncoder.isConfigSupported(aConfig);
      if (aSupport.supported) {
        muxerAudioConfig = {
          codec: 'aac',
          numberOfChannels,
          sampleRate,
        };
      }
    } catch {
      // Audio encoding unsupported on this browser
    }
  }

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: { codec: 'avc', width, height, frameRate: fps },
    audio: muxerAudioConfig,
    fastStart: 'in-memory',
    firstTimestampBehavior: 'offset',
  });

  if (muxerAudioConfig) {
    audioEncoder = new AudioEncoder({
      output: (chunk, meta) => muxer.addAudioChunk(chunk, meta),
      error: (e) => { audioEncoderError = e; },
    });
    audioEncoder.configure({
      codec: 'mp4a.40.2',
      sampleRate: muxerAudioConfig.sampleRate,
      numberOfChannels: muxerAudioConfig.numberOfChannels,
      bitrate: 128_000,
    });
  }

  let encoderError = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (e) => { encoderError = e; },
  });
  encoder.configure(config);

  const check = () => {
    if (signal?.aborted) throw abortError();
    if (encoderError) throw new Error(`Video encoder failed: ${encoderError.message ?? encoderError}`);
    if (audioEncoderError) throw new Error(`Audio encoder failed: ${audioEncoderError.message ?? audioEncoderError}`);
  };
  const keyEvery = Math.max(1, Math.round(fps * 2));
  const frameDur = Math.round(1e6 / fps);

  try {
    // 1. Encode original audio track if present
    if (audioEncoder && audioBuffer) {
      const sampleRate = muxerAudioConfig.sampleRate;
      const numChannels = muxerAudioConfig.numberOfChannels;
      const totalAudioFrames = Math.min(audioBuffer.length, Math.ceil(duration * sampleRate));
      const CHUNK_SIZE = 1024;

      for (let offset = 0; offset < totalAudioFrames; offset += CHUNK_SIZE) {
        check();
        while (audioEncoder.encodeQueueSize > MAX_QUEUE) {
          await new Promise((r) => setTimeout(r, 4));
          check();
        }
        const currentChunk = Math.min(CHUNK_SIZE, totalAudioFrames - offset);
        const chunkData = new Float32Array(currentChunk * numChannels);
        for (let c = 0; c < numChannels; c++) {
          const channelData = audioBuffer.getChannelData(c).subarray(offset, offset + currentChunk);
          chunkData.set(channelData, c * currentChunk);
        }
        const audioData = new AudioData({
          format: 'f32-planar',
          sampleRate,
          numberOfFrames: currentChunk,
          numberOfChannels: numChannels,
          timestamp: Math.round((offset / sampleRate) * 1e6),
          data: chunkData,
        });
        try {
          audioEncoder.encode(audioData);
        } finally {
          audioData.close();
        }
      }
      await audioEncoder.flush();
      check();
    }

    // 2. Encode video frames
    for (let i = 0; i < times.length; i++) {
      check();
      while (encoder.encodeQueueSize > MAX_QUEUE) {
        await new Promise((r) => setTimeout(r, 4));
        check();
      }
      const canvas = await renderFrame(times[i], i);
      check();
      if (canvas.width !== width || canvas.height !== height) {
        throw new Error(`Frame ${i} is ${canvas.width}x${canvas.height}, expected ${width}x${height}`);
      }
      const frame = new VideoFrame(canvas, { timestamp: Math.round((i * 1e6) / fps), duration: frameDur });
      try {
        encoder.encode(frame, { keyFrame: i % keyEvery === 0 });
      } finally {
        frame.close();
      }
      onProgress?.(i + 1, times.length);
    }
    await encoder.flush();
    check();
    muxer.finalize();
    return new Blob([target.buffer], { type: 'video/mp4' });
  } finally {
    if (encoder.state !== 'closed') encoder.close();
    if (audioEncoder && audioEncoder.state !== 'closed') audioEncoder.close();
  }
}
