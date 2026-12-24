# AI ASCII Video

Turn any video into stylized ASCII art, using tiny neural networks that run entirely in your browser.

Small, quantization-free ONNX style-transfer models (4–7 MB each) repaint every frame with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) on WebGPU, with a WASM fallback. Then the frame is rasterized to ASCII and exported as an MP4 with WebCodecs. There is no server, no API key and no upload. Your video never leaves your machine, and it works in Chrome or Edge with no special headers.

## Why small models

- **Tiny downloads.** Each style is about 6.6 MB (AnimeGANv3 is 4.3 MB), fetched once and cached in IndexedDB, so later visits need no model download.
- **Real on-device inference.** Every frame runs through the network locally, on the GPU through WebGPU when available and on the CPU through WASM otherwise.
- **Pluggable.** Pick a built-in style or load any compatible `.onnx` from a file or a direct URL (for example a Hugging Face link).
- **Graceful fallback.** If a model can't download or run, the preview switches to a built-in WebGL2 cel-shader.

## Built-in styles

| Style | Source | Size |
| --- | --- | --- |
| Candy, Mosaic, Rain Princess, Udnie, Pointilism | [ONNX Model Zoo](https://huggingface.co/onnxmodelzoo) fast neural style transfer | ~6.6 MB each |
| AnimeGANv3 Portrait Sketch | [vumichien/AnimeGANv3_PortraitSketch](https://huggingface.co/vumichien/AnimeGANv3_PortraitSketch) | ~4.3 MB |

The app starts with "None" (pure real-time ASCII, no model download). Pick a style from the AI Style Styler to download and use it.

## Run locally (Windows PowerShell)

```powershell
npm install
npm run dev      # open the URL it prints (http://localhost:5173)
npm test         # unit tests for the pure logic
```

## Deploy to GitHub Pages

Every push to `main` runs [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml), which installs dependencies, runs the tests, builds, and publishes `dist/` to GitHub Pages. You can also trigger it manually from the Actions tab (`workflow_dispatch`).

One-time setup: in the repo go to Settings → Pages → Source and choose "GitHub Actions".

To build by hand, run `npm run build`. It writes `dist/` with relative asset paths (`base: './'`), so the folder can be copied to any static host.

## Notes

- Export renders every frame deterministically (seek, infer, draw, encode) with WebCodecs H.264 `avc1.42001f`, so it is slower than realtime on purpose. The long side is capped at 1280 px, the limit for that H.264 level.
- The result appears in a player in the sidebar, with a download link, as well as downloading automatically.
- Custom `.onnx` models need a 4-D float32 RGB input in either NCHW or NHWC layout. Pick `[0, 255]` or `[-1, 1]` to match how the model was trained.
- `mp4-muxer` is deprecated upstream in favour of Mediabunny. It still works and is what this project uses.
