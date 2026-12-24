# ASCII·AI Video Studio

Upload a video, style it with a neural model in your browser, render it as ASCII, and export an MP4. Everything runs client-side in Chrome or Edge. There is no backend, and no special headers are needed.

## Run locally (Windows PowerShell)

```powershell
npm install
npm run dev      # open the URL it prints (http://localhost:5173)
npm test         # unit tests for the pure logic
```

The default model (Candy, 6.7 MB) downloads on first load and is cached in IndexedDB, so later visits need no network. Until it arrives the preview uses a built-in cel-shader, and it falls back to the same shader if the download or the model fails.

## Deploy to GitHub Pages

Every push to `main` runs [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml), which installs dependencies, runs the tests, builds, and publishes `dist/` to GitHub Pages. You can also trigger it manually from the Actions tab (`workflow_dispatch`).

One-time setup: in the repo go to Settings → Pages → Source and choose "GitHub Actions".

To build by hand, run `npm run build`. It writes `dist/` with relative asset paths (`base: './'`), so the folder can be copied to any static host.

## Notes

- Export renders every frame deterministically (seek, infer, draw, encode) with WebCodecs H.264 `avc1.42001f`, so it is slower than realtime on purpose. The long side is capped at 1280 px, the limit for that H.264 level.
- The result appears in a player in the sidebar, with a download link, as well as downloading automatically.
- Custom `.onnx` models need a 4-D float32 RGB input in either NCHW or NHWC layout. Pick `[0, 255]` or `[-1, 1]` to match how the model was trained.
- `mp4-muxer` is deprecated upstream in favour of Mediabunny. It still works and is what this project uses.
