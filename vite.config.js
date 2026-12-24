import { defineConfig } from 'vite';

// base './' keeps every asset URL relative so the build works from a GitHub Pages sub-path.
export default defineConfig({
  base: './',
  build: { target: 'esnext', chunkSizeWarningLimit: 4000 },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
});
