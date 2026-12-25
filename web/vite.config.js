import { defineConfig } from 'vite';
// Relative paths, so the built site works under any folder.
export default defineConfig({ base: './', build: { chunkSizeWarningLimit: 900 } });
