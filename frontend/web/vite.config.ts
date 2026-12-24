import { fileURLToPath } from 'node:url';
import tailwind from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// mocks are on unless the mode is "live"; no .env file needed (they are git-ignored)
export default defineConfig(({ mode }) => ({
  define: { 'import.meta.env.VITE_MOCKS': JSON.stringify(mode === 'live' ? '0' : '1') },
  plugins: [react(), tailwind()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  server: { port: 5173, proxy: { '/api': 'http://localhost:8000', '/media': 'http://localhost:8000' } },
  test: {
    // jsdom throughout: the route tests need a DOM, and the pure-logic tests (fusion, mel,
    // fixtures, i18n) are unaffected by running in one.
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    globals: false,
    // Routes mount lazily and fetch through MSW; the default 5 s is tight on a cold run.
    testTimeout: 20_000,
  },
}));
