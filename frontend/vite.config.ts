import { unplugin as stylex } from '@stylexjs/unplugin';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

const styles = stylex.vite({ useCSSLayers: true });

// The browser talks to /api on the dev server's own origin, and Vite forwards it to uvicorn:
// same origin means no CORS layer to configure, and the deployed build can use the same paths.
export default defineConfig({
  // Component tests need the StyleX compiler (an uncompiled stylex.create throws), but not its
  // dev CSS server: that hook starts an interval it clears only when an HTTP server closes, and
  // vitest's Vite has none, so the process hung ten seconds after every run.
  plugins: [process.env.VITEST ? { ...styles, configureServer: undefined } : styles, react()],
  server: {
    // Plain `localhost` let Vite listen on IPv6 ::1 only, while Chrome reached for 127.0.0.1
    // and was refused (17 Oct 2026). One explicit IPv4 address works for both.
    host: '127.0.0.1',
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
  test: {
    environment: 'node',
    // Component tests (.test.tsx) opt into jsdom with a `@vitest-environment jsdom` first line.
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
