import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '^/(api)(/|$|\\?)': 'http://127.0.0.1:8098',
    },
  },
  build: {
    outDir: '../src/stockpilot/static',
    emptyOutDir: true,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/zrender/')) return 'renderer'
          if (id.includes('/node_modules/echarts/')) return 'visualization'
          if (id.includes('/node_modules/')) return 'vendor'
        },
      },
    },
  },
})
