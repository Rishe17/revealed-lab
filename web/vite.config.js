import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Required for GitHub Pages subpath deployment: https://rishe17.github.io/revealed-lab/
export default defineConfig({
  base: "/revealed-lab/",
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/recharts")) return "recharts";
          if (id.includes("node_modules/lucide-react")) return "icons";
          if (id.includes("node_modules/react")) return "vendor";
        },
      },
    },
    chunkSizeWarningLimit: 600,
  },
});
