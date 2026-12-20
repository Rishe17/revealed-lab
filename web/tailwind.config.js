/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        ink: {
          950: "#070b12",
          900: "#0c1320",
          800: "#141f33",
          700: "#1f2e48",
        },
        stated: "#38bdf8",
        revealed: "#10b981",
        signal: "#f59e0b",
      },
    },
  },
  plugins: [],
};
