/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        serif: ["Fraunces", "Georgia", "serif"],
        sans: ["Plus Jakarta Sans", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        cream: "#fdfaf6",
        sand: "#f5efe6",
        line: "#e8dfd2",
        ink: "#262320",
        muted: "#6d655c",
        skysoft: "#eaf4fb",
        skyline: "#69a9cf",
        skydeep: "#245c7d",
        mintsoft: "#e9f6ef",
        mintline: "#66b394",
        mintdeep: "#1f6147",
        peachsoft: "#fdf0e9",
        peachline: "#e59672",
        peachdeep: "#8d3f1d",
        lavsoft: "#f1eefb",
        lavline: "#9e8ed1",
        lavdeep: "#4a3880",
        butter: "#f9e7a2",
        buttersoft: "#fdf8e3",
        butterdeep: "#6e560d",
      },
      boxShadow: {
        paper: "0 1px 2px rgba(38, 35, 32, 0.04), 0 8px 24px -12px rgba(38, 35, 32, 0.08)",
      },
    },
  },
  plugins: [],
};
