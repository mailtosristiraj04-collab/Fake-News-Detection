/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#e6f0ff",
        muted: "#93a4bf",
        panel: "rgba(15, 23, 42, 0.7)",
        border: "rgba(148, 163, 184, 0.22)",
        accent: "#3b82f6",
        fake: "#ef4444",
        real: "#22c55e",
      },
      boxShadow: {
        glow: "0 25px 60px rgba(30, 41, 59, 0.35)",
      },
      backgroundImage: {
        "hero-grid":
          "radial-gradient(circle at top, rgba(59,130,246,0.2), transparent 34%), linear-gradient(135deg, rgba(15,23,42,1), rgba(2,6,23,1))",
      },
    },
  },
  plugins: [],
};

