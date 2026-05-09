import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: "#06111f",
        panel: "#0d1b2f",
        accent: "#38bdf8",
      },
      boxShadow: {
        glow: "0 0 40px rgba(56, 189, 248, 0.16)",
      },
    },
  },
  plugins: [],
};

export default config;
