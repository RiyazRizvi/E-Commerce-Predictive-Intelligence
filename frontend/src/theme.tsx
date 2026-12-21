import { createContext, ReactNode, useContext, useEffect, useMemo, useState } from "react";

/** Chart colours. The categorical triple was checked with the dataviz palette validator (all-pairs, colour-blind safe, >= 3:1 on its surface) in both modes. */
export interface Palette { series: [string, string, string]; then: string; now: string; ok: string; warn: string; alert: string; grid: string; text: string; surface: string; pos: string; neg: string }
const LIGHT: Palette = { series: ["#0b8f80", "#e0701a", "#3563d6"], then: "#b8bec9", now: "#0b8f80", ok: "#15803d", warn: "#d99a00", alert: "#dc3b30", grid: "#e5e7eb", text: "#4b5563", surface: "#ffffff", pos: "#3563d6", neg: "#e0701a" };
const DARK: Palette = { series: ["#25a899", "#d9762b", "#5b86e8"], then: "#4b5563", now: "#25a899", ok: "#4ade80", warn: "#f2b84b", alert: "#ff8a80", grid: "#262d37", text: "#b3bac5", surface: "#161b22", pos: "#5b86e8", neg: "#d9762b" };

type Mode = "light" | "dark";
const Ctx = createContext<{ mode: Mode; toggle: () => void; palette: Palette; reduced: boolean }>({ mode: "light", toggle: () => {}, palette: LIGHT, reduced: false });
export const useTheme = () => useContext(Ctx);

const initialMode = (): Mode => {
  try { const q = new URLSearchParams((window.location.hash.split("?")[1] ?? "") + "&" + window.location.search.slice(1)).get("theme"); if (q === "light" || q === "dark") return q; } catch { /* no URL */ }
  try { const s = localStorage.getItem("theme"); if (s === "light" || s === "dark") return s; } catch { /* storage unavailable */ }
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
};

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [mode, setMode] = useState<Mode>(initialMode);
  const reduced = typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  useEffect(() => { document.documentElement.dataset.theme = mode; try { localStorage.setItem("theme", mode); } catch { /* ignore */ } }, [mode]);
  const value = useMemo(() => ({ mode, toggle: () => setMode(m => (m === "light" ? "dark" : "light")), palette: mode === "light" ? LIGHT : DARK, reduced }), [mode, reduced]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
