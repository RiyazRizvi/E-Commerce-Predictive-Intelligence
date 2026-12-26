import { createContext, ReactNode, useContext, useEffect, useMemo, useState } from "react";

/** Chart colours. Each categorical triple was checked with the dataviz palette validator (lightness band, chroma, colour-blind separation, >= 3:1 on its surface) in its own mode.
 *  then/now: earlier period (pewter) vs later period (brand gold). ok/warn/alert: status only, never a series colour. */
export interface Palette { series: [string, string, string]; then: string; now: string; ok: string; warn: string; alert: string; grid: string; text: string; surface: string; pos: string; neg: string; accent: string; cyan: string }
const LIGHT: Palette = { series: ["#A9781A", "#2F6FB0", "#2E8A66"], then: "#B4B9C2", now: "#9E7B34", ok: "#2E7D63", warn: "#B7862A", alert: "#B23A4E", grid: "#ECE7DC", text: "#5D6675", surface: "#FFFFFF", pos: "#2F6FB0", neg: "#B7862A", accent: "#9E7B34", cyan: "#2F6FB0" };
const DARK: Palette = { series: ["#BE9744", "#4F8FD6", "#2E9B78"], then: "#4A5872", now: "#C9A45C", ok: "#2E9B78", warn: "#D9A441", alert: "#E05D6F", grid: "rgba(212,175,106,0.09)", text: "#8291A7", surface: "#0E182C", pos: "#4F8FD6", neg: "#D9A441", accent: "#C9A45C", cyan: "#4F8FD6" };

type Mode = "light" | "dark";
const Ctx = createContext<{ mode: Mode; toggle: () => void; palette: Palette; reduced: boolean }>({ mode: "dark", toggle: () => {}, palette: DARK, reduced: false });
export const useTheme = () => useContext(Ctx);

const initialMode = (): Mode => {
  try { const q = new URLSearchParams((window.location.hash.split("?")[1] ?? "") + "&" + window.location.search.slice(1)).get("theme"); if (q === "light" || q === "dark") return q; } catch { /* no URL */ }
  try { const s = localStorage.getItem("theme"); if (s === "light" || s === "dark") return s; } catch { /* storage unavailable */ }
  return "dark";                                                                 // Precision Dark is the default; the toggle and ?theme= override it
};

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [mode, setMode] = useState<Mode>(initialMode);
  const reduced = typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  useEffect(() => { document.documentElement.dataset.theme = mode; try { localStorage.setItem("theme", mode); } catch { /* ignore */ } }, [mode]);
  const value = useMemo(() => ({ mode, toggle: () => setMode(m => (m === "light" ? "dark" : "light")), palette: mode === "light" ? LIGHT : DARK, reduced }), [mode, reduced]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
