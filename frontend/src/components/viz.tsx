import { ReactNode, useEffect, useRef, useState } from "react";
import { Icon, IconName } from "./Icon";
import { useTheme } from "../theme";

export type Accent = "indigo" | "teal" | "berry" | "amber" | "coral" | "slate";

/** Count up to `value` once when first shown (instant if the user prefers reduced motion or matchMedia is unavailable). */
export function CountUp({ value, digits = 0, format }: { value: number | null | undefined; digits?: number; format?: (n: number) => string }) {
  const { reduced } = useTheme();
  const canAnimate = typeof window !== "undefined" && !!window.matchMedia && !reduced;
  const [shown, setShown] = useState<number | null>(canAnimate ? 0 : (value ?? null));
  const started = useRef(false);
  useEffect(() => {
    if (value === null || value === undefined) { setShown(null); return; }
    if (!canAnimate || started.current) { setShown(value); return; }
    started.current = true;
    const t0 = performance.now(), dur = 900;
    let raf = 0;
    const tick = (t: number) => { const p = Math.min(1, (t - t0) / dur); setShown(value * (1 - Math.pow(1 - p, 3))); if (p < 1) raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, canAnimate]);
  if (shown === null) return <>—</>;
  const f = format ?? ((n: number) => n.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits }));
  return <>{f(shown)}</>;
}

/** Page header: icon, title and one sentence. */
export function Hero({ icon, title, children }: { accent?: Accent; icon: IconName; title: string; children: ReactNode; animated?: boolean }) {
  return (
    <section className="hero">
      <div className="hero-body">
        <span className="hero-icon"><Icon name={icon} size={20} /></span>
        <div><h1>{title}</h1><p>{children}</p></div>
      </div>
    </section>
  );
}

/** Horizontal bars as plain HTML: labels wrap instead of colliding, bars grow with a CSS transition. */
export interface BarItem { key: string; label: string; value: number; color: string; right?: ReactNode; sub?: ReactNode }
export function BarList({ items, max, onSelect, selected, ariaLabel }: { items: BarItem[]; max?: number; onSelect?: (key: string) => void; selected?: string; ariaLabel: string }) {
  const m = max ?? Math.max(...items.map(i => i.value), 1e-9);
  return (
    <ul className="barlist" aria-label={ariaLabel}>
      {items.map(i => (
        <li key={i.key} className={selected === i.key ? "on" : ""}>
          <button type="button" disabled={!onSelect} onClick={() => onSelect?.(i.key)} aria-pressed={selected === i.key}>
            <span className="bl-label">{i.label}{i.sub && <small>{i.sub}</small>}</span>
            <span className="bl-track"><span className="bl-fill" style={{ width: `${Math.max(1.5, (i.value / m) * 100)}%`, background: i.color }} /></span>
            <span className="bl-value">{i.right ?? i.value.toLocaleString("en-US", { maximumFractionDigits: 2 })}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

/** Diverging heat-map table: teal = above average, coral = below average. Values are printed in every cell (colour is never the only cue). */
export function Heatmap({ rows, cols, ariaLabel }: { rows: { label: string; values: (number | null)[] }[]; cols: { label: string; color: string }[]; ariaLabel: string }) {
  const { palette } = useTheme();
  const maxAbs = Math.max(0.5, ...rows.flatMap(r => r.values.map(v => Math.abs(v ?? 0))));
  const cell = (v: number | null) => {
    if (v === null) return {};
    const a = Math.min(1, Math.abs(v) / maxAbs);
    return { background: `color-mix(in srgb, ${v >= 0 ? palette.pos : palette.neg} ${Math.round(14 + a * 62)}%, var(--surface))` };
  };
  return (
    <div className="heat-wrap"><table className="heat" aria-label={ariaLabel}>
      <thead><tr><th /> {cols.map(c => <th key={c.label} style={{ borderBottomColor: c.color }}><span style={{ color: c.color }}>●</span> {c.label}</th>)}</tr></thead>
      <tbody>{rows.map(r => <tr key={r.label}><th scope="row">{r.label}</th>{r.values.map((v, i) => <td key={i} style={cell(v)}>{v === null ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(1)}`}</td>)}</tr>)}</tbody>
    </table></div>
  );
}

/** Position of a risk score relative to the flag level: left half = typical, right half = higher risk. Not a probability scale. */
export function RiskMeter({ score, threshold }: { score: number; threshold: number }) {
  const raw = score <= threshold ? (score / threshold) * 50 : 50 + Math.min(1, (score - threshold) / threshold) * 50;
  return (
    <div className="meter" role="img" aria-label={score > threshold ? "Above the flag level" : "Below the flag level"}>
      <div className="meter-zones"><span className="z-low" /><span className="z-high" /></div>
      <i className="meter-pin" style={{ left: `${Math.max(2, Math.min(98, raw))}%` }} />
      <div className="meter-legend"><span>Typical</span><span>Higher</span></div>
    </div>
  );
}

/** Placed -> estimated arrival, drawn as a short route. */
export function Journey({ placed, days }: { placed: string; days: number }) {
  const start = new Date(placed);
  const d = Math.max(0, days);
  const end = new Date(start.getTime() + d * 86400000);
  const fmt = (x: Date) => x.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
  return (
    <div className="journey" aria-label={`Placed ${fmt(start)}, estimated arrival ${fmt(end)}`}>
      <div className="j-line"><span className="j-dot" /><span className="j-track" /><span className="j-truck"><Icon name="truck" size={18} /></span></div>
      <div className="j-labels"><span><small>Placed</small>{fmt(start)}</span><span className="j-mid">{days < 0 ? "under a day" : `${days.toFixed(1)} days`}</span><span><small>Estimated arrival</small>{fmt(end)}</span></div>
    </div>
  );
}

export function Trend({ dir, children }: { dir: "up" | "down"; children: ReactNode }) {
  return <span className={`trend trend-${dir}`}><Icon name={dir === "down" ? "down" : "up"} size={16} />{children}</span>;
}

export function Skeleton({ lines = 3, label = "Loading…" }: { lines?: number; label?: string }) {
  return <div className="skeleton" role="status" aria-live="polite"><span className="sr-only">{label}</span>{Array.from({ length: lines }, (_, i) => <i key={i} style={{ width: `${92 - i * 14}%` }} />)}</div>;
}
