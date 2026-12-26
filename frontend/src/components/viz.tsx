import { CSSProperties, ReactNode, useEffect, useRef, useState } from "react";
import { Area, AreaChart, ResponsiveContainer, Tooltip } from "recharts";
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
    const t0 = performance.now(), dur = 500;
    let raf = 0;
    const tick = (t: number) => { const p = Math.min(1, (t - t0) / dur); setShown(value * (1 - Math.pow(1 - p, 3))); if (p < 1) raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, canAnimate]);
  if (shown === null) return <>—</>;
  const f = format ?? ((n: number) => n.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits }));
  return <>{f(shown)}</>;
}

/** Uppercase middle-dot eyebrow: `<Eyebrow parts={["Operations", "Olist dataset"]} />`. */
export function Eyebrow({ parts }: { parts: ReactNode[] }) {
  return <div className="eyebrow">{parts.filter(Boolean).map((p, i) => <span key={i}>{p}</span>)}</div>;
}

/** Faint gold index numeral for the corner of a module card (01, 02, ...). Decorative: the order it shows is already the reading order. */
export const Index = ({ n }: { n: number }) => <span className="idx" aria-hidden="true">{String(n).padStart(2, "0")}</span>;

/** Section header: eyebrow, serif title, optional sentence, and a thin gold rule. */
export function SectionHead({ eyebrow, title, children }: { eyebrow?: ReactNode[]; title: string; children?: ReactNode }) {
  return <header className="section-head">{eyebrow && <Eyebrow parts={eyebrow} />}<h2>{title}</h2>{children && <p>{children}</p>}<hr className="rule" /></header>;
}

/** Page header: eyebrow, serif title and one sentence. */
export function Hero({ title, children, aside, eyebrow, after }: { accent?: Accent; icon?: IconName; title: string; children: ReactNode; animated?: boolean; aside?: ReactNode; eyebrow?: ReactNode[]; after?: ReactNode }) {
  return (
    <section className="hero" style={after ? { display: "block" } : undefined}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", gap: 20, flexWrap: "wrap" }}>
        <div className="hero-body">
          {eyebrow && <Eyebrow parts={eyebrow} />}
          <h1>{title}</h1><p>{children}</p>
        </div>
        {aside && <div className="card-actions">{aside}</div>}
      </div>
      {after}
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
    return { background: `color-mix(in srgb, ${v >= 0 ? palette.pos : palette.neg} ${Math.round(8 + a * 46)}%, var(--surface))` };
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
      <i className="meter-tick" />
      <i className="meter-pin" style={{ left: `${Math.max(2, Math.min(98, raw))}%` }} />
      <div className="meter-legend"><span>Typical</span><span>Flag level</span><span>Higher</span></div>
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
      <div className="j-line"><span className="j-dot" /><span className="j-track" /><span className="j-truck"><Icon name="truck" size={15} /></span></div>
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

/** Inline style for the staggered entrance: `<div className="rise" style={rise(2)}>`. */
export const rise = (i: number) => ({ ["--i" as any]: i }) as CSSProperties;

/** Signed change shown as a compact monospace pill. `good` decides colour; the arrow always follows the sign, so direction is never colour-only. */
export function DeltaPill({ dir, good, children, label }: { dir: "up" | "down" | "flat"; good?: boolean; children: ReactNode; label?: ReactNode }) {
  const kind = good === undefined ? "neutral" : good ? "good" : "bad";
  return <span className={`delta delta-${kind}`}>{dir === "down" ? "↓" : dir === "up" ? "↑" : "→"} {children}{label && <small>{label}</small>}</span>;
}

/** Themed Recharts tooltip body. `rows` are [colour, name, formatted value]. */
export function TipBox({ title, rows }: { title: ReactNode; rows: [string, ReactNode, ReactNode][] }) {
  return <div className="tt"><b>{title}</b>{rows.map(([c, n, v], i) => <div key={i}><span><i style={{ ["--c" as any]: c }} />{n}</span><em>{v}</em></div>)}</div>;
}

/** A tiny area sparkline for a KPI tile. Only ever fed a real series from the API; gaps (null) stay gaps. */
export function Sparkline({ data, color, label, format }: { data: { x: string; y: number | null }[]; color: string; label: string; format: (n: number) => string }) {
  const { reduced } = useTheme();
  const id = `sp-${label.replace(/\W/g, "")}`;
  return (
    <div className="metric-chart" role="img" aria-label={label}>
      <ResponsiveContainer>
        <AreaChart data={data} margin={{ top: 4, right: 4, bottom: 0, left: 4 }}>
          <defs><linearGradient id={id} x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={color} stopOpacity={0.32} /><stop offset="100%" stopColor={color} stopOpacity={0} /></linearGradient></defs>
          <Tooltip cursor={{ stroke: color, strokeOpacity: 0.4 }} content={({ active, payload }) => active && payload?.length ? <TipBox title={payload[0].payload.x} rows={[[color, label, payload[0].value == null ? "no orders" : format(Number(payload[0].value))]]} /> : null} />
          <Area type="monotone" dataKey="y" stroke={color} strokeWidth={1.5} fill={`url(#${id})`} isAnimationActive={!reduced} animationDuration={600} dot={false} activeDot={{ r: 3, strokeWidth: 2, stroke: "var(--surface)" }} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

/** 2x2 confusion matrix from recorded counts. Cell shade = share of all orders; every cell prints its count and share, and focusing a cell explains it. */
export interface CMCounts { TP: number; FP: number; FN: number; TN: number }
export function ConfusionMatrix({ c, positive, flagged = "Flagged", notFlagged = "Not flagged" }: { c: CMCounts; positive: string; flagged?: string; notFlagged?: string }) {
  const { palette } = useTheme();
  const total = c.TP + c.FP + c.FN + c.TN;
  const [on, setOn] = useState<keyof CMCounts>("TP");
  const cells: { k: keyof CMCounts; name: string; color: string; text: string }[] = [
    { k: "TP", name: "Caught", color: palette.ok, text: `Flagged and really ${positive}: the alerts that paid off.` },
    { k: "FN", name: "Missed", color: palette.alert, text: `Really ${positive} but not flagged: the cases the tool let through.` },
    { k: "FP", name: "False alarms", color: palette.warn, text: `Flagged but not ${positive}: work spent on orders that turned out fine.` },
    { k: "TN", name: "Correctly left alone", color: palette.then, text: `Not flagged and not ${positive}.` },
  ];
  const share = (n: number) => (total ? n / total : 0);
  const cell = (k: keyof CMCounts) => {
    const d = cells.find(x => x.k === k)!;
    const s = Math.round(8 + Math.sqrt(share(c[k])) * 40);
    return (
      <button type="button" key={k} className={`cm-cell ${on === k ? "on" : ""}`} style={{ ["--c" as any]: d.color, ["--s" as any]: s }} onMouseEnter={() => setOn(k)} onFocus={() => setOn(k)} onClick={() => setOn(k)} aria-pressed={on === k}>
        <span>{d.name}</span><b>{c[k].toLocaleString("en-US")}</b><small>{(share(c[k]) * 100).toFixed(1)}% of orders</small>
      </button>
    );
  };
  return (
    <div>
      <div className="cm" role="group" aria-label="outcomes on the final test period">
        <span /><span className="cm-h">Really {positive}</span><span className="cm-h">Not {positive}</span>
        <span className="cm-h side">{flagged}</span>{cell("TP")}{cell("FP")}
        <span className="cm-h side">{notFlagged}</span>{cell("FN")}{cell("TN")}
      </div>
      <p className="cm-note" aria-live="polite">{cells.find(x => x.k === on)!.text} <span className="muted">Out of {total.toLocaleString("en-US")} orders.</span></p>
    </div>
  );
}
