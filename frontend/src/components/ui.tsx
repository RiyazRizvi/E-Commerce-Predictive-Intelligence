import { CSSProperties, ReactNode } from "react";
import { Link } from "react-router-dom";
import { ApiError } from "../api/client";
import { Skeleton } from "./viz";

export const fmt = {
  num: (v: unknown, d = 2) => (typeof v === "number" && isFinite(v) ? v.toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: 0 }) : "—"),
  pct: (v: unknown, d = 1) => (typeof v === "number" && isFinite(v) ? `${(v * 100).toFixed(d)}%` : "—"),
  money: (v: unknown) => (typeof v === "number" && isFinite(v) ? `R$ ${v.toLocaleString("en-US", { maximumFractionDigits: 0 })}` : "—"),
  date: (v: unknown) => (typeof v === "string" ? v.replace("T", " ").slice(0, 16) : "—"),
  day: (v: unknown) => (typeof v === "string" ? v.slice(0, 10) : "—"),
};

export function Card({ title, subtitle, children, actions, className = "", style }: { title?: ReactNode; subtitle?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string; style?: CSSProperties }) {
  return (
    <section className={`card ${className}`} style={style}>
      {(title || actions) && (
        <header className="card-head">
          <div><h3>{title}</h3>{subtitle && <p className="muted small">{subtitle}</p>}</div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export type ChipKind = "neutral" | "ok" | "warn" | "alert" | "info" | "gold";
export function Chip({ kind = "neutral", children, title }: { kind?: ChipKind; children: ReactNode; title?: string }) {
  return <span className={`chip chip-${kind}`} title={title}>{children}</span>;
}
export const statusKind = (s: string): ChipKind => (s === "ok" ? "ok" : s === "warn" ? "warn" : s === "alert" ? "alert" : "neutral");

export function Loading({ label = "Loading…" }: { label?: string }) {
  return <Skeleton label={label} lines={3} />;
}

export function ErrorBox({ error, onRetry }: { error: ApiError; onRetry?: () => void }) {
  const down = error.kind === "network" || error.kind === "not_ready";
  return (
    <div className="error-box" role="alert">
      <strong>{down ? "The data service isn't available right now" : "Something went wrong"}</strong>
      <p>{down ? "It may still be starting up. Please try again in a moment." : error.message}</p>
      {!down && error.issues.length > 0 && <ul>{error.issues.slice(0, 6).map((i, k) => <li key={k}>{i.field ? <em>{i.field}: </em> : null}{i.problem}</li>)}</ul>}
      <details><summary>Technical details</summary><p className="small">{error.status || "no response"} · {error.kind} · {error.message}</p></details>
      {onRetry && <button className="btn" onClick={onRetry}>Try again</button>}
    </div>
  );
}

export function Async<T>({ state, children, label }: { state: { data: T | null; error: ApiError | null; loading: boolean; reload: () => void }; children: (d: T) => ReactNode; label?: string }) {
  if (state.error) return <ErrorBox error={state.error} onRetry={state.reload} />;
  if (state.loading && !state.data) return <Loading label={label} />;
  if (!state.data) return null;
  return <div className={state.loading ? "stale" : undefined}>{children(state.data)}</div>;
}

/** KPI tile. `meta` is a small monospace pill beside the label; `chart` sits under the hint (only real series, see Sparkline). */
export function Metric({ label, value, hint, kind, meta, chart, className = "", style }: { label: string; value: ReactNode; hint?: ReactNode; kind?: "ok" | "warn" | "alert"; meta?: ReactNode; chart?: ReactNode; className?: string; style?: CSSProperties }) {
  return (
    <div className={`metric ${kind ? `metric-${kind}` : ""} ${className}`} style={style}>
      <div className="metric-top"><span className="metric-label">{label}</span>{meta && <span className="pill">{meta}</span>}</div>
      <span className="metric-value">{value}</span>{hint && <span className="metric-hint">{hint}</span>}{chart}
    </div>
  );
}

/** Technical key/value details; only rendered inside a closed <details>. */
export function KeyValue({ data, digits = 4 }: { data: Record<string, unknown>; digits?: number }) {
  const rows = Object.entries(data).filter(([, v]) => v === null || ["string", "number", "boolean"].includes(typeof v));
  return (
    <table className="kv"><tbody>
      {rows.map(([k, v]) => <tr key={k}><th>{k.replace(/_/g, " ")}</th><td>{typeof v === "number" ? fmt.num(v, digits) : v === null ? "—" : String(v)}</td></tr>)}
    </tbody></table>
  );
}

export function Details({ summary, children, open = false }: { summary: ReactNode; children: ReactNode; open?: boolean }) {
  return <details className="more" open={open}><summary>{summary}</summary><div className="more-body">{children}</div></details>;
}

export function Pager({ total, limit, offset, onChange }: { total: number; limit: number; offset: number; onChange: (offset: number) => void }) {
  const page = Math.floor(offset / limit) + 1, pages = Math.max(1, Math.ceil(total / limit));
  return (
    <div className="pager">
      <button className="btn" disabled={offset <= 0} onClick={() => onChange(Math.max(0, offset - limit))}>Previous</button>
      <span className="muted small">Page <span className="num">{page.toLocaleString()}</span> of <span className="num">{pages.toLocaleString()}</span> (<span className="num">{total.toLocaleString()}</span> results)</span>
      <button className="btn" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}>Next</button>
    </div>
  );
}

/** A quiet, contextual hint with a link to the Model Limitations section. Used only where a number could otherwise mislead. */
export function Hint({ children, model }: { children: ReactNode; model?: string }) {
  return <p className="hint">{children} <Link to={`/performance?view=limitations${model ? `&model=${model}` : ""}`}>Learn more</Link></p>;
}
