import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get, qs } from "../api/client";
import { Bin, FeatureDrift, ModelMonitor, MonitoringReport } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, Hint, Metric, fmt, statusKind } from "../components/ui";
import { BarList, Hero } from "../components/viz";
import { Icon } from "../components/Icon";
import { useTheme } from "../theme";
import { useCatalog } from "../catalog";

const compact = (v: number | null) => (v === null ? "" : Math.abs(v) >= 100 ? v.toFixed(0) : String(Number(v.toPrecision(2))));
const binLabel = (b: Bin) => (b.missing ? "unknown" : b.lower === null ? `< ${compact(b.upper)}` : b.upper === null ? `≥ ${compact(b.lower)}` : `${compact(b.lower)}–${compact(b.upper)}`);
const DEFAULTS = { psi_warn: 0.1, psi_alert: 0.25, ks_warn: 0.1, ks_alert: 0.2 };

function Distribution({ f, then, now, height = 280 }: { f: FeatureDrift; then: string; now: string; height?: number }) {
  const { palette, reduced } = useTheme();
  const REF_COLOR = palette.then, CUR_COLOR = palette.now;
  const data = f.bins ? f.bins.map(b => ({ name: binLabel(b), then: b.reference_share * 100, now: b.current_share * 100 }))
    : (f.levels ?? []).map(l => ({ name: l.level.replace(/_/g, " "), then: l.reference_share * 100, now: l.current_share * 100 }));
  if (!data.length) return <p className="muted">No distribution available.</p>;
  return (
    <div className="chart-box" style={{ height }}><ResponsiveContainer>
      <BarChart data={data} margin={{ bottom: 8, left: 0, right: 8 }}><CartesianGrid stroke={palette.grid} strokeDasharray="3 3" /><XAxis dataKey="name" angle={-35} textAnchor="end" interval="preserveStartEnd" minTickGap={4} height={64} tick={{ fontSize: 10, fill: palette.text }} /><YAxis unit="%" width={44} tick={{ fontSize: 11, fill: palette.text }} /><Tooltip formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend verticalAlign="top" />
        <Bar isAnimationActive={!reduced} dataKey="then" name={then} fill={REF_COLOR} /><Bar isAnimationActive={!reduced} dataKey="now" name={now} fill={CUR_COLOR} /></BarChart></ResponsiveContainer></div>
  );
}

function ToolCard({ m, then, now }: { m: ModelMonitor; then: string; now: string }) {
  const cat = useCatalog();
  const a = m.alert_rate;
  const { palette, reduced } = useTheme();
  const REF_COLOR = palette.then, CUR_COLOR = palette.now;
  return (
    <Card title={cat.toolTitle(m.model_id)} actions={<Chip kind={statusKind(m.status)}>{cat.changeLabel(m.status)}</Chip>}>
      {a ? (
        <>
          <p className="answer" style={{ fontSize: 22 }}>{fmt.pct(a.reference, 0)} <span className="muted">→</span> {fmt.pct(a.current, 0)}</p>
          <p className="muted small">share of orders flagged as higher risk ({then} → {now})</p>
          <div className="chart-box" style={{ height: 130 }}><ResponsiveContainer>
            <BarChart data={[{ name: "Flagged", then: a.reference * 100, now: a.current * 100 }]} layout="vertical"><CartesianGrid stroke={palette.grid} strokeDasharray="3 3" /><XAxis type="number" unit="%" domain={[0, 100]} /><YAxis type="category" dataKey="name" width={60} /><Tooltip formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend />
              <Bar isAnimationActive={!reduced} dataKey="then" name={then} fill={REF_COLOR} /><Bar isAnimationActive={!reduced} dataKey="now" name={now} fill={CUR_COLOR} /></BarChart></ResponsiveContainer></div>
          <Hint model={m.model_id}>The flag level was set using earlier data, so the share flagged is not comparable between periods.</Hint>
        </>
      ) : (
        <>
          <p className="answer" style={{ fontSize: 22 }}>{fmt.num(m.reference_summary.mean, 1)} <span className="muted">→</span> {fmt.num(m.current_summary.mean, 1)} days</p>
          <p className="muted small">average estimated delivery time ({then} → {now})</p>
        </>
      )}
      <Details summary="Show how the scores shifted"><Distribution f={m.score_distribution} then={then} now={now} height={240} /></Details>
    </Card>
  );
}

export default function Monitoring() {
  const [cfg, setCfg] = useState(DEFAULTS);
  const [applied, setApplied] = useState(cfg);
  const report = useApi(() => get<MonitoringReport>("/api/v1/monitoring/report" + qs(applied)), [applied]);
  const [params, setParams] = useSearchParams();
  const sel = params.get("feature") ?? "sys_trailing_late_rate";
  const setSel = (f: string) => setParams({ feature: f });
  const [statusFilter, setStatusFilter] = useState("");
  const set = (k: keyof typeof cfg) => (e: React.ChangeEvent<HTMLInputElement>) => setCfg({ ...cfg, [k]: Number(e.target.value) });
  const invalid = cfg.psi_warn >= cfg.psi_alert || cfg.ks_warn >= cfg.ks_alert || Object.values(cfg).some(v => !(v > 0));
  return (
    <div>
      <Hero accent="coral" icon="pulse" title="Model Monitoring">Is the data changing over time? This page compares orders from {report.data ? report.data.windows.reference.label : "an earlier period"} with orders from {report.data ? report.data.windows.current.label : "a later period"}, since tools built on older data work less well when things change.</Hero>
      <Async state={report} label="Comparing the two periods…">{r => <Body r={r} sel={sel} setSel={setSel} statusFilter={statusFilter} setStatusFilter={setStatusFilter} />}</Async>
      <Details summary="Adjust sensitivity">
        <p className="small muted">Inputs are labelled “some change” or “large change” using rules of thumb. Raise the numbers to make the labels less sensitive.</p>
        <div className="filters">
          {(["psi_warn", "psi_alert", "ks_warn", "ks_alert"] as const).map(k => (
            <label key={k} className="field">{k.startsWith("psi") ? "Change score" : "Shape difference"}: {k.endsWith("warn") ? "some change from" : "large change from"}
              <input type="number" step="0.01" min="0.01" value={cfg[k]} onChange={set(k)} style={{ width: 90 }} aria-label={k} /></label>))}
          <button className="btn btn-primary" disabled={invalid} onClick={() => setApplied(cfg)}>Apply</button>
          <button className="btn" onClick={() => { setCfg(DEFAULTS); setApplied(DEFAULTS); }}>Reset</button>
          {invalid && <span className="small" style={{ color: "var(--alert)" }}>“Some change” must be below “large change”.</span>}
        </div>
      </Details>
    </div>
  );
}

function Body({ r, sel, setSel, statusFilter, setStatusFilter }: { r: MonitoringReport; sel: string; setSel: (s: string) => void; statusFilter: string; setStatusFilter: (s: string) => void }) {
  const sorted = useMemo(() => [...r.features].filter(f => f.psi !== undefined).sort((a, b) => (b.psi ?? 0) - (a.psi ?? 0)), [r]);
  const rows = statusFilter ? sorted.filter(f => f.status === statusFilter) : sorted;
  const feat = r.features.find(f => f.feature === sel) ?? sorted[0];
  const c = r.summary.feature_status_counts, w = r.windows;
  const { palette } = useTheme();
  const cat = useCatalog();
  const then = w.reference.label, now = w.current.label;
  const [showAll, setShowAll] = useState(false);
  const top = sorted.filter(f => f.status === "alert").slice(0, 3);
  return (
    <>
      <div className="insight"><Icon name="search" size={22} /><div>
        <b>{(c.alert ?? 0) + (c.warn ?? 0)} of {r.summary.n_features}</b> things the tools look at changed noticeably between the two periods
        {top.length > 0 && <>; the biggest changes are in {top.map((f, i) => <span key={f.feature}>{i > 0 && (i === top.length - 1 ? " and " : ", ")}<b>{cat.featureLabel(f.feature).toLowerCase()}</b></span>)}</>}.
        {" "}Order contents and locations stayed largely stable; what moved is how deliveries have been performing.</div></div>
      <div className="kpi-row">
        <Metric label="Large change" value={c.alert ?? 0} kind={c.alert ? "alert" : undefined} /><Metric label="Some change" value={c.warn ?? 0} kind={c.warn ? "warn" : undefined} /><Metric label="Stable" value={c.ok ?? 0} kind="ok" />
        <Metric label="Orders compared" value={`${fmt.num(w.reference.scorable_orders_with_items, 0)} → ${fmt.num(w.current.scorable_orders_with_items, 0)}`} hint={`${then} → ${now}`} />
      </div>
      <Card title="How much each input changed" subtitle="Longer bar = bigger change. Click a row to see it in detail.">
        <BarList ariaLabel="input changes ranked" selected={feat?.feature} onSelect={setSel}
          items={(showAll ? sorted : sorted.slice(0, 10)).map(f => ({ key: f.feature, label: cat.featureLabel(f.feature), value: f.psi ?? 0, color: palette[f.status === "alert" ? "alert" : f.status === "warn" ? "warn" : "ok"], right: cat.changeLabel(f.status) }))} />
        <button className="btn" style={{ marginTop: 10 }} onClick={() => setShowAll(v => !v)}>{showAll ? "Show only the biggest changes" : `Show all ${sorted.length} inputs`}</button>
        <p className="small muted" style={{ marginTop: 10 }}><span style={{ color: palette.alert }}>■</span> Large change · <span style={{ color: palette.warn }}>■</span> Some change · <span style={{ color: palette.ok }}>■</span> Stable. Every row also says its level in words.</p>
      </Card>
      <div className="split">
        <Card title="All inputs" actions={<select value={statusFilter} onChange={e => setStatusFilter(e.target.value)} aria-label="status filter"><option value="">Everything</option><option value="alert">Large change</option><option value="warn">Some change</option><option value="ok">Stable</option></select>}>
          <div className="table-wrap"><table aria-label="input changes">
            <thead><tr><th>Input</th><th className="right">{then}</th><th className="right">{now}</th><th>Change</th></tr></thead>
            <tbody>{rows.map(f => (<tr key={f.feature} className={`clickable ${f.feature === feat?.feature ? "selected" : ""}`} onClick={() => setSel(f.feature)} tabIndex={0} onKeyDown={e => e.key === "Enter" && setSel(f.feature)}>
              <td>{cat.featureLabel(f.feature)}</td><td className="right">{f.kind === "numeric" ? fmt.num(f.reference_mean, 2) : "—"}</td><td className="right">{f.kind === "numeric" ? fmt.num(f.current_mean, 2) : "—"}</td>
              <td><Chip kind={statusKind(f.status)}>{cat.changeLabel(f.status)}</Chip></td></tr>))}</tbody>
          </table></div>
        </Card>
        {feat && (
          <Card title={cat.featureLabel(feat.feature)} subtitle={`Share of orders in each range, ${then} vs ${now}`} actions={<Chip kind={statusKind(feat.status)}>{cat.changeLabel(feat.status)}</Chip>}>
            <Distribution f={feat} then={then} now={now} />
            <Details summary="Technical details"><p className="small muted">Change score {fmt.num(feat.psi, 3)}{feat.ks_statistic != null ? ` · shape difference ${fmt.num(feat.ks_statistic, 3)}` : ""}{feat.new_levels?.length ? ` · new values: ${feat.new_levels.join(", ")}` : ""}</p></Details>
          </Card>
        )}
      </div>
      <h2>What this means for the tools</h2>
      <div className="grid g3">{r.predictions.map(m => <ToolCard key={m.model_id} m={m} then={then} now={now} />)}</div>
      <p className="hint">Checking accuracy over time needs real outcomes (such as actual delivery dates) as they arrive, which a historical demo does not have. <Link to="/performance?view=limitations">What to keep in mind</Link></p>
    </>
  );
}
