import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get, qs } from "../api/client";
import { Bin, FeatureDrift, ModelMonitor, MonitoringReport } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, Hint, Metric, fmt, statusKind } from "../components/ui";
import { CUR_COLOR, REF_COLOR, STATUS_COLOR } from "../components/palette";
import { CHANGE_LABEL, MODEL_TITLE, featureLabel } from "../labels";

const THEN = "Jan–Feb 2018", NOW = "Apr–May 2018";
const binLabel = (b: Bin) => (b.missing ? "unknown" : b.lower === null ? `below ${fmt.num(b.upper, 3)}` : b.upper === null ? `${fmt.num(b.lower, 3)} and above` : `${fmt.num(b.lower, 3)}–${fmt.num(b.upper, 3)}`);
const DEFAULTS = { psi_warn: 0.1, psi_alert: 0.25, ks_warn: 0.1, ks_alert: 0.2 };

function Distribution({ f, height = 280 }: { f: FeatureDrift; height?: number }) {
  const data = f.bins ? f.bins.map(b => ({ name: binLabel(b), then: b.reference_share * 100, now: b.current_share * 100 }))
    : (f.levels ?? []).map(l => ({ name: l.level.replace(/_/g, " "), then: l.reference_share * 100, now: l.current_share * 100 }));
  if (!data.length) return <p className="muted">No distribution available.</p>;
  return (
    <div className="chart-box" style={{ height }}><ResponsiveContainer>
      <BarChart data={data} margin={{ bottom: 60 }}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="name" angle={-35} textAnchor="end" interval={0} height={70} fontSize={10} /><YAxis unit="%" /><Tooltip formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend verticalAlign="top" />
        <Bar isAnimationActive={false} dataKey="then" name={THEN} fill={REF_COLOR} /><Bar isAnimationActive={false} dataKey="now" name={NOW} fill={CUR_COLOR} /></BarChart></ResponsiveContainer></div>
  );
}

function ToolCard({ m }: { m: ModelMonitor }) {
  const a = m.alert_rate;
  return (
    <Card title={MODEL_TITLE[m.model_id] ?? m.model_id} actions={<Chip kind={statusKind(m.status)}>{CHANGE_LABEL[m.status] ?? m.status}</Chip>}>
      {a ? (
        <>
          <p className="answer" style={{ fontSize: 22 }}>{fmt.pct(a.reference, 0)} <span className="muted">→</span> {fmt.pct(a.current, 0)}</p>
          <p className="muted small">share of orders flagged as higher risk ({THEN} → {NOW})</p>
          <div className="chart-box" style={{ height: 130 }}><ResponsiveContainer>
            <BarChart data={[{ name: "Flagged", then: a.reference * 100, now: a.current * 100 }]} layout="vertical"><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" unit="%" domain={[0, 100]} /><YAxis type="category" dataKey="name" width={60} /><Tooltip formatter={(v: number) => `${v.toFixed(1)}%`} /><Legend />
              <Bar isAnimationActive={false} dataKey="then" name={THEN} fill={REF_COLOR} /><Bar isAnimationActive={false} dataKey="now" name={NOW} fill={CUR_COLOR} /></BarChart></ResponsiveContainer></div>
          <Hint model={m.model_id}>The flag level was set using earlier data, so the share flagged is not comparable between periods.</Hint>
        </>
      ) : (
        <>
          <p className="answer" style={{ fontSize: 22 }}>{fmt.num(m.reference_summary.mean, 1)} <span className="muted">→</span> {fmt.num(m.current_summary.mean, 1)} days</p>
          <p className="muted small">average estimated delivery time ({THEN} → {NOW})</p>
        </>
      )}
      <Details summary="Show how the scores shifted"><Distribution f={m.score_distribution} height={240} /></Details>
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
    <>
      <div className="page-head"><h1>Model Monitoring</h1>
        <p>Is the data changing over time? This page compares orders from {THEN} with orders from {NOW}, since tools built on older data work less well when things change.</p></div>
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
    </>
  );
}

function Body({ r, sel, setSel, statusFilter, setStatusFilter }: { r: MonitoringReport; sel: string; setSel: (s: string) => void; statusFilter: string; setStatusFilter: (s: string) => void }) {
  const sorted = useMemo(() => [...r.features].filter(f => f.psi !== undefined).sort((a, b) => (b.psi ?? 0) - (a.psi ?? 0)), [r]);
  const rows = statusFilter ? sorted.filter(f => f.status === statusFilter) : sorted;
  const feat = r.features.find(f => f.feature === sel) ?? sorted[0];
  const c = r.summary.feature_status_counts, w = r.windows;
  const top = sorted.filter(f => f.status === "alert").slice(0, 3);
  return (
    <>
      <div className="insight"><span>🔎</span><div>
        <b>{(c.alert ?? 0) + (c.warn ?? 0)} of {r.summary.n_features}</b> things the tools look at changed noticeably between the two periods
        {top.length > 0 && <>; the biggest changes are in {top.map((f, i) => <span key={f.feature}>{i > 0 && (i === top.length - 1 ? " and " : ", ")}<b>{featureLabel(f.feature).toLowerCase()}</b></span>)}</>}.
        {" "}Order contents and locations stayed largely stable; what moved is how deliveries have been performing.</div></div>
      <div className="kpi-row">
        <Metric label="Large change" value={c.alert ?? 0} kind={c.alert ? "alert" : undefined} /><Metric label="Some change" value={c.warn ?? 0} kind={c.warn ? "warn" : undefined} /><Metric label="Stable" value={c.ok ?? 0} kind="ok" />
        <Metric label="Orders compared" value={`${fmt.num(w.reference.scorable_orders_with_items, 0)} → ${fmt.num(w.current.scorable_orders_with_items, 0)}`} hint={`${THEN} → ${NOW}`} />
      </div>
      <Card title="How much each input changed" subtitle="Longer bar = bigger change. Click a bar to see it in detail.">
        <div className="chart-box" style={{ height: Math.max(320, sorted.length * 24) }}><ResponsiveContainer>
          <BarChart data={sorted.map(f => ({ feature: featureLabel(f.feature), key: f.feature, change: f.psi, status: f.status }))} layout="vertical" margin={{ left: 150 }}>
            <CartesianGrid strokeDasharray="3 3" /><XAxis type="number" /><YAxis type="category" dataKey="feature" width={250} interval={0} fontSize={11} /><Tooltip formatter={(v: number) => v.toFixed(2)} />
            <Bar isAnimationActive={false} dataKey="change" name="Change score" onClick={(d: any) => setSel(d.key)}>{sorted.map(f => <Cell key={f.feature} fill={STATUS_COLOR[f.status] ?? "#9aa4b8"} cursor="pointer" />)}</Bar>
          </BarChart></ResponsiveContainer></div>
        <p className="small muted"><span style={{ color: STATUS_COLOR.alert }}>■</span> Large change · <span style={{ color: STATUS_COLOR.warn }}>■</span> Some change · <span style={{ color: STATUS_COLOR.ok }}>■</span> Stable</p>
      </Card>
      <div className="split">
        <Card title="All inputs" actions={<select value={statusFilter} onChange={e => setStatusFilter(e.target.value)} aria-label="status filter"><option value="">Everything</option><option value="alert">Large change</option><option value="warn">Some change</option><option value="ok">Stable</option></select>}>
          <div className="table-wrap"><table aria-label="input changes">
            <thead><tr><th>Input</th><th className="right">{THEN}</th><th className="right">{NOW}</th><th>Change</th></tr></thead>
            <tbody>{rows.map(f => (<tr key={f.feature} className={`clickable ${f.feature === feat?.feature ? "selected" : ""}`} onClick={() => setSel(f.feature)} tabIndex={0} onKeyDown={e => e.key === "Enter" && setSel(f.feature)}>
              <td>{featureLabel(f.feature)}</td><td className="right">{f.kind === "numeric" ? fmt.num(f.reference_mean, 2) : "—"}</td><td className="right">{f.kind === "numeric" ? fmt.num(f.current_mean, 2) : "—"}</td>
              <td><Chip kind={statusKind(f.status)}>{CHANGE_LABEL[f.status] ?? f.status}</Chip></td></tr>))}</tbody>
          </table></div>
        </Card>
        {feat && (
          <Card title={featureLabel(feat.feature)} subtitle={`Share of orders in each range, ${THEN} vs ${NOW}`} actions={<Chip kind={statusKind(feat.status)}>{CHANGE_LABEL[feat.status] ?? feat.status}</Chip>}>
            <Distribution f={feat} />
            <Details summary="Technical details"><p className="small muted">Change score {fmt.num(feat.psi, 3)}{feat.ks_statistic != null ? ` · shape difference ${fmt.num(feat.ks_statistic, 3)}` : ""}{feat.new_levels?.length ? ` · new values: ${feat.new_levels.join(", ")}` : ""}</p></Details>
          </Card>
        )}
      </div>
      <h2>What this means for the tools</h2>
      <div className="grid g3">{r.predictions.map(m => <ToolCard key={m.model_id} m={m} />)}</div>
      <p className="hint">Checking accuracy over time needs real outcomes (such as actual delivery dates) as they arrive, which a historical demo does not have. <Link to="/performance?view=limitations">What to keep in mind</Link></p>
    </>
  );
}
