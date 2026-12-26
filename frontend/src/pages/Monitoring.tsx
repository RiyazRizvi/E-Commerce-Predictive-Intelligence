import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get, qs } from "../api/client";
import { Bin, FeatureDrift, ModelMonitor, MonitoringReport } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, Hint, Metric, fmt, statusKind } from "../components/ui";
import { BarList, Hero, SectionHead, TipBox, rise } from "../components/viz";
import { Icon } from "../components/Icon";
import { useTheme } from "../theme";
import { useCatalog } from "../catalog";

const compact = (v: number | null) => (v === null ? "" : Math.abs(v) >= 100 ? v.toFixed(0) : String(Number(v.toPrecision(2))));
const binLabel = (b: Bin) => (b.missing ? "unknown" : b.lower === null ? `< ${compact(b.upper)}` : b.upper === null ? `≥ ${compact(b.lower)}` : `${compact(b.lower)}–${compact(b.upper)}`);
const DEFAULTS = { psi_warn: 0.1, psi_alert: 0.25, ks_warn: 0.1, ks_alert: 0.2 };

function Distribution({ f, then, now, height = 280, kind = "bar" }: { f: FeatureDrift; then: string; now: string; height?: number; kind?: "bar" | "area" }) {
  const { palette, reduced } = useTheme();
  const REF_COLOR = palette.then, CUR_COLOR = palette.now;
  /** The area view draws a continuous shape, so the "unknown" (missing) bin is left out of it; the bar view keeps it. */
  const bins = kind === "area" ? (f.bins ?? []).filter(b => !b.missing) : f.bins;
  const data = bins ? bins.map(b => ({ name: binLabel(b), then: b.reference_share * 100, now: b.current_share * 100 }))
    : (f.levels ?? []).map(l => ({ name: l.level.replace(/_/g, " "), then: l.reference_share * 100, now: l.current_share * 100 }));
  if (!data.length) return <p className="muted">No distribution available.</p>;
  const tip = ({ active, payload, label }: any) => active && payload?.length ? <TipBox title={label} rows={payload.map((r: any) => [String(r.color), r.name, `${Number(r.value).toFixed(1)}%`])} /> : null;
  const axes = <>
    <CartesianGrid stroke={palette.grid} vertical={false} />
    <XAxis dataKey="name" angle={kind === "bar" ? -35 : 0} textAnchor={kind === "bar" ? "end" : "middle"} interval="preserveStartEnd" minTickGap={kind === "bar" ? 4 : 24} height={kind === "bar" ? 64 : 28} tick={{ fontSize: 10, fill: palette.text }} tickLine={false} axisLine={{ stroke: palette.grid }} />
    <YAxis unit="%" width={44} tick={{ fontSize: 11, fill: palette.text }} tickLine={false} axisLine={false} />
    <Tooltip cursor={kind === "bar" ? { fill: palette.grid } : { stroke: palette.accent, strokeOpacity: 0.4 }} content={tip} />
  </>;
  return (
    <>
      <div className="chart-box" style={{ height }}><ResponsiveContainer>
        {kind === "area" ? (
          <AreaChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>{axes}
            <Area isAnimationActive={!reduced} animationDuration={700} type="monotone" dataKey="then" name={then} stroke={REF_COLOR} strokeWidth={1.5} fill={REF_COLOR} fillOpacity={0.18} />
            <Area isAnimationActive={!reduced} animationDuration={700} type="monotone" dataKey="now" name={now} stroke={CUR_COLOR} strokeWidth={2} fill={CUR_COLOR} fillOpacity={0.16} />
          </AreaChart>
        ) : (
          <BarChart data={data} barGap={2} margin={{ bottom: 8, left: 0, right: 8 }}>{axes}
            <Bar isAnimationActive={!reduced} animationDuration={700} dataKey="then" name={then} fill={REF_COLOR} radius={[3, 3, 0, 0]} /><Bar isAnimationActive={!reduced} animationDuration={700} dataKey="now" name={now} fill={CUR_COLOR} radius={[3, 3, 0, 0]} />
          </BarChart>
        )}
      </ResponsiveContainer></div>
      <div className="legend"><span><i style={{ ["--c" as any]: REF_COLOR }} />{then}</span><span><i style={{ ["--c" as any]: CUR_COLOR }} />{now}</span></div>
    </>
  );
}

function ToolCard({ m, then, now, i }: { m: ModelMonitor; then: string; now: string; i: number }) {
  const cat = useCatalog();
  const a = m.alert_rate;
  const shifted = m.status === "alert" || m.status === "warn";
  return (
    <Card title={cat.toolTitle(m.model_id)} className="rise" style={rise(i)} actions={<><Chip kind={statusKind(m.status)}>{cat.changeLabel(m.status)}</Chip>{shifted && <Chip kind="gold">Shift detected</Chip>}</>}>
      {a ? (
        <>
          <p className="answer">{fmt.pct(a.reference, 0)} <span className="muted">→</span> {fmt.pct(a.current, 0)}</p>
          <p className="muted small">share of orders flagged as higher risk ({then} → {now})</p>
        </>
      ) : (
        <>
          <p className="answer">{fmt.num(m.reference_summary.mean, 1)} <span className="muted">→</span> {fmt.num(m.current_summary.mean, 1)}<span className="unit">days</span></p>
          <p className="muted small">average estimated delivery time ({then} → {now})</p>
        </>
      )}
      <h4 className="subhead" style={{ margin: "14px 0 6px" }}>How the {a ? "scores" : "estimates"} shifted</h4>
      <Distribution f={m.score_distribution} then={then} now={now} height={150} kind="area" />
      {a && <Hint model={m.model_id}>The flag level was set using earlier data, so the share flagged is not comparable between periods.</Hint>}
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
      <Hero accent="coral" icon="pulse" title="Model Monitoring" eyebrow={["Temporal drift", "Two periods", "Delayed labels"]}>Is the data changing over time? This page compares orders from {report.data ? report.data.windows.reference.label : "an earlier period"} with orders from {report.data ? report.data.windows.current.label : "a later period"}, since tools built on older data work less well when things change.</Hero>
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
  const shifted = (c.alert ?? 0) + (c.warn ?? 0);
  const noLabels = r.performance?.status === "no_ground_truth";
  const days = (wi: typeof w.reference) => (wi.start && wi.end_exclusive ? `${wi.start} to ${wi.end_exclusive}, end excluded` : "historical orders");
  return (
    <>
      <div className="status-strip rise" style={rise(0)}>
        {r.summary.overall_status === "ok" ? <Chip kind="ok">Stable</Chip> : <Chip kind="gold">Shift detected</Chip>}
        {noLabels && <Chip kind="info">Delayed labels</Chip>}
      </div>
      <ol className="arc rise" style={{ ...rise(1), listStyle: "none", padding: 0 }} aria-label="monitoring steps">
        <li className="arc-step"><span className="n">01</span><h4>Reference period</h4><span className="v">{then}</span><p className="num">{days(w.reference)}</p></li>
        <li className="arc-step"><span className="n">02</span><h4>Current period</h4><span className="v">{now}</span><p className="num">{days(w.current)}</p></li>
        <li className="arc-step"><span className="n">03</span><h4>Orders compared</h4><span className="v">{`${fmt.num(w.reference.scorable_orders_with_items, 0)} → ${fmt.num(w.current.scorable_orders_with_items, 0)}`}</span><p>orders with items that can be scored</p></li>
        <li className="arc-step"><span className="n">04</span><h4>Inputs that moved</h4><span className="v">{shifted} of {r.summary.n_features}</span><p>{shifted ? "a shift was detected; details below" : "no input moved beyond the set levels"}</p></li>
        <li className="arc-step"><span className="n">05</span><h4>Real outcomes</h4>{noLabels
          ? <><span className="v" style={{ fontFamily: "var(--font-display)", fontSize: 22, letterSpacing: 0 }}>Not yet checkable</span><p>Delivery dates and reviews arrive after the order is placed, so accuracy for these periods is checked once they land.</p></>
          : <><span className="v" style={{ fontFamily: "var(--font-display)", fontSize: 22, letterSpacing: 0 }}>Available</span><p>Recorded outcomes can be compared for these periods.</p></>}</li>
      </ol>
      <div className="insight rise" style={rise(2)}><Icon name="search" size={20} /><div>
        <b>{(c.alert ?? 0) + (c.warn ?? 0)} of {r.summary.n_features}</b> things the tools look at changed noticeably between the two periods
        {top.length > 0 && <>; the biggest changes are in {top.map((f, i) => <span key={f.feature}>{i > 0 && (i === top.length - 1 ? " and " : ", ")}<b>{cat.featureLabel(f.feature).toLowerCase()}</b></span>)}</>}.
        {" "}Order contents and locations stayed largely stable; what moved is how deliveries have been performing.</div></div>
      <SectionHead eyebrow={["Inputs", `${then} vs ${now}`]} title="What moved in the data">Each input the tools look at, compared across the two periods. Longer bar, bigger change.</SectionHead>
      <div className="kpi-row" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
        <Metric label="Large change" value={c.alert ?? 0} kind={c.alert ? "alert" : undefined} hint="inputs" /><Metric label="Some change" value={c.warn ?? 0} kind={c.warn ? "warn" : undefined} hint="inputs" /><Metric label="Stable" value={c.ok ?? 0} kind="ok" hint="inputs" />
      </div>
      <Card title="How much each input changed" subtitle="Longer bar = bigger change. Click a row to see it in detail.">
        <BarList ariaLabel="input changes ranked" selected={feat?.feature} onSelect={setSel}
          items={(showAll ? sorted : sorted.slice(0, 10)).map(f => ({ key: f.feature, label: cat.featureLabel(f.feature), value: f.psi ?? 0, color: palette[f.status === "alert" ? "alert" : f.status === "warn" ? "warn" : "ok"], right: cat.changeLabel(f.status) }))} />
        <button className="btn" style={{ marginTop: 10 }} onClick={() => setShowAll(v => !v)}>{showAll ? "Show only the biggest changes" : `Show all ${sorted.length} inputs`}</button>
        <div className="legend"><span><i style={{ ["--c" as any]: palette.alert }} />Large change</span><span><i style={{ ["--c" as any]: palette.warn }} />Some change</span><span><i style={{ ["--c" as any]: palette.ok }} />Stable</span><span className="muted">Every row also says its level in words.</span></div>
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
      <SectionHead eyebrow={["Predictions", `${then} vs ${now}`]} title="What this means for the tools">How each tool's output shifted for orders placed in the two periods.</SectionHead>
      <div className="grid g3 stretch">{r.predictions.map((m, i) => <ToolCard key={m.model_id} m={m} then={then} now={now} i={3 + i} />)}</div>
    </>
  );
}
