import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Area, AreaChart, CartesianGrid, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get, qs } from "../api/client";
import { ExamplePage, Facets, ModelMonitor, ModelSummary, MonitoringReport, Segments, WindowInfo } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Chip, ErrorBox, Metric, fmt } from "../components/ui";
import { Icon } from "../components/Icon";
import { CountUp, DeltaPill, Hero, Index, SectionHead, Sparkline, TipBox, Trend, rise } from "../components/viz";
import { useCatalog } from "../catalog";
import { useTheme } from "../theme";

/** Every month from first to last inclusive ("2016-09" … "2018-05"), so a month with no listed orders shows as a gap instead of being skipped. */
function monthRange(first: string, last: string): string[] {
  const out: string[] = [];
  let [y, m] = first.split("-").map(Number);
  const [ly, lm] = last.split("-").map(Number);
  while ((y < ly || (y === ly && m <= lm)) && out.length < 240) { out.push(`${y}-${String(m).padStart(2, "0")}`); m++; if (m > 12) { m = 1; y++; } }
  return out;
}
const TASK: Record<string, string> = { estimate: "Regression", risk: "Classification" };
const winMonths = (w: WindowInfo) => {
  if (!w.start || !w.end_exclusive) return null;
  const [y, m] = w.end_exclusive.slice(0, 7).split("-").map(Number);
  const last = m === 1 ? `${y - 1}-12` : `${y}-${String(m - 1).padStart(2, "0")}`;
  return { x1: w.start.slice(0, 7), x2: last };
};

export default function Overview() {
  const cat = useCatalog();
  const { palette } = useTheme();
  const facets = useApi(() => get<Facets>("/api/v1/orders/examples/facets"), []);
  const seg = useApi(() => get<Segments>("/api/v1/sellers/segments"), []);
  const mon = useApi(() => get<MonitoringReport>("/api/v1/monitoring/report"), []);
  const months = facets.data?.months ?? [];
  /** Real orders per month: the `total` of the existing examples listing filtered by month. Optional; the page works without it. */
  const monthly = useApi<{ x: string; y: number | null }[] | null>(() => {
    if (!months.length) return Promise.resolve(null);
    const listed = new Set(months);
    const all = monthRange(months[0], months[months.length - 1]);
    return Promise.all(all.map(m => (listed.has(m) ? get<ExamplePage>("/api/v1/orders/examples" + qs({ month: m, limit: 1 })).then(p => p.total) : Promise.resolve(null))))
      .then(t => all.map((x, i) => ({ x, y: t[i] })));
  }, [months.join(",")]);
  const delivery = mon.data?.predictions.find(p => p.model_id === "delivery_duration");
  const late = mon.data?.predictions.find(p => p.model_id === "late_delivery");
  const w = mon.data?.windows;
  const predictionTools = cat.tools.filter(t => t.kind !== "groups");
  const groupTool = cat.tools.find(t => t.kind === "groups");
  const taskMix = Object.entries(predictionTools.reduce<Record<string, number>>((a, t) => { const k = TASK[t.kind] ?? t.kind; a[k] = (a[k] ?? 0) + 1; return a; }, {})).map(([k, n]) => `${n} ${k.toLowerCase()}`).join(" · ");
  const totalSellers = seg.data && typeof seg.data.ineligible_sellers === "number" ? seg.data.eligible_sellers + seg.data.ineligible_sellers : null;
  const spark = monthly.data && monthly.data.some(d => d.y !== null) ? monthly.data : null;

  const kpis = (
    <div className="kpi-band rise" style={rise(1)}>
      <Metric label="Orders you can explore" value={<CountUp value={facets.data?.total} />} meta={spark ? `${spark.length} months` : undefined}
        hint={months.length ? `${months[0]} to ${months[months.length - 1]}` : "historical orders"}
        chart={spark ? <Sparkline data={spark} color={palette.accent} label="Orders per month" format={n => `${n.toLocaleString("en-US")} orders`} /> : undefined} />
      <Metric label="Sellers grouped" value={<CountUp value={seg.data?.eligible_sellers} />} meta={totalSellers ? `of ${totalSellers.toLocaleString("en-US")}` : undefined}
        hint={seg.data ? `${seg.data.model.min_delivered_orders} or more delivered orders` : undefined} />
      <Metric label="Prediction tools" value={predictionTools.length ? <CountUp value={predictionTools.length} /> : "—"} meta={predictionTools.length ? "supervised" : undefined}
        hint={taskMix ? `${taskMix.replace(" · ", " and ")}: ${predictionTools.map(t => t.title.toLowerCase()).join(", ")}` : undefined} />
      <Metric label={groupTool?.title ?? "Seller groups"} value={seg.data ? <CountUp value={seg.data.clusters.length} /> : "—"} meta={seg.data?.snapshot ? `as of ${seg.data.snapshot}` : undefined}
        hint="by size, speed and service" />
    </div>
  );

  return (
    <div>
      <Hero title="Delivery and risk intelligence" eyebrow={["Operations", "Logistics", "Risk intelligence"]} after={kpis}>
        See how long past orders were estimated to take and which looked at risk, compare seller groups, and check how the data changes over time.
      </Hero>
      {(facets.error || seg.error) && <ErrorBox error={(facets.error ?? seg.error)!} onRetry={() => { facets.reload(); seg.reload(); mon.reload(); }} />}

      {w && delivery?.mean_shift_days && late?.alert_rate && <HeroInsight w={w} delivery={delivery} late={late} />}

      <SectionHead eyebrow={["Prediction engines", "Supervised models"]} title="Three tools, scored on any past order">Each one answers a single operational question. Open an order to see all three at once.</SectionHead>
      <div className="grid g3 stretch" style={{ marginBottom: 18 }} aria-label="prediction tools">
        {predictionTools.map((t, i) => (
          <article key={t.model_id} className="card pillar lift rise" style={rise(4 + i)}>
            <Index n={i + 1} />
            <div className="pill-row">{TASK[t.kind] && <span className="pill">{TASK[t.kind]}</span>}</div>
            <h3>{t.title}</h3>
            <p>{t.description}</p>
            <div className="launcher-cta">
              <Link to="/orders">Try it on an order <Icon name="arrow" size={13} /></Link>
              <Link to={`/performance?model=${t.model_id}`} className="secondary">See how well it works</Link>
            </div>
          </article>))}
        {cat.loading && <p className="muted">Loading…</p>}
      </div>
      <TrendCard className="rise" i={7} spark={spark} loading={monthly.loading} report={mon.data} />

      <SectionHead eyebrow={["Architecture", "What each model is for"]} title="From business question to decision">Every row is a capability the project actually ships. How far to trust each one is set by its recorded limitations.</SectionHead>
      <ArchitectureMatrix />

    </div>
  );
}

/** Business question → ML task → supported decision. Rows exist only for tools the backend lists; trust level comes from the backend's limitations. */
const MATRIX: Record<string, { q: string; use: string }> = {
  delivery_duration: { q: "How many days will this order take to arrive?", use: "Setting a delivery expectation and spotting orders likely to run long." },
  late_delivery: { q: "Will this order arrive after the promised date?", use: "Choosing which orders to watch more closely." },
  customer_dissatisfaction: { q: "Is this customer likely to leave a poor review?", use: "Picking orders for proactive service follow-up." },
  seller_segmentation: { q: "Which sellers behave alike?", use: "Comparing sellers by size, speed and service." },
};
const humanTask = (t: string) => t.replace(/_/g, " ").replace(/^./, c => c.toUpperCase());
function ArchitectureMatrix() {
  const cat = useCatalog();
  /** ML task and approval status come from the model records; optional, so the table still renders without them. */
  const models = useApi(() => get<ModelSummary[]>("/api/v1/models"), []);
  const rec = (id: string) => (Array.isArray(models.data) ? models.data.find(m => m.model_id === id) : undefined);
  const rows = cat.tools.filter(t => MATRIX[t.model_id]);
  const trust = (id: string) => {
    const sev = cat.meta?.limitations.filter(l => l.scope === id).map(l => l.severity) ?? [];
    return sev.includes("critical") ? <Chip kind="alert">Illustration only</Chip> : sev.includes("warning") ? <Chip kind="warn">Use with caution</Chip> : <Chip kind="neutral">Experimental</Chip>;
  };
  if (!rows.length) return null;
  return (
    <section className="card rise" style={rise(8)}>
      <table className="matrix" aria-label="architecture matrix">
        <thead><tr><th>Business question</th><th>ML task</th><th>Designed to help with</th><th>Trust level</th></tr></thead>
        <tbody>{rows.map((t, i) => (
          <tr key={t.model_id}>
            <td className="q"><span className="n">{String(i + 1).padStart(2, "0")}</span>{MATRIX[t.model_id].q}</td>
            <td>{rec(t.model_id) ? <span className="pill">{humanTask(rec(t.model_id)!.task_type)}</span> : <span className="muted">—</span>}</td>
            <td>{MATRIX[t.model_id].use}</td>
            <td>{trust(t.model_id)}</td>
          </tr>))}</tbody>
      </table>
    </section>
  );
}

/** The one bold element on the landing page: what moved between the two monitoring periods, as a sentence, two delta pills and a paired bar. */
function HeroInsight({ w, delivery, late }: { w: MonitoringReport["windows"]; delivery: ModelMonitor; late: ModelMonitor }) {
  const { palette } = useTheme();
  const shift = delivery.mean_shift_days!.shift, a = late.alert_rate!;
  const ref = delivery.reference_summary.mean, cur = delivery.current_summary.mean;
  const maxDays = Math.max(ref ?? 0, cur ?? 0, 1);
  const bar = (label: string, color: string, width: number, value: string) => (
    <div className="compare-bar"><span>{label}</span><span className="track"><span className="fill" style={{ width: `${Math.max(1.5, width * 100)}%`, background: color }} /></span><span className="v">{value}</span></div>
  );
  return (
    <section className="hero-insight rise" style={rise(2)} aria-label="highlight">
      <div>
        <span className="hi-kicker">What changed recently</span>
        <p className="hi-text">Comparing orders placed between <b>{w.reference.label}</b> and <b>{w.current.label}</b>: estimated delivery times {shift < 0 ? "fell" : "rose"} by about{" "}
          <Trend dir={shift < 0 ? "down" : "up"}>{Math.abs(shift).toFixed(1)} days</Trend> on average, and the share of orders flagged as higher late-delivery risk {a.current < a.reference ? "dropped" : "rose"} from <b>{fmt.pct(a.reference, 0)}</b> to <b>{fmt.pct(a.current, 0)}</b>.</p>
        <div className="hi-pills">
          <DeltaPill dir={shift < 0 ? "down" : "up"} good={shift < 0} label="avg estimate">{Math.abs(shift).toFixed(1)} days</DeltaPill>
          <span className={`delta ${a.current < a.reference ? "delta-good" : "delta-bad"}`}>{fmt.pct(a.reference, 0)} → {fmt.pct(a.current, 0)} <small>high late-risk share</small></span>
        </div>
        <div className="hi-foot">
          <Link to="/monitoring" className="cta">See what moved <Icon name="arrow" size={14} /></Link>
        </div>
      </div>
      <div className="compare" aria-label="period comparison">
        <div className="compare-row">
          <h4><span>Average delivery estimate</span><span className="pill">days</span></h4>
          {bar(w.reference.label, palette.then, (ref ?? 0) / maxDays, fmt.num(ref, 1))}
          {bar(w.current.label, palette.now, (cur ?? 0) / maxDays, fmt.num(cur, 1))}
        </div>
        <div className="compare-row">
          <h4><span>Flagged as higher late-delivery risk</span><span className="pill">share</span></h4>
          {bar(w.reference.label, palette.then, a.reference, fmt.pct(a.reference, 0))}
          {bar(w.current.label, palette.now, a.current, fmt.pct(a.current, 0))}
        </div>
      </div>
    </section>
  );
}

/** Left bento cell. View 1: real orders per month with the two monitoring periods shaded. View 2: the spread of delivery estimates and flag shares in those two periods. */
function TrendCard({ spark, loading, report, className, i }: { spark: { x: string; y: number | null }[] | null; loading: boolean; report: MonitoringReport | null; className: string; i: number }) {
  const [view, setView] = useState<"volume" | "periods">("volume");
  const { palette, reduced } = useTheme();
  const w = report?.windows;
  const bands = useMemo(() => { const ref = w && winMonths(w.reference), cur = w && winMonths(w.current); return ref && cur ? { ref, cur } : null; }, [w]);
  return (
    <section className={`card ${className}`} style={rise(i)} aria-label="trend preview">
      <header className="card-head">
        <div><h3>{view === "volume" ? "Orders per month" : "Delivery estimates and risk flags in the two periods"}</h3>
          <p className="muted small">{view === "volume" ? "Past orders with item records. Shaded: the periods compared in Model Monitoring; switch to By period for the delivery and risk shift." : "What the tools produced for orders placed in each period. No month-by-month delivery or risk series is recorded."}</p></div>
        <div className="seg" role="tablist" aria-label="trend view">
          <button role="tab" aria-selected={view === "volume"} className={view === "volume" ? "on" : ""} onClick={() => setView("volume")}>Volume</button>
          <button role="tab" aria-selected={view === "periods"} className={view === "periods" ? "on" : ""} onClick={() => setView("periods")} disabled={!report}>By period</button>
        </div>
      </header>
      {view === "volume" ? (
        spark ? (
          <>
            <div className="chart-box" style={{ height: 280 }}>
              <ResponsiveContainer>
                <AreaChart data={spark} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                  <defs><linearGradient id="ov-vol" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={palette.accent} stopOpacity={0.26} /><stop offset="100%" stopColor={palette.cyan} stopOpacity={0} /></linearGradient></defs>
                  <CartesianGrid stroke={palette.grid} vertical={false} />
                  {bands && <ReferenceArea x1={bands.ref.x1} x2={bands.ref.x2} fill={palette.then} fillOpacity={0.22} stroke={palette.then} strokeOpacity={0.5} strokeDasharray="3 3" ifOverflow="extendDomain" />}
                  {bands && <ReferenceArea x1={bands.cur.x1} x2={bands.cur.x2} fill={palette.cyan} fillOpacity={0.16} stroke={palette.cyan} strokeOpacity={0.5} strokeDasharray="3 3" ifOverflow="extendDomain" />}
                  <XAxis dataKey="x" tick={{ fill: palette.text }} tickLine={false} axisLine={{ stroke: palette.grid }} interval="preserveStartEnd" minTickGap={28} />
                  <YAxis tick={{ fill: palette.text }} tickLine={false} axisLine={false} width={48} tickFormatter={(v: number) => (v >= 1000 ? `${(v / 1000).toFixed(0)}k` : String(v))} />
                  <Tooltip cursor={{ stroke: palette.accent, strokeOpacity: 0.35 }} content={({ active, payload }) => active && payload?.length ? <TipBox title={payload[0].payload.x} rows={[[palette.accent, "Orders", payload[0].value == null ? "none listed" : Number(payload[0].value).toLocaleString("en-US")]]} /> : null} />
                  <Area type="monotone" dataKey="y" name="Orders" stroke={palette.accent} strokeWidth={2} fill="url(#ov-vol)" isAnimationActive={!reduced} animationDuration={600} activeDot={{ r: 4, strokeWidth: 2, stroke: palette.surface }} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            {w && bands && <div className="legend"><span><i style={{ ["--c" as any]: palette.accent }} />Orders per month</span><span><i className="band" style={{ ["--c" as any]: palette.then }} />{w.reference.label}</span><span><i className="band" style={{ ["--c" as any]: palette.cyan }} />{w.current.label}</span></div>}
          </>
        ) : loading ? <div className="skeleton" role="status"><span className="sr-only">Loading…</span><i style={{ height: 200 }} /></div>
          : <div className="empty"><Icon name="pulse" size={20} /><p className="small">The monthly view isn't available right now.</p></div>
      ) : report && <PeriodView r={report} />}
    </section>
  );
}

function PeriodView({ r }: { r: MonitoringReport }) {
  const { palette } = useTheme();
  const cat = useCatalog();
  const w = r.windows, d = r.predictions.find(p => p.model_id === "delivery_duration");
  const risks = r.predictions.filter(p => p.alert_rate);
  const max = Math.max(d?.reference_summary.p95 ?? 0, d?.current_summary.p95 ?? 0, 1) * 1.05;
  const pos = (v: number | undefined) => `${((v ?? 0) / max) * 100}%`;
  const box = (label: string, s: Record<string, number>, color: string) => (
    <div className="compare-bar" title={`${label}: middle half of estimates ${fmt.num(s.p25, 1)}–${fmt.num(s.p75, 1)} days, median ${fmt.num(s.p50, 1)}`}>
      <span>{label}</span>
      <span style={{ position: "relative", height: 18 }}>
        <i style={{ position: "absolute", top: 8, height: 2, left: pos(s.p05), width: `calc(${pos(s.p95)} - ${pos(s.p05)})`, background: color, opacity: 0.55 }} />
        <i style={{ position: "absolute", top: 2, height: 14, left: pos(s.p25), width: `calc(${pos(s.p75)} - ${pos(s.p25)})`, background: `color-mix(in srgb, ${color} 35%, transparent)`, border: `1px solid ${color}`, borderRadius: 4 }} />
        <i style={{ position: "absolute", top: 0, height: 18, width: 2, left: pos(s.p50), background: "var(--ink)", borderRadius: 1 }} />
      </span>
      <span className="v">{fmt.num(s.p50, 1)}</span>
    </div>
  );
  return (
    <div className="compare" style={{ gap: 22 }}>
      {d && (
        <div className="compare-row">
          <h4><span>Delivery estimates: median and spread</span><span className="pill">days</span></h4>
          {box(w.reference.label, d.reference_summary, palette.then)}
          {box(w.current.label, d.current_summary, palette.now)}
          <div className="compare-bar" aria-hidden="true"><span /><span className="num" style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}><span>0</span><span>{Math.round(max / 2)}</span><span>{Math.round(max)} days</span></span><span /></div>
          <p className="small muted" style={{ margin: "8px 0 0" }}>Box: the middle half of estimates. Line: 5th to 95th percentile. Tick: median.</p>
        </div>
      )}
      {risks.map(m => (
        <div className="compare-row" key={m.model_id}>
          <h4><span>{cat.toolTitle(m.model_id)}: share of orders flagged</span><span className="pill">share</span></h4>
          {[["reference", w.reference.label, palette.then], ["current", w.current.label, palette.now]].map(([k, label, c]) => (
            <div className="compare-bar" key={k}><span>{label}</span><span className="track"><span className="fill" style={{ width: `${(m.alert_rate as any)[k] * 100}%`, background: c }} /></span><span className="v">{fmt.pct((m.alert_rate as any)[k], 0)}</span></div>))}
        </div>))}
      <p className="hint">Both periods fall inside the data the tools learned from, and the flag levels were set on earlier data, so these shares describe change, not accuracy.</p>
    </div>
  );
}
