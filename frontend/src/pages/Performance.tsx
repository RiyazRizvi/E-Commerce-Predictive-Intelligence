import { Link, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get } from "../api/client";
import { Limitation, ModelSummary, Performance as Perf } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Details, KeyValue, Metric, fmt } from "../components/ui";
import { Hero } from "../components/viz";
import { Icon } from "../components/Icon";
import { useTheme } from "../theme";
import { humanize, plain } from "../labels";
import { useCatalog } from "../catalog";

const num = (v: unknown): number | null => (typeof v === "number" && isFinite(v) ? v : null);

export default function Performance() {
  const cat = useCatalog();
  const ORDER = cat.tools.map(t => t.model_id);
  const [params, setParams] = useSearchParams();
  const view = params.get("view") === "limitations" ? "limitations" : "results";
  const sel = ORDER.includes(params.get("model") ?? "") ? params.get("model")! : (ORDER[0] ?? "delivery_duration");
  const go = (patch: Record<string, string>) => setParams({ view, model: sel, ...patch });
  return (
    <div>
      <Hero accent="amber" icon="gauge" title="Model Performance">How well each tool works, in plain terms, and what to keep in mind when using it.</Hero>
      <div className="seg" role="tablist" aria-label="view">
        <button role="tab" aria-selected={view === "results"} className={view === "results" ? "on" : ""} onClick={() => go({ view: "results" })}>How well it works</button>
        <button role="tab" aria-selected={view === "limitations"} className={view === "limitations" ? "on" : ""} onClick={() => go({ view: "limitations" })}>Model Limitations</button>
      </div>
      {view === "results" ? <Results sel={sel} setSel={m => go({ model: m })} order={ORDER} /> : <Limitations sel={sel} setSel={m => go({ model: m })} order={ORDER} />}
    </div>
  );
}

function ToolTabs({ sel, setSel, order }: { sel: string; setSel: (m: string) => void; order: string[] }) {
  const cat = useCatalog();
  return <div className="tabs" role="tablist" aria-label="tool">{order.map(m => <button key={m} role="tab" aria-selected={sel === m} className={`tab ${sel === m ? "on" : ""}`} onClick={() => setSel(m)}>{cat.toolTitle(m)}</button>)}</div>;
}

function Results({ sel, setSel, order }: { sel: string; setSel: (m: string) => void; order: string[] }) {
  const cat = useCatalog();
  const models = useApi(() => get<ModelSummary[]>("/api/v1/models"), []);
  const perf = useApi(() => get<Perf>(`/api/v1/models/${sel}/performance`), [sel]);
  const note = cat.meta?.limitations.find(l => l.scope === sel && (l.severity === "critical" || l.severity === "warning"));
  return (
    <>
      <ToolTabs sel={sel} setSel={setSel} order={order} />
      <p className="muted">{cat.toolDescription(sel)}</p>
      <Async state={perf} label="Loading results…">{p => (
        <>
          <Summary p={p} models={models.data ?? []} />
          {note && <p className="hint" role="note"><strong>Keep in mind:</strong> {note.text} <Link to={`/performance?view=limitations&model=${sel}`}>All limitations</Link></p>}
          <Details summary="Show technical details">
            <div className="grid g2">{Object.entries(p.evaluation).filter(([, v]) => v && typeof v === "object").map(([k, v]) => (
              <div key={k}><h4>{humanize(k)}</h4><KeyValue data={v as Record<string, any>} /></div>))}</div>
          </Details>
        </>
      )}</Async>
    </>
  );
}

/** Plain-language headline and one chart, built only from recorded values. */
function Summary({ p, models }: { p: Perf; models: ModelSummary[] }) {
  const { palette, reduced } = useTheme();
  const CUR_COLOR = palette.series[0], REF_COLOR = palette.then, anim = !reduced;
  const ev = p.evaluation, cv = ev.cross_validation_development, test = ev.reserved_test_existing;
  if (p.model_id === "delivery_duration" && cv) {
    const data = [{ when: "Past orders (cross-checked)", tool: num(cv.MAE), simple: num(cv.baseline_median_MAE) }, ...(test ? [{ when: "Final test period", tool: num(test.MAE), simple: num(test.baseline_median_MAE) }] : [])];
    return (
      <>
        <div className="insight"><Icon name="clock" size={22} /><div>On past orders the estimate was off by <b>{fmt.num(cv.MAE, 1)} days</b> on average, compared with <b>{fmt.num(cv.baseline_median_MAE, 1)} days</b> when simply guessing the typical delivery time.
          {ev.out_of_fold_error_profile && <> About <b>{fmt.num(ev.out_of_fold_error_profile.within_7_days_pct, 0)}%</b> of estimates were within a week of the real delivery time.</>}</div></div>
        <div className="grid g3" style={{ marginBottom: 12 }}>
          <Metric label="Average error" value={`${fmt.num(cv.MAE, 1)} days`} hint="smaller is better" /><Metric label="Within 3 days" value={`${fmt.num(ev.out_of_fold_error_profile?.within_3_days_pct, 0)}%`} /><Metric label="Within 7 days" value={`${fmt.num(ev.out_of_fold_error_profile?.within_7_days_pct, 0)}%`} />
        </div>
        <Card title="Average error compared with a simple guess" subtitle="Days; lower is better">
          <div className="chart-box" style={{ height: 240 }}><ResponsiveContainer><BarChart data={data}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="when" /><YAxis /><Tooltip /><Legend />
            <Bar isAnimationActive={anim} dataKey="tool" name="This tool" fill={CUR_COLOR} /><Bar isAnimationActive={anim} dataKey="simple" name="Simple guess" fill={REF_COLOR} /></BarChart></ResponsiveContainer></div>
        </Card>
      </>
    );
  }
  if (test?.baseline && num(test.ROC_AUC) !== null) {
    const data = [{ what: "Separating risky from safe orders", tool: num(test.ROC_AUC), simple: num(test.baseline.ROC_AUC) }, { what: "Precision of flagged orders", tool: num(test.AP), simple: num(test.baseline.AP) }];
    const worse = data.some(d => d.tool !== null && d.simple !== null && d.tool < d.simple);
    return (
      <>
        <div className="insight"><Icon name="gauge" size={22} /><div>
          {worse ? <>On the final test period this tool did <b>worse than a simple guess</b>.</> : <>On the final test period this tool did <b>better than a simple guess</b>, but only modestly.</>}
          {" "}It flagged about <b>{fmt.pct(test.Alert_Rate ?? test.alert_rate, 0)}</b> of orders, of which about <b>{fmt.pct(test.Precision, 0)}</b> were really affected, and it caught about <b>{fmt.pct(test.Recall, 0)}</b> of all affected orders.</div></div>
        <Card title="Compared with a simple guess" subtitle="Higher is better. The simple guess is what you would get by ignoring the order details.">
          <div className="chart-box" style={{ height: 240 }}><ResponsiveContainer><BarChart data={data}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="what" /><YAxis domain={[0, 1]} /><Tooltip /><Legend />
            <Bar isAnimationActive={anim} dataKey="tool" name="This tool" fill={CUR_COLOR} /><Bar isAnimationActive={anim} dataKey="simple" name="Simple guess" fill={REF_COLOR} /></BarChart></ResponsiveContainer></div>
        </Card>
      </>
    );
  }
  const sweep = ev.k_sweep_silhouette_reduced as Record<string, number> | undefined;
  if (sweep) {
    return (
      <>
        <div className="insight"><Icon name="users" size={22} /><div>Sellers are sorted into <b>three groups</b>. The groups overlap noticeably, so use them as a rough guide to compare sellers, not as strict categories.</div></div>
        <Card title="How clearly separated are the groups?" subtitle="Higher means clearer groups; below about 0.2 means they overlap a lot">
          <div className="chart-box" style={{ height: 220 }}><ResponsiveContainer><BarChart data={Object.entries(sweep).map(([k, v]) => ({ groups: k.replace("k=", "") + " groups", score: v }))}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="groups" /><YAxis domain={[0, 0.3]} /><Tooltip />
            <Bar isAnimationActive={anim} dataKey="score" name="Separation" fill={CUR_COLOR} /></BarChart></ResponsiveContainer></div>
        </Card>
      </>
    );
  }
  return <p className="muted">No summary available for this tool. {models.length ? "" : ""}</p>;
}

function Limitations({ sel, setSel, order }: { sel: string; setSel: (m: string) => void; order: string[] }) {
  const cat = useCatalog();
  const scopeTitle = (scope: string) => (scope === "general" ? "About this demo" : scope === "monitoring" ? "Model Monitoring" : cat.toolTitle(scope));
  const perf = useApi(() => get<Perf>(`/api/v1/models/${sel}/performance`), [sel]);
  return (
    <Async state={{ data: cat.meta, error: null, loading: cat.loading, reload: () => {} }} label="Loading…">{m => {
      const by = (scope: string): Limitation[] => m.limitations.filter(l => l.scope === scope);
      const block = (scope: string) => by(scope).length > 0 && (
        <Card key={scope} title={scopeTitle(scope)}>
          {by(scope).map(l => <div key={l.id} className={`lim sev-${l.severity}`}><h4><Icon name={l.severity === "info" ? "info" : "alert"} size={17} />{l.title}</h4><p>{l.text}</p></div>)}
        </Card>
      );
      return (
        <>
          <p className="muted">These models are experiments on historical data. This page gathers everything worth knowing before relying on any number you see elsewhere in the application.</p>
          {block("general")}
          <h2>Tool by tool</h2>
          <div className="grid g2">{[...order, "monitoring"].map(block)}</div>
          <Details summary="Technical notes recorded with each model">
            <ToolTabs sel={sel} setSel={setSel} order={order} />
            <Async state={perf}>{p => <ul>{p.limitations.map((l, i) => <li key={i}>{plain(l)}</li>)}</ul>}</Async>
          </Details>
        </>
      );
    }}</Async>
  );
}
