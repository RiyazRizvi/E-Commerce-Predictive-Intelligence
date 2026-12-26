import { ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get } from "../api/client";
import { Limitation, ModelSummary, Performance as Perf } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Details, KeyValue, fmt } from "../components/ui";
import { BarList, ConfusionMatrix, Hero, TipBox, rise } from "../components/viz";
import { Icon } from "../components/Icon";
import { useTheme } from "../theme";
import { humanize, plain } from "../labels";
import { useCatalog } from "../catalog";

const num = (v: unknown): number | null => (typeof v === "number" && isFinite(v) ? v : null);
const TASK: Record<string, string> = { estimate: "Regression", risk: "Classification", groups: "Clustering" };
/** What a "positive" case means for each classifier, in plain words (used in the confusion matrix). */
const POSITIVE: Record<string, string> = { late_delivery: "late", customer_dissatisfaction: "unhappy" };

export default function Performance() {
  const cat = useCatalog();
  const ORDER = cat.tools.map(t => t.model_id);
  const [params, setParams] = useSearchParams();
  const view = params.get("view") === "limitations" ? "limitations" : "results";
  const sel = ORDER.includes(params.get("model") ?? "") ? params.get("model")! : (ORDER[0] ?? "delivery_duration");
  const go = (patch: Record<string, string>) => setParams({ view, model: sel, ...patch });
  return (
    <div>
      <Hero accent="amber" icon="gauge" title="Model Performance" eyebrow={["Model evaluation", "Recorded results", "Nothing recomputed"]}>How well each tool works, in plain terms, and what to keep in mind when using it.</Hero>
      <div className="seg" role="tablist" aria-label="view">
        <button role="tab" aria-selected={view === "results"} className={view === "results" ? "on" : ""} onClick={() => go({ view: "results" })}>How well it works</button>
        <button role="tab" aria-selected={view === "limitations"} className={view === "limitations" ? "on" : ""} onClick={() => go({ view: "limitations" })}>Model Limitations</button>
      </div>
      {view === "results" ? <Results sel={sel} setSel={m => go({ model: m })} order={ORDER} /> : <Limitations sel={sel} setSel={m => go({ model: m })} order={ORDER} />}
    </div>
  );
}

/** Tool tabs, each carrying its ML task so the page reads as grouped by task. */
function ToolTabs({ sel, setSel, order }: { sel: string; setSel: (m: string) => void; order: string[] }) {
  const cat = useCatalog();
  const kind = (m: string) => cat.tools.find(t => t.model_id === m)?.kind ?? "";
  return (
    <div className="tabs" role="tablist" aria-label="tool">{order.map(m => (
      <button key={m} role="tab" aria-selected={sel === m} className={`tab ${sel === m ? "on" : ""}`} onClick={() => setSel(m)}>{cat.toolTitle(m)}{TASK[kind(m)] && <span className="pill">{TASK[kind(m)]}</span>}</button>))}
    </div>
  );
}

function Results({ sel, setSel, order }: { sel: string; setSel: (m: string) => void; order: string[] }) {
  const cat = useCatalog();
  const models = useApi(() => get<ModelSummary[]>("/api/v1/models"), []);
  const perf = useApi(() => get<Perf>(`/api/v1/models/${sel}/performance`), [sel]);
  const note = cat.meta?.limitations.find(l => l.scope === sel && (l.severity === "critical" || l.severity === "warning"));
  const kind = cat.tools.find(t => t.model_id === sel)?.kind ?? "";
  return (
    <>
      <ToolTabs sel={sel} setSel={setSel} order={order} />
      <div className="task-head" style={{ marginTop: 4 }}>
        {TASK[kind] && <span className="pill">{TASK[kind]}</span>}
        <p className="muted" style={{ margin: 0 }}>{cat.toolDescription(sel)}</p>
      </div>
      <Async state={perf} label="Loading results…">{p => (
        <>
          <Summary p={p} models={Array.isArray(models.data) ? models.data : []} />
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

/** One metric cell: plain label first, the technical abbreviation second, then a reference value if one was recorded. */
function M({ label, code, value, sub, tone }: { label: string; code?: string; value: ReactNode; sub?: ReactNode; tone?: "good" | "bad" }) {
  return <div className={`mcell ${tone ? `is-${tone}` : ""}`}><span className="mcell-label">{label}{code && <code>{code}</code>}</span><span className="mcell-value">{value}</span>{sub && <span className="mcell-sub">{sub}</span>}</div>;
}

/** Themed paired bar chart: this tool vs a simple guess. */
function VsGuess({ data, xKey, domain, unit }: { data: Record<string, any>[]; xKey: string; domain?: [number, number]; unit?: string }) {
  const { palette, reduced } = useTheme();
  return (
    <>
      <div className="chart-box" style={{ height: 230 }}><ResponsiveContainer>
        <BarChart data={data} barGap={2} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid stroke={palette.grid} vertical={false} />
          <XAxis dataKey={xKey} tick={{ fill: palette.text, fontSize: 11 }} tickLine={false} axisLine={{ stroke: palette.grid }} />
          <YAxis domain={domain} tick={{ fill: palette.text }} tickLine={false} axisLine={false} width={40} />
          <Tooltip cursor={{ fill: palette.grid }} content={({ active, payload, label }) => active && payload?.length ? <TipBox title={label} rows={payload.map(r => [String(r.color), r.name, `${fmt.num(r.value, 3)}${unit ?? ""}`])} /> : null} />
          <Bar isAnimationActive={!reduced} animationDuration={600} dataKey="tool" name="This tool" fill={palette.accent} radius={[4, 4, 0, 0]} maxBarSize={44} />
          <Bar isAnimationActive={!reduced} animationDuration={600} dataKey="simple" name="Simple guess" fill={palette.then} radius={[4, 4, 0, 0]} maxBarSize={44} />
        </BarChart></ResponsiveContainer></div>
      <div className="legend"><span><i style={{ ["--c" as any]: palette.accent }} />This tool</span><span><i style={{ ["--c" as any]: palette.then }} />Simple guess</span></div>
    </>
  );
}

/** Plain-language headline, grouped metrics and charts, built only from recorded values. Nothing is recomputed or simulated. */
function Summary({ p, models }: { p: Perf; models: ModelSummary[] }) {
  const { palette, reduced } = useTheme();
  const ev = p.evaluation, cv = ev.cross_validation_development, test = ev.reserved_test_existing;
  const summary = models.find(m => m.model_id === p.model_id);

  if (p.model_id === "delivery_duration" && cv) {
    const data = [{ when: "Past orders (cross-checked)", tool: num(cv.MAE), simple: num(cv.baseline_median_MAE) }, ...(test ? [{ when: "Final test period", tool: num(test.MAE), simple: num(test.baseline_median_MAE) }] : [])];
    const prof = ev.out_of_fold_error_profile;
    const long = prof?.orders_30_plus_days;
    return (
      <>
        <div className="insight rise" style={rise(0)}><Icon name="clock" size={20} /><div>On past orders the estimate was off by <b>{fmt.num(cv.MAE, 1)} days</b> on average, compared with <b>{fmt.num(cv.baseline_median_MAE, 1)} days</b> when simply guessing the typical delivery time.
          {prof && <> About <b>{fmt.num(prof.within_7_days_pct, 0)}%</b> of estimates were within a week of the real delivery time.</>}</div></div>
        <div className="grid g2">
          <Card title="Cross-checked on past orders" subtitle={cv.candidate ? plain(String(cv.candidate)) : "Five-fold cross-validation"} className="rise" style={rise(1)}>
            <div className="metric-grid" style={{ marginBottom: 0 }}>
              <M label="Average error" code="MAE" value={<>{fmt.num(cv.MAE, 2)}<small className="muted"> d</small></>} sub={num(cv.baseline_median_MAE) !== null && <>Simple guess <span className="num">{fmt.num(cv.baseline_median_MAE, 2)}</span></>} tone="good" />
              <M label="Typical large error" code="RMSE" value={fmt.num(cv.RMSE, 2)} sub="days, weights big misses" />
              <M label="Share explained" code="R²" value={fmt.num(cv.R2, 3)} sub="1.0 would be perfect" />
              {num(cv.mean_bias_days) !== null && <M label="Average lean" code="bias" value={fmt.num(cv.mean_bias_days, 2)} sub={cv.mean_bias_days < 0 ? "days, estimates run short" : "days, estimates run long"} />}
            </div>
          </Card>
          {test && (
            <Card title="Final test period" subtitle={num(test.records) !== null ? <>Held-out later orders, <span className="num">{fmt.num(test.records, 0)}</span> records</> : "Held-out later orders"} className="rise" style={rise(2)}>
              <div className="metric-grid" style={{ marginBottom: 0 }}>
                <M label="Average error" code="MAE" value={<>{fmt.num(test.MAE, 2)}<small className="muted"> d</small></>} sub={num(test.baseline_median_MAE) !== null && <>Simple guess <span className="num">{fmt.num(test.baseline_median_MAE, 2)}</span></>} tone="good" />
                <M label="Typical large error" code="RMSE" value={fmt.num(test.RMSE, 2)} sub={num(test.baseline_median_RMSE) !== null && <>Simple guess <span className="num">{fmt.num(test.baseline_median_RMSE, 2)}</span></>} />
                {num(test.MSE) !== null && <M label="Squared error" code="MSE" value={fmt.num(test.MSE, 2)} sub="days²" />}
                <M label="Share explained" code="R²" value={fmt.num(test.R2, 3)} sub={num(test.baseline_median_R2) !== null && <>Simple guess <span className="num">{fmt.num(test.baseline_median_R2, 3)}</span></>} />
              </div>
            </Card>)}
        </div>
        <div className="grid g2">
          <Card title="Average error compared with a simple guess" subtitle="Days; lower is better" className="rise" style={rise(3)}>
            <VsGuess data={data} xKey="when" unit=" d" />
          </Card>
          {prof && (
            <Card title="Where the errors fall" subtitle="Recorded error profile on past orders" className="rise" style={rise(4)}>
              <BarList ariaLabel="error profile" max={100} items={[
                { key: "w3", label: "Within 3 days", value: prof.within_3_days_pct ?? 0, color: palette.accent, right: <span className="num">{fmt.num(prof.within_3_days_pct, 1)}%</span> },
                { key: "w7", label: "Within 7 days", value: prof.within_7_days_pct ?? 0, color: palette.accent, right: <span className="num">{fmt.num(prof.within_7_days_pct, 1)}%</span> },
                ...(num(prof.under_prediction_by_more_than_7_days_pct) !== null ? [{ key: "u7", label: "Estimated over a week too short", value: prof.under_prediction_by_more_than_7_days_pct, color: palette.warn, right: <span className="num">{fmt.num(prof.under_prediction_by_more_than_7_days_pct, 1)}%</span> }] : []),
              ]} />
              {long && <div className="side-note" style={{ marginTop: 14 }}><h4><Icon name="alert" size={14} />Long deliveries are underestimated</h4>
                Orders that took 30 days or more averaged <span className="num">{fmt.num(long.avg_actual, 1)}</span> days but were estimated at <span className="num">{fmt.num(long.avg_predicted, 1)}</span>, an average miss of <span className="num">{fmt.num(long.MAE, 1)}</span> days.</div>}
              <p className="small muted" style={{ margin: "10px 0 0" }}>Per-order errors weren't stored with the model, so this recorded profile stands in for a residual plot.</p>
            </Card>)}
        </div>
      </>
    );
  }

  if (test?.baseline && num(test.ROC_AUC) !== null) {
    const data = [{ what: "Separating risky from safe orders", tool: num(test.ROC_AUC), simple: num(test.baseline.ROC_AUC) }, { what: "Precision of flagged orders", tool: num(test.AP), simple: num(test.baseline.AP) }];
    const worse = data.some(d => d.tool !== null && d.simple !== null && d.tool < d.simple);
    const oof = ev.out_of_fold_validation_at_threshold;
    const hasCM = ["TP", "FP", "FN", "TN"].every(k => num(test[k]) !== null);
    const thr = summary?.threshold ?? null;
    const col = (src: Record<string, any>, k: string[]) => num(k.map(x => src[x]).find(v => v !== undefined));
    const block = (title: string, sub: ReactNode, src: Record<string, any>, withBase: boolean, i: number) => {
      const auc = col(src, ["ROC_AUC"]), ap = col(src, ["AP"]);
      return (
        <Card title={title} subtitle={sub} className="rise" style={rise(i)}>
          <div className="metric-grid" style={{ marginBottom: 0 }}>
            <M label="Precision" value={fmt.num(col(src, ["Precision", "precision"]), 3)} sub="of flagged, share really affected" />
            <M label="Recall" value={fmt.num(col(src, ["Recall", "recall"]), 3)} sub="of affected, share caught" />
            <M label="Balance" code="F1" value={fmt.num(col(src, ["F1"]), 3)} sub="precision and recall together" />
            <M label="Ranking quality" code="ROC-AUC" value={fmt.num(auc, 3)} tone={withBase && auc !== null && num(test.baseline.ROC_AUC) !== null && auc < test.baseline.ROC_AUC ? "bad" : undefined}
              sub={withBase && num(test.baseline.ROC_AUC) !== null ? <>No-skill <span className="num">{fmt.num(test.baseline.ROC_AUC, 2)}</span></> : "0.5 = coin toss"} />
            <M label="Precision across levels" code="PR-AUC" value={fmt.num(ap, 3)} tone={withBase && ap !== null && num(test.baseline.AP) !== null && ap < test.baseline.AP ? "bad" : undefined}
              sub={withBase && num(test.baseline.AP) !== null ? <>No-skill <span className="num">{fmt.num(test.baseline.AP, 3)}</span></> : undefined} />
            <M label="Orders flagged" value={fmt.pct(col(src, ["Alert_Rate", "alert_rate"]), 1)} sub="share of all orders" />
          </div>
        </Card>
      );
    };
    return (
      <>
        <div className={`insight rise ${worse ? "is-alert" : ""}`} style={rise(0)}><Icon name="gauge" size={20} /><div>
          {worse ? <>On the final test period this tool did <b>worse than a simple guess</b>.</> : <>On the final test period this tool did <b>better than a simple guess</b>, but only modestly.</>}
          {" "}It flagged about <b>{fmt.pct(test.Alert_Rate ?? test.alert_rate, 0)}</b> of orders, of which about <b>{fmt.pct(test.Precision, 0)}</b> were really affected, and it caught about <b>{fmt.pct(test.Recall, 0)}</b> of all affected orders.</div></div>
        <div className="grid g2">
          {oof && block("Validation on past orders", "Out-of-fold, at the chosen flag level", oof, false, 1)}
          {block("Final test period", num(test.records) !== null ? <>Held-out later orders, <span className="num">{fmt.num(test.records, 0)}</span> records{num(test.positive_rate) !== null && <>, <span className="num">{fmt.pct(test.positive_rate, 1)}</span> really affected</>}</> : "Held-out later orders", test, true, 2)}
        </div>
        <div className="grid g2">
          {hasCM && (
            <Card title="What the flags got right and wrong" subtitle="Final test period. Hover or focus a cell to read it." className="rise" style={rise(3)}>
              <ConfusionMatrix c={{ TP: test.TP, FP: test.FP, FN: test.FN, TN: test.TN }} positive={POSITIVE[p.model_id] ?? "affected"} />
            </Card>)}
          <Card title="Compared with a simple guess" subtitle="Higher is better. The simple guess is what you would get by ignoring the order details." className="rise" style={rise(4)}>
            <VsGuess data={data} xKey="what" domain={[0, 1]} />
          </Card>
        </div>
        <div className="grid g2" style={{ marginBottom: 12 }}>
          <div className="side-note"><h4><Icon name="info" size={14} />Flag level</h4>
            {thr !== null ? <>Orders are flagged when the score reaches <span className="num">{thr}</span>. Every figure above is measured at that one level; the tool records no other levels to compare.</> : "Every figure above is measured at the single flag level the tool was set up with."}</div>
          <div className="side-note"><h4><Icon name="info" size={14} />Scores are rankings, not chances</h4>
            The scores were not calibrated, so a score of 0.3 does not mean a 30% chance. No calibration curve was recorded{num(test.Brier) !== null && <>; the recorded Brier score is <span className="num">{fmt.num(test.Brier, 3)}</span></>}.</div>
        </div>
      </>
    );
  }

  const sweep = ev.k_sweep_silhouette_reduced as Record<string, number> | undefined;
  if (sweep) {
    return (
      <>
        <div className="insight rise" style={rise(0)}><Icon name="users" size={20} /><div>Sellers are sorted into <b>three groups</b>. The groups overlap noticeably, so use them as a rough guide to compare sellers, not as strict categories.</div></div>
        <Card title="How clearly separated are the groups?" subtitle="Higher means clearer groups; below about 0.2 means they overlap a lot" className="rise" style={rise(1)}>
          <div className="chart-box" style={{ height: 230 }}><ResponsiveContainer><BarChart data={Object.entries(sweep).map(([k, v]) => ({ groups: k.replace("k=", "") + " groups", score: v }))} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke={palette.grid} vertical={false} /><XAxis dataKey="groups" tick={{ fill: palette.text }} tickLine={false} axisLine={{ stroke: palette.grid }} /><YAxis domain={[0, 0.3]} tick={{ fill: palette.text }} tickLine={false} axisLine={false} width={40} />
            <Tooltip cursor={{ fill: palette.grid }} content={({ active, payload, label }) => active && payload?.length ? <TipBox title={label} rows={[[palette.accent, "Separation", fmt.num(payload[0].value, 3)]]} /> : null} />
            <Bar isAnimationActive={!reduced} animationDuration={600} dataKey="score" name="Separation" fill={palette.accent} radius={[4, 4, 0, 0]} maxBarSize={48} /></BarChart></ResponsiveContainer></div>
        </Card>
      </>
    );
  }
  return <p className="muted">No summary available for this tool.</p>;
}

function Limitations({ sel, setSel, order }: { sel: string; setSel: (m: string) => void; order: string[] }) {
  const cat = useCatalog();
  const scopeTitle = (scope: string) => (scope === "general" ? "About this demo" : scope === "monitoring" ? "Model Monitoring" : cat.toolTitle(scope));
  const perf = useApi(() => get<Perf>(`/api/v1/models/${sel}/performance`), [sel]);
  return (
    <Async state={{ data: cat.meta, error: null, loading: cat.loading, reload: () => {} }} label="Loading…">{m => {
      const by = (scope: string): Limitation[] => m.limitations.filter(l => l.scope === scope);
      const block = (scope: string, i: number) => by(scope).length > 0 && (
        <Card key={scope} title={scopeTitle(scope)} className="rise" style={rise(i)}>
          {by(scope).map(l => <div key={l.id} className={`lim sev-${l.severity}`}><h4><Icon name={l.severity === "info" ? "info" : "alert"} size={15} />{l.title}</h4><p>{l.text}</p></div>)}
        </Card>
      );
      return (
        <>
          <p className="muted">Everything worth knowing before relying on any number you see elsewhere in the application.</p>
          {block("general", 0)}
          <h2>Tool by tool</h2>
          <div className="grid g2">{[...order, "monitoring"].map((s, i) => block(s, i + 1))}</div>
          <Details summary="Technical notes recorded with each model">
            <ToolTabs sel={sel} setSel={setSel} order={order} />
            <Async state={perf}>{p => <ul>{p.limitations.map((l, i) => <li key={i}>{plain(l)}</li>)}</ul>}</Async>
          </Details>
        </>
      );
    }}</Async>
  );
}
