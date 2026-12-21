import { Link } from "react-router-dom";
import { get } from "../api/client";
import { Facets, MonitoringReport, Segments } from "../api/types";
import { useApi } from "../hooks/useApi";
import { ErrorBox, Metric, fmt } from "../components/ui";
import { Icon, IconName } from "../components/Icon";
import { CountUp, Hero, Trend } from "../components/viz";
import { useCatalog } from "../catalog";

const TILES: [string, string, string, IconName][] = [
  ["/orders", "Order Intelligence", "Pick a past order and see its delivery estimate and risk flags.", "box"],
  ["/sellers", "Seller Intelligence", "Compare seller groups and look up individual sellers.", "store"],
  ["/performance", "Model Performance", "How well each tool works, and what to keep in mind.", "gauge"],
  ["/monitoring", "Model Monitoring", "Is the data changing over time?", "pulse"],
];

export default function Overview() {
  const cat = useCatalog();
  const facets = useApi(() => get<Facets>("/api/v1/orders/examples/facets"), []);
  const seg = useApi(() => get<Segments>("/api/v1/sellers/segments"), []);
  const mon = useApi(() => get<MonitoringReport>("/api/v1/monitoring/report"), []);
  const months = facets.data?.months ?? [];
  const delivery = mon.data?.predictions.find(p => p.model_id === "delivery_duration");
  const late = mon.data?.predictions.find(p => p.model_id === "late_delivery");
  const w = mon.data?.windows;
  const predictionTools = cat.tools.filter(t => t.kind !== "groups");
  const groupTool = cat.tools.find(t => t.kind === "groups");
  return (
    <div>
      <Hero accent="indigo" icon="home" title="Overview">See how long past orders were estimated to take and which looked at risk, compare seller groups, and check how the data changes over time.</Hero>
      {(facets.error || seg.error) && <ErrorBox error={(facets.error ?? seg.error)!} onRetry={() => { facets.reload(); seg.reload(); mon.reload(); }} />}
      <div className="kpi-row">
        <Metric label="Orders you can explore" value={<CountUp value={facets.data?.total} />} hint={months.length ? `${months[0]} to ${months[months.length - 1]}` : "historical orders"} />
        <Metric label="Sellers grouped" value={<CountUp value={seg.data?.eligible_sellers} />} hint={seg.data ? `${seg.data.model.min_delivered_orders} or more delivered orders` : undefined} />
        <Metric label="Prediction tools" value={predictionTools.length || "—"} hint={predictionTools.map(t => t.title.toLowerCase()).join(", ")} />
        <Metric label={groupTool?.title ?? "Seller groups"} value={seg.data?.clusters.length ?? "—"} hint="by size, speed and service" />
      </div>
      {w && delivery?.mean_shift_days && late?.alert_rate && (
        <div className="insight" aria-label="highlight"><Icon name="info" size={22} />
          <div><b>What changed recently:</b> between {w.reference.label} and {w.current.label}, estimated delivery times {delivery.mean_shift_days.shift < 0 ? "fell" : "rose"} by about{" "}
            <Trend dir={delivery.mean_shift_days.shift < 0 ? "down" : "up"}>{Math.abs(delivery.mean_shift_days.shift).toFixed(1)} days</Trend> on average,
            and the share of orders flagged as higher late-delivery risk {late.alert_rate.current < late.alert_rate.reference ? "dropped" : "rose"} from <b>{fmt.pct(late.alert_rate.reference, 0)}</b> to <b>{fmt.pct(late.alert_rate.current, 0)}</b>. <Link to="/monitoring">See what moved</Link></div></div>
      )}
      <div className="grid g4" style={{ marginBottom: 8 }}>
        {TILES.map(([to, title, text, icon]) => (
          <Link key={to} to={to} className="tile"><span className="tile-ic"><Icon name={icon} size={20} /></span><h3>{title}</h3><p>{text}</p></Link>))}
      </div>
      <h2>The tools</h2>
      <section className="card">
        {cat.tools.map(t => (
          <div key={t.model_id} className="tool"><span className="tool-ic"><Icon name={t.icon as IconName} size={20} /></span>
            <div><h3>{t.title}</h3><p>{t.description}</p><Link to={t.kind === "groups" ? "/sellers" : `/performance?model=${t.model_id}`}>{t.kind === "groups" ? "Open Seller Intelligence" : "See how well it works"}</Link></div></div>))}
        {cat.loading && <p className="muted">Loading…</p>}
      </section>
      <p className="hint">This is a demonstration built on past orders. <Link to="/performance?view=limitations">What to keep in mind</Link></p>
    </div>
  );
}
