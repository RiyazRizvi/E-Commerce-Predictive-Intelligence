import { Link } from "react-router-dom";
import { get } from "../api/client";
import { Facets, Meta, MonitoringReport, Segments } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Metric, fmt } from "../components/ui";
import { MODEL_BLURB, MODEL_TITLE } from "../labels";

const TOOLS: [string, string][] = [["delivery_duration", "/performance?model=delivery_duration"], ["late_delivery", "/performance?model=late_delivery"],
  ["customer_dissatisfaction", "/performance?model=customer_dissatisfaction"], ["seller_segmentation", "/sellers"]];

export default function Overview() {
  const meta = useApi(() => get<Meta>("/api/v1/meta"), []);
  const facets = useApi(() => get<Facets>("/api/v1/orders/examples/facets"), []);
  const seg = useApi(() => get<Segments>("/api/v1/sellers/segments"), []);
  const mon = useApi(() => get<MonitoringReport>("/api/v1/monitoring/report"), []);
  const months = facets.data?.months ?? [];
  const delivery = mon.data?.predictions.find(p => p.model_id === "delivery_duration");
  const late = mon.data?.predictions.find(p => p.model_id === "late_delivery");
  return (
    <>
      <div className="page-head">
        <h1>Welcome</h1>
        <p>Explore how delivery times, late-delivery risk and customer satisfaction can be anticipated for e-commerce orders, and how sellers compare. Pick a past order, see what the tools predict, and check how the data is changing over time.</p>
      </div>
      <div className="kpi-row">
        <Metric label="Orders you can explore" value={fmt.num(meta.data?.scope.development_orders_with_items ?? facets.data?.total, 0)} hint={months.length ? `${months[0]} to ${months[months.length - 1]}` : "historical orders"} />
        <Metric label="Sellers grouped" value={fmt.num(seg.data?.eligible_sellers, 0)} hint="with enough delivered orders" />
        <Metric label="Prediction tools" value={3} hint="delivery time, late risk, unhappy customer" />
        <Metric label="Seller groups" value={seg.data?.clusters.length ?? "—"} hint="by size, speed and service" />
      </div>
      {delivery && late?.alert_rate && delivery.mean_shift_days && (
        <div className="insight" aria-label="highlight"><span>💡</span>
          <div><b>What changed recently:</b> between January–February and April–May 2018, estimated delivery times fell by about <b>{Math.abs(delivery.mean_shift_days.shift).toFixed(1)} days</b> on average,
            and the share of orders flagged as higher late-delivery risk dropped from <b>{fmt.pct(late.alert_rate.reference, 0)}</b> to <b>{fmt.pct(late.alert_rate.current, 0)}</b>. <Link to="/monitoring">See what moved</Link></div></div>
      )}
      <Async state={meta} label="Loading…">{() => (
        <div className="grid g4" style={{ marginBottom: 16 }}>
          <Link className="tile" to="/orders"><h3>Order Intelligence →</h3><p>Pick a past order and see its delivery estimate and risk flags.</p></Link>
          <Link className="tile" to="/sellers"><h3>Seller Intelligence →</h3><p>Compare seller groups and look up individual sellers.</p></Link>
          <Link className="tile" to="/performance"><h3>Model Performance →</h3><p>How well each tool works, and what to keep in mind.</p></Link>
          <Link className="tile" to="/monitoring"><h3>Model Monitoring →</h3><p>Is the data changing over time?</p></Link>
        </div>
      )}</Async>
      <h2>The tools</h2>
      <div className="grid g2">
        {TOOLS.map(([id, to]) => (
          <Card key={id} title={MODEL_TITLE[id]} subtitle={MODEL_BLURB[id]}>
            <Link to={to}>{id === "seller_segmentation" ? "Open Seller Intelligence →" : "See how well it works →"}</Link>
          </Card>
        ))}
      </div>
      <p className="hint">This is a demonstration built on past orders. <Link to="/performance?view=limitations">What to keep in mind</Link></p>
    </>
  );
}
