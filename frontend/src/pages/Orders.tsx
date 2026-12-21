import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ApiError, get, post, qs } from "../api/client";
import { ClassPrediction, ExampleDetail, ExamplePage, Facets, OrderResult, Performance, RawOrder } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, ErrorBox, Hint, Loading, Pager, fmt } from "../components/ui";
import { useCatalog } from "../catalog";
import { Icon } from "../components/Icon";
import { Hero, Journey, RiskMeter } from "../components/viz";

const PAGE = 12;
const YES_NO = new Set(["weight_incomplete", "same_state", "distance_missing", "hist_seller_delivery_missing", "hist_seller_review_missing", "sys_missing", "state_missing"]);
const value = (k: string, v: number | string | null) => (v === null ? "not available" : YES_NO.has(k) ? (v ? "Yes" : "No") : typeof v === "number" ? fmt.num(v, 2) : String(v));

export default function Orders() {
  const [params, setParams] = useSearchParams();
  const selected = params.get("example");
  const [filters, setFilters] = useState({ state: "", month: "", category: "", multi: false, cold: false, dist: false });
  const [offset, setOffset] = useState(0);
  const facets = useApi(() => get<Facets>("/api/v1/orders/examples/facets"), []);
  const list = useApi(() => get<ExamplePage>("/api/v1/orders/examples" + qs({
    limit: PAGE, offset, state: filters.state, month: filters.month, category: filters.category,
    multi_seller: filters.multi || undefined, cold_start_seller: filters.cold || undefined, distance_missing: filters.dist || undefined })), [offset, filters]);
  const setF = (patch: Partial<typeof filters>) => { setOffset(0); setFilters(f => ({ ...f, ...patch })); };
  const pick = (id: string) => setParams({ example: id });
  return (
    <div>
      <Hero accent="teal" icon="box" title="Order Intelligence">Choose a past order to see how long it was estimated to take, and whether it looks at risk of arriving late or leaving the customer unhappy.</Hero>
      <div className="split">
        <Card title="Past orders" subtitle="Newest first">
          <div className="filters">
            <label className="field">State
              <select value={filters.state} onChange={e => setF({ state: e.target.value })} aria-label="state filter"><option value="">All</option>{facets.data?.states.map(s => <option key={s}>{s}</option>)}</select></label>
            <label className="field">Month
              <select value={filters.month} onChange={e => setF({ month: e.target.value })} aria-label="month filter"><option value="">All</option>{facets.data?.months.map(s => <option key={s}>{s}</option>)}</select></label>
            <label className="field">Product category
              <select value={filters.category} onChange={e => setF({ category: e.target.value })} aria-label="category filter"><option value="">All</option>{facets.data?.categories.map(s => <option key={s} value={s}>{s.replace(/_/g, " ")}</option>)}</select></label>
          </div>
          <Details summary="More filters">
            <div className="filters">
              <label className="check"><input type="checkbox" checked={filters.multi} onChange={e => setF({ multi: e.target.checked })} />Several sellers</label>
              <label className="check"><input type="checkbox" checked={filters.cold} onChange={e => setF({ cold: e.target.checked })} />New seller (little history)</label>
              <label className="check"><input type="checkbox" checked={filters.dist} onChange={e => setF({ dist: e.target.checked })} />Distance unknown</label>
            </div>
          </Details>
          <Async state={list} label="Loading orders…">{p => (
            <>
              <div className="table-wrap"><table aria-label="past orders">
                <thead><tr><th>Order</th><th>Date</th><th>State</th><th className="hide-sm">Category</th><th className="right">Value</th></tr></thead>
                <tbody>{p.items.map(r => (
                  <tr key={r.order_id} className={`clickable ${selected === r.order_id ? "selected" : ""}`} onClick={() => pick(r.order_id)} tabIndex={0} onKeyDown={e => e.key === "Enter" && pick(r.order_id)}>
                    <td className="mono">{r.order_id.slice(0, 8)}</td><td className="nowrap">{fmt.day(r.purchase_ts)}</td><td>{r.customer_state}</td><td className="cell-clip hide-sm" title={(r.category_primary ?? "").replace(/_/g, " ")}>{(r.category_primary ?? "").replace(/_/g, " ")}</td>
                    <td className="right nowrap">{fmt.money(r.price_total)}{r.n_items > 1 ? ` · ${r.n_items} items` : ""}</td></tr>))}</tbody>
              </table></div>
              {p.items.length === 0 && <p className="muted">No orders match these filters.</p>}
              <Pager total={p.total} limit={p.limit} offset={p.offset} onChange={setOffset} />
              <BatchScorer ids={p.items.map(i => i.order_id)} />
            </>
          )}</Async>
        </Card>
        <div>{selected ? <OrderWorkbench key={selected} id={selected} /> : <Card title="Pick an order"><p className="muted">Select an order on the left to see its estimates.</p></Card>}</div>
      </div>
    </div>
  );
}

function OrderWorkbench({ id }: { id: string }) {
  const detail = useApi(() => get<ExampleDetail>(`/api/v1/orders/examples/${id}`), [id]);
  const perf = useApi(() => get<Performance>("/api/v1/models/delivery_duration/performance"), []);
  const [order, setOrder] = useState<RawOrder | null>(null);
  const [result, setResult] = useState<OrderResult | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const run = async (o: RawOrder) => {
    setBusy(true); setError(null);
    try { setResult(await post<OrderResult>("/api/v1/orders/predict", o)); } catch (e) { setError(e as ApiError); setResult(null); } finally { setBusy(false); }
  };
  useEffect(() => { if (detail.data) { setOrder(detail.data.raw_order); setResult(null); run(detail.data.raw_order); } }, [detail.data]);
  const typicalError = perf.data?.evaluation?.cross_validation_development?.MAE as number | undefined;
  const setItem = (i: number, patch: Record<string, string | number>) => setOrder(o => o && ({ ...o, items: o.items.map((it, k) => (k === i ? { ...it, ...patch } : it)) }));

  return (
    <>
      <Async state={detail} label="Loading order…">{d => order && (
        <Card title={`Order ${order.order_id.slice(0, 8)}`} subtitle={`Placed ${fmt.date(order.order_purchase_timestamp)} · customer in ${order.customer_state} · ${order.items.length} item${order.items.length > 1 ? "s" : ""} · ${fmt.money(order.items.reduce((a, b) => a + b.price, 0))} + ${fmt.money(order.items.reduce((a, b) => a + b.freight_value, 0))} shipping`}>
          {result && <Journey placed={order.order_purchase_timestamp} days={result.predictions.delivery_duration.predicted_days} />}
          <p className="small muted" style={{ margin: "10px 0 0" }}>What actually happened: delivered in {fmt.num(d.recorded_outcome.delivery_days, 1)} days · {d.recorded_outcome.late === null ? "lateness unknown" : d.recorded_outcome.late ? "arrived late" : "arrived on time"} · {d.recorded_outcome.poor_review === null ? "no review" : d.recorded_outcome.poor_review ? "poor review" : "good review"}</p>
          <Details summary="Edit order details and re-run">
            <div className="grid g2">
              <label className="field">Placed at<input value={order.order_purchase_timestamp} onChange={e => setOrder({ ...order, order_purchase_timestamp: e.target.value })} aria-label="purchase time" /></label>
              <label className="field">Customer state<input value={order.customer_state} maxLength={2} onChange={e => setOrder({ ...order, customer_state: e.target.value.toUpperCase() })} aria-label="customer state" /></label>
              <label className="field">Customer postcode prefix (5 digits)<input value={order.customer_zip_code_prefix} onChange={e => setOrder({ ...order, customer_zip_code_prefix: e.target.value })} aria-label="zip prefix" /></label>
            </div>
            <div className="table-wrap items" style={{ marginTop: 10 }}><table aria-label="order items">
              <thead><tr><th>#</th><th>Product</th><th>Seller</th><th className="right">Price</th><th className="right">Shipping</th><th /></tr></thead>
              <tbody>{order.items.map((it, i) => (
                <tr key={i}><td>{it.order_item_id ?? i + 1}</td>
                  <td><input value={it.product_id} onChange={e => setItem(i, { product_id: e.target.value })} aria-label={`product ${i + 1}`} /></td>
                  <td><input value={it.seller_id} onChange={e => setItem(i, { seller_id: e.target.value })} aria-label={`seller ${i + 1}`} /></td>
                  <td className="num"><input type="number" step="0.01" min="0.01" value={it.price} onChange={e => setItem(i, { price: Number(e.target.value) })} aria-label={`price ${i + 1}`} /></td>
                  <td className="num"><input type="number" step="0.01" min="0" value={it.freight_value} onChange={e => setItem(i, { freight_value: Number(e.target.value) })} aria-label={`freight ${i + 1}`} /></td>
                  <td><button className="btn" disabled={order.items.length < 2} onClick={() => setOrder({ ...order, items: order.items.filter((_, k) => k !== i) })} aria-label={`remove item ${i + 1}`}>✕</button></td></tr>))}</tbody>
            </table></div>
            <div className="card-actions" style={{ marginTop: 10 }}>
              <button className="btn btn-primary" onClick={() => run(order)} disabled={busy}>{busy ? "Working…" : "Re-run estimates"}</button>
              <button className="btn" onClick={() => { setOrder(d.raw_order); run(d.raw_order); }}>Reset to the original order</button>
            </div>
          </Details>
        </Card>
      )}</Async>
      {busy && !result && <Loading label="Working out the estimates…" />}
      {error && <ErrorBox error={error} />}
      {result && <Results r={result} typicalError={typicalError} />}
    </>
  );
}

function RiskCard({ title, icon, p, hint, model }: { title: string; icon: "truck" | "smile"; p: ClassPrediction; hint?: string; model: string }) {
  return (
    <div className={`pred ${p.alert ? "lvl-high" : "lvl-low"}`} data-testid={`pred-${p.model_id}`}>
      <h4><Icon name={icon} size={18} />{title}</h4>
      <div className={`answer ${p.alert ? "lvl-high-t" : "lvl-low-t"}`}>{p.alert ? "Higher risk" : "Typical risk"}</div>
      <RiskMeter score={p.probability} threshold={p.threshold} />
      <div className="small muted">{p.alert ? "Above the level at which orders get flagged." : "Below the level at which orders get flagged."}</div>
      {hint && <Hint model={model}>{hint}</Hint>}
      <Details summary="How is this worked out?">
        <p className="small muted">Risk score {fmt.num(p.probability, 2)}; orders are flagged from {p.threshold}. The score ranks orders from lower to higher risk. It is not an exact chance.</p>
      </Details>
    </div>
  );
}

function Results({ r, typicalError }: { r: OrderResult; typicalError?: number }) {
  const cat = useCatalog();
  const d = r.predictions.delivery_duration;
  const groups = useMemo(() => {
    const g: Record<string, [string, number | string | null][]> = {};
    Object.entries(r.features).forEach(([k, v]) => { (g[cat.featureGroup(k)] ??= []).push([k, v]); });
    return g;
  }, [r, cat]);
  const notes: string[] = [];
  if (r.flags.cold_start_seller_history) notes.push("This seller has little delivery history yet, so the estimates are less certain.");
  if (r.flags.distance_missing) notes.push("The distance between seller and customer could not be worked out.");
  Object.values(r.flags.unseen_categories).flat().forEach(u => notes.push(`This order includes a value (“${u.value}”) the tools have rarely seen.`));
  return (
    <Card title="Estimates for this order">
      <div className="results-grid">
        <div className="pred is-time" data-testid="pred-delivery_duration">
          <h4><Icon name="clock" size={18} />{cat.toolTitle("delivery_duration")}</h4>
          <div className="answer">{d.predicted_days.toFixed(1)} <span className="small muted">days</span></div>
          <div className="small muted">{typicalError ? `On past orders, estimates were typically off by about ${Math.round(typicalError)} days.` : "A rough estimate."}</div>
          {d.negative_prediction && <p className="hint" role="note">The tool produced a value below zero days ({d.predicted_days.toFixed(3)}). {cat.limitation("delivery_duration", "negative_predictions")?.hint ?? "It is shown as produced."}</p>}
        </div>
        <RiskCard title={cat.toolTitle("late_delivery")} icon="truck" p={r.predictions.late_delivery} model="late_delivery" hint={cat.limitation("late_delivery")?.hint} />
        <RiskCard title={cat.toolTitle("customer_dissatisfaction")} icon="smile" p={r.predictions.customer_dissatisfaction} model="customer_dissatisfaction" hint={cat.limitation("customer_dissatisfaction")?.hint} />
      </div>
      {notes.length > 0 && <div className="stack" style={{ marginTop: 12 }}>{notes.map((n, i) => <div key={i} className="tint small"><Icon name="info" size={16} /> {n}</div>)}</div>}
      <Details summary="What the tools looked at">
        <div className="feat-groups">{Object.entries(groups).map(([name, rows]) => (
          <div key={name}><h4 className="muted small">{name}</h4><div className="feat-list">{rows.map(([k, v]) => <div key={k} className="feat"><span>{cat.featureLabel(k)}</span><b>{value(k, v)}</b></div>)}</div></div>))}</div>
      </Details>
    </Card>
  );
}

function BatchScorer({ ids }: { ids: string[] }) {
  const [state, setState] = useState<{ busy: boolean; error: ApiError | null; rows: OrderResult[] | null }>({ busy: false, error: null, rows: null });
  useEffect(() => setState({ busy: false, error: null, rows: null }), [ids.join(",")]);
  const run = async () => {
    setState({ busy: true, error: null, rows: null });
    try {
      const details = await Promise.all(ids.map(i => get<ExampleDetail>(`/api/v1/orders/examples/${i}`)));
      const res = await post<{ results: OrderResult[] }>("/api/v1/orders/predict/batch", { orders: details.map(d => d.raw_order) });
      setState({ busy: false, error: null, rows: res.results });
    } catch (e) { setState({ busy: false, error: e as ApiError, rows: null }); }
  };
  const rows = state.rows;
  return (
    <div style={{ marginTop: 14 }}>
      <button className="btn" onClick={run} disabled={state.busy || ids.length === 0}>{state.busy ? "Working…" : `Compare all ${ids.length} orders on this page`}</button>
      {state.error && <ErrorBox error={state.error} />}
      {rows && (
        <div className="table-wrap" style={{ marginTop: 10 }}><table aria-label="comparison">
          <thead><tr><th>Order</th><th className="right">Delivery time</th><th>Late delivery</th><th>Unhappy customer</th></tr></thead>
          <tbody>{rows.map(r => (<tr key={r.order_id}><td className="mono">{r.order_id.slice(0, 8)}</td>
            <td className="right">{r.predictions.delivery_duration.predicted_days.toFixed(1)} days</td>
            <td>{r.predictions.late_delivery.alert ? <Chip kind="warn">Higher risk</Chip> : <Chip kind="ok">Typical</Chip>}</td>
            <td>{r.predictions.customer_dissatisfaction.alert ? <Chip kind="warn">Higher risk</Chip> : <Chip kind="ok">Typical</Chip>}</td></tr>))}</tbody>
        </table></div>)}
    </div>
  );
}
