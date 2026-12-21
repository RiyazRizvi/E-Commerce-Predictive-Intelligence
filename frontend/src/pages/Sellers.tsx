import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get, qs } from "../api/client";
import { SellerDetail, SellerPage, Segments, SnapshotInfo } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, Hint, KeyValue, Metric, Pager, fmt } from "../components/ui";
import { CLUSTER_COLORS } from "../components/palette";
import { humanize } from "../labels";

const PAGE = 12;
const asOf = (s: SnapshotInfo) => `As of ${new Date(s.snapshot + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}${s.in_sample_for_model ? " (used to build the groups)" : ""}`;

export default function Sellers() {
  const [snapshot, setSnapshot] = useState("2018-06-01");
  const snaps = useApi(() => get<SnapshotInfo[]>("/api/v1/sellers/snapshots"), []);
  const seg = useApi(() => get<Segments>("/api/v1/sellers/segments" + qs({ snapshot })), [snapshot]);
  const [f, setF] = useState({ eligible: "", cluster: "", state: "", q: "", sort: "delivered_orders" });
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const list = useApi(() => get<SellerPage>("/api/v1/sellers" + qs({ snapshot, limit: PAGE, offset, eligible: f.eligible, cluster_id: f.cluster, state: f.state, q: f.q.length >= 2 ? f.q : "", sort: f.sort })), [snapshot, offset, f]);
  const upd = (p: Partial<typeof f>) => { setOffset(0); setF(x => ({ ...x, ...p })); };
  const color = (id: number | null) => (id === null ? "#9aa4b8" : CLUSTER_COLORS[id % CLUSTER_COLORS.length]);

  return (
    <>
      <div className="page-head"><h1>Seller Intelligence</h1>
        <p>Established sellers are sorted into three groups based on how much they sell, how fast they deliver and how customers rate them. Sellers with fewer than 30 delivered orders are not grouped yet.</p></div>
      <div className="filters">
        <label className="field">View
          <select value={snapshot} onChange={e => { setSnapshot(e.target.value); setOffset(0); setSelected(null); }} aria-label="snapshot">
            {(snaps.data ?? []).map(s => <option key={s.snapshot} value={s.snapshot}>{asOf(s)}</option>)}
            {!snaps.data && <option value="2018-06-01">Latest</option>}
          </select></label>
      </div>
      <Async state={seg} label="Loading seller groups…">{s => {
        const largest = [...s.clusters].sort((a, b) => b.size - a.size)[0];
        return (
          <>
            <div className="kpi-row">
              <Metric label="Sellers in a group" value={s.eligible_sellers} hint="30 or more delivered orders" />
              <Metric label="Not grouped yet" value={s.ineligible_sellers} hint="fewer than 30 delivered orders" />
              <Metric label="Largest group" value={<span style={{ fontSize: 16 }}>{largest.segment}</span>} hint={`${fmt.pct(largest.share_of_eligible, 0)} of grouped sellers`} />
              <Metric label="Groups" value={s.clusters.length} />
            </div>
            <div className="grid g2">
              <Card title="How many sellers in each group">
                <div className="chart-box" style={{ height: 250 }}><ResponsiveContainer>
                  <BarChart data={s.clusters.map(c => ({ name: c.segment, size: c.size }))} layout="vertical" margin={{ left: 30 }}>
                    <CartesianGrid strokeDasharray="3 3" /><XAxis type="number" allowDecimals={false} /><YAxis type="category" dataKey="name" width={190} /><Tooltip />
                    <Bar isAnimationActive={false} dataKey="size" name="Sellers">{s.clusters.map(c => <Cell key={c.cluster_id} fill={color(c.cluster_id)} />)}</Bar>
                  </BarChart></ResponsiveContainer></div>
              </Card>
              <Card title="What sets each group apart" subtitle="Each bar compares a group with the average seller (0 = average; higher = more of it)">
                <div className="chart-box" style={{ height: 250 }}><ResponsiveContainer>
                  <BarChart data={s.feature_names.map(n => ({ feature: humanize(n), ...Object.fromEntries(s.clusters.map(c => [c.segment, c.relative_to_overall[n]])) }))} margin={{ bottom: 70 }}>
                    <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="feature" angle={-40} textAnchor="end" interval={0} height={80} fontSize={11} /><YAxis /><Tooltip formatter={(v: number) => v?.toFixed(2)} /><Legend verticalAlign="top" />
                    {s.clusters.map(c => <Bar isAnimationActive={false} key={c.cluster_id} dataKey={c.segment} fill={color(c.cluster_id)} />)}
                  </BarChart></ResponsiveContainer></div>
                <Hint model="seller_segmentation">The groups are approximate and can shift over time.</Hint>
              </Card>
            </div>
            <Details summary="Show the average figures behind each group">
              <div className="table-wrap"><table aria-label="group averages">
                <thead><tr><th>Group</th><th className="right">Sellers</th>{s.feature_names.map(n => <th key={n} className="right">{humanize(n)}</th>)}</tr></thead>
                <tbody>{s.clusters.map(c => (<tr key={c.cluster_id}><td style={{ color: color(c.cluster_id), fontWeight: 600 }}>{c.segment}</td><td className="right">{c.size}</td>
                  {s.feature_names.map(n => <td key={n} className="right">{fmt.num(c.feature_means[n], 2)}</td>)}</tr>))}</tbody>
              </table></div>
            </Details>
          </>
        );
      }}</Async>
      <div className="split" style={{ marginTop: 16 }}>
        <Card title="Find a seller">
          <div className="filters">
            <label className="field">Show<select value={f.eligible} onChange={e => upd({ eligible: e.target.value })} aria-label="eligibility filter"><option value="">All sellers</option><option value="true">Grouped sellers</option><option value="false">Not grouped yet</option></select></label>
            <label className="field">Group<select value={f.cluster} onChange={e => upd({ cluster: e.target.value })} aria-label="cluster filter"><option value="">All</option>{seg.data?.clusters.map(c => <option key={c.cluster_id} value={c.cluster_id}>{c.segment}</option>)}</select></label>
            <label className="field">State<input value={f.state} maxLength={2} onChange={e => upd({ state: e.target.value.toUpperCase() })} style={{ width: 56 }} aria-label="seller state" /></label>
            <label className="field">Sort by<select value={f.sort} onChange={e => upd({ sort: e.target.value })} aria-label="sort"><option value="delivered_orders">Delivered orders</option><option value="revenue">Revenue</option><option value="late_rate">Late deliveries</option><option value="mean_days">Delivery time</option><option value="low_score_rate">Poor reviews</option></select></label>
          </div>
          <Async state={list} label="Loading sellers…">{p => (
            <>
              <div className="table-wrap"><table aria-label="sellers">
                <thead><tr><th>Seller</th><th>State</th><th className="right">Delivered</th><th className="right">Revenue</th><th className="right">Late</th><th>Group</th></tr></thead>
                <tbody>{p.items.map(r => (
                  <tr key={r.seller_id} className={`clickable ${selected === r.seller_id ? "selected" : ""}`} onClick={() => setSelected(r.seller_id)} tabIndex={0} onKeyDown={e => e.key === "Enter" && setSelected(r.seller_id)}>
                    <td className="mono">{r.seller_id.slice(0, 8)}</td><td>{r.seller_state}</td><td className="right">{r.delivered_orders}</td><td className="right nowrap">{fmt.money(r.revenue)}</td><td className="right">{fmt.pct(r.late_rate, 0)}</td>
                    <td>{r.segment ? <span style={{ color: color(r.cluster_id), fontWeight: 600 }}>{r.segment}</span> : <Chip>not grouped yet</Chip>}</td></tr>))}</tbody>
              </table></div>
              <Pager total={p.total} limit={p.limit} offset={p.offset} onChange={setOffset} />
            </>
          )}</Async>
        </Card>
        {selected ? <SellerPanel id={selected} snapshot={snapshot} /> : <Card title="Seller details"><p className="muted">Select a seller to see its profile and group.</p></Card>}
      </div>
      <p className="hint"><Link to="/performance?view=limitations&model=seller_segmentation">About the seller groups</Link></p>
    </>
  );
}

const HIDE = new Set(["window_start", "snapshot", "first_order", "last_order", "seller_id", "eligible_for_segmentation"]);
function SellerPanel({ id, snapshot }: { id: string; snapshot: string }) {
  const d = useApi(() => get<SellerDetail>(`/api/v1/sellers/${id}` + qs({ snapshot })), [id, snapshot]);
  return (
    <Async state={d} label="Loading seller…">{s => (
      <Card title={`Seller ${id.slice(0, 8)}`} subtitle={`${s.profile.seller_state} · ${s.profile.delivered_orders} delivered orders`}>
        {s.eligible ? <p><strong>{s.segment}</strong></p> : <p className="muted">Not grouped yet: {s.profile.delivered_orders} delivered orders (30 are needed).</p>}
        <div className="grid g3" style={{ margin: "10px 0" }}>
          <Metric label="Revenue" value={fmt.money(s.profile.revenue)} /><Metric label="Late deliveries" value={fmt.pct(s.profile.late_rate, 0)} /><Metric label="Average delivery" value={`${fmt.num(s.profile.mean_days, 1)} d`} />
        </div>
        <Details summary="All figures"><KeyValue data={Object.fromEntries(Object.entries(s.profile).filter(([k]) => !HIDE.has(k)))} digits={3} /></Details>
      </Card>)}</Async>
  );
}
