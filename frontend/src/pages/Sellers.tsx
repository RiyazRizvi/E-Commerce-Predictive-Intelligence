import { useState } from "react";
import { Link } from "react-router-dom";
import { get, qs } from "../api/client";
import { SellerDetail, SellerPage, Segments, SnapshotInfo } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, Hint, KeyValue, Metric, Pager, fmt } from "../components/ui";
import { Heatmap, Hero } from "../components/viz";
import { useTheme } from "../theme";
import { useCatalog } from "../catalog";

const PAGE = 12;
const asOf = (s: SnapshotInfo) => `As of ${new Date(s.snapshot + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}${s.in_sample_for_model ? " (used to build the groups)" : ""}`;

export default function Sellers() {
  const cat = useCatalog();
  const humanize = cat.sellerLabel;
  const [snapshot, setSnapshot] = useState("2018-06-01");
  const snaps = useApi(() => get<SnapshotInfo[]>("/api/v1/sellers/snapshots"), []);
  const seg = useApi(() => get<Segments>("/api/v1/sellers/segments" + qs({ snapshot })), [snapshot]);
  const [f, setF] = useState({ eligible: "", cluster: "", state: "", q: "", sort: "delivered_orders" });
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const list = useApi(() => get<SellerPage>("/api/v1/sellers" + qs({ snapshot, limit: PAGE, offset, eligible: f.eligible, cluster_id: f.cluster, state: f.state, q: f.q.length >= 2 ? f.q : "", sort: f.sort })), [snapshot, offset, f]);
  const upd = (p: Partial<typeof f>) => { setOffset(0); setF(x => ({ ...x, ...p })); };
  const { palette } = useTheme();
  const color = (id: number | null) => (id === null ? palette.then : palette.series[id % 3]);

  return (
    <div>
      <Hero accent="berry" icon="store" title="Seller Intelligence">{cat.toolDescription("seller_segmentation")} Sellers with fewer than {cat.meta?.scope.seller_min_delivered_orders ?? "enough"} delivered orders are not grouped yet.</Hero>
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
              <Metric label="Sellers in a group" value={s.eligible_sellers} hint={`${s.model.min_delivered_orders} or more delivered orders`} />
              <Metric label="Not grouped yet" value={s.ineligible_sellers} hint={`fewer than ${s.model.min_delivered_orders} delivered orders`} />
              <Metric label="Largest group" value={<span style={{ fontSize: 18 }}>{largest.segment}</span>} hint={`${fmt.pct(largest.share_of_eligible, 0)} of grouped sellers`} />
              <Metric label="Groups" value={s.clusters.length} />
            </div>
            <div className="grid g3 stretch" style={{ marginBottom: 18 }}>
              {s.clusters.map(c => {
                const ranked = s.feature_names.map(n => [n, c.relative_to_overall[n]] as const).filter(([, v]) => v !== null && v !== undefined).sort((a, b) => (b[1] as number) - (a[1] as number));
                const high = ranked.slice(0, 2).filter(([, v]) => (v as number) > 0.3).map(([n]) => humanize(n)), low = ranked.slice(-2).filter(([, v]) => (v as number) < -0.3).map(([n]) => humanize(n));
                return (
                  <article key={c.cluster_id} className="group-card" style={{ ["--g" as any]: color(c.cluster_id) }}>
                    <h3>{c.segment}</h3>
                    <div className="big">{c.size}</div><span className="muted small">sellers · {fmt.pct(c.share_of_eligible, 0)} of grouped sellers</span>
                    <div className="share"><i style={{ width: `${c.share_of_eligible * 100}%` }} /></div>
                    {high.length > 0 && <p className="small"><b>Stands out for more:</b> {high.join(", ")}</p>}
                    {low.length > 0 && <p className="small"><b>{high.length > 0 ? "And less" : "Stands out for less"}:</b> {low.join(", ")}</p>}
                  </article>
                );
              })}
            </div>
            <Card title="What sets each group apart" subtitle="Compared with the average seller, in standard steps. Blue = more than average, orange = less; every cell shows its number. More is not always better: more late deliveries is worse.">
              <Heatmap ariaLabel="group comparison" cols={s.clusters.map(c => ({ label: c.segment, color: color(c.cluster_id) }))}
                rows={s.feature_names.map(n => ({ label: humanize(n), values: s.clusters.map(c => c.relative_to_overall[n] ?? null) }))} />
              <Hint model="seller_segmentation">{cat.limitation("seller_segmentation")?.hint ?? ""}</Hint>
            </Card>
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
      <div className="split" style={{ marginTop: 18 }}>
        <Card title="Find a seller">
          <div className="filters">
            <label className="field">Show<select value={f.eligible} onChange={e => upd({ eligible: e.target.value })} aria-label="eligibility filter"><option value="">All sellers</option><option value="true">Grouped sellers</option><option value="false">Not grouped yet</option></select></label>
            <label className="field">Group<select value={f.cluster} onChange={e => upd({ cluster: e.target.value })} aria-label="cluster filter"><option value="">All</option>{seg.data?.clusters.map(c => <option key={c.cluster_id} value={c.cluster_id}>{c.segment}</option>)}</select></label>
            <label className="field">State<input placeholder="e.g. SP" value={f.state} maxLength={2} onChange={e => upd({ state: e.target.value.toUpperCase() })} style={{ width: 56 }} aria-label="seller state" /></label>
            <label className="field">Sort by<select value={f.sort} onChange={e => upd({ sort: e.target.value })} aria-label="sort"><option value="delivered_orders">Delivered orders</option><option value="revenue">Revenue</option><option value="late_rate">Late deliveries</option><option value="mean_days">Delivery time</option><option value="low_score_rate">Poor reviews</option></select></label>
          </div>
          <Async state={list} label="Loading sellers…">{p => (
            <>
              <div className="table-wrap"><table aria-label="sellers">
                <thead><tr><th>Seller</th><th className="hide-sm">State</th><th className="right">Delivered</th><th className="right hide-sm">Revenue</th><th className="right">Late</th><th>Group</th></tr></thead>
                <tbody>{p.items.map(r => (
                  <tr key={r.seller_id} className={`clickable ${selected === r.seller_id ? "selected" : ""}`} onClick={() => setSelected(r.seller_id)} tabIndex={0} onKeyDown={e => e.key === "Enter" && setSelected(r.seller_id)}>
                    <td className="mono">{r.seller_id.slice(0, 8)}</td><td className="hide-sm">{r.seller_state}</td><td className="right">{r.delivered_orders}</td><td className="right nowrap hide-sm">{fmt.money(r.revenue)}</td><td className="right">{fmt.pct(r.late_rate, 0)}</td>
                    <td>{r.segment ? <span style={{ color: color(r.cluster_id), fontWeight: 600 }}>{r.segment}</span> : <Chip>not grouped yet</Chip>}</td></tr>))}</tbody>
              </table></div>
              <Pager total={p.total} limit={p.limit} offset={p.offset} onChange={setOffset} />
            </>
          )}</Async>
        </Card>
        {selected ? <SellerPanel id={selected} snapshot={snapshot} /> : <Card title="Seller details"><p className="muted">Select a seller to see its profile and group.</p></Card>}
      </div>
      <p className="hint"><Link to="/performance?view=limitations&model=seller_segmentation">About the seller groups</Link></p>
    </div>
  );
}

const HIDE = new Set(["window_start", "snapshot", "first_order", "last_order", "seller_id", "eligible_for_segmentation"]);
function SellerPanel({ id, snapshot }: { id: string; snapshot: string }) {
  const d = useApi(() => get<SellerDetail>(`/api/v1/sellers/${id}` + qs({ snapshot })), [id, snapshot]);
  return (
    <Async state={d} label="Loading seller…">{s => (
      <Card title={`Seller ${id.slice(0, 8)}`} subtitle={`${s.profile.seller_state} · ${s.profile.delivered_orders} delivered orders`}>
        {s.eligible ? <p><strong>{s.segment}</strong></p> : <p className="muted">Not grouped yet: {s.profile.delivered_orders} delivered orders ({s.min_delivered_orders} are needed).</p>}
        <div className="grid g3" style={{ margin: "10px 0" }}>
          <Metric label="Revenue" value={fmt.money(s.profile.revenue)} /><Metric label="Late deliveries" value={fmt.pct(s.profile.late_rate, 0)} /><Metric label="Average delivery" value={`${fmt.num(s.profile.mean_days, 1)} d`} />
        </div>
        <Details summary="All figures"><KeyValue data={Object.fromEntries(Object.entries(s.profile).filter(([k]) => !HIDE.has(k)))} digits={3} /></Details>
      </Card>)}</Async>
  );
}
