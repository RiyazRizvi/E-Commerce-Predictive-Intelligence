import { useState } from "react";
import { Link } from "react-router-dom";
import { get, qs } from "../api/client";
import { SellerDetail, SellerPage, Segments, SnapshotInfo } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, Hint, KeyValue, Metric, Pager, fmt } from "../components/ui";
import { CountUp, Heatmap, Hero, Index, rise } from "../components/viz";
import { Icon } from "../components/Icon";
import { useTheme } from "../theme";
import { useCatalog } from "../catalog";

const PAGE = 12;
const asOf = (s: SnapshotInfo) => `As of ${new Date(s.snapshot + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}${s.in_sample_for_model ? " (used to build the groups)" : ""}`;
type SortKey = "seller_id" | "delivered_orders" | "revenue" | "late_rate" | "mean_days" | "low_score_rate";

export default function Sellers() {
  const cat = useCatalog();
  const humanize = cat.sellerLabel;
  const [snapshot, setSnapshot] = useState("2018-06-01");
  const snaps = useApi(() => get<SnapshotInfo[]>("/api/v1/sellers/snapshots"), []);
  const seg = useApi(() => get<Segments>("/api/v1/sellers/segments" + qs({ snapshot })), [snapshot]);
  const [f, setF] = useState({ eligible: "", cluster: "", state: "", q: "", sort: "delivered_orders" as SortKey, desc: true });
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const list = useApi(() => get<SellerPage>("/api/v1/sellers" + qs({ snapshot, limit: PAGE, offset, eligible: f.eligible, cluster_id: f.cluster, state: f.state, q: f.q.length >= 2 ? f.q : "", sort: f.sort, descending: f.desc })), [snapshot, offset, f]);
  const upd = (p: Partial<typeof f>) => { setOffset(0); setF(x => ({ ...x, ...p })); };
  const { palette } = useTheme();
  const color = (id: number | null) => (id === null ? palette.then : palette.series[id % 3]);
  /** Header sorting is done by the server across every seller, never on the 12 rows of the current page. */
  const sortBy = (k: SortKey) => upd(f.sort === k ? { desc: !f.desc } : { sort: k, desc: k !== "seller_id" });
  const Th = ({ k, children, className = "" }: { k: SortKey; children: string; className?: string }) => (
    <th className={`sortable ${className}`} aria-sort={f.sort === k ? (f.desc ? "descending" : "ascending") : "none"}>
      <button type="button" onClick={() => sortBy(k)} aria-label={`Sort by ${children}`}>{children}<Icon name="sort" size={12} className={f.sort === k && !f.desc ? "flip" : ""} /></button>
    </th>
  );

  return (
    <div>
      <Hero accent="berry" icon="store" title="Seller Intelligence" eyebrow={["Segmentation", "Size", "Speed", "Service"]}
        aside={<label className="field">View
          <select value={snapshot} onChange={e => { setSnapshot(e.target.value); setOffset(0); setSelected(null); }} aria-label="snapshot">
            {(snaps.data ?? []).map(s => <option key={s.snapshot} value={s.snapshot}>{asOf(s)}</option>)}
            {!snaps.data && <option value="2018-06-01">Latest</option>}
          </select></label>}>
        {cat.toolDescription("seller_segmentation")} Sellers with fewer than {cat.meta?.scope.seller_min_delivered_orders ?? "enough"} delivered orders are not grouped yet.
      </Hero>
      <Async state={seg} label="Loading seller groups…">{s => {
        const largest = [...s.clusters].sort((a, b) => b.size - a.size)[0];
        return (
          <>
            <div className="kpi-row">
              <Metric className="rise" style={rise(0)} label="Sellers in a group" value={<CountUp value={s.eligible_sellers} />} hint={`${s.model.min_delivered_orders} or more delivered orders`} />
              <Metric className="rise" style={rise(1)} label="Not grouped yet" value={<CountUp value={s.ineligible_sellers} />} hint={`fewer than ${s.model.min_delivered_orders} delivered orders`} />
              <Metric className="rise" style={rise(2)} label="Largest group" value={<span style={{ fontFamily: "var(--font-ui)", fontSize: 17, letterSpacing: "-.02em", display: "flex", alignItems: "center", gap: 10 }}><span className="dot" style={{ ["--g" as any]: color(largest.cluster_id) }} />{largest.segment}</span>} hint={`${fmt.pct(largest.share_of_eligible, 0)} of grouped sellers`} />
              <Metric className="rise" style={rise(3)} label="Groups" value={<CountUp value={s.clusters.length} />} hint="by size, speed and service" />
            </div>
            <div className="grid g3 stretch" style={{ marginBottom: 16 }}>
              {s.clusters.map((c, i) => {
                const ranked = s.feature_names.map(n => [n, c.relative_to_overall[n]] as const).filter(([, v]) => v !== null && v !== undefined).sort((a, b) => (b[1] as number) - (a[1] as number));
                const high = ranked.slice(0, 2).filter(([, v]) => (v as number) > 0.3), low = ranked.slice(-2).filter(([, v]) => (v as number) < -0.3);
                const on = f.cluster === String(c.cluster_id);
                return (
                  <button type="button" key={c.cluster_id} className={`group-card lift rise ${on ? "on" : ""}`} style={{ ["--g" as any]: color(c.cluster_id), ...rise(4 + i) }}
                    onClick={() => { upd({ cluster: on ? "" : String(c.cluster_id), eligible: "" }); setSelected(null); }} aria-pressed={on}>
                    <Index n={i + 1} />
                    <h3><span className="dot" />{c.segment}</h3>
                    <div className="big">{c.size}</div><span className="muted small">sellers, {fmt.pct(c.share_of_eligible, 0)} of grouped sellers</span>
                    <div className="share"><i style={{ width: `${c.share_of_eligible * 100}%` }} /></div>
                    {(high.length > 0 || low.length > 0) && <div className="traits">
                      {high.map(([n, v]) => <span key={n} className="trait up" title="Above the average seller, in standard steps"><b>+{(v as number).toFixed(1)}</b>{humanize(n)}</span>)}
                      {low.map(([n, v]) => <span key={n} className="trait down" title="Below the average seller, in standard steps"><b>{(v as number).toFixed(1)}</b>{humanize(n)}</span>)}
                    </div>}
                    <span className="small" style={{ color: "var(--a-ink)", marginTop: 8, paddingTop: 12, borderTop: "1px solid var(--line-gold)" }}>{on ? "Showing this group below. Click to clear." : "Show these sellers"}</span>
                  </button>
                );
              })}
            </div>
            <Card title="What sets each group apart" subtitle="Compared with the average seller, in standard steps. Blue = more than average, amber = less; every cell shows its number. More is not always better: more late deliveries is worse.">
              <Heatmap ariaLabel="group comparison" cols={s.clusters.map(c => ({ label: c.segment, color: color(c.cluster_id) }))}
                rows={s.feature_names.map(n => ({ label: humanize(n), values: s.clusters.map(c => c.relative_to_overall[n] ?? null) }))} />
              <Hint model="seller_segmentation">{cat.limitation("seller_segmentation")?.hint ?? ""}</Hint>
              <Details summary="Show the average figures behind each group">
                <div className="table-wrap"><table aria-label="group averages">
                  <thead><tr><th>Group</th><th className="right">Sellers</th>{s.feature_names.map(n => <th key={n} className="right">{humanize(n)}</th>)}</tr></thead>
                  <tbody>{s.clusters.map(c => (<tr key={c.cluster_id}><td style={{ fontWeight: 600 }}><span className="dot" style={{ ["--g" as any]: color(c.cluster_id), marginRight: 8 }} />{c.segment}</td><td className="right">{c.size}</td>
                    {s.feature_names.map(n => <td key={n} className="right">{fmt.num(c.feature_means[n], 2)}</td>)}</tr>))}</tbody>
                </table></div>
              </Details>
            </Card>
          </>
        );
      }}</Async>
      <div className="split" style={{ marginTop: 16 }}>
        <Card title="Find a seller" subtitle="Click a column heading to sort all sellers by it.">
          <div className="filters">
            <label className="field" style={{ flex: 1, minWidth: 180 }}>Seller ID starts with
              <span className="search"><Icon name="search" size={15} /><input className="mono" placeholder="at least 2 characters" value={f.q} onChange={e => upd({ q: e.target.value.trim().toLowerCase() })} aria-label="seller id search" spellCheck={false} /></span></label>
            <label className="field">Show<select value={f.eligible} onChange={e => upd({ eligible: e.target.value })} aria-label="eligibility filter"><option value="">All sellers</option><option value="true">Grouped sellers</option><option value="false">Not grouped yet</option></select></label>
            <label className="field">Group<select value={f.cluster} onChange={e => upd({ cluster: e.target.value })} aria-label="cluster filter"><option value="">All</option>{seg.data?.clusters.map(c => <option key={c.cluster_id} value={c.cluster_id}>{c.segment}</option>)}</select></label>
            <label className="field">State<input placeholder="e.g. SP" value={f.state} maxLength={2} onChange={e => upd({ state: e.target.value.toUpperCase() })} style={{ width: 64 }} aria-label="seller state" /></label>
          </div>
          <Async state={list} label="Loading sellers…">{p => (
            <>
              <div className="table-wrap"><table aria-label="sellers">
                <thead><tr><Th k="seller_id">Seller</Th><th className="hide-sm">State</th><Th k="delivered_orders" className="right">Delivered</Th><Th k="revenue" className="right hide-sm">Revenue</Th><Th k="late_rate" className="right">Late</Th><Th k="low_score_rate" className="right hide-sm">Poor reviews</Th><th>Group</th></tr></thead>
                <tbody>{p.items.map(r => (
                  <tr key={r.seller_id} className={`clickable ${selected === r.seller_id ? "selected" : ""}`} onClick={() => setSelected(r.seller_id)} tabIndex={0} onKeyDown={e => e.key === "Enter" && setSelected(r.seller_id)}>
                    <td className="mono">{r.seller_id.slice(0, 8)}</td><td className="hide-sm">{r.seller_state}</td><td className="right">{r.delivered_orders}</td><td className="right nowrap hide-sm">{fmt.money(r.revenue)}</td><td className="right">{fmt.pct(r.late_rate, 0)}</td><td className="right hide-sm">{fmt.pct(r.low_score_rate, 0)}</td>
                    <td>{r.segment ? <span style={{ display: "inline-flex", alignItems: "center", gap: 8, fontWeight: 600, minWidth: 150 }}><span className="dot" style={{ ["--g" as any]: color(r.cluster_id) }} />{r.segment}</span> : <Chip>not grouped yet</Chip>}</td></tr>))}</tbody>
              </table></div>
              {p.items.length === 0 && <div className="empty"><Icon name="search" size={18} /><p className="small">No sellers match. Try a shorter ID prefix or clear a filter.</p></div>}
              <Pager total={p.total} limit={p.limit} offset={p.offset} onChange={setOffset} />
            </>
          )}</Async>
        </Card>
        {selected ? <SellerPanel id={selected} snapshot={snapshot} color={color} /> : <Card><div className="empty"><Icon name="store" size={22} /><h3>Pick a seller</h3><p className="small">Select a row to see the seller's profile and which group it falls in.</p></div></Card>}
      </div>
      <p className="hint"><Link to="/performance?view=limitations&model=seller_segmentation">About the seller groups</Link></p>
    </div>
  );
}

const HIDE = new Set(["window_start", "snapshot", "first_order", "last_order", "seller_id", "eligible_for_segmentation"]);
function SellerPanel({ id, snapshot, color }: { id: string; snapshot: string; color: (id: number | null) => string }) {
  const d = useApi(() => get<SellerDetail>(`/api/v1/sellers/${id}` + qs({ snapshot })), [id, snapshot]);
  return (
    <Async state={d} label="Loading seller…">{s => (
      <Card title={<>Seller <span className="mono">{id.slice(0, 8)}</span></>} actions={<span className="pill" title={id}>{id}</span>} subtitle={<>{s.profile.seller_state}, <span className="num">{s.profile.delivered_orders}</span> delivered orders</>}>
        {s.eligible
          ? <p style={{ display: "flex", alignItems: "center", gap: 10 }}><span className="dot" style={{ ["--g" as any]: color(s.cluster_id) }} /><strong>{s.segment}</strong></p>
          : <p className="muted">Not grouped yet: {s.profile.delivered_orders} delivered orders ({s.min_delivered_orders} are needed).</p>}
        <div className="grid g3" style={{ margin: "12px 0", gap: 10 }}>
          <Metric label="Revenue" value={fmt.money(s.profile.revenue)} /><Metric label="Late deliveries" value={fmt.pct(s.profile.late_rate, 0)} /><Metric label="Average delivery" value={`${fmt.num(s.profile.mean_days, 1)} d`} />
        </div>
        <Details summary="All figures"><KeyValue data={Object.fromEntries(Object.entries(s.profile).filter(([k]) => !HIDE.has(k)))} digits={3} /></Details>
      </Card>)}</Async>
  );
}
