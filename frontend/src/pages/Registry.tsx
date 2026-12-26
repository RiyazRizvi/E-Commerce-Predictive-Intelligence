import { get } from "../api/client";
import { Registry as RegistryT } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Async, Card, Chip, Details, fmt } from "../components/ui";
import { useCatalog } from "../catalog";
import { Hero } from "../components/viz";

export default function Registry() {
  const cat = useCatalog();
  const reg = useApi(() => get<RegistryT>("/api/v1/registry"), []);
  return (
    <div>
      <Hero accent="slate" icon="layers" title="Model Registry" eyebrow={["MLflow", "Exported snapshot"]}>The catalogue of model versions that have been recorded, with when each was added.</Hero>
      <Async state={reg}>{r => !r.available ? (
        <Card title="Registry not available"><p className="muted">The registry overview hasn't been generated yet.</p><Details summary="How to create it"><p className="small">{r.reason}</p></Details></Card>
      ) : (
        <>
          <p className="small muted">Last updated {fmt.date(r.generated_at)}. Version numbers here count how many times a model was recorded; they are not release versions of the model itself.</p>
          <div className="grid g2">{r.models.map(m => (
            <Card key={m.name} title={cat.toolTitle(m.name)}>
              <div className="table-wrap"><table aria-label={`${m.name} versions`}>
                <thead><tr><th>Version</th><th>Model release</th><th>Status</th><th>Added</th></tr></thead>
                <tbody>{m.versions.map(v => (
                  <tr key={v.registry_version}><td><strong>v{v.registry_version}</strong></td><td>{r.project_versions?.[m.name] ?? v.project_model_version ?? "—"}</td>
                    <td><Chip kind={v.status === "READY" ? "ok" : "warn"}>{v.status === "READY" ? "Ready" : v.status}</Chip></td><td>{fmt.day(v.created)}</td></tr>))}</tbody>
              </table></div>
              <Details summary="Technical details">
                {m.versions.map(v => (
                  <div key={v.registry_version}><strong>v{v.registry_version}</strong>
                    <table className="kv"><tbody>
                      <tr><th>run</th><td className="mono">{v.run_id}</td></tr><tr><th>run type</th><td>{v.run_type ?? "—"}</td></tr><tr><th>input/output signature recorded</th><td>{v.has_signature === null ? "—" : v.has_signature ? "yes" : "no"}</td></tr>
                      <tr><th>fingerprint</th><td className="mono">{v.artifact_sha256 ?? "—"}</td></tr>{Object.entries(v.tags).map(([k, val]) => <tr key={k}><th>{k}</th><td>{val}</td></tr>)}
                    </tbody></table></div>))}
              </Details>
            </Card>))}</div>
        </>
      )}</Async>
    </div>
  );
}
