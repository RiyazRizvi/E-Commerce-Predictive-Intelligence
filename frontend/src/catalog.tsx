import { createContext, ReactNode, useContext, useMemo } from "react";
import { get } from "./api/client";
import { Meta } from "./api/types";
import { useApi } from "./hooks/useApi";

/** Names, descriptions and labels come from the backend (`/api/v1/meta`); nothing is typed into the interface. Falls back to the raw identifier while loading. */
const humanize = (k: string) => k.replace(/_/g, " ");
interface Catalog {
  meta: Meta | null; loading: boolean;
  toolTitle: (id: string) => string; toolDescription: (id: string) => string; toolIcon: (id: string) => string;
  featureLabel: (n: string) => string; sellerLabel: (n: string) => string; changeLabel: (s: string) => string; featureGroup: (n: string) => string;
  limitation: (scope: string, id?: string) => Meta["limitations"][number] | undefined; tools: Meta["tools"];
}
const empty: Catalog = { meta: null, loading: true, toolTitle: humanize, toolDescription: () => "", toolIcon: () => "box", featureLabel: humanize, sellerLabel: humanize, changeLabel: humanize, featureGroup: () => "Inputs", limitation: () => undefined, tools: [] };
const Ctx = createContext<Catalog>(empty);
export const useCatalog = () => useContext(Ctx);

export function CatalogProvider({ children }: { children: ReactNode }) {
  const meta = useApi(() => get<Meta>("/api/v1/meta"), []);
  const value = useMemo<Catalog>(() => {
    const m = meta.data;
    if (!m) return { ...empty, loading: meta.loading };
    const tool = (id: string) => m.tools.find(t => t.model_id === id);
    return {
      meta: m, loading: false, tools: m.tools,
      toolTitle: id => tool(id)?.title ?? humanize(id), toolDescription: id => tool(id)?.description ?? "", toolIcon: id => tool(id)?.icon ?? "box",
      featureLabel: n => m.feature_labels[n] ?? humanize(n), sellerLabel: n => m.seller_labels[n] ?? humanize(n), changeLabel: s => m.change_labels[s] ?? humanize(s),
      featureGroup: n => m.feature_groups[n] ?? "Inputs", limitation: (scope, id) => m.limitations.find(l => l.scope === scope && (!id || l.id === id)),
    };
  }, [meta.data, meta.loading]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
