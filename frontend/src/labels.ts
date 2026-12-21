/** Text helpers. Display names and descriptions are served by the backend (see catalog.tsx); only generic text utilities live here. */
export const humanize = (k: string) => k.replace(/_/g, " ");

/** Remove internal decision references such as "(D-65)" from text that originates in model records. */
export const plain = (s: string) => s.replace(/\s*[(\[]?\bD-\d+(?:\s*(?:,|and|\.\.)\s*D?-?\d+)*[)\]]?/g, "").replace(/\s{2,}/g, " ").replace(/\s+([.,;])/g, "$1").trim();
