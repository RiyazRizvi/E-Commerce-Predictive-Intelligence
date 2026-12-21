/** Typed access to the backend. Every number the UI shows comes from these calls; nothing is hard-coded or invented. */
export interface ApiIssue { problem: string; field?: string | null; order_ids?: string[] | null; type?: string }
export class ApiError extends Error {
  status: number; kind: string; issues: ApiIssue[];
  constructor(status: number, kind: string, message: string, issues: ApiIssue[] = []) { super(message); this.status = status; this.kind = kind; this.issues = issues; }
}

const BASE = (import.meta.env?.VITE_API_BASE as string | undefined) ?? "";

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, { headers: { "Content-Type": "application/json", Accept: "application/json" }, ...init });
  } catch (e) {
    throw new ApiError(0, "network", "Cannot reach the backend. Is the API running (see README)?");
  }
  const text = await res.text();
  let body: any = null;
  try { body = text ? JSON.parse(text) : null; } catch { /* non-JSON error page */ }
  if (!res.ok) {
    const err = body?.error;
    throw new ApiError(res.status, err?.type ?? "http_error", err?.message ?? body?.detail ?? `HTTP ${res.status}`, err?.issues ?? []);
  }
  return body as T;
}

export const get = <T,>(path: string) => request<T>(path);
export const post = <T,>(path: string, body: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(body) });

export function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const p = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => { if (v !== undefined && v !== null && v !== "") p.set(k, String(v)); });
  const s = p.toString();
  return s ? `?${s}` : "";
}
