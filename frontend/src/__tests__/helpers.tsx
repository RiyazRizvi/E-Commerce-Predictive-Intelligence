import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { CatalogProvider } from "../catalog";
import { ReactElement } from "react";
import { vi } from "vitest";

type Route = [RegExp, unknown | ((url: string, init?: RequestInit) => { status?: number; body: unknown })];

/** Replace fetch with a router of canned responses. These are TEST FIXTURES for UI behaviour, not project results. */
export function mockApi(routes: Route[]) {
  const fn = vi.fn(async (url: string, init?: RequestInit) => {
    for (const [re, val] of routes) {
      if (re.test(url)) {
        const r = typeof val === "function" ? (val as any)(url, init) : { body: val };
        return new Response(JSON.stringify(r.body), { status: r.status ?? 200, headers: { "Content-Type": "application/json" } });
      }
    }
    return new Response(JSON.stringify({ error: { type: "not_found", message: `no mock for ${url}`, issues: [] } }), { status: 404 });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

export const renderAt = (ui: ReactElement, path = "/") => render(<CatalogProvider><MemoryRouter initialEntries={[path]}>{ui}</MemoryRouter></CatalogProvider>);
