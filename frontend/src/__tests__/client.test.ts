import { describe, expect, it, vi } from "vitest";
import { ApiError, get, post, qs } from "../api/client";

describe("api client", () => {
  it("builds query strings and skips empty values", () => {
    expect(qs({ a: 1, b: "", c: undefined, d: false, e: "x y" })).toBe("?a=1&d=false&e=x+y");
    expect(qs({})).toBe("");
  });
  it("turns a backend error body into a typed ApiError with issues", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { type: "invalid_raw_order", message: "unexpected order fields", issues: [{ problem: "outcome field", field: "order_status" }] } }), { status: 422 })));
    await expect(post("/api/v1/orders/predict", {})).rejects.toMatchObject({ status: 422, kind: "invalid_raw_order", issues: [{ field: "order_status" }] });
  });
  it("reports an unreachable backend distinctly", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("fetch failed"); }));
    const e: any = await get("/health").catch(x => x);
    expect(e).toBeInstanceOf(ApiError);
    expect(e.kind).toBe("network");
  });
  it("survives a non-JSON error page", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>bad gateway</html>", { status: 502 })));
    await expect(get("/x")).rejects.toMatchObject({ status: 502, kind: "http_error" });
  });
});
