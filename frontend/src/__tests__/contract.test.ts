import { describe, expect, it } from "vitest";

/** Runs only when API_BASE points at a live backend (npm run test:contract): checks that the fields the UI reads exist in the real responses. */
const base = (globalThis as any).process?.env?.API_BASE as string | undefined;
const j = async (p: string, init?: RequestInit) => (await fetch(base + p, init)).json();

describe.skipIf(!base)("live backend contract", () => {
  it("meta, models and limitations", async () => {
    const m = await j("/api/v1/meta");
    expect(m.all_experimental).toBe(true);
    expect(m.limitations.map((l: any) => l.id)).toEqual(expect.arrayContaining(["experimental", "late_below_baseline", "test_consumed", "scores_not_probabilities"]));
    expect(m.tools).toHaveLength(4); expect(Object.keys(m.feature_labels).length).toBeGreaterThanOrEqual(29);
    m.limitations.forEach((l: any) => { expect(l.title).toBeTruthy(); expect(l.scope).toBeTruthy(); expect(l.text).not.toMatch(/D-\d/); });
    const ms = await j("/api/v1/models");
    expect(ms).toHaveLength(4);
    ms.forEach((x: any) => { expect(x.production_ready).toBe(false); expect(x.artifact_verified).toBe(true); });
  });
  it("historical order workflow: example -> raw order -> prediction", async () => {
    const page = await j("/api/v1/orders/examples?limit=3&cold_start_seller=true");
    expect(page.items[0]).toHaveProperty("purchase_ts");
    const d = await j(`/api/v1/orders/examples/${page.items[0].order_id}`);
    expect(Object.keys(d.raw_order).sort()).toEqual(["customer_state", "customer_zip_code_prefix", "items", "order_id", "order_purchase_timestamp"]);
    const r = await j("/api/v1/orders/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(d.raw_order) });
    expect(Object.keys(r.features)).toHaveLength(29);
    expect(r.predictions.late_delivery.threshold).toBe(0.04);
    expect(r.production_ready).toBe(false);
  });
  it("sellers, monitoring and registry shapes", async () => {
    const s = await j("/api/v1/sellers/segments");
    expect(s.clusters.reduce((a: number, c: any) => a + c.size, 0)).toBe(s.eligible_sellers);
    const m = await j("/api/v1/monitoring/report");
    expect(m.features).toHaveLength(29);
    expect(m.features.find((f: any) => f.feature === "sys_trailing_late_rate").bins.length).toBeGreaterThan(3);
    expect(m.performance.status).toBe("no_ground_truth");
    const r = await j("/api/v1/registry");
    expect(r).toHaveProperty("available");
  });
});
