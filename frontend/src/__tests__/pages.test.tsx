import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Layout from "../components/Layout";
import Overview from "../pages/Overview";
import Orders from "../pages/Orders";
import Monitoring from "../pages/Monitoring";
import Performance from "../pages/Performance";
import Registry from "../pages/Registry";
import Sellers from "../pages/Sellers";
import { plain } from "../labels";
import { mockApi, renderAt } from "./helpers";

/** Words and patterns a first-time business user should never meet on a page (they may appear only inside closed technical-detail sections). */
const JARGON = [/\bD-\d+/, /production_ready/i, /EXPERIMENTAL/, /sha-?256/i, /\.joblib/i, /\.metadata\.json/i, /\bPSI\b/, /\bROC-AUC\b/, /\bKS\b/, /\bAP\b/];
const noJargon = (el: HTMLElement) => JARGON.forEach(re => expect(el.textContent ?? "", String(re)).not.toMatch(re));

const LIMS = [
  { id: "experimental", scope: "general", severity: "critical", title: "Experimental models", text: "These models are experiments built to demonstrate the approach.", source: "D-51" },
  { id: "replay_only", scope: "general", severity: "info", title: "Historical data only", text: "Everything you see is a replay of historical orders.", source: "D-67" },
  { id: "late_below_baseline", scope: "late_delivery", severity: "critical", title: "Late-delivery risk is not reliable", text: "On the final test period this model did worse than a simple guess.", hint: "A rough guide only: in its final check this tool did no better than chance.", source: "x D-51" },
  { id: "dissatisfaction_modest", scope: "customer_dissatisfaction", severity: "warning", title: "Unhappy-customer risk is only modestly informative", text: "Its ability to rank unhappy customers is modest.", hint: "Only modestly informative.", source: "D-65" },
  { id: "segmentation_weak", scope: "seller_segmentation", severity: "warning", title: "Seller groups are approximate", text: "The three seller groups overlap.", hint: "The groups are approximate and can shift over time.", source: "D-47" },
  { id: "negative_predictions", scope: "delivery_duration", severity: "info", title: "Occasional estimates below zero days", text: "Very rarely the estimate is below zero.", hint: "Estimates below zero days mean very quick.", source: "D-62" },
];
const TOOLS = [{ model_id: "delivery_duration", title: "Delivery time estimate", description: "Estimates how many days an order will take.", icon: "clock", kind: "estimate" },
  { model_id: "late_delivery", title: "Late delivery risk", description: "Flags orders that may arrive late.", icon: "truck", kind: "risk" },
  { model_id: "customer_dissatisfaction", title: "Unhappy customer risk", description: "Flags unhappy customers.", icon: "smile", kind: "risk" },
  { model_id: "seller_segmentation", title: "Seller groups", description: "Groups established sellers.", icon: "users", kind: "groups" }];
const META = { tools: TOOLS, feature_labels: { sys_trailing_late_rate: "Recent late-delivery rate, all orders (last 14 days)", distance_primary_km: "Distance seller → customer (km)" }, seller_labels: {}, change_labels: { ok: "Stable", warn: "Some change", alert: "Large change", insufficient_data: "Not enough data" }, feature_groups: {}, project: "P", dataset: "D", mode: "historical_replay", statement: "Illustrative prediction on a historical order.", limitations: LIMS,
  models: [{ model_id: "late_delivery", production_ready: false, status: "experimental", version: "0.1.0" }], all_experimental: true, artifact_integrity: { late_delivery: true },
  scope: { development_orders_with_items: 79780, example_window: "before 2018-06-01", reserved_test_window: "consumed", seller_snapshots: {}, history_horizon: "2018-06-01", seller_min_delivered_orders: 30 } };

const REPORT = { schema_version: "monitoring_report/1.1", mode: "historical_replay", source: "computed", windows: { reference: { label: "Jan–Feb 2018", orders: 13997, scorable_orders_with_items: 13914 }, current: { label: "Apr–May 2018", orders: 13812, scorable_orders_with_items: 13787 } },
  config: { psi_warn: 0.1, psi_alert: 0.25 }, summary: { overall_status: "alert", feature_status_counts: { ok: 1, warn: 0, alert: 1 }, n_features: 2, top_psi: [], prediction_status: {} },
  features: [{ feature: "sys_trailing_late_rate", declared_kind: "numeric", kind: "numeric", status: "alert", reasons: ["psi alert"], psi: 1.945, ks_statistic: 0.42, reference_missing_rate: 0, current_missing_rate: 0, missing_rate_change: 0, reference_mean: 0.089, current_mean: 0.132,
      bins: [{ lower: null, upper: 0.05, reference_share: 0.2, current_share: 0.05, reference_count: 1, current_count: 1 }, { lower: 0.05, upper: null, reference_share: 0.8, current_share: 0.95, reference_count: 1, current_count: 1 }] },
    { feature: "distance_primary_km", declared_kind: "numeric", kind: "numeric", status: "ok", reasons: [], psi: 0.016, ks_statistic: 0.05, reference_missing_rate: 0, current_missing_rate: 0, missing_rate_change: 0, reference_mean: 400, current_mean: 410, bins: [] }],
  predictions: [{ model_id: "late_delivery", task_type: "binary_classification", status: "alert", production_ready: false, score_column: "probability", score_distribution: { feature: "x", declared_kind: "numeric", kind: "numeric", status: "alert", reasons: [], psi: 2.4, bins: [{ lower: null, upper: 0.1, reference_share: 0.5, current_share: 0.9, reference_count: 1, current_count: 1 }] },
      reference_summary: { mean: 0.1 }, current_summary: { mean: 0.05 }, alert_rate: { threshold: 0.04, reference: 0.857, current: 0.268, absolute_change: -0.589, relative_change: -0.69, status: "alert" } },
    { model_id: "delivery_duration", task_type: "regression", status: "alert", production_ready: false, score_column: "predicted_days", score_distribution: { feature: "y", declared_kind: "numeric", kind: "numeric", status: "alert", reasons: [], psi: 0.7, bins: [] },
      reference_summary: { mean: 15.1 }, current_summary: { mean: 10.4 }, mean_shift_days: { shift: -4.69, status: "alert" } }],
  performance: { status: "no_ground_truth", reason: "historical replay: no live outcomes." }, model_limitations: {}, interpretation: ["Drift is not accuracy."] };

const DELIVERY_PERF = { model_id: "delivery_duration", source: "x", status: "experimental", production_ready: false, limitations: ["Explains little variance (R2 0.12) (D-52)."], output_contract: null, training: null, reserved_test_window: "consumed",
  evaluation: { cross_validation_development: { MAE: 5.276, baseline_median_MAE: 6.678 }, out_of_fold_error_profile: { within_3_days_pct: 43.5, within_7_days_pct: 78.3 }, reserved_test_existing: { MAE: 3.897, baseline_median_MAE: 4.878 } } };
const LATE_PERF = { model_id: "late_delivery", source: "x", status: "experimental", production_ready: false, limitations: ["Below baseline on the reserved test: ROC-AUC 0.42 (D-51)"], output_contract: null, training: null, reserved_test_window: "consumed",
  evaluation: { reserved_test_existing: { ROC_AUC: 0.42, AP: 0.031, Precision: 0.032, Recall: 0.153, Alert_Rate: 0.1755, baseline: { ROC_AUC: 0.5, AP: 0.036 } } } };

describe("Layout", () => {
  it("shows one subtle Historical Data Demo indicator and no experimental banner", async () => {
    mockApi([[/\/ready/, { status: "ready" }]]);
    render(<MemoryRouter><Routes><Route element={<Layout />}><Route index element={<div>page</div>} /></Route></Routes></MemoryRouter>);
    expect(screen.getAllByText("Historical Data Demo")).toHaveLength(1);
    expect(screen.queryByText(/EXPERIMENTAL/)).toBeNull();
    expect(screen.queryByText(/production/i)).toBeNull();
    await waitFor(() => expect(screen.queryByTestId("connection")).toBeNull());      // nothing shown while the backend is healthy
  });
  it("credits the dataset and its licence in the footer", async () => {
    mockApi([[/\/ready/, { status: "ready" }]]);
    render(<MemoryRouter><Routes><Route element={<Layout />}><Route index element={<div>page</div>} /></Route></Routes></MemoryRouter>);
    const footer = screen.getByRole("contentinfo");
    expect(footer).toHaveTextContent(/Olist Brazilian E-Commerce Public Dataset/);
    expect(within(footer).getByRole("link", { name: "CC BY-NC-SA 4.0" })).toHaveAttribute("href", "https://creativecommons.org/licenses/by-nc-sa/4.0/");
    expect(footer).toHaveTextContent(/Non-commercial demonstration/);
  });
  it("only mentions the connection when the data service is unavailable", async () => {
    mockApi([[/\/ready/, () => ({ status: 503, body: { status: "loading" } })]]);
    render(<MemoryRouter><Routes><Route element={<Layout />}><Route index element={<div>page</div>} /></Route></Routes></MemoryRouter>);
    expect(await screen.findByTestId("connection")).toHaveTextContent(/getting things ready/i);
  });
});

describe("Overview", () => {
  const routes: any[] = [[/\/api\/v1\/meta/, META], [/examples\/facets/, { states: [], categories: [], months: ["2016-09", "2018-05"], total: 79780, multi_seller: 1, cold_start_seller: 1, distance_missing: 1 }],
    [/sellers\/segments/, { eligible_sellers: 498, clusters: [{}, {}, {}], model: { min_delivered_orders: 30 } }], [/monitoring\/report/, REPORT]];
  it("is a business overview with a highlight, no warnings or internal ids", async () => {
    mockApi(routes);
    const { container } = renderAt(<Overview />);
    expect(await screen.findByText("79,780")).toBeInTheDocument();
    expect(await screen.findByLabelText("highlight")).toHaveTextContent(/fell by about 4\.7 days/);
    expect(screen.getByText("Late delivery risk")).toBeInTheDocument();
    noJargon(container);
  });
  it("takes tool names, descriptions and period labels from the API, not from the interface", async () => {
    const meta = { ...META, tools: TOOLS.map(t => (t.model_id === "late_delivery" ? { ...t, title: "Parcel lateness watch", description: "Custom description from the API." } : t)) };
    const report = { ...REPORT, windows: { reference: { ...REPORT.windows.reference, label: "Q1 2019" }, current: { ...REPORT.windows.current, label: "Q3 2019" } } };
    mockApi([[/\/api\/v1\/meta/, meta], [/examples\/facets/, { states: [], categories: [], months: ["2019-01", "2019-09"], total: 5, multi_seller: 0, cold_start_seller: 0, distance_missing: 0 }],
      [/sellers\/segments/, { eligible_sellers: 7, clusters: [{}, {}], model: { min_delivered_orders: 12 } }], [/monitoring\/report/, report]]);
    renderAt(<Overview />);
    expect(await screen.findByText("Parcel lateness watch")).toBeInTheDocument();
    expect(screen.getByText("Custom description from the API.")).toBeInTheDocument();
    expect(await screen.findByLabelText("highlight")).toHaveTextContent(/between Q1 2019 and Q3 2019/);
    expect(screen.getByText("12 or more delivered orders")).toBeInTheDocument();
    expect(screen.getByText("2019-01 to 2019-09")).toBeInTheDocument();
    expect(screen.queryByText(/Jan–Feb|January/)).toBeNull();
  });
  it("shows a friendly retry when the data service is down", async () => {
    mockApi([[/.*/, () => ({ status: 503, body: { error: { type: "not_ready", message: "still loading models", issues: [] } } })]]);
    renderAt(<Overview />);
    expect((await screen.findAllByRole("alert"))[0]).toHaveTextContent(/isn't available right now/);
    expect(screen.getAllByRole("button", { name: "Try again" }).length).toBeGreaterThan(0);
  });
});

const RAW = { order_id: "o1abcdef12345", order_purchase_timestamp: "2018-03-01T10:00:00", customer_zip_code_prefix: "01046", customer_state: "SP", items: [{ product_id: "p1", seller_id: "s1", price: 10, freight_value: 2, order_item_id: 1 }] };
const PRED = (neg: boolean) => ({ order_id: "o1abcdef12345", features: { price_total: 10, hist_seller_mean_days: null, customer_state: "SP", same_state: 1 }, status: "experimental", production_ready: false,
  disclaimer: "Illustrative prediction on a historical order.", history_horizon: "2018-06-01 00:00:00",
  flags: { negative_prediction: neg, unseen_categories: {}, cold_start_seller_history: true, distance_missing: false },
  predictions: { delivery_duration: { model_id: "delivery_duration", label: "Delivery duration (days)", model_version: "0.1.0", production_ready: false, predicted_days: neg ? -0.0945 : 8.8, negative_prediction: neg, unit: "days" },
    late_delivery: { model_id: "late_delivery", label: "Late-delivery risk", model_version: "0.1.0", production_ready: false, probability: 0.023, threshold: 0.04, alert: false, calibrated: false },
    customer_dissatisfaction: { model_id: "customer_dissatisfaction", label: "Customer dissatisfaction risk", model_version: "0.1.0", production_ready: false, probability: 0.26, threshold: 0.13, alert: true, calibrated: false } } });
const ORDER_ROUTES = (neg: boolean, onPredict?: (b: any) => void): any[] => [
  [/\/api\/v1\/meta/, META],
  [/examples\/facets/, { states: ["SP"], categories: ["toys"], months: ["2018-03"], total: 1, multi_seller: 0, cold_start_seller: 1, distance_missing: 0 }],
  [/models\/delivery_duration\/performance/, DELIVERY_PERF],
  [/orders\/examples\/o1abcdef12345/, { raw_order: RAW, recorded_outcome: { delivery_days: 7.1, late: 0, poor_review: 0, caution: "in-sample" } }],
  [/orders\/examples\?/, { total: 1, limit: 12, offset: 0, scope: "x", items: [{ order_id: "o1abcdef12345", purchase_ts: "2018-03-01 10:00:00", customer_state: "SP", seller_state_primary: "SP", category_primary: "toys", price_total: 10, freight_total: 2, n_items: 1, n_sellers: 1, multi_seller: false, cold_start_seller: true, distance_missing: 0 }] }],
  [/orders\/predict/, (_u: string, init?: RequestInit) => { onPredict?.(JSON.parse(String(init?.body))); return { body: PRED(neg) }; }],
];

describe("Order Intelligence", () => {
  it("one click on an order sends the RAW order to the backend and answers in plain language", async () => {
    let sent: any = null;
    mockApi(ORDER_ROUTES(false, b => (sent = b)));
    const { container } = renderAt(<Orders />);
    await userEvent.click(await screen.findByText(/o1abcdef/));
    const late = await screen.findByTestId("pred-late_delivery");
    expect(within(late).getByText("Typical risk")).toBeInTheDocument();
    expect(within(screen.getByTestId("pred-customer_dissatisfaction")).getByText("Higher risk")).toBeInTheDocument();
    expect(within(screen.getByTestId("pred-delivery_duration")).getByText(/8\.8/)).toBeInTheDocument();
    expect(within(screen.getByTestId("pred-delivery_duration")).getByText(/off by about 5 days/)).toBeInTheDocument();
    expect(Object.keys(sent).sort()).toEqual(["customer_state", "customer_zip_code_prefix", "items", "order_id", "order_purchase_timestamp"]);
    expect(screen.getByText(/little delivery history/)).toBeInTheDocument();
    noJargon(container);
  });
  it("gives a contextual explanation where a score could mislead, linking to Model Limitations", async () => {
    mockApi(ORDER_ROUTES(false));
    renderAt(<Orders />, "/orders?example=o1abcdef12345");
    const late = await screen.findByTestId("pred-late_delivery");
    expect(within(late).getByText(/no better than chance/)).toBeInTheDocument();
    expect(within(late).getByRole("link", { name: "Learn more" })).toHaveAttribute("href", "/performance?view=limitations&model=late_delivery");
    expect(within(screen.getByTestId("pred-customer_dissatisfaction")).getByText(/modestly informative/)).toBeInTheDocument();
  });
  it("keeps technical detail behind a closed section and never calls a score a percentage chance", async () => {
    mockApi(ORDER_ROUTES(false));
    renderAt(<Orders />, "/orders?example=o1abcdef12345");
    const late = await screen.findByTestId("pred-late_delivery");
    expect(late.textContent).not.toMatch(/%/);
    const how = within(late).getByText("How is this worked out?").closest("details")!;
    expect(how).not.toHaveAttribute("open");
    expect(how.textContent).toMatch(/not an exact chance/);
    expect(screen.getByText("What the tools looked at").closest("details")).not.toHaveAttribute("open");
  });
  it("flags a negative estimate without changing it", async () => {
    mockApi(ORDER_ROUTES(true));
    renderAt(<Orders />, "/orders?example=o1abcdef12345");
    expect(await screen.findByText(/below zero days \(-0\.095\)/)).toBeInTheDocument();
    expect(screen.getByTestId("pred-delivery_duration")).toHaveTextContent("-0.1");
  });
  it("lets the user edit the order and shows validation problems kindly", async () => {
    mockApi([...ORDER_ROUTES(false).slice(0, 5), [/orders\/predict/, () => ({ status: 422, body: { error: { type: "invalid_raw_order", message: "unexpected order fields", issues: [{ problem: "price must be > 0", field: "price" }] } } })]]);
    renderAt(<Orders />, "/orders?example=o1abcdef12345");
    await screen.findByText("Edit order details and re-run");
    fireEvent.change(screen.getByLabelText("price 1"), { target: { value: "0" } });
    await userEvent.click(screen.getByRole("button", { name: "Re-run estimates" }));
    expect((await screen.findAllByRole("alert"))[0]).toHaveTextContent(/price must be > 0/);
  });
});

describe("Model Performance", () => {
  const routes: any[] = [[/models\/delivery_duration\/performance/, DELIVERY_PERF], [/models\/late_delivery\/performance/, LATE_PERF], [/\/api\/v1\/models$/, []], [/\/api\/v1\/meta/, META]];
  it("explains results in plain language and hides technical metrics until asked", async () => {
    mockApi(routes);
    const { container } = renderAt(<Performance />, "/performance?model=late_delivery");
    expect(await screen.findByText(/did worse than a simple guess/)).toBeInTheDocument();
    expect(screen.getByText(/Keep in mind/).closest("p")).toHaveTextContent(/worse than a simple guess/);
    expect(screen.getByText("Show technical details").closest("details")).not.toHaveAttribute("open");
    noJargon(container.querySelector(".insight") as HTMLElement);
  });
  it("shows the delivery estimate error against a simple guess", async () => {
    mockApi(routes);
    renderAt(<Performance />);
    expect(await screen.findByText(/off by/)).toHaveTextContent(/5\.3 days.*6\.7 days/);
  });
  it("has a dedicated Model Limitations section that gathers every limitation, in plain language", async () => {
    mockApi(routes);
    const { container } = renderAt(<Performance />, "/performance?view=limitations");
    expect(await screen.findByText("Historical data only")).toBeInTheDocument();
    for (const l of LIMS) expect(screen.getByText(l.title)).toBeInTheDocument();
    expect(screen.getByText("Late-delivery risk is not reliable")).toBeInTheDocument();
    expect(screen.getByText(/Technical notes recorded with each model/).closest("details")).not.toHaveAttribute("open");
    noJargon(container.querySelector(".lim")!.parentElement!.parentElement as HTMLElement);
  });
  it("sanitises internal decision ids from recorded notes", () => {
    expect(plain("Explains little variance (D-52)")).toBe("Explains little variance");
    expect(plain("Look-ahead D-65 remains")).toBe("Look-ahead remains");
    expect(plain("see D-51, D-53 and D-54.")).not.toMatch(/D-\d/);
  });
});

describe("Model Monitoring", () => {
  it("speaks about change, not statistics, and shows the like-for-like order counts", async () => {
    mockApi([[/\/api\/v1\/meta/, META], [/monitoring\/report/, REPORT]]);
    const { container } = renderAt(<Monitoring />);
    expect(await screen.findByText(/changed noticeably/)).toBeInTheDocument();
    expect(screen.getByText("13,914 → 13,787")).toBeInTheDocument();
    expect(screen.getAllByText("Large change").length).toBeGreaterThan(0);
    expect(screen.getByRole("table", { name: "input changes" })).toHaveTextContent("Recent late-delivery rate, all orders");
    expect(container.textContent).toMatch(/85\.7%|86%/);
    expect(container.textContent).not.toMatch(/<\/?b>/);                        // the highlight sentence renders real emphasis, not markup text
    expect(container.textContent).not.toMatch(/PSI|\bKS\b|D-\d|production/);
  });
  it("re-requests the report with the chosen sensitivity and rejects an inverted pair", async () => {
    const f = mockApi([[/\/api\/v1\/meta/, META], [/monitoring\/report/, REPORT]]);
    renderAt(<Monitoring />);
    await screen.findByText(/changed noticeably/);
    await userEvent.click(screen.getByText("Adjust sensitivity"));
    fireEvent.change(screen.getByLabelText("psi_warn"), { target: { value: "0.3" } });
    expect(screen.getByRole("button", { name: "Apply" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("psi_alert"), { target: { value: "0.6" } });
    await userEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(f.mock.calls.some(c => String(c[0]).includes("psi_warn=0.3") && String(c[0]).includes("psi_alert=0.6"))).toBe(true));
  });
  it("filters the input table by change level", async () => {
    mockApi([[/\/api\/v1\/meta/, META], [/monitoring\/report/, REPORT]]);
    renderAt(<Monitoring />);
    await screen.findByRole("table", { name: "input changes" });
    await userEvent.selectOptions(screen.getByLabelText("status filter"), "ok");
    const t = screen.getByRole("table", { name: "input changes" });
    expect(t).toHaveTextContent("Distance seller → customer");
    expect(within(t).queryByText(/Recent late-delivery rate, all orders/)).toBeNull();
  });
});

describe("Registry and sellers", () => {
  it("explains a missing registry overview kindly", async () => {
    mockApi([[/registry/, { available: false, reason: "no snapshot found", models: [] }]]);
    renderAt(<Registry />);
    expect(await screen.findByText(/hasn't been generated yet/)).toBeInTheDocument();
  });
  it("keeps release versions apart from registration counts and hides fingerprints", async () => {
    mockApi([[/\/api\/v1\/meta/, META], [/registry/, { available: true, generated_at: "2026-12-21T10:00:00+00:00", source: "s", mlflow_version: "3.19.0", note: "n", explanation: "e", project_versions: { late_delivery: "0.1.0" },
      models: [{ name: "late_delivery", description: null, tags: {}, aliases: {}, versions: [{ registry_version: "1", status: "READY", run_id: "e087f4450fe74ae7", run_name: "r", run_status: "FINISHED", tags: { production_ready: "false" }, aliases: [], has_signature: true, carries_project_code: true, project_model_version: "0.1.0", artifact_sha256: "d144d7ed2497", run_type: "historical_import", created: "2026-12-21T10:36:00+00:00" }] }] }]]);
    renderAt(<Registry />);
    expect(await screen.findByText("Late delivery risk")).toBeInTheDocument();
    const table = screen.getByRole("table", { name: "late_delivery versions" });
    expect(table).toHaveTextContent("v1"); expect(table).toHaveTextContent("0.1.0"); expect(table).toHaveTextContent("Ready");
    expect(table.textContent).not.toMatch(/d144d7ed|e087f445|production_ready/);
    expect(screen.getByText("Technical details").closest("details")).not.toHaveAttribute("open");
  });
  it("shows ungrouped sellers plainly", async () => {
    const seg = { snapshot: "2018-06-01", in_sample: false, eligible_sellers: 1, ineligible_sellers: 1, clusters: [{ cluster_id: 0, segment: "Reliable Lower-Volume Sellers", size: 1, share_of_eligible: 1, feature_means: {}, feature_medians: {}, relative_to_overall: {} }], feature_names: [], model: { production_ready: false, stored_metrics: { silhouette: 0.163, temporal_ARI: 0.58 }, min_delivered_orders: 30 }, status: "experimental", production_ready: false, caution: "c" };
    mockApi([[/sellers\/snapshots/, [{ snapshot: "2018-06-01", description: "d", sellers: 2, eligible: 1, in_sample_for_model: false }, { snapshot: "2018-03-01", description: "d", sellers: 2, eligible: 1, in_sample_for_model: true }]], [/sellers\/segments/, seg],
      [/api\/v1\/sellers\?/, { snapshot: "2018-06-01", total: 1, limit: 12, offset: 0, items: [{ seller_id: "abcdef1234567890", seller_state: "SP", orders: 10, delivered_orders: 9, revenue: 100, avg_price: 10, late_rate: 0.1, mean_days: 10, low_score_rate: 0.1, eligible_for_segmentation: false, cluster_id: null, segment: null }] }]]);
    const { container } = renderAt(<Sellers />);
    expect(await screen.findByText("not grouped yet")).toBeInTheDocument();
    expect(await screen.findByText(/used to build the groups/)).toBeInTheDocument();
    expect(screen.queryByText("0.163")).toBeNull();                       // scientific scores live under Model Limitations, not on this page
    noJargon(container);
  });
});
