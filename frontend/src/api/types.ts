export interface Limitation { id: string; scope: string; severity: "critical" | "warning" | "info"; title: string; text: string; hint?: string; source: string }
export interface Meta {
  project: string; dataset: string; mode: string; statement: string; limitations: Limitation[];
  models: { model_id: string; production_ready: boolean; status: string; version: string }[]; all_experimental: boolean;
  artifact_integrity: Record<string, boolean>;
  tools: { model_id: string; title: string; description: string; icon: string; kind: string }[]; feature_labels: Record<string, string>; seller_labels: Record<string, string>;
  change_labels: Record<string, string>; feature_groups: Record<string, string>;
  scope: { development_orders_with_items: number; example_window: string; reserved_test_window: string; seller_snapshots: Record<string, string>; history_horizon: string; seller_min_delivered_orders: number };
}
export interface ModelSummary {
  model_id: string; name: string | null; task_type: string; project_version: string; status: string; production_ready: boolean; approved_for_operational_decisions: boolean;
  algorithm: string | null; threshold: number | null; n_features: number | null; artifact_sha256: string; artifact_verified: boolean; trained_on_records: number | null; unknowns?: unknown;
}
export interface Performance { model_id: string; source: string; evaluation: Record<string, any>; limitations: string[]; output_contract: Record<string, any> | null; training: Record<string, any> | null; status: string; production_ready: boolean; reserved_test_window: string }
export interface ExampleRow {
  order_id: string; purchase_ts: string; customer_state: string; seller_state_primary: string | null; category_primary: string | null; price_total: number; freight_total: number;
  n_items: number; n_sellers: number; multi_seller: boolean; cold_start_seller: boolean; distance_missing: number;
}
export interface ExamplePage { total: number; limit: number; offset: number; items: ExampleRow[]; scope: string }
export interface Facets { states: string[]; categories: string[]; months: string[]; total: number; multi_seller: number; cold_start_seller: number; distance_missing: number }
export interface RawItem { product_id: string; seller_id: string; price: number; freight_value: number; order_item_id?: number }
export interface RawOrder { order_id: string; order_purchase_timestamp: string; customer_zip_code_prefix: string; customer_state: string; items: RawItem[] }
export interface ExampleDetail { raw_order: RawOrder; recorded_outcome: { delivery_days: number | null; late: number | null; poor_review: number | null; caution: string } }
export interface DeliveryPrediction { model_id: string; label: string; model_version: string; production_ready: boolean; predicted_days: number; negative_prediction: boolean; unit: string }
export interface ClassPrediction { model_id: string; label: string; model_version: string; production_ready: boolean; probability: number; threshold: number; alert: boolean; calibrated: boolean }
export interface OrderResult {
  order_id: string; features: Record<string, number | string | null>;
  predictions: { delivery_duration: DeliveryPrediction; late_delivery: ClassPrediction; customer_dissatisfaction: ClassPrediction };
  flags: { negative_prediction: boolean; unseen_categories: Record<string, { feature: string; value: string }[]>; cold_start_seller_history: boolean; distance_missing: boolean };
  history_horizon: string | null; status: string; production_ready: boolean; disclaimer: string;
}
export interface SellerRow {
  seller_id: string; seller_state: string; orders: number; delivered_orders: number; revenue: number; avg_price: number; late_rate: number | null; mean_days: number | null;
  low_score_rate: number | null; eligible_for_segmentation: boolean; cluster_id: number | null; segment: string | null;
}
export interface SellerPage { snapshot: string; total: number; limit: number; offset: number; items: SellerRow[] }
export interface SnapshotInfo { snapshot: string; description: string; sellers: number; eligible: number; in_sample_for_model: boolean }
export interface ClusterProfile {
  cluster_id: number; segment: string; size: number; share_of_eligible: number; feature_means: Record<string, number | null>;
  feature_medians: Record<string, number | null>; relative_to_overall: Record<string, number | null>;
}
export interface Segments {
  snapshot: string; in_sample: boolean; eligible_sellers: number; ineligible_sellers: number; clusters: ClusterProfile[]; feature_names: string[];
  model: { production_ready: boolean; stored_metrics: Record<string, number>; note?: string; cluster_mapping_stability?: string; min_delivered_orders: number };
  status: string; production_ready: boolean; caution: string;
}
export interface SellerDetail { snapshot: string; profile: Record<string, any>; eligible: boolean; min_delivered_orders: number; cluster_id: number | null; segment: string | null; eligibility_reason: string | null }
export interface Bin { lower: number | null; upper: number | null; missing?: boolean; reference_share: number; current_share: number; reference_count: number; current_count: number }
export interface Level { level: string; reference_share: number; current_share: number }
export interface FeatureDrift {
  feature: string; declared_kind: string; kind: string; status: string; reasons: string[]; psi?: number; ks_statistic?: number | null; ks_p_value?: number | null;
  reference_missing_rate?: number; current_missing_rate?: number; missing_rate_change?: number; reference_mean?: number | null; current_mean?: number | null;
  bins?: Bin[]; levels?: Level[]; new_levels?: string[]; total_variation?: number; js_distance?: number;
}
export interface ModelMonitor {
  model_id: string; task_type: string; status: string; production_ready: boolean; score_column: string; score_distribution: FeatureDrift;
  reference_summary: Record<string, number>; current_summary: Record<string, number>;
  alert_rate?: { threshold: number; reference: number; current: number; absolute_change: number; relative_change: number | null; status: string };
  mean_shift_days?: { shift: number; status: string }; negative_predictions?: { reference: number; current: number; handling: string };
}
export interface WindowInfo { label: string; start: string; end_exclusive: string; orders: number; scorable_orders_with_items: number }
export interface MonitoringReport {
  schema_version: string; mode: string; source: string; windows: { reference: WindowInfo; current: WindowInfo }; config: Record<string, number>;
  summary: { overall_status: string; feature_status_counts: Record<string, number>; n_features: number; top_psi: { feature: string; psi: number; ks_statistic: number | null; status: string }[]; prediction_status: Record<string, string> };
  features: FeatureDrift[]; predictions: ModelMonitor[]; performance: { status: string; reason: string };
  model_limitations: Record<string, { production_ready: boolean; model_version: string; limitations: string[] }>; interpretation: string[];
}
export interface RegistryVersion {
  registry_version: string; status: string; run_id: string; run_name: string | null; run_status: string | null; tags: Record<string, string>; aliases: string[];
  has_signature: boolean | null; carries_project_code: boolean | null; project_model_version: string | null; artifact_sha256: string | null; run_type: string | null; created: string;
}
export interface Registry {
  available: boolean; reason?: string; generated_at?: string; source?: string; mlflow_version?: string; note?: string; explanation?: string;
  models: { name: string; description: string | null; tags: Record<string, string>; aliases: Record<string, string>; versions: RegistryVersion[] }[]; project_versions?: Record<string, string>;
}
