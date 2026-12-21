/** Plain-language names for the interface. These are display labels only; every value shown still comes from the backend. */
export const MODEL_TITLE: Record<string, string> = {
  delivery_duration: "Delivery time estimate", late_delivery: "Late delivery risk", customer_dissatisfaction: "Unhappy customer risk", seller_segmentation: "Seller groups",
};
export const MODEL_BLURB: Record<string, string> = {
  delivery_duration: "Estimates how many days an order will take to reach the customer, from the moment it is placed.",
  late_delivery: "Flags orders that may arrive after the date promised to the customer.",
  customer_dissatisfaction: "Flags orders whose customer is more likely to leave a poor review.",
  seller_segmentation: "Groups established sellers by size, speed and service quality.",
};

export const FEATURE_LABEL: Record<string, string> = {
  price_total: "Order value", freight_total: "Shipping cost", freight_to_price: "Shipping cost relative to order value", n_items: "Number of items", n_products: "Number of different products",
  weight_total_g: "Total weight (g)", volume_total_cm3: "Total volume (cm³)", longest_side_max_cm: "Longest item side (cm)", weight_incomplete: "Some item weights unknown",
  category_primary: "Main product category", customer_state: "Customer state", seller_state_primary: "Seller state", same_state: "Seller and customer in same state",
  distance_primary_km: "Distance seller → customer (km)", distance_missing: "Distance unknown", purchase_weekday: "Day of week", purchase_hour: "Hour of day",
  hist_seller_mean_days: "Seller's recent average delivery time (days)", hist_seller_late_rate: "Seller's recent late-delivery rate", hist_seller_low_rate: "Seller's recent share of poor reviews",
  hist_seller_n_prior: "Seller's past deliveries on record", hist_seller_orders_placed: "Seller's past orders on record", hist_seller_delivery_missing: "Seller has little delivery history",
  hist_seller_review_missing: "Seller has little review history", sys_trailing_late_rate: "Recent late-delivery rate, all orders (last 14 days)",
  sys_trailing_log_days: "Recent delivery time, all orders (last 14 days)", sys_missing: "Too few recent deliveries to measure", state_trailing_late_rate: "Recent late-delivery rate in the customer's state (last 28 days)",
  state_missing: "Too few recent deliveries in the state",
};
export const featureLabel = (n: string) => FEATURE_LABEL[n] ?? n.replace(/_/g, " ");

export const FEATURE_GROUP = (n: string): string =>
  /^(hist_|sys_|state_)/.test(n) ? "Seller and delivery track record" : /(state|distance|same_state|weekday|hour)/.test(n) ? "Where and when" : "The order itself";

export const CHANGE_LABEL: Record<string, string> = { ok: "Stable", warn: "Some change", alert: "Large change", insufficient_data: "Not enough data" };

/** Remove internal decision references such as "(D-65)" from text that originates in model records. */
export const plain = (s: string) => s.replace(/\s*[(\[]?\bD-\d+(?:\s*(?:,|and|\.\.)\s*D?-?\d+)*[)\]]?/g, "").replace(/\s{2,}/g, " ").replace(/\s+([.,;])/g, "$1").trim();

export const humanize = (k: string) => k.replace(/_/g, " ");
