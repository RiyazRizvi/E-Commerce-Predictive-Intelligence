import { NavLink, Outlet } from "react-router-dom";
import { useEffect, useState } from "react";
import { get } from "../api/client";

const NAV = [
  ["/", "Overview"], ["/orders", "Order Intelligence"], ["/sellers", "Seller Intelligence"], ["/performance", "Model Performance"],
  ["/monitoring", "Model Monitoring"], ["/registry", "Model Registry"],
] as const;

export default function Layout() {
  const [ready, setReady] = useState<"checking" | "ready" | "loading" | "down">("checking");
  useEffect(() => {
    let stop = false;
    const poll = async () => {
      try { const r = await get<{ status: string }>("/ready"); if (!stop) setReady(r.status === "ready" ? "ready" : "loading"); }
      catch (e: any) { if (!stop) setReady(e?.status === 503 ? "loading" : "down"); }
    };
    poll(); const t = setInterval(poll, 15000);
    return () => { stop = true; clearInterval(t); };
  }, []);
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand"><span className="logo">EP</span><div><strong>E-Commerce</strong><br /><span>Predictive Intelligence</span></div></div>
        <nav aria-label="Primary">{NAV.map(([to, label]) => <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => (isActive ? "active" : "")}>{label}</NavLink>)}</nav>
        {ready !== "ready" && <div className={`conn conn-${ready}`} data-testid="connection">{ready === "down" ? "Data service unavailable" : "Getting things ready…"}</div>}
      </aside>
      <div className="main">
        <header className="header"><span className="demo-chip" title="All figures come from past orders in a public dataset">Historical Data Demo</span></header>
        <main className="content"><Outlet /></main>
        <footer className="footer">Based on the public Olist Brazilian e-commerce dataset (2016–2018)</footer>
      </div>
    </div>
  );
}
