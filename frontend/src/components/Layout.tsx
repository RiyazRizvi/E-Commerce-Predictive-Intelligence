import { NavLink, Outlet } from "react-router-dom";
import { useEffect, useState } from "react";
import { get } from "../api/client";
import { Icon, IconName } from "./Icon";
import { useTheme } from "../theme";

const NAV: [string, string, IconName, string][] = [
  ["/", "Overview", "home", "indigo"], ["/orders", "Order Intelligence", "box", "teal"], ["/sellers", "Seller Intelligence", "store", "berry"],
  ["/performance", "Model Performance", "gauge", "amber"], ["/monitoring", "Model Monitoring", "pulse", "coral"], ["/registry", "Model Registry", "layers", "slate"],
];

export default function Layout() {
  const [ready, setReady] = useState<"checking" | "ready" | "loading" | "down">("checking");
  const { mode, toggle } = useTheme();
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
      <header className="topbar">
        <div className="topbar-in">
          <div className="brand"><span className="logo"><Icon name="parcel" size={20} /></span><div><strong>E-Commerce</strong><span>Predictive Intelligence</span></div></div>
          <nav aria-label="Primary">{NAV.map(([to, label, icon, accent]) => (
            <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => `navlink accent-${accent}${isActive ? " active" : ""}`}><Icon name={icon} size={17} /><span>{label}</span></NavLink>))}</nav>
          <div className="topbar-right">
            <span className="demo-chip" title="All figures come from past orders in a public dataset">Historical Data Demo</span>
            <button className="icon-btn" onClick={toggle} aria-label={mode === "light" ? "Switch to dark theme" : "Switch to light theme"} title="Switch theme"><Icon name={mode === "light" ? "moon" : "sun"} size={18} /></button>
          </div>
        </div>
        {ready !== "ready" && ready !== "checking" && <div className={`conn conn-${ready}`} data-testid="connection">{ready === "down" ? "Data service unavailable" : "Getting things ready…"}</div>}
      </header>
      <main className="content"><Outlet /></main>
      <footer className="footer">Data: <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce" target="_blank" rel="noreferrer">Olist Brazilian E-Commerce Public Dataset</a> (2016–2018), licensed <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noreferrer">CC BY-NC-SA 4.0</a>. Non-commercial demonstration.</footer>
    </div>
  );
}
