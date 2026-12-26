import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { get } from "../api/client";
import { Icon, IconName } from "./Icon";
import { useTheme } from "../theme";

/** The five primary routes. Model Registry (/registry) stays a live route, linked from the footer. */
const NAV: [string, string, IconName][] = [
  ["/", "Overview", "home"], ["/orders", "Order Intelligence", "box"], ["/sellers", "Seller Intelligence", "store"],
  ["/performance", "Model Performance", "gauge"], ["/monitoring", "Model Monitoring", "pulse"],
];

/** Sliding pill + underline that follows the active link. Measured from the DOM so it adapts to label width and responsive collapsing. */
function useIndicator(pathname: string) {
  const navRef = useRef<HTMLElement>(null);
  const [box, setBox] = useState<{ left: number; width: number } | null>(null);
  useLayoutEffect(() => {
    const measure = () => {
      const el = navRef.current?.querySelector<HTMLElement>(".navlink.active");
      setBox(el ? { left: el.offsetLeft, width: el.offsetWidth } : null);
    };
    measure();
    window.addEventListener("resize", measure);
    const fonts = (document as any).fonts;
    fonts?.ready?.then(measure).catch(() => {});
    return () => window.removeEventListener("resize", measure);
  }, [pathname]);
  return { navRef, box };
}

export default function Layout() {
  const [ready, setReady] = useState<"checking" | "ready" | "loading" | "down">("checking");
  const { mode, toggle } = useTheme();
  const { pathname } = useLocation();
  const { navRef, box } = useIndicator(pathname);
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
          <Link to="/" className="brand" aria-label="E-Commerce Predictive Intelligence, overview"><span className="logo" aria-hidden="true"><svg width="28" height="28" viewBox="0 0 28 28" fill="none" stroke="currentColor" strokeWidth="1.2"><path d="M14 2 26 14 14 26 2 14Z" /><path d="M14 8 20 14 14 20 8 14Z" /><path d="M14 2v6M26 14h-6M14 26v-6M2 14h6" strokeOpacity=".55" /></svg></span><div><strong>E-Commerce</strong><span>Predictive Intelligence</span></div></Link>
          <nav aria-label="Primary" ref={navRef}>
            <span className="nav-pill" aria-hidden="true" style={box ? { left: box.left, width: box.width, opacity: 1 } : { opacity: 0 }} />
            {NAV.map(([to, label, icon]) => (
              <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => `navlink${isActive ? " active" : ""}`} title={label}><Icon name={icon} size={16} /><span>{label}</span></NavLink>))}
          </nav>
          <div className="topbar-right">
            <span className="demo-chip" title="Every figure comes from past orders in a public dataset. Predictions are a replay of historical orders, not live traffic."><span className="full">Historical Data Demo</span><span className="short" aria-hidden="true">Demo</span></span>
            <button className="icon-btn" onClick={toggle} aria-label={mode === "light" ? "Switch to dark theme" : "Switch to light theme"} title={mode === "light" ? "Dark theme" : "Light theme"}><Icon name={mode === "light" ? "moon" : "sun"} size={16} /></button>
          </div>
        </div>
        {ready !== "ready" && ready !== "checking" && <div className={`conn conn-${ready}`} data-testid="connection">{ready === "down" ? "Data service unavailable" : "Getting things ready…"}</div>}
      </header>
      <main className="content"><Outlet /></main>
      <footer className="footer">
        <div className="footer-in">
          <span>Data: <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce" target="_blank" rel="noreferrer">Olist Brazilian E-Commerce Public Dataset</a> (2016–2018), licensed <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noreferrer">CC BY-NC-SA 4.0</a>.</span>
          <span><Link to="/registry">Model Registry</Link> · <Link to="/performance?view=limitations">Model Limitations</Link></span>
        </div>
      </footer>
    </div>
  );
}
