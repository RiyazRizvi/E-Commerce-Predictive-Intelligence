import { Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import Overview from "./pages/Overview";
import Orders from "./pages/Orders";
import Sellers from "./pages/Sellers";
import Performance from "./pages/Performance";
import Monitoring from "./pages/Monitoring";
import Registry from "./pages/Registry";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Overview />} />
        <Route path="orders" element={<Orders />} />
        <Route path="sellers" element={<Sellers />} />
        <Route path="performance" element={<Performance />} />
        <Route path="monitoring" element={<Monitoring />} />
        <Route path="registry" element={<Registry />} />
        <Route path="*" element={<div className="card">Page not found.</div>} />
      </Route>
    </Routes>
  );
}
