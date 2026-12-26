import React from "react";
import ReactDOM from "react-dom/client";
import { HashRouter } from "react-router-dom";
import App from "./App";
import { ThemeProvider } from "./theme";
import { CatalogProvider } from "./catalog";
import "@fontsource-variable/cormorant-garamond/wght.css";
import "@fontsource-variable/plus-jakarta-sans/wght.css";
import "@fontsource-variable/jetbrains-mono/wght.css";
import "./styles.css";

ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><ThemeProvider><CatalogProvider><HashRouter><App /></HashRouter></CatalogProvider></ThemeProvider></React.StrictMode>);
