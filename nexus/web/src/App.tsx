import { useEffect, useState } from "react";
import { BookOpen, Compass, Download, FlaskConical, Palette, ShieldCheck } from "lucide-react";
import {
  fetchApiBundleSnapshot,
  fetchApiHealth,
  isApiModeEnabled,
  postApiExportMarkdown,
  type ApiHealthPayload,
} from "./api/client";
import { MOCK_BUNDLE, type NexusBundleData } from "./mock/bundleLoader";
import {
  CommandCenterView,
  DesignGalleryView,
  DiscoveriesView,
  LabSummaryView,
  LandingView,
  SimulatorView,
} from "./views/Views";
import { WidgetCard } from "./design/Primitives";

const ROUTES = [
  { path: "/", label: "Entry" },
  { path: "/command", label: "Command" },
  { path: "/lab/discoveries", label: "Discoveries" },
  { path: "/lab/features", label: "Features" },
  { path: "/lab/models", label: "Models" },
  { path: "/lab/archetypes", label: "Archetypes" },
  { path: "/lab/errors", label: "Errors" },
  { path: "/lab/calibration", label: "Calibration" },
  { path: "/lab/operating", label: "Operating" },
  { path: "/lab/validity", label: "Validity" },
  { path: "/sim", label: "Simulator" },
  { path: "/report", label: "Report" },
  { path: "/design", label: "Design" },
  { path: "/about", label: "About" },
];

function parseBrowserRoute(rawPath: string): {
  route: string;
  discoveryId: string | null;
  notFoundPath: string | null;
} {
  const m = rawPath.match(/^\/lab\/discoveries\/(D\d{3})$/);
  if (m) return { route: "/lab/discoveries", discoveryId: m[1], notFoundPath: null };
  const known = ROUTES.some((r) => r.path === rawPath);
  return { route: known ? rawPath : "/", discoveryId: null, notFoundPath: known ? null : rawPath };
}

export function App({ initialRoute }: { initialRoute?: string }) {
  const initialParsed = parseBrowserRoute(
    initialRoute ?? (typeof window !== "undefined" ? window.location.pathname : "/")
  );
  const apiMode = isApiModeEnabled();
  const [route, setRoute] = useState(initialParsed.route);
  const [notFoundPath, setNotFoundPath] = useState<string | null>(initialParsed.notFoundPath);
  const [selectedDiscovery, setSelectedDiscovery] = useState<string | null>(
    initialParsed.discoveryId ?? "D001"
  );
  const [bookmarks, setBookmarks] = useState<string[]>(["D001"]);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [motionMode, setMotionMode] = useState<"full" | "reduced">("reduced");
  const [webglSafe, setWebglSafe] = useState(false);
  const [apiConnected, setApiConnected] = useState(false);
  const [apiHealth, setApiHealth] = useState<ApiHealthPayload | null>(null);
  const [apiBundle, setApiBundle] = useState<NexusBundleData | null>(null);
  const [apiHealthError, setApiHealthError] = useState<string | null>(null);
  const [exportedMd, setExportedMd] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-motion", motionMode);
    document.documentElement.setAttribute("data-webgl-safe", String(webglSafe));
  }, [theme, motionMode, webglSafe]);

  useEffect(() => {
    if (!apiMode) {
      setApiConnected(false);
      setApiHealth(null);
      setApiBundle(null);
      setApiHealthError(null);
      return;
    }
    const ctrl = new AbortController();
    fetchApiHealth("/api/v1", ctrl.signal)
      .then((health) => {
        if (ctrl.signal.aborted) return;
        setApiConnected(true);
        setApiHealth(health);
        setApiHealthError(null);
        return fetchApiBundleSnapshot("/api/v1", ctrl.signal, health);
      })
      .then((snap) => {
        if (!ctrl.signal.aborted && snap) {
          setApiBundle(snap.bundle);
          if (snap.failedCount > 0) {
            setApiHealthError(`${snap.failedCount} API endpoint(s) fell back to bundled snapshot`);
          }
        }
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setApiConnected(false);
          setApiHealth(null);
          setApiBundle(null);
          setApiHealthError(err instanceof Error ? err.message : "API unavailable");
        }
      });
    return () => {
      ctrl.abort();
    };
  }, [apiMode]);

  useEffect(() => {
    if (bookmarks.length === 0) {
      setExportedMd(null);
      setExportError(null);
      return;
    }
    if (!apiMode || route !== "/report") return;
    setExportedMd(null);
    const ctrl = new AbortController();
    postApiExportMarkdown(bookmarks.slice(0, 20), "/api/v1", ctrl.signal)
      .then((txt) => {
        if (!ctrl.signal.aborted) {
          setExportedMd(txt);
          setExportError(null);
        }
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setExportedMd(null);
          setExportError(err instanceof Error ? err.message : "Markdown export request failed");
        }
      });
    return () => {
      ctrl.abort();
    };
  }, [apiMode, route, bookmarks]);

  useEffect(() => {
    if (initialRoute) return;
    const onPop = () => {
      const parsed = parseBrowserRoute(window.location.pathname);
      setRoute(parsed.route);
      setNotFoundPath(parsed.notFoundPath);
      if (parsed.discoveryId) setSelectedDiscovery(parsed.discoveryId);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [initialRoute]);

  const navigate = (nextPath: string, discoveryId?: string) => {
    setRoute(nextPath);
    setNotFoundPath(null);
    if (discoveryId) setSelectedDiscovery(discoveryId);
    if (!initialRoute && typeof window !== "undefined" && window.history?.pushState) {
      const browserUrl = (discoveryId ? `/lab/discoveries/${discoveryId}` : nextPath) + window.location.search;
      if (window.location.pathname + window.location.search !== browserUrl) {
        window.history.pushState(null, "", browserUrl);
      }
    }
  };

  const toggleBookmark = (id: string) => {
    setBookmarks((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const activeBundle = apiMode && apiBundle ? apiBundle : MOCK_BUNDLE;

  const fallbackMd = activeBundle.discoveries
    .filter((d) => bookmarks.includes(d.discovery_id))
    .map(
      (d) =>
        `## ${d.discovery_id}: ${d.title} [${d.status}]\n- Question: ${d.question}\n- Caveat: ${d.caveat}`
    )
    .join("\n\n");

  const activeMd = bookmarks.length > 0 && apiMode && exportedMd ? exportedMd : fallbackMd;

  const downloadMarkdown = () => {
    const blob = new Blob([activeMd || "# NEXUS Empty Export\n"], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "nexus_report_export.md";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const renderMain = () => {
    if (route === "/") {
      return (
        <LandingView
          bundle={activeBundle}
          apiHealth={apiHealth}
          webglSafe={webglSafe}
          theme={theme}
          motionMode={motionMode}
          onNavigate={(p) => navigate(p)}
        />
      );
    }
    if (route === "/design") {
      return (
        <DesignGalleryView
          motionMode={motionMode}
          onToggleMotion={() => setMotionMode((m) => (m === "full" ? "reduced" : "full"))}
        />
      );
    }
    if (route === "/command") {
      return (
        <CommandCenterView
          bundle={activeBundle}
          apiHealth={apiHealth}
          onSelectDiscovery={(id) => navigate("/lab/discoveries", id)}
        />
      );
    }
    if (route === "/lab/discoveries") {
      return (
        <DiscoveriesView
          bundle={activeBundle}
          selectedId={selectedDiscovery}
          bookmarks={bookmarks}
          onSelectId={(id) => navigate("/lab/discoveries", id)}
          onToggleBookmark={toggleBookmark}
        />
      );
    }
    if (route === "/sim") return <SimulatorView apiMode={apiMode} bundle={activeBundle} />;
    if (route === "/report") {
      return (
        <WidgetCard
          title="Markdown Report Export Preview"
          question="What content will be exported from bookmarked findings?"
          source={apiMode && exportedMd ? "/api/v1/report/export" : "discoveries.json (client preview)"}
        >
          {apiMode && exportError && (
            <div
              role="alert"
              className="mb-3 rounded-lg px-3 py-2 text-xs"
              style={{ backgroundColor: "var(--nx-glass)", border: "1px solid var(--nx-amber)", color: "var(--nx-amber)" }}
            >
              API export unavailable ({exportError}); showing client preview fallback.
            </div>
          )}
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span style={{ color: "var(--nx-text-2)" }}>
              Bookmarked findings: <strong className="nx-mono">{bookmarks.length}</strong>
            </span>
            <button
              type="button"
              onClick={downloadMarkdown}
              className="nx-focus inline-flex min-h-[44px] items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium"
              style={{ backgroundColor: "var(--nx-cyan)", color: "var(--nx-on-accent)" }}
            >
              <Download size={14} aria-hidden="true" />
              <span>Download Markdown</span>
            </button>
          </div>
          <pre className="overflow-x-auto rounded-lg p-3 text-xs nx-mono" style={{ backgroundColor: "var(--nx-glass)" }}>
            {activeMd || "Select discoveries to preview export."}
          </pre>
        </WidgetCard>
      );
    }
    return (
      <LabSummaryView
        route={route}
        bookmarks={bookmarks}
        bundle={activeBundle}
        webglSafe={webglSafe}
        theme={theme}
        motionMode={motionMode}
      />
    );
  };

  return (
    <div className="min-h-screen" style={{ backgroundColor: "var(--nx-bg-0)", color: "var(--nx-text-1)" }}>
      <a
        href="#nexus-main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:px-3 focus:py-2 focus:text-xs"
        style={{ backgroundColor: "var(--nx-cyan)", color: "var(--nx-on-accent)" }}
      >
        Skip to content
      </a>

      <header className="nx-glass md:sticky md:top-0 z-10 px-4 py-3">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <ShieldCheck size={18} style={{ color: "var(--nx-cyan)" }} aria-hidden="true" />
            <span className="font-bold tracking-tight" style={{ fontFamily: "var(--nx-font-display)" }}>
              NEXUS // FRAUD INTELLIGENCE
            </span>
            <span
              className="rounded px-2 py-0.5 text-[11px] nx-mono"
              style={{
                border: "1px solid var(--nx-line)",
                color: apiConnected ? "var(--nx-emerald)" : "var(--nx-amber)",
              }}
            >
              {apiConnected
                ? (apiBundle ? activeBundle.manifest.is_mock : Boolean(apiHealth?.bundle_version.startsWith("0.")))
                  ? "API CONNECTED (MOCK)"
                  : "API CONNECTED"
                : "N1 MOCK BUNDLE"}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <button
              type="button"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1"
              style={{ border: "1px solid var(--nx-line)" }}
            >
              Theme: {theme}
            </button>
            <button
              type="button"
              onClick={() => setMotionMode((m) => (m === "full" ? "reduced" : "full"))}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1"
              style={{ border: "1px solid var(--nx-line)" }}
            >
              Motion: {motionMode}
            </button>
            <button
              type="button"
              onClick={() => setWebglSafe((w) => !w)}
              aria-pressed={webglSafe}
              className="nx-focus min-h-[44px] rounded-lg px-3 py-1"
              style={{
                border: "1px solid var(--nx-line)",
                color: webglSafe ? "var(--nx-amber)" : "var(--nx-cyan)",
              }}
            >
              2D: WebGL Safe: {webglSafe ? "ON" : "OFF"}
            </button>
          </div>
        </div>

        <nav aria-label="Primary sections" className="mx-auto mt-2.5 flex max-w-6xl flex-wrap gap-1.5">
          {ROUTES.map((r) => {
            const active = route === r.path;
            return (
              <button
                key={r.path}
                type="button"
                onClick={() => navigate(r.path)}
                aria-current={active ? "page" : undefined}
                className="nx-focus inline-flex min-h-[44px] items-center gap-1 rounded-lg px-3 py-1 text-xs font-medium"
                style={{
                  border: "1px solid var(--nx-line)",
                  backgroundColor: active ? "var(--nx-bg-1)" : "transparent",
                  color: active ? "var(--nx-cyan)" : "var(--nx-text-2)",
                }}
              >
                {r.path === "/design" && <Palette size={13} aria-hidden="true" />}
                {r.path === "/sim" && <FlaskConical size={13} aria-hidden="true" />}
                {r.path === "/command" && <Compass size={13} aria-hidden="true" />}
                {r.path === "/lab/discoveries" && <BookOpen size={13} aria-hidden="true" />}
                <span>{r.label}</span>
              </button>
            );
          })}
        </nav>
      </header>

      <main id="nexus-main" className="mx-auto max-w-6xl px-4 py-6">
        {notFoundPath && (
          <div
            role="status"
            className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl px-4 py-2.5 text-xs"
            style={{
              backgroundColor: "var(--nx-glass)",
              border: "1px solid var(--nx-amber)",
              color: "var(--nx-amber)",
            }}
          >
            <span>
              Unknown route <code className="nx-mono">{notFoundPath}</code> — showing Entry portal.
            </span>
            <button
              type="button"
              onClick={() => navigate("/")}
              className="nx-focus min-h-[44px] rounded px-3 py-1.5 font-medium"
              style={{ border: "1px solid var(--nx-amber)" }}
            >
              Reset URL
            </button>
          </div>
        )}
        {apiMode && apiHealthError && (
          <div
            role="status"
            className="mb-4 rounded-xl px-4 py-2.5 text-xs"
            style={{
              backgroundColor: "var(--nx-glass)",
              border: "1px solid var(--nx-amber)",
              color: "var(--nx-amber)",
            }}
          >
            NEXUS API health probe failed ({apiHealthError}); serving local N1 mock fallback where needed.
          </div>
        )}
        {renderMain()}
      </main>
    </div>
  );
}
