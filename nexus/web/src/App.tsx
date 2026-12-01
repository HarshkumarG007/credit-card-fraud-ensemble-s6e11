import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import { BookOpen, Compass, Download, FlaskConical, Palette, ShieldCheck } from "lucide-react";
import {
  fetchCoreBundleSnapshot,
  fetchRouteBundlePatch,
  getApiBaseUrl,
  postApiExportMarkdown,
  resolveDataMode,
  routeNeedsHydration,
  type ApiHealthPayload,
} from "./api/client";
import { fetchV2Health } from "./api/v2Client";
import { subscribeWakeStatus, type WakeStatus } from "./api/wakeRetry";
import type { NexusBundleData, PartialNexusBundle, SectionErrorMap, SectionStatusMap } from "./types/bundle";
import type { V2HealthResponse } from "./types/v2";
import {
  CommandCenterView,
  DesignGalleryView,
  DiscoveriesView,
  LabSummaryView,
  LandingView,
  SimulatorView,
} from "./views/Views";
import { DataStatusBadge, UnavailablePanel, WidgetCard } from "./design/Primitives";

const GovernanceView = lazy(() =>
  import("./views/V2Centers").then((m) => ({ default: m.GovernanceView }))
);
const QualityView = lazy(() =>
  import("./views/V2Centers").then((m) => ({ default: m.QualityView }))
);
const AuditView = lazy(() =>
  import("./views/V2Centers").then((m) => ({ default: m.AuditView }))
);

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
  { path: "/lab/governance", label: "Governance" },
  { path: "/lab/quality", label: "Quality" },
  { path: "/lab/audit", label: "Audit" },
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

export function App({
  initialRoute,
  initialBundle,
}: {
  initialRoute?: string;
  initialBundle?: NexusBundleData;
}) {
  const initialParsed = parseBrowserRoute(
    initialRoute ?? (typeof window !== "undefined" ? window.location.pathname : "/")
  );
  const modeResolution = resolveDataMode();
  const isFixtureInjection = Boolean(initialBundle);
  const effectiveMode = isFixtureInjection ? "demo" : modeResolution.mode;
  const apiMode = effectiveMode === "api";
  const apiBase = getApiBaseUrl();

  const [route, setRoute] = useState(initialParsed.route);
  const [notFoundPath, setNotFoundPath] = useState<string | null>(initialParsed.notFoundPath);
  const [selectedDiscovery, setSelectedDiscovery] = useState<string | null>(
    initialParsed.discoveryId ?? "D001"
  );
  const [bookmarks, setBookmarks] = useState<string[]>(["D001"]);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [motionMode, setMotionMode] = useState<"full" | "reduced">("reduced");
  const [webglSafe, setWebglSafe] = useState(false);

  const [reloadTick, setReloadTick] = useState(0);
  const [exportRetryTick, setExportRetryTick] = useState(0);

  const [loading, setLoading] = useState(!isFixtureInjection);
  const [apiConnected, setApiConnected] = useState(false);
  const [apiHealth, setApiHealth] = useState<ApiHealthPayload | null>(null);
  const [v2Health, setV2Health] = useState<V2HealthResponse | null>(null);
  const [v2LatencyMs, setV2LatencyMs] = useState<number | null>(null);
  const [bundleState, setBundleState] = useState<PartialNexusBundle | null>(initialBundle ?? null);
  const [sectionErrors, setSectionErrors] = useState<SectionErrorMap>({});
  const [sectionStatuses, setSectionStatuses] = useState<SectionStatusMap>({});
  const [apiHealthError, setApiHealthError] = useState<string | null>(null);

  const [exportedMd, setExportedMd] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [routeLoading, setRouteLoading] = useState<string | null>(null);
  const [wakeStatus, setWakeStatus] = useState<WakeStatus>({ waking: false, attempt: 0, maxAttempts: 3 });

  useEffect(() => subscribeWakeStatus(setWakeStatus), []);

  const triggerReload = useCallback(() => setReloadTick((n) => n + 1), []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-motion", motionMode);
    document.documentElement.setAttribute("data-webgl-safe", String(webglSafe));
  }, [theme, motionMode, webglSafe]);

  useEffect(() => {
    if (initialBundle) {
      setBundleState(initialBundle);
      setLoading(false);
      setApiConnected(false);
      setApiHealth(null);
      setApiHealthError(null);
      setSectionErrors({});
      setSectionStatuses({});
      return;
    }

    const ctrl = new AbortController();
    setLoading(true);

    if (effectiveMode === "demo") {
      if (import.meta.env.VITE_ALLOW_DEMO_MODE !== "true") {
        setBundleState(null);
        setLoading(false);
        setApiHealthError("Demo fixture mode is disabled in production builds.");
        return;
      }
      import("./mock/bundleLoader")
        .then((mod) => {
          if (ctrl.signal.aborted) return;
          setBundleState(mod.MOCK_BUNDLE);
          setApiConnected(false);
          setApiHealth(null);
          setApiHealthError(null);
          setSectionErrors({});
          setLoading(false);
        })
        .catch((err: unknown) => {
          if (ctrl.signal.aborted) return;
          setBundleState(null);
          setLoading(false);
          setApiHealthError(err instanceof Error ? err.message : "Failed to load demo fixture.");
        });
      return () => ctrl.abort();
    }

    fetchV2Health(ctrl.signal)
      .then((v2Res) => {
        if (ctrl.signal.aborted) return;
        const v2 = v2Res.data;
        const resolvedMock = v2Res.isMockHeader ?? v2?.provenance?.is_mock ?? false;
        const health: ApiHealthPayload = {
          status: "ok",
          bundle_version: v2.bundle_version ?? "1.0.0",
          bundle_hash: v2.bundle_hash ?? v2?.provenance?.artifact_hash ?? "",
          gate_version: v2.gate_version ?? "1.2.0",
          uptime_s: v2.uptime_s ?? 0,
          is_mock: v2Res.isMockHeader ?? v2?.provenance?.is_mock ?? null,
          data_status:
            v2Res.dataStatusHeader ??
            v2?.provenance?.data_status ??
            (resolvedMock ? "DEMO" : "DERIVED"),
        };
        setApiConnected(true);
        setApiHealth(health);
        setV2Health(v2);
        setV2LatencyMs(v2Res.latencyMs);
        setApiHealthError(null);
        return fetchCoreBundleSnapshot(apiBase, ctrl.signal, health);
      })
      .then((snap) => {
        if (ctrl.signal.aborted || !snap) return;
        setBundleState(snap.bundle);
        setSectionErrors(snap.errors);
        setSectionStatuses(snap.statuses);
        setLoading(false);
        if (snap.failedCount > 0) {
          setApiHealthError(
            `${snap.failedCount} API endpoint(s) failed — affected views marked UNAVAILABLE without mock fallback.`
          );
        }
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        setApiConnected(false);
        setApiHealth(null);
        setV2Health(null);
        setV2LatencyMs(null);
        setBundleState(null);
        setSectionErrors({});
        setSectionStatuses({});
        setLoading(false);
        setApiHealthError(err instanceof Error ? err.message : "Verified NEXUS API is unavailable.");
      });

    return () => ctrl.abort();
  }, [apiBase, effectiveMode, initialBundle, reloadTick]);

  useEffect(() => {
    if (!apiMode || initialBundle || loading || !apiConnected || !bundleState) return;
    if (!routeNeedsHydration(route, bundleState, sectionErrors)) {
      setRouteLoading(null);
      return;
    }
    const ctrl = new AbortController();
    setRouteLoading(route);
    fetchRouteBundlePatch(route, apiBase, ctrl.signal, apiHealth)
      .then((patch) => {
        if (ctrl.signal.aborted) return;
        setBundleState((prev) => (prev ? { ...prev, ...patch.bundlePatch } : prev));
        setSectionErrors((prev) => ({ ...prev, ...patch.errorsPatch }));
        setSectionStatuses((prev) => ({ ...prev, ...patch.statusesPatch }));
        setRouteLoading(null);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) {
          setRouteLoading(null);
        }
      });
    return () => ctrl.abort();
  }, [apiBase, apiConnected, apiHealth, apiMode, bundleState, initialBundle, loading, route, sectionErrors]);

  useEffect(() => {
    if (bookmarks.length === 0) {
      setExportedMd(null);
      setExportError(null);
      return;
    }
    if (!apiMode || route !== "/report") return;
    if (!apiConnected) {
      setExportedMd(null);
      setExportError(apiHealthError ?? "Backend API unavailable for report export.");
      return;
    }
    setExportedMd(null);
    setExportError(null);
    const ctrl = new AbortController();
    postApiExportMarkdown(bookmarks.slice(0, 20), apiBase, ctrl.signal)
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
    return () => ctrl.abort();
  }, [apiBase, apiConnected, apiHealthError, apiMode, route, bookmarks, exportRetryTick]);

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

  const demoMd =
    effectiveMode === "demo" && bundleState?.discoveries
      ? bundleState.discoveries
          .filter((d) => bookmarks.includes(d.discovery_id))
          .map(
            (d) =>
              `## ${d.discovery_id}: ${d.title} [${d.status}]\n- Question: ${d.question}\n- Caveat: ${d.caveat}`
          )
          .join("\n\n")
      : null;

  const activeMd = apiMode ? exportedMd : demoMd;

  const downloadMarkdown = () => {
    if (!activeMd) return;
    const blob = new Blob([activeMd], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "nexus_report_export.md";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const renderMain = () => {
    if (route === "/design") {
      return (
        <DesignGalleryView
          motionMode={motionMode}
          onToggleMotion={() => setMotionMode((m) => (m === "full" ? "reduced" : "full"))}
        />
      );
    }

    if (loading) {
      return (
        <WidgetCard
          title="NEXUS // Connecting to Research API"
          question="Waiting for verified aggregate bundle provenance and contract check."
          source={apiMode ? `${apiBase}/health` : "isolated-demo-fixture"}
        >
          <div className="py-6 text-xs nx-mono space-y-2" style={{ color: "var(--nx-text-2)" }}>
            <p>Verifying bundle integrity and loading requested evidence...</p>
            {wakeStatus.waking && (
              <p role="status" style={{ color: "var(--nx-amber)" }}>
                Backend waking from free-tier sleep, retrying automatically... (attempt {wakeStatus.attempt}/
                {wakeStatus.maxAttempts})
              </p>
            )}
          </div>
        </WidgetCard>
      );
    }

    if (apiMode && !bundleState) {
      return (
        <UnavailablePanel
          title="NEXUS Research API Unavailable"
          question="Why are aggregate views not shown right now?"
          source={`${apiBase}/health`}
          reason={apiHealthError ?? "Could not reach verified NEXUS API."}
          onRetry={triggerReload}
        />
      );
    }

    if (apiMode && routeLoading === route) {
      return (
        <WidgetCard
          title="NEXUS // Loading Section Slice"
          question="Hydrating verified endpoints on demand for this view."
          source={`${apiBase}${route}`}
        >
          <div className="py-6 text-xs nx-mono" style={{ color: "var(--nx-text-2)" }}>
            Fetching verified analytical payload...
          </div>
        </WidgetCard>
      );
    }

    if (route === "/") {
      return (
        <LandingView
          bundle={bundleState}
          sectionErrors={sectionErrors}
          apiHealth={apiHealth}
          v2Health={v2Health}
          v2LatencyMs={v2LatencyMs}
          webglSafe={webglSafe}
          theme={theme}
          motionMode={motionMode}
          onNavigate={(p) => navigate(p)}
          onRetry={triggerReload}
        />
      );
    }
    if (route === "/command") {
      return (
        <CommandCenterView
          bundle={bundleState}
          sectionErrors={sectionErrors}
          statuses={sectionStatuses}
          apiHealth={apiHealth}
          onSelectDiscovery={(id) => navigate("/lab/discoveries", id)}
          onRetry={triggerReload}
        />
      );
    }
    if (route === "/lab/discoveries") {
      return (
        <DiscoveriesView
          bundle={bundleState}
          sectionErrors={sectionErrors}
          selectedId={selectedDiscovery}
          bookmarks={bookmarks}
          onSelectId={(id) => navigate("/lab/discoveries", id)}
          onToggleBookmark={toggleBookmark}
          onRetry={triggerReload}
        />
      );
    }
    if (route === "/lab/governance") {
      return (
        <Suspense fallback={<WidgetCard title="Model Governance" question="Loading governance module..." source="/api/v2/governance/model-cards"><p className="text-xs nx-mono">Loading view chunk...</p></WidgetCard>}>
          <GovernanceView apiMode={apiMode} />
        </Suspense>
      );
    }
    if (route === "/lab/quality") {
      return (
        <Suspense fallback={<WidgetCard title="Data Quality & Provenance" question="Loading quality module..." source="/api/v2/governance/data-quality"><p className="text-xs nx-mono">Loading view chunk...</p></WidgetCard>}>
          <QualityView apiMode={apiMode} />
        </Suspense>
      );
    }
    if (route === "/lab/audit") {
      return (
        <Suspense fallback={<WidgetCard title="Session Prediction Audit" question="Loading audit module..." source="/api/v2/audit/predictions"><p className="text-xs nx-mono">Loading view chunk...</p></WidgetCard>}>
          <AuditView apiMode={apiMode} onNavigate={(p) => navigate(p)} />
        </Suspense>
      );
    }
    if (route === "/sim") {
      return (
        <SimulatorView
          apiMode={apiMode}
          apiBase={apiBase}
          bundle={bundleState}
          sectionErrors={sectionErrors}
          onRetry={triggerReload}
        />
      );
    }
    if (route === "/report") {
      return (
        <WidgetCard
          title="Markdown Report Export Preview"
          question="What content will be exported from bookmarked findings?"
          source={apiMode ? `${apiBase}/report/export` : "discoveries.json (demo fixture preview)"}
        >
          {apiMode && exportError && (
            <UnavailablePanel
              title="Report Export Unavailable"
              question="Could a verified Markdown report be generated from the API?"
              source={`${apiBase}/report/export`}
              reason={exportError}
              onRetry={() => setExportRetryTick((n) => n + 1)}
            />
          )}
          {(!apiMode || !exportError) && (
            <>
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span style={{ color: "var(--nx-text-2)" }}>
                  Bookmarked findings: <strong className="nx-mono">{bookmarks.length}</strong>
                </span>
                <button
                  type="button"
                  disabled={!activeMd}
                  onClick={downloadMarkdown}
                  className="nx-focus inline-flex min-h-[44px] items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium disabled:opacity-50"
                  style={{ backgroundColor: "var(--nx-cyan)", color: "var(--nx-on-accent)" }}
                >
                  <Download size={14} aria-hidden="true" />
                  <span>Download Markdown</span>
                </button>
              </div>
              <pre className="overflow-x-auto rounded-lg p-3 text-xs nx-mono" style={{ backgroundColor: "var(--nx-glass)" }}>
                {bookmarks.length === 0
                  ? "Select discoveries to preview export."
                  : activeMd ?? "Generating verified Markdown export..."}
              </pre>
            </>
          )}
        </WidgetCard>
      );
    }

    return (
      <LabSummaryView
        route={route}
        bookmarks={bookmarks}
        bundle={bundleState}
        sectionErrors={sectionErrors}
        webglSafe={webglSafe}
        theme={theme}
        motionMode={motionMode}
        onRetry={triggerReload}
      />
    );
  };

  const activeIsMock = Boolean(
    apiHealth?.is_mock ?? bundleState?.manifest?.is_mock ?? (effectiveMode === "demo")
  );
  const badgeText =
    effectiveMode === "demo"
      ? "DEMO FIXTURE"
      : loading
        ? "API CONNECTING"
        : apiConnected
          ? activeIsMock
            ? "API CONNECTED (MOCK)"
            : "API CONNECTED"
          : "API UNAVAILABLE";

  const badgeColor =
    effectiveMode === "demo"
      ? "var(--nx-amber)"
      : apiConnected
        ? activeIsMock
          ? "var(--nx-amber)"
          : "var(--nx-emerald)"
        : "var(--nx-rose)";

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
          <div className="flex flex-wrap items-center gap-2">
            <ShieldCheck size={18} style={{ color: "var(--nx-cyan)" }} aria-hidden="true" />
            <span className="font-bold tracking-tight" style={{ fontFamily: "var(--nx-font-display)" }}>
              NEXUS // FRAUD INTELLIGENCE
            </span>
            <span
              className="rounded px-2 py-0.5 text-[11px] nx-mono"
              style={{
                border: "1px solid var(--nx-line)",
                color: badgeColor,
              }}
            >
              {badgeText}
            </span>
            {apiHealth && <DataStatusBadge status={apiHealth.data_status} />}
            {v2LatencyMs !== null && (
              <span
                className="rounded px-2 py-0.5 text-[11px] nx-mono"
                style={{ border: "1px solid var(--nx-line)", color: "var(--nx-text-2)" }}
              >
                {v2LatencyMs.toFixed(0)} ms · {v2Health?.artifact_integrity ?? "VERIFIED"}
              </span>
            )}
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
        {wakeStatus.waking && !loading && (
          <div
            role="status"
            className="mb-4 rounded-xl px-4 py-2.5 text-xs nx-mono"
            style={{
              backgroundColor: "var(--nx-glass)",
              border: "1px solid var(--nx-amber)",
              color: "var(--nx-amber)",
            }}
          >
            Backend waking from free-tier sleep, retrying automatically... (attempt {wakeStatus.attempt}/
            {wakeStatus.maxAttempts})
          </div>
        )}
        {modeResolution.demoRejected && (
          <div
            role="alert"
            className="mb-4 rounded-xl px-4 py-2.5 text-xs"
            style={{
              backgroundColor: "var(--nx-glass)",
              border: "1px solid var(--nx-rose)",
              color: "var(--nx-rose)",
            }}
          >
            Demo fixture mode (`?mode=demo`) is disabled in production builds; serving verified API mode only.
          </div>
        )}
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
        {apiMode && !loading && apiHealthError && bundleState && (
          <div
            role="alert"
            className="mb-4 rounded-xl px-4 py-2.5 text-xs"
            style={{
              backgroundColor: "var(--nx-glass)",
              border: "1px solid var(--nx-rose)",
              color: "var(--nx-rose)",
            }}
          >
            {apiHealthError}
          </div>
        )}
        {renderMain()}
      </main>
    </div>
  );
}
