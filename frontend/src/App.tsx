import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Loader2 } from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { api } from "./api";
import { CommandDock } from "./components/CommandDock";
import { CinematicEntryView } from "./views/CinematicEntryView";
import type {
  ArchetypesResponse,
  CodebookInspectorResponse,
  CounterfactualValidationResponse,
  DiscoveriesResponse,
  EdaResponse,
  ExperimentsAutopsyResponse,
  FamilyRescueMatrixResponse,
  ForensicsXaiResponse,
  HealthResponse,
  MotionMode,
  NexusEnvironment,
  OverviewResponse,
  RobustnessAleResponse,
  SpatialResponse,
  ThemeMode,
  ThresholdsResponse,
  TransactionSimulationInput,
} from "./types";

const CommandCenterView = lazy(() =>
  import("./views/CommandCenterView").then((m) => ({ default: m.CommandCenterView })),
);
const DiscoveryEngineView = lazy(() =>
  import("./views/DiscoveryEngineView").then((m) => ({ default: m.DiscoveryEngineView })),
);
const ExperimentAutopsyView = lazy(() =>
  import("./views/ExperimentAutopsyView").then((m) => ({ default: m.ExperimentAutopsyView })),
);
const DatasetForensicsView = lazy(() =>
  import("./views/DatasetForensicsView").then((m) => ({ default: m.DatasetForensicsView })),
);
const ArchetypeFailureView = lazy(() =>
  import("./views/ArchetypeFailureView").then((m) => ({ default: m.ArchetypeFailureView })),
);
const EnsembleRoiView = lazy(() =>
  import("./views/EnsembleRoiView").then((m) => ({ default: m.EnsembleRoiView })),
);
const SimulationSandboxView = lazy(() =>
  import("./views/SimulationSandboxView").then((m) => ({ default: m.SimulationSandboxView })),
);

interface NexusDataState {
  health: HealthResponse | null;
  overview: OverviewResponse;
  spatial: SpatialResponse;
  archetypes: ArchetypesResponse;
  discoveries?: DiscoveriesResponse;
  experiments?: ExperimentsAutopsyResponse;
  cfValidation?: CounterfactualValidationResponse;
  robustnessAle?: RobustnessAleResponse;
  codebook?: CodebookInspectorResponse;
  familyRescue?: FamilyRescueMatrixResponse;
  eda?: EdaResponse;
  forensics?: ForensicsXaiResponse;
  thresholds?: ThresholdsResponse;
}

const BOOKMARKS_KEY = "nexus_bookmarked_discoveries_v1";

type LazySliceKey = keyof Omit<NexusDataState, "health" | "overview" | "spatial" | "archetypes">;

const ENV_REQUIRED_SLICES: Record<NexusEnvironment, LazySliceKey[]> = {
  entry: [],
  command: ["discoveries", "forensics"],
  discoveries: ["discoveries", "eda", "forensics"],
  autopsy: ["discoveries", "experiments"],
  dataset: ["discoveries", "eda", "robustnessAle", "codebook"],
  archetypes: ["discoveries", "eda", "forensics", "robustnessAle"],
  ensemble: ["discoveries", "forensics", "thresholds", "familyRescue"],
  sandbox: ["discoveries", "cfValidation"],
};

export function App() {
  const [activeEnv, setActiveEnv] = useState<NexusEnvironment>("entry");
  const [focusedDiscoveryId, setFocusedDiscoveryId] = useState<string | null>(null);
  const [theme, setTheme] = useState<ThemeMode>("dark");
  const [motionMode, setMotionMode] = useState<MotionMode>(() => {
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      return "reduced";
    }
    return "full";
  });

  const [bookmarks, setBookmarks] = useState<string[]>(() => {
    try {
      const raw = typeof window !== "undefined" ? window.localStorage.getItem(BOOKMARKS_KEY) : null;
      return raw ? (JSON.parse(raw) as string[]) : ["DISC-01", "DISC-10"];
    } catch {
      return ["DISC-01", "DISC-10"];
    }
  });

  const [state, setState] = useState<NexusDataState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [envError, setEnvError] = useState<string | null>(null);
  const loadingSlicesRef = useRef<Set<LazySliceKey>>(new Set());
  const [sandboxPreset, setSandboxPreset] = useState<{
    input: TransactionSimulationInput;
    label: string;
  } | null>(null);

  useEffect(() => {
    if (typeof document === "undefined") return;
    const root = document.documentElement;
    root.classList.remove("theme-dark", "theme-light", "reduce-motion");
    root.classList.add(theme === "dark" ? "theme-dark" : "theme-light");
    if (motionMode !== "full") {
      root.classList.add("reduce-motion");
    }
  }, [theme, motionMode]);

  useEffect(() => {
    try {
      window.localStorage.setItem(BOOKMARKS_KEY, JSON.stringify(bookmarks));
    } catch {
      // ignore storage failures cleanly
    }
  }, [bookmarks]);

  useEffect(() => {
    let active = true;
    // Phase 2E cold-start reduction: boot Env 00 on 4 core endpoints instead of 13 upfront
    Promise.all([
      api.health(),
      api.overview(),
      api.spatial(),
      api.archetypes(),
    ])
      .then(([health, overview, spatial, archetypes]) => {
        if (active) {
          setState({ health, overview, spatial, archetypes });
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to initialize NEXUS Command Center.");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const ensureEnvSlices = useCallback(
    (env: NexusEnvironment) => {
      if (!state) return;
      const needed = ENV_REQUIRED_SLICES[env];
      const missing = needed.filter(
        (key) => state[key] === undefined && !loadingSlicesRef.current.has(key),
      );
      if (missing.length === 0) return;

      missing.forEach((k) => loadingSlicesRef.current.add(k));
      setEnvError(null);

      const fetchSlice = async (key: LazySliceKey): Promise<[LazySliceKey, unknown]> => {
        switch (key) {
          case "discoveries":
            return [key, await api.discoveries()];
          case "experiments":
            return [key, await api.experiments()];
          case "cfValidation":
            return [key, await api.counterfactualValidation()];
          case "robustnessAle":
            return [key, await api.robustnessAle()];
          case "codebook":
            return [key, await api.codebookInspector()];
          case "familyRescue":
            return [key, await api.familyRescueMatrix()];
          case "eda":
            return [key, await api.eda()];
          case "forensics":
            return [key, await api.forensicsXai()];
          case "thresholds":
            return [key, await api.thresholds()];
        }
      };

      void Promise.all(missing.map(fetchSlice))
        .then((pairs) => {
          setState((prev) => {
            if (!prev) return prev;
            const patch: Partial<NexusDataState> = {};
            for (const [k, val] of pairs) {
              (patch as Record<string, unknown>)[k] = val;
            }
            return { ...prev, ...patch };
          });
        })
        .catch((err) => {
          setEnvError(err instanceof Error ? err.message : `Failed to load ${env} data slices.`);
        })
        .finally(() => {
          missing.forEach((k) => loadingSlicesRef.current.delete(k));
        });
    },
    [state],
  );

  useEffect(() => {
    if (!envError) {
      ensureEnvSlices(activeEnv);
    }
  }, [activeEnv, envError, ensureEnvSlices]);

  const handleToggleBookmark = (id: string) => {
    setBookmarks((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleJumpDiscovery = (id: string) => {
    setFocusedDiscoveryId(id);
    setActiveEnv("discoveries");
  };

  const handleLoadInSandbox = (input: TransactionSimulationInput, label: string) => {
    setSandboxPreset({ input, label });
    setActiveEnv("sandbox");
  };

  const cycleMotion = () => {
    setMotionMode((m) => (m === "full" ? "reduced" : m === "reduced" ? "safe-2d" : "full"));
  };

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6">
        <div className="nx-panel max-w-md rounded-2xl border border-rose-500/40 p-6">
          <div className="flex items-center gap-2 text-rose-400">
            <AlertTriangle className="h-5 w-5" />
            <h2 className="font-display text-sm font-bold">NEXUS Backend Link Interrupted</h2>
          </div>
          <p className="nx-muted mt-2 text-xs">{error}</p>
          <p className="nx-muted mt-3 text-[11px]">
            Launch backend via <code className="text-cyan-400">python -m uvicorn backend.main:app --port 8000</code> and reload.
          </p>
        </div>
      </div>
    );
  }

  if (!state) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center">
        <Loader2 className="h-9 w-9 animate-spin text-cyan-400" />
        <p className="mono-num nx-muted mt-3 text-xs tracking-widest">
          INITIALIZING NEXUS // DUCKDB OLAP + SURROGATE ENGINE...
        </p>
      </div>
    );
  }

  return (
    <MotionConfig reducedMotion={motionMode === "full" ? "never" : "always"}>
      <div className="min-h-screen">
        {activeEnv !== "entry" && (
          <CommandDock
            activeEnv={activeEnv}
            onSelectEnv={(env) => {
              if (env !== "discoveries") setFocusedDiscoveryId(null);
              setActiveEnv(env);
            }}
            theme={theme}
            onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            motionMode={motionMode}
            onCycleMotion={cycleMotion}
            health={state.health}
            bookmarkCount={bookmarks.length}
            discoveries={state.discoveries?.discoveries ?? []}
            onJumpDiscovery={handleJumpDiscovery}
          />
        )}

        <main className={activeEnv === "entry" ? "" : "mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8"}>
          {envError && (
            <div role="alert" className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
              <span>Environment data UNAVAILABLE: {envError}</span>
              <button
                type="button"
                onClick={() => ensureEnvSlices(activeEnv)}
                className="rounded-md border border-rose-400/50 bg-rose-500/20 px-2.5 py-1 text-[11px] font-semibold text-rose-200"
              >
                Retry Slice Load
              </button>
            </div>
          )}
          <Suspense
            fallback={
              <div className="flex min-h-[40vh] flex-col items-center justify-center">
                <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
                <p className="mono-num nx-muted mt-2 text-xs">Loading research environment...</p>
              </div>
            }
          >
            <AnimatePresence mode="wait">
              <motion.div
                key={activeEnv}
                initial={motionMode === "full" ? { opacity: 0, y: 10 } : false}
                animate={{ opacity: 1, y: 0 }}
                exit={motionMode === "full" ? { opacity: 0, y: -6 } : undefined}
                transition={{ duration: 0.18 }}
              >
                {activeEnv === "entry" && (
                  <CinematicEntryView
                    overview={state.overview}
                    spatial={state.spatial}
                    archetypes={state.archetypes}
                    health={state.health}
                    theme={theme}
                    onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
                    motionMode={motionMode}
                    onCycleMotion={cycleMotion}
                    onEnterEnv={setActiveEnv}
                  />
                )}

                {activeEnv !== "entry" &&
                  ENV_REQUIRED_SLICES[activeEnv].some((k) => state[k] === undefined) &&
                  !envError && (
                    <div className="flex min-h-[38vh] flex-col items-center justify-center">
                      <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
                      <p className="mono-num nx-muted mt-2 text-xs">
                        Hydrating DuckDB analytical slices for {activeEnv}...
                      </p>
                    </div>
                  )}

                {activeEnv === "command" && state.discoveries && state.forensics && (
                  <CommandCenterView
                    overview={state.overview}
                    discoveries={state.discoveries}
                    spatial={state.spatial}
                    forensics={state.forensics}
                    motionMode={motionMode}
                    onJumpDiscovery={handleJumpDiscovery}
                    onSelectEnv={setActiveEnv}
                  />
                )}

                {activeEnv === "discoveries" && state.discoveries && state.eda && state.forensics && (
                  <DiscoveryEngineView
                    discoveries={state.discoveries}
                    eda={state.eda}
                    archetypes={state.archetypes}
                    forensics={state.forensics}
                    theme={theme}
                    bookmarks={bookmarks}
                    onToggleBookmark={handleToggleBookmark}
                    focusedId={focusedDiscoveryId}
                    onFocusDiscovery={setFocusedDiscoveryId}
                  />
                )}

                {activeEnv === "autopsy" && state.experiments && (
                  <ExperimentAutopsyView
                    data={state.experiments}
                    theme={theme}
                    onJumpDiscovery={handleJumpDiscovery}
                  />
                )}

                {activeEnv === "dataset" && state.eda && state.robustnessAle && state.codebook && (
                  <DatasetForensicsView
                    eda={state.eda}
                    spatial={state.spatial}
                    overview={state.overview}
                    robustnessAle={state.robustnessAle}
                    codebook={state.codebook}
                    motionMode={motionMode}
                    theme={theme}
                  />
                )}

                {activeEnv === "archetypes" && state.eda && state.forensics && state.robustnessAle && (
                  <ArchetypeFailureView
                    archetypes={state.archetypes}
                    eda={state.eda}
                    forensics={state.forensics}
                    spatial={state.spatial}
                    robustnessAle={state.robustnessAle}
                    motionMode={motionMode}
                    theme={theme}
                    onLoadInSandbox={handleLoadInSandbox}
                  />
                )}

                {activeEnv === "ensemble" && state.forensics && state.thresholds && state.familyRescue && (
                  <EnsembleRoiView
                    forensics={state.forensics}
                    thresholds={state.thresholds}
                    familyRescue={state.familyRescue}
                    theme={theme}
                  />
                )}

                {activeEnv === "sandbox" && state.cfValidation && (
                  <SimulationSandboxView
                    overview={state.overview}
                    archetypes={state.archetypes}
                    cfValidation={state.cfValidation}
                    initialPreset={sandboxPreset}
                    theme={theme}
                  />
                )}
              </motion.div>
            </AnimatePresence>
          </Suspense>
        </main>
      </div>
    </MotionConfig>
  );
}

export default App;
