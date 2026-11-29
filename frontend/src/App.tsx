import { useEffect, useState } from "react";
import { AlertTriangle, Loader2 } from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { api } from "./api";
import { CommandDock } from "./components/CommandDock";
import { ArchetypeFailureView } from "./views/ArchetypeFailureView";
import { CinematicEntryView } from "./views/CinematicEntryView";
import { CommandCenterView } from "./views/CommandCenterView";
import { DatasetForensicsView } from "./views/DatasetForensicsView";
import { DiscoveryEngineView } from "./views/DiscoveryEngineView";
import { EnsembleRoiView } from "./views/EnsembleRoiView";
import { ExperimentAutopsyView } from "./views/ExperimentAutopsyView";
import { SimulationSandboxView } from "./views/SimulationSandboxView";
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

interface NexusDataState {
  health: HealthResponse | null;
  overview: OverviewResponse;
  spatial: SpatialResponse;
  discoveries: DiscoveriesResponse;
  experiments: ExperimentsAutopsyResponse;
  cfValidation: CounterfactualValidationResponse;
  robustnessAle: RobustnessAleResponse;
  codebook: CodebookInspectorResponse;
  familyRescue: FamilyRescueMatrixResponse;
  eda: EdaResponse;
  archetypes: ArchetypesResponse;
  forensics: ForensicsXaiResponse;
  thresholds: ThresholdsResponse;
}

const BOOKMARKS_KEY = "nexus_bookmarked_discoveries_v1";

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
    Promise.all([
      api.health(),
      api.overview(),
      api.spatial(),
      api.discoveries(),
      api.experiments(),
      api.counterfactualValidation(),
      api.robustnessAle(),
      api.codebookInspector(),
      api.familyRescueMatrix(),
      api.eda(),
      api.archetypes(),
      api.forensicsXai(),
      api.thresholds(),
    ])
      .then(([health, overview, spatial, discoveries, experiments, cfValidation, robustnessAle, codebook, familyRescue, eda, archetypes, forensics, thresholds]) => {
        if (active) {
          setState({ health, overview, spatial, discoveries, experiments, cfValidation, robustnessAle, codebook, familyRescue, eda, archetypes, forensics, thresholds });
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
            discoveries={state.discoveries.discoveries}
            onJumpDiscovery={handleJumpDiscovery}
          />
        )}

        <main className={activeEnv === "entry" ? "" : "mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8"}>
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

              {activeEnv === "command" && (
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

              {activeEnv === "discoveries" && (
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

              {activeEnv === "autopsy" && (
                <ExperimentAutopsyView
                  data={state.experiments}
                  theme={theme}
                  onJumpDiscovery={handleJumpDiscovery}
                />
              )}

              {activeEnv === "dataset" && (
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

              {activeEnv === "archetypes" && (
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

              {activeEnv === "ensemble" && (
                <EnsembleRoiView
                  forensics={state.forensics}
                  thresholds={state.thresholds}
                  familyRescue={state.familyRescue}
                  theme={theme}
                />
              )}

              {activeEnv === "sandbox" && (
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
        </main>
      </div>
    </MotionConfig>
  );
}

export default App;
