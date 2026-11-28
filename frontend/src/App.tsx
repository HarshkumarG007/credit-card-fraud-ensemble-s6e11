import { useEffect, useState } from "react";
import { AlertTriangle, Loader2 } from "lucide-react";
import { api } from "./api";
import { ShellLayout } from "./components/ShellLayout";
import { ArchetypesView } from "./views/ArchetypesView";
import { DecisionView } from "./views/DecisionView";
import { ExecutiveView } from "./views/ExecutiveView";
import { ExplorerView } from "./views/ExplorerView";
import { ForensicsView } from "./views/ForensicsView";
import { SandboxView } from "./views/SandboxView";
import type {
  ArchetypesResponse,
  DiscoveriesResponse,
  EdaResponse,
  ForensicsXaiResponse,
  HealthResponse,
  OverviewResponse,
  ThresholdsResponse,
  TransactionSimulationInput,
  WorkbenchTab,
} from "./types";

interface WorkbenchState {
  health: HealthResponse | null;
  overview: OverviewResponse;
  discoveries: DiscoveriesResponse;
  eda: EdaResponse;
  archetypes: ArchetypesResponse;
  forensics: ForensicsXaiResponse;
  thresholds: ThresholdsResponse;
}

export function App() {
  const [activeTab, setActiveTab] = useState<WorkbenchTab>("executive");
  const [state, setState] = useState<WorkbenchState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sandboxPreset, setSandboxPreset] = useState<{
    input: TransactionSimulationInput;
    label: string;
  } | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      api.health(),
      api.overview(),
      api.discoveries(),
      api.eda(),
      api.archetypes(),
      api.forensicsXai(),
      api.thresholds(),
    ])
      .then(([health, overview, discoveries, eda, archetypes, forensics, thresholds]) => {
        if (active) {
          setState({ health, overview, discoveries, eda, archetypes, forensics, thresholds });
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to initialize Fraud Workbench API.");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const handleLoadInSandbox = (input: TransactionSimulationInput, label: string) => {
    setSandboxPreset({ input, label });
    setActiveTab("sandbox");
  };

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#090d16] p-6 text-slate-200">
        <div className="max-w-md rounded-xl border border-rose-500/40 bg-rose-500/10 p-6">
          <div className="flex items-center gap-2 text-rose-300">
            <AlertTriangle className="h-5 w-5" />
            <h2 className="text-sm font-bold">Backend Connection Error</h2>
          </div>
          <p className="mt-2 text-xs text-slate-300">{error}</p>
          <p className="mt-3 text-[11px] text-slate-400">
            Start FastAPI locally with <code className="text-cyan-300">uvicorn backend.main:app --port 8000</code> and refresh.
          </p>
        </div>
      </div>
    );
  }

  if (!state) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-[#090d16] text-slate-300">
        <Loader2 className="h-8 w-8 animate-spin text-cyan-400" />
        <p className="mt-3 text-xs tracking-wide text-slate-400">
          Loading S6E11 Research Store & Pickle-Free Surrogate...
        </p>
      </div>
    );
  }

  return (
    <ShellLayout activeTab={activeTab} onSelectTab={setActiveTab} health={state.health}>
      {activeTab === "executive" && (
        <ExecutiveView overview={state.overview} discoveries={state.discoveries} />
      )}
      {activeTab === "explorer" && <ExplorerView eda={state.eda} />}
      {activeTab === "archetypes" && (
        <ArchetypesView
          archetypes={state.archetypes}
          eda={state.eda}
          onLoadInSandbox={handleLoadInSandbox}
        />
      )}
      {activeTab === "forensics" && <ForensicsView forensics={state.forensics} />}
      {activeTab === "decision" && <DecisionView thresholds={state.thresholds} />}
      {activeTab === "sandbox" && (
        <SandboxView
          overview={state.overview}
          archetypes={state.archetypes}
          initialPreset={sandboxPreset}
        />
      )}
    </ShellLayout>
  );
}

export default App;
