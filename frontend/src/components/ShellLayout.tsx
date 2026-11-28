import type { ReactNode } from "react";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Compass,
  FlaskConical,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import type { HealthResponse, WorkbenchTab } from "../types";

interface ShellLayoutProps {
  activeTab: WorkbenchTab;
  onSelectTab: (tab: WorkbenchTab) => void;
  health: HealthResponse | null;
  children: ReactNode;
}

const NAV_ITEMS: Array<{
  id: WorkbenchTab;
  label: string;
  trackSpan: string;
  icon: typeof Activity;
}> = [
  { id: "executive", label: "Executive Intelligence", trackSpan: "KPIs, Leaderboard & Registry", icon: Activity },
  { id: "explorer", label: "Data & Synthetic Audit", trackSpan: "Tracks 1–4 Shift & Codebooks", icon: Compass },
  { id: "archetypes", label: "Fraud Discovery Lab", trackSpan: "Tracks 5–6 Clusters & GLMs", icon: FlaskConical },
  { id: "forensics", label: "Explainability & Forensics", trackSpan: "Tracks 7–9 & 11 XAI / Lift", icon: BrainCircuit },
  { id: "decision", label: "Decision Simulator", trackSpan: "Track 12 Alert Queue ROI", icon: BarChart3 },
  { id: "sandbox", label: "Transaction Sandbox", trackSpan: "Surrogate + Live TreeSHAP", icon: SlidersHorizontal },
];

export function ShellLayout({ activeTab, onSelectTab, health, children }: ShellLayoutProps) {
  return (
    <div className="flex min-h-screen flex-col bg-[#090d16] text-slate-100 lg:flex-row">
      <aside className="w-full shrink-0 border-b border-slate-800/80 bg-[#0b1120] lg:w-72 lg:border-b-0 lg:border-r">
        <div className="flex h-full flex-col justify-between p-5">
          <div>
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 text-cyan-300">
                <ShieldCheck className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-sm font-bold tracking-tight text-white">S6E11 Fraud Workbench</h1>
                <p className="text-[11px] text-slate-400">Applied ML Research Platform</p>
              </div>
            </div>

            <nav className="mt-6 space-y-1.5" aria-label="Workbench Modules">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = item.id === activeTab;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onSelectTab(item.id)}
                    className={`flex w-full items-start gap-3 rounded-lg border px-3 py-2.5 text-left transition-colors ${
                      active
                        ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-200"
                        : "border-transparent text-slate-400 hover:border-slate-800 hover:bg-slate-900/70 hover:text-slate-200"
                    }`}
                  >
                    <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${active ? "text-cyan-300" : "text-slate-500"}`} />
                    <div>
                      <div className="text-xs font-semibold leading-tight">{item.label}</div>
                      <div className="mt-0.5 text-[11px] text-slate-500">{item.trackSpan}</div>
                    </div>
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="mt-6 space-y-3 border-t border-slate-800/80 pt-4 text-[11px]">
            <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/5 p-3">
              <div className="flex items-center justify-between text-emerald-300">
                <span className="font-semibold">Privacy & Data Guard</span>
                <span className="h-2 w-2 rounded-full bg-emerald-400" />
              </div>
              <p className="mt-1 leading-relaxed text-slate-400">
                {health ? `${health.privacy_mode} · Raw CSVs Blocked (${String(health.raw_data_exposed)})` : "Connecting to API..."}
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3 text-slate-400">
              <div className="font-semibold text-slate-300">Primary Benchmark</div>
              <div className="mono-num mt-1 text-slate-200">Slot 1: 0.949422 OOF / 0.94960 LB</div>
              <div className="mt-0.5 text-[10px] text-slate-500">
                Surrogate ({health?.surrogate_ready ? "Ready" : "Offline"}): 0.948053 [Synthetic Sim]
              </div>
            </div>
          </div>
        </div>
      </aside>

      <main className="min-w-0 flex-1 overflow-x-hidden px-4 py-6 sm:px-7 lg:px-9">
        <div className="mx-auto max-w-7xl">{children}</div>
      </main>
    </div>
  );
}
