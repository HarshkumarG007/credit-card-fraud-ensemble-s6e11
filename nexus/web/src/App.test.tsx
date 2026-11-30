import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { App } from "./App";
import { MOCK_BUNDLE } from "./mock/bundleLoader";
import { LandingView } from "./views/Views";

describe("NEXUS N1/N4a Web Prototype & Epistemic Quality Gates", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.history.replaceState(null, "", "/");
  });

  it("renders landing, design gallery, command pruning curve, discoveries compare, simulator, and labs", () => {
    render(<App initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/Explore the evidence from 699,960 synthetic/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Design$/i }));
    expect(screen.getByLabelText("Status: Validated")).toBeTruthy();
    expect(screen.getByLabelText("Status: Exploratory")).toBeTruthy();
    expect(screen.getByLabelText("Status: Rejected")).toBeTruthy();
    expect(screen.getByLabelText("Status: Inconclusive")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Command$/i }));
    expect(screen.getByText("0.949422")).toBeTruthy();
    expect(screen.getByRole("img", { name: /2D ensemble clone-pruning curve/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Discoveries$/i }));
    expect(screen.getByText(/Side-by-Side Discovery Comparison/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    expect(screen.getByRole("img", { name: /2D pairwise Spearman correlation matrix heatmap/i })).toBeTruthy();
    expect(screen.getByText(/Strong Collinearity Pairs/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Features$/i }));
    expect(screen.getByRole("img", { name: /2D feature relationship network graph/i })).toBeTruthy();
    expect(screen.getByText(/Out-of-Fold TreeSHAP Attribution Ranking/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Archetypes$/i }));
    expect(screen.getByRole("img", { name: /2D aggregated fraud archetype density heatmap/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Operating$/i }));
    expect(screen.getByText(/Client-Side Cost-Ratio Simulator/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Calibration$/i }));
    expect(screen.getByRole("img", { name: /2D reliability calibration curve/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Simulator$/i }));
    expect(screen.getByLabelText("Simulation disclaimer")).toBeTruthy();
    expect(screen.getAllByText("SIMULATION").length).toBeGreaterThanOrEqual(2);

    fireEvent.click(screen.getByRole("button", { name: /^Report$/i }));
    expect(screen.getByRole("button", { name: /Download Markdown/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Validity$/i }));
    expect(screen.getByText(/adversarial_auc/i)).toBeTruthy();
    expect(screen.getByText(/train_vs_test/i)).toBeTruthy();
  });

  it("supports /lab/discoveries/:id deep linking and Escape-key Evidence close", () => {
    render(<App initialRoute="/lab/discoveries/D003" initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/D003 — Dense collinear ratio/i)).toBeTruthy();

    const evidenceBtns = screen.getAllByRole("button", { name: /^Evidence$/i });
    fireEvent.click(evidenceBtns[0]);
    expect(screen.getByText(/Artifact Provenance/i)).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByText(/Artifact Provenance/i)).toBeNull();
  });

  it("clears report preview when unbookmarked and displays route/discovery notices + range focus rings", () => {
    cleanup();
    render(<App initialRoute="/nonexistent-path" initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/Unknown route/i)).toBeTruthy();
    const resetBtn = screen.getByRole("button", { name: /Reset URL/i });
    expect(resetBtn.className).toContain("min-h-[44px]");

    // Status filtering updates active inspection panel when selected ID is outside filter
    fireEvent.click(screen.getByRole("button", { name: /^Discoveries$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Rejected$/i }));
    expect(screen.getByText(/D003 — Dense collinear ratio/i)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^ALL$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Bookmarked$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Report$/i }));
    expect(screen.getByText(/Select discoveries to preview export\./i)).toBeTruthy();

    // Unknown discovery deep link shows explicit notice
    cleanup();
    render(<App initialRoute="/lab/discoveries/D999" initialBundle={MOCK_BUNDLE} />);
    expect(screen.getByText(/D999/)).toBeTruthy();
    expect(screen.getByText(/was not found in the verified bundle/i)).toBeTruthy();

    // Simulator sliders preserve keyboard nx-focus class
    fireEvent.click(screen.getByRole("button", { name: /^Simulator$/i }));
    const sliders = document.querySelectorAll('input[type="range"]');
    expect(sliders.length).toBeGreaterThanOrEqual(1);
    sliders.forEach((s) => expect(s.className).toContain("nx-focus"));
  });

  it("renders dynamically supplied bundle metrics instead of static mock constants", () => {
    cleanup();
    const customBundle = {
      ...MOCK_BUNDLE,
      overview: {
        ...MOCK_BUNDLE.overview,
        dataset: { ...MOCK_BUNDLE.overview.dataset, train_rows: 888888 },
        headline: { ...MOCK_BUNDLE.overview.headline, slot1_oof_auc: 0.954321 },
      },
    };
    render(<LandingView bundle={customBundle} onNavigate={() => undefined} />);
    expect(screen.getByText(/888,888 synthetic credit card transactions/i)).toBeTruthy();
    expect(screen.getByText(/0\.954321 nested OOF ROC-AUC/i)).toBeTruthy();
  });

  it("toggles 2D WebGL Safe and Motion accessibility attributes with automatic 2D fallbacks", () => {
    cleanup();
    render(<App initialBundle={MOCK_BUNDLE} />);
    const webglBtn = screen.getByRole("button", { name: /2D: WebGL Safe/i });
    const motionBtn = screen.getByRole("button", { name: /Motion:/i });
    expect(webglBtn.className).toContain("min-h-[44px]");
    expect(document.documentElement.getAttribute("data-webgl-safe")).toBe("false");
    expect(document.documentElement.getAttribute("data-motion")).toBe("reduced");

    fireEvent.click(webglBtn);
    expect(document.documentElement.getAttribute("data-webgl-safe")).toBe("true");
    fireEvent.click(motionBtn);
    expect(document.documentElement.getAttribute("data-motion")).toBe("full");

    fireEvent.click(screen.getByRole("button", { name: /^Archetypes$/i }));
    expect(document.querySelector('[data-spatial-mode="2d-safe"]')).toBeTruthy();
  });

  it("renders explicit API UNAVAILABLE state instead of MOCK_BUNDLE when backend is unreachable", async () => {
    cleanup();
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("ECONNREFUSED"));
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Retry API Fetch/i })).toBeTruthy();
    });
    expect(screen.getAllByText(/API UNAVAILABLE/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(/0\.945336/i)).toBeNull();
    expect(screen.queryByText("DEMO FIXTURE")).toBeNull();
    expect(screen.queryByText(/Explore the evidence from 699,960/i)).toBeNull();
  });

  it("blocks ?mode=demo fallback when VITE_ALLOW_DEMO_MODE is not enabled", async () => {
    cleanup();
    window.history.replaceState(null, "", "/?mode=demo");
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("ECONNREFUSED"));
    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Retry API Fetch/i })).toBeTruthy();
    });
    expect(screen.getByText(/Demo fixture mode.*disabled in production builds/i)).toBeTruthy();
    expect(screen.queryByText("DEMO FIXTURE")).toBeNull();
    expect(screen.queryByText(/Explore the evidence from 699,960/i)).toBeNull();
  });

  it("defers heavy lab API fetches at boot and hydrates lazily per route (Phase 2E)", async () => {
    cleanup();
    const calledUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      calledUrls.push(url);
      const jsonResp = (payload: unknown) =>
        new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json", "X-Bundle-Is-Mock": "false", "X-Data-Status": "DERIVED" },
        });
      if (url.endsWith("/health")) {
        return jsonResp({ status: "ok", bundle_version: "1.0.0", bundle_hash: "a".repeat(64), gate_version: "1.2.0", uptime_s: 0.1 });
      }
      if (url.endsWith("/overview")) return jsonResp(MOCK_BUNDLE.overview);
      if (url.endsWith("/uncertainty")) return jsonResp({ candidates: MOCK_BUNDLE.uncertainty.rows });
      if (url.includes("/discoveries")) return jsonResp({ items: MOCK_BUNDLE.discoveries, next_cursor: null });
      if (url.endsWith("/ensemble")) return jsonResp(MOCK_BUNDLE.ensemble);
      if (url.endsWith("/models")) return jsonResp({ models: MOCK_BUNDLE.models.rows });
      if (url.endsWith("/models/graph")) return jsonResp(MOCK_BUNDLE.modelGraph);
      if (url.endsWith("/models/correlations")) return jsonResp(MOCK_BUNDLE.corrMatrix);
      return new Response("Not found", { status: 404 });
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Explore the evidence from 699,960/i)).toBeTruthy();
    });
    expect(calledUrls.length).toBe(5);
    expect(calledUrls.some((u) => u.includes("/models") || u.includes("/features"))).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Strong Collinearity Pairs/i)).toBeTruthy();
    });
    expect(calledUrls.some((u) => u.endsWith("/models"))).toBe(true);
    expect(calledUrls.some((u) => u.endsWith("/models/correlations"))).toBe(true);
  });
});
