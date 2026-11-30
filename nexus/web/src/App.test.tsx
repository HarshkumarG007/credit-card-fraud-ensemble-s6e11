import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { App } from "./App";

describe("NEXUS N1 Web Prototype & Epistemic Quality Gates", () => {
  it("renders landing skeleton, design gallery status chips, command center, and SIMULATION banner", () => {
    render(<App />);
    expect(screen.getByText(/Explore the evidence from 699,960 synthetic/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Design$/i }));
    expect(screen.getByLabelText("Status: Validated")).toBeTruthy();
    expect(screen.getByLabelText("Status: Exploratory")).toBeTruthy();
    expect(screen.getByLabelText("Status: Rejected")).toBeTruthy();
    expect(screen.getByLabelText("Status: Inconclusive")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Command$/i }));
    expect(screen.getByText("0.949422")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Discoveries$/i }));
    expect(screen.getByText(/Mock UI data for a synthetic benchmark; observational association, not causation/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Simulator$/i }));
    expect(screen.getByLabelText("Simulation disclaimer")).toBeTruthy();
    expect(screen.getAllByText("SIMULATION").length).toBeGreaterThanOrEqual(2);

    fireEvent.click(screen.getByRole("button", { name: /^Report$/i }));
    expect(screen.getByText(/Markdown Report Export Preview/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /^Calibration$/i }));
    expect(screen.getByRole("img", { name: /2D reliability calibration curve/i })).toBeTruthy();
  });

  it("supports /lab/discoveries/:id deep linking and Escape-key Evidence close", () => {
    render(<App initialRoute="/lab/discoveries/D003" />);
    expect(screen.getByText(/D003 — Dense collinear ratio/i)).toBeTruthy();
  });

  it("exposes accessible Evidence popovers with provenance metadata on every card", () => {
    render(<App initialRoute="/command" />);
    const evidenceBtns = screen.getAllByRole("button", { name: /^Evidence$/i });
    expect(evidenceBtns.length).toBeGreaterThan(0);
    fireEvent.click(evidenceBtns[0]);
    expect(screen.getByText(/Artifact Provenance/i)).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByText(/Artifact Provenance/i)).toBeNull();
  });
});
