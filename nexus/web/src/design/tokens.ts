export type DiscoveryStatus = "Validated" | "Exploratory" | "Rejected" | "Inconclusive";

export interface TokenSwatch {
  token: string;
  cssVar: string;
  hexDark: string;
  hexLight: string;
  contrastOnBg1: string;
  purpose: string;
}

export const DESIGN_TOKENS: TokenSwatch[] = [
  { token: "bg-0", cssVar: "--nx-bg-0", hexDark: "#060A12", hexLight: "#F8FAFC", contrastOnBg1: "base", purpose: "Deep obsidian canvas / light research base" },
  { token: "bg-1", cssVar: "--nx-bg-1", hexDark: "#0B1220", hexLight: "#FFFFFF", contrastOnBg1: "surface", purpose: "Primary analytical card & control surface" },
  { token: "text-1", cssVar: "--nx-text-1", hexDark: "#E6EDF7", hexLight: "#0F172A", contrastOnBg1: "15.9:1 dark / 17.8:1 light", purpose: "Primary headings, numbers, body copy" },
  { token: "text-2", cssVar: "--nx-text-2", hexDark: "#9AA7BD", hexLight: "#475569", contrastOnBg1: "7.7:1 dark / 7.6:1 light", purpose: "Captions, sources, table headers" },
  { token: "cyan", cssVar: "--nx-cyan", hexDark: "#22D3EE", hexLight: "#0369A1", contrastOnBg1: "10.4:1 dark / 5.9:1 light", purpose: "Exploratory signal, focus outlines, links" },
  { token: "violet-400", cssVar: "--nx-violet-400", hexDark: "#A78BFA", hexLight: "#5B21B6", contrastOnBg1: "6.9:1 dark / 9.0:1 light", purpose: "Small text & neural model labels" },
  { token: "emerald", cssVar: "--nx-emerald", hexDark: "#10B981", hexLight: "#047857", contrastOnBg1: "7.4:1 dark / 5.5:1 light", purpose: "Validated status & passing gates" },
  { token: "amber", cssVar: "--nx-amber", hexDark: "#F59E0B", hexLight: "#92400E", contrastOnBg1: "8.7:1 dark / 7.1:1 light", purpose: "Inconclusive status & SIMULATION warning" },
  { token: "rose", cssVar: "--nx-rose", hexDark: "#FB7185", hexLight: "#BE123C", contrastOnBg1: "7.0:1 dark / 6.3:1 light", purpose: "Fraud concentration & Rejected status" },
  { token: "on-accent", cssVar: "--nx-on-accent", hexDark: "#060A12", hexLight: "#FFFFFF", contrastOnBg1: "10.9:1 dark / 5.9:1+ light", purpose: "Accessible foreground text over accent fills" },
];
