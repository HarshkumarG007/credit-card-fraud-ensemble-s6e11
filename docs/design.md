# Design System — Credit Card Fraud Detection (`playground-series-s6e11`)

Because this project is a machine learning pipeline, experimental reporting suite, and Kaggle Jupyter Notebook (with no web frontend), this design system standardizes **data visualizations, metric tables, CLI logging, and notebook presentation** to ensure clarity and consistency.

## 1. Design Philosophy
- **Signal Over Decoration:** Every chart and table must directly inform a modeling, error-analysis, or threshold-calibration decision.
- **Consistency Across Outputs:** Scripts in `src/`, Markdown reports in `reports/`, and cells in `notebooks/` share identical color semantics, numeric precision, and layout structure.
- **Accessibility & Legibility:** Use high-contrast, colorblind-safe hues, clear axis units, and non-overlapping rotated tick labels.

## 2. Color Palette (Charts & Diagnostics)
| Semantic Role | Hex Code | Usage |
| :--- | :--- | :--- |
| Primary Signal / Baseline | `#2563eb` | Baseline ROC/PR curves, feature gain bars, quantile trend lines |
| Fraud / High-Risk Alert | `#dc2626` | Fraud class (`is_fraud=1`), risk-flag escalation bars, error spikes |
| Positive Lift / Ensemble | `#059669` | Category fraud lift, CV improvements, final ensemble highlights |
| Secondary Model Family | `#7c3aed` | Orthogonal non-tree models (`Spline-GAM`, `PyTorch NN`) |
| Neutral / Reference | `#64748b` | Majority class (`is_fraud=0`), diagonal random baseline, gridlines (`alpha=0.3`) |

## 3. Typography, Spacing & Layout Standards
- **Matplotlib / Seaborn Figures (`reports/*.png`):**
  - Export resolution: `150 DPI` PNG with `plt.tight_layout()` prior to saving and `plt.close()` after saving.
  - Grid sizing: `(14, 10)` for `2x2` overview dashboards; `(10, 5)` or `(8, 6)` for single diagnostic plots (ROC curve, Precision-Recall curve, Confusion Matrix heatmap, calibration plot).
  - Typography: concise title (`12pt` bold), axis labels (`10pt`) always stating metric or unit (`Fraud Rate (%)`, `Precision`, `Recall`, `ROC-AUC`), tick labels (`8–9pt`, `rotation=45` for dense bins).
- **Markdown & Report Tables:**
  - ROC-AUC / PR-AUC / LogLoss formatted consistently to `6` decimal places (`0.947458`).
  - Percentages formatted to `2–3` decimal places (`1.670%`).
  - Standard column alignment: left-aligned identifiers/notes, center-aligned counts/status, right-aligned metrics.
- **Kaggle Notebook Structure (`notebooks/`):**
  - Numbered Markdown section headers (`## 1. Setup & Data Discovery`, `## 2. EDA Highlights`, etc.) with crisp summary callouts before code blocks.
  - Single-responsibility cells (config, data loading, feature functions, per-model CV loop, ensemble & diagnostics, submission verification).

## 4. Pipeline States (CLI & Notebook Feedback)
- **Progress / Loading State:** Always print dataset shapes, fold index (`Fold 0..4`), iteration count, and elapsed time per fold (`python -u` unbuffered).
- **Empty / Missing Optional Input State:** If optional external data (`credit_card_fraud_2026.csv`) is absent, log a clear `[INFO] Original dataset not mounted; training on competition data only.` notice and proceed cleanly without error.
- **Error / Validation Failure State:** Fail loudly with explicit `AssertionError` messages specifying expected vs. actual column names, row count, ID mismatch, or invalid probability range—never silently write corrupt submissions.
