# Security, Privacy & Competition Compliance

## 1. Data Privacy & Classification
- All competition files in `playground-series-s6e11/` contain synthetic tabular transaction records with **no real cardholder PII** (no names, card numbers, SSNs, emails, or real merchant IDs).
- **Zero External Exposure:** Raw competition data and model artifacts remain strictly local inside `Credit Card Fraud Detection/` and are never transmitted to unauthorized third-party services.

## 2. Kaggle Competition Rules Compliance (`playground-series-s6e11`)
- **Section 2.4 (Data Security & Attribution):** Competition data is licensed under CC BY 4.0 for competition/educational/research use and must not be redistributed outside authorized Kaggle channels.
- **Section 2.6 (External Data & Tools):** Optional use of `uditjain13/credit-card-fraud-detection-2026` (`credit_card_fraud_2026.csv`) is compliant because the dataset is publicly available on Kaggle at zero cost under CC0 Public Domain.
- **Section 3.4 (Entry Integrity):** Strictly automated ML inference only—zero manual inspection, hand-labeling, or heuristic probing of `test.csv` records.
- **Section 2.2 (Submission Limits):** Respect the 10 submissions/day cap and 2 final submission selection limit on Kaggle.

## 3. Operational & Code Security Hygiene
- **Read-Only Input Protection:** Never modify or overwrite files inside `playground-series-s6e11/`.
- **No Hardcoded Credentials:** Never store Kaggle API keys, tokens, or user paths in source scripts, notebooks, or documentation.
- **Safe Serialization:** Persist intermediate predictions strictly as typed NumPy arrays (`.npy`) and JSON metrics (`.json`)—avoid `pickle` deserialization of untrusted artifacts.
- **Sandbox & Dependency Discipline:** Execute all local training inside the standard workspace sandbox without elevating network privileges or adding unvetted external packages.
