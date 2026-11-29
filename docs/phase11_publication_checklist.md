# Phase 11 — NEXUS v2.0.0 Publication Checklist

> **Current Gate Status:** **HOLD** — Competition closes **`2026-11-30 23:59 UTC`** (`2026-12-01 05:29 IST`). Do NOT push tags, push branches, merge to `main`, or publish a GitHub Release until competition closure AND explicit user authorization.

---

## Frozen Reference Manifest

| Item | Verified Value |
|---|---|
| Release tag | `v2.0.0-nexus` (annotated tag `b9775292ffaa0949af87bb9363e79da25bd6a3fa`) |
| Target commit | `c2d506e` (`c2d506e854dbfc7e225de16bafd9fdd70ec68d73`) on `nexus-workbench` |
| `main` / `origin/main` | `a379233` (local) / `3a864bc` (`origin/main`) — untouched |
| Next-gen development | `nexus-v2.1` (`7cb9639` + docs) — kept separate from `v2.0.0-nexus` publication |
| Release archive | `artifacts/nexus-workbench-release.zip` (`2,838,610` bytes, `217` entries) |
| Archive SHA-256 | `239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b` |
| Competition assets | `92` aligned OOF/test arrays (`oof/*.npy`) + `6` validated submissions (`submissions/*.csv`) |

---

## Pre-Deadline Verification (Participant)

- [x] Pipeline, OOFs, and 6 submission CSVs locked and verified (`test_submissions_schema_alignment_and_bounds`).
- [ ] Participant confirms final 2 selected submissions in Kaggle UI (`submissions/submission.csv` + `submissions/submission_rank_blend.csv`) >= 1 hour before `2026-11-30 23:59 UTC`.

---

## Post-Deadline Execution Sequence (Authorize Explicitly First)

1. **Confirm competition closure & record Private LB (`M6-6`):**
   - Record final Private LB score, rank, and CV-vs-Private delta in [memory.md](memory.md) §2 and [task.md](task.md).
2. **Verify frozen branch, tag, and archive integrity:**
   ```bash
   git show v2.0.0-nexus --quiet
   # Expected commit: c2d506e854dbfc7e225de16bafd9fdd70ec68d73
   git archive --format=zip v2.0.0-nexus -o /tmp/check_v2.zip
   # Confirm size == 2,838,610 bytes and SHA-256 == 239b326b6883e20266cea4bad6cff61c3b85cb665f08dbbd97299251ba2f235b
   ```
3. **Publish frozen tag & create GitHub Release (without v2.1 changes):**
   ```bash
   git push origin v2.0.0-nexus
   ```
   - Create GitHub Release from tag `v2.0.0-nexus` titled `NEXUS // FRAUD INTELLIGENCE v2.0.0`.
   - Attach `artifacts/nexus-workbench-release.zip` (`2,838,610` bytes) and include its SHA-256 in the release notes.
   - Verify zero personal Kaggle handles, raw competition CSVs, or credentials exist in any published asset.
4. **Decide `nexus-v2.1` promotion separately:**
   - With explicit user approval after v2.0.0 publication, decide whether to push `nexus-v2.1`, tag `v2.1.0-nexus`, or open a PR to `main`.
