"""
nexus/research/export_gate.py — NEXUS Export Gate (N2-2)
=========================================================
Checks every file in the bundle against the manifest, contract JSON Schemas
(Draft 2020-12), and structural security/scientific rules.
Returns empty list = gate passes; non-empty list = fail closed.

Usage:
    python nexus/research/export_gate.py nexus/artifacts/bundle/
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import jsonschema

# ── Constants ──────────────────────────────────────────────────────────────────
K_MIN = 50
ALLOWED_SUFFIXES = {".json"}           # add ".parquet" only after DuckDB validator
FORBIDDEN_KEYS   = {"id", "row_id", "transaction_id", "index"}
CAUSAL_WORDS     = re.compile(r"\b(causes?|drives?|leads? to|responsible for)\b", re.IGNORECASE)
MAX_FILE_BYTES   = 5_000_000           # 5 MB per table
MAX_BUNDLE_BYTES = 50_000_000          # 50 MB total bundle
MAX_NUMERIC_DECIMALS = 6               # prevent spurious IEEE-754 tail digits

GATE_VERSION = "1.1.0"
CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "contracts"


# ── Helpers ────────────────────────────────────────────────────────────────────
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk_keys(obj: Any, where: str = "$"):
    """Yield (location, key) for every dict key in nested JSON."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield where, k
            yield from _walk_keys(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_keys(v, f"{where}[{i}]")


def _walk_strings(obj: Any, where: str = "$"):
    """Yield (location, str_value) for every string in nested JSON."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_strings(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_strings(v, f"{where}[{i}]")
    elif isinstance(obj, str):
        yield where, obj


def _check_numeric_precision(obj: Any, where: str, errors: list[str]) -> None:
    """Flag floats with more than MAX_NUMERIC_DECIMALS fractional digits."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_numeric_precision(v, f"{where}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_numeric_precision(v, f"{where}[{i}]", errors)
    elif isinstance(obj, float):
        s = f"{obj:.12g}"
        # Validate exact Python shortest representation so 0.123456 passes cleanly
        raw = repr(obj)
        if "." in raw and "e" not in raw.lower() and len(raw.split(".")[1]) > MAX_NUMERIC_DECIMALS:
            errors.append(f"{where}: float {obj!r} exceeds {MAX_NUMERIC_DECIMALS} decimal places")
        elif "e-" in s:
            exp = int(s.split("e-")[1])
            if exp > MAX_NUMERIC_DECIMALS:
                # Allow legitimate tiny p/q values only down to e-12 in scientific form if < 1e-6?
                # No: cap p/q/float formatting cleanly or allow 0.0 when rounded; report violation
                errors.append(f"{where}: float {obj!r} exceeds {MAX_NUMERIC_DECIMALS} decimal precision")


def _validate_with_schema(instance: Any, schema_path: Path, label: str, errors: list[str]) -> None:
    if not schema_path.is_file():
        return
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    for err in sorted(validator.iter_errors(instance), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "$"
        errors.append(f"{label}: schema violation at {loc}: {err.message}")


# ── Main gate ──────────────────────────────────────────────────────────────────
def check_bundle(bundle_dir: str | Path, require_table_schemas: bool = False) -> list[str]:
    """Return violations; empty list -> gate passes -> bundle may be exported."""
    root = Path(bundle_dir)
    errors: list[str] = []

    # 1. Manifest present and schema-valid
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return ["manifest.json missing"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"manifest.json is not valid JSON: {e}"]

    _validate_with_schema(
        manifest,
        CONTRACTS_DIR / "bundle_manifest.schema.json",
        "manifest.json",
        errors,
    )

    tables = manifest.get("tables", [])

    # 2. No unlisted files on disk
    listed = {t.get("path") for t in tables}
    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*") if p.is_file()
    } - {"manifest.json"}
    for extra in sorted(on_disk - listed):
        errors.append(f"{extra}: file not listed in the manifest")

    # 3. Per-table checks
    total_bytes = 0
    for t in tables:
        name = t.get("name", "")
        rel  = t.get("path", "")
        path = root / rel

        if not path.is_file():
            errors.append(f"{rel}: listed but missing")
            continue

        # File type
        if path.suffix not in ALLOWED_SUFFIXES:
            errors.append(f"{rel}: file type {path.suffix!r} not in allow-list {ALLOWED_SUFFIXES}")
            continue

        # Size
        size = path.stat().st_size
        total_bytes += size
        if size > MAX_FILE_BYTES:
            errors.append(f"{rel}: {size} bytes exceeds per-file cap {MAX_FILE_BYTES}")

        # Hash
        actual_hash = sha256(path)
        if actual_hash != t.get("sha256"):
            errors.append(f"{rel}: hash mismatch (manifest={t.get('sha256')!r} actual={actual_hash!r})")

        # Parse JSON
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errors.append(f"{rel}: invalid JSON — {e}")
            continue

        # Table JSON Schema validation (Draft 2020-12)
        table_schema = CONTRACTS_DIR / "tables" / f"{name}.schema.json"
        if table_schema.is_file():
            _validate_with_schema(data, table_schema, rel, errors)
        elif require_table_schemas:
            errors.append(f"{rel}: missing contract schema contracts/tables/{name}.schema.json")

        # Forbidden keys
        for where, key in _walk_keys(data):
            if key in FORBIDDEN_KEYS:
                errors.append(f"{rel}: forbidden key {key!r} at {where}")

        # K_MIN on cell tables
        if t.get("kind") == "cell":
            rows = data.get("rows") if isinstance(data, dict) else None
            if not isinstance(rows, list) or not rows:
                errors.append(f"{rel}: cell table needs a non-empty 'rows' list")
            else:
                for i, row in enumerate(rows):
                    n = row.get("n") if isinstance(row, dict) else None
                    if isinstance(n, bool) or not isinstance(n, int) or n < K_MIN:
                        errors.append(f"{rel}: rows[{i}].n={n!r} < K_MIN={K_MIN}")

        # Discoveries epistemic guardrail (Q10 caveat required on every record)
        if name == "discoveries" and isinstance(data, dict):
            for i, rec in enumerate(data.get("records", [])):
                caveat = str(rec.get("caveat", "")).lower()
                if "synthetic benchmark" not in caveat or "not causation" not in caveat:
                    errors.append(
                        f"{rel}: records[{i}].caveat must include 'synthetic benchmark' and 'not causation'"
                    )

        # Causal-language lint
        for where, s in _walk_strings(data):
            if CAUSAL_WORDS.search(s):
                errors.append(f"{rel}: causal language detected at {where}: {s[:80]!r}")

        # Numeric precision
        _check_numeric_precision(data, rel, errors)

    # 4. Bundle size cap
    if total_bytes > MAX_BUNDLE_BYTES:
        errors.append(f"total bundle size {total_bytes} bytes exceeds cap {MAX_BUNDLE_BYTES}")

    return errors


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) not in (2, 3):
        print("Usage: python export_gate.py <bundle_dir> [--strict-schemas]", file=sys.stderr)
        sys.exit(2)
    strict = len(sys.argv) == 3 and sys.argv[2] == "--strict-schemas"
    problems = check_bundle(sys.argv[1], require_table_schemas=strict)
    for p in problems:
        print("VIOLATION:", p)
    if problems:
        print(f"\nGATE FAILED ({len(problems)} violation(s))")
        sys.exit(1)
    else:
        print(f"GATE PASSED — gate version {GATE_VERSION}")
        sys.exit(0)
