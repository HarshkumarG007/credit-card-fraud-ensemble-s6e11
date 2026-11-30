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
import math
import re
from collections import deque
from decimal import Decimal, InvalidOperation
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
MAX_JSON_DEPTH   = 64                  # iterative parser/inspector recursion guard
SAFE_REL_PATH_RE = re.compile(r"^[A-Za-z0-9_.-]+\.json$")
SAFE_TABLE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
UNSAFE_TEXT_RE   = re.compile(r"<\s*/?\s*[A-Za-z!/?]|javascript\s*:|data\s*:\s*text/html", re.IGNORECASE)

GATE_VERSION = "1.2.0"
CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "contracts"


# ── Helpers ────────────────────────────────────────────────────────────────────
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {constant!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON object key {k!r}")
        out[k] = v
    return out


def load_json_strict(raw_text: str) -> Any:
    """Parse JSON strictly, rejecting NaN/Infinity constants and duplicate object keys."""
    return json.loads(
        raw_text,
        parse_constant=_reject_nonfinite,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _is_safe_rel_path(rel: str) -> bool:
    if not isinstance(rel, str) or not SAFE_REL_PATH_RE.fullmatch(rel):
        return False
    p = Path(rel)
    return not (p.is_absolute() or ".." in p.parts or len(p.parts) != 1)


def _check_float_value(val: float, where: str, errors: list[str]) -> None:
    if not math.isfinite(val):
        errors.append(f"{where}: non-finite float {val!r} is forbidden")
        return
    try:
        dec = Decimal(str(val))
    except InvalidOperation:
        errors.append(f"{where}: invalid float {val!r}")
        return
    exp = dec.as_tuple().exponent
    if isinstance(exp, int) and exp < -MAX_NUMERIC_DECIMALS:
        errors.append(f"{where}: float {val!r} exceeds {MAX_NUMERIC_DECIMALS} decimal places")


def _inspect_tree(root_obj: Any, rel: str, errors: list[str]) -> None:
    """Iterative depth-bounded inspection for depth cap, forbidden keys, causal prose, and floats."""
    stack: deque[tuple[Any, str, int]] = deque([(root_obj, "$", 0)])
    depth_reported = False
    while stack:
        obj, where, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            if not depth_reported:
                errors.append(f"{rel}: JSON nesting depth exceeds MAX_JSON_DEPTH={MAX_JSON_DEPTH} at {where}")
                depth_reported = True
            continue
        if isinstance(obj, dict):
            for k, v in reversed(list(obj.items())):
                k_lower = k.lower() if isinstance(k, str) else ""
                if k in FORBIDDEN_KEYS or k_lower in FORBIDDEN_KEYS:
                    errors.append(f"{rel}: forbidden key {k!r} at {where}")
                stack.append((v, f"{where}.{k}", depth + 1))
        elif isinstance(obj, list):
            for i in range(len(obj) - 1, -1, -1):
                stack.append((obj[i], f"{where}[{i}]", depth + 1))
        elif isinstance(obj, str):
            if CAUSAL_WORDS.search(obj):
                errors.append(f"{rel}: causal language detected at {where}: {obj[:80]!r}")
        elif not isinstance(obj, bool) and isinstance(obj, float):
            _check_float_value(obj, f"{rel}:{where}", errors)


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
    if not root.is_dir():
        return [f"bundle directory does not exist: {root.name}"]
    root_resolved = root.resolve()

    # 1. Manifest present, bounded, symlink-free, strict JSON, and schema-valid
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return ["manifest.json missing"]
    if manifest_path.is_symlink() or not manifest_path.resolve().is_relative_to(root_resolved):
        return ["manifest.json: symlink or outside-root path forbidden"]
    manifest_size = manifest_path.stat().st_size
    if manifest_size > MAX_FILE_BYTES:
        return [f"manifest.json: {manifest_size} bytes exceeds per-file cap {MAX_FILE_BYTES}"]
    try:
        manifest = load_json_strict(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError, RecursionError) as e:
        return [f"manifest.json is not valid strict JSON: {e}"]
    if not isinstance(manifest, dict):
        return ["manifest.json must be a JSON object"]

    _validate_with_schema(
        manifest,
        CONTRACTS_DIR / "bundle_manifest.schema.json",
        "manifest.json",
        errors,
    )

    gate_meta = manifest.get("gate")
    if not isinstance(gate_meta, dict) or gate_meta.get("passed") is not True:
        errors.append("manifest.json: gate.passed must be true")

    tables = manifest.get("tables", [])
    if not isinstance(tables, list):
        return errors + ["manifest.json: tables must be an array"]

    # 2. No symlinks or unlisted files on disk
    listed = {
        t.get("path")
        for t in tables
        if isinstance(t, dict) and _is_safe_rel_path(t.get("path", ""))
    }
    on_disk: set[str] = set()
    for p in root.rglob("*"):
        if p.is_symlink():
            errors.append(f"{p.relative_to(root).as_posix()}: symbolic links are forbidden in bundle")
            continue
        if p.is_file():
            rel_disk = p.relative_to(root).as_posix()
            if rel_disk != "manifest.json":
                on_disk.add(rel_disk)
    for extra in sorted(on_disk - listed):
        errors.append(f"{extra}: file not listed in the manifest")

    # 3. Per-table checks (strict containment, hash, schema, iterative inspection, K_MIN)
    total_bytes = manifest_size
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    loaded_tables: dict[str, Any] = {}

    for t in tables:
        if not isinstance(t, dict):
            errors.append("manifest.json: table entry must be an object")
            continue
        name = t.get("name", "")
        rel  = t.get("path", "")

        if not isinstance(name, str) or not SAFE_TABLE_NAME_RE.fullmatch(name):
            errors.append(f"{rel or name!r}: invalid table name {name!r}")
            continue
        if name in seen_names:
            errors.append(f"{name}: duplicate table name in manifest")
            continue
        seen_names.add(name)

        if not _is_safe_rel_path(rel):
            errors.append(f"{rel!r}: invalid or unsafe relative table path")
            continue
        if rel in seen_paths:
            errors.append(f"{rel}: duplicate table path in manifest")
            continue
        seen_paths.add(rel)

        path = root / rel
        if path.is_symlink():
            errors.append(f"{rel}: symbolic links are forbidden")
            continue
        if not path.is_file():
            errors.append(f"{rel}: listed but missing")
            continue
        try:
            resolved = path.resolve(strict=True)
        except OSError as e:
            errors.append(f"{rel}: cannot resolve table file ({e})")
            continue
        if not resolved.is_relative_to(root_resolved):
            errors.append(f"{rel}: path resolves outside bundle root")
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

        # Strict JSON Parse
        try:
            data = load_json_strict(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError, UnicodeDecodeError, RecursionError) as e:
            errors.append(f"{rel}: invalid strict JSON — {e}")
            continue
        loaded_tables[name] = data

        # Manifest declared row-count integrity
        declared_rows = t.get("rows")
        if isinstance(data, dict):
            if "rows" in data and isinstance(data["rows"], list):
                actual_rows = len(data["rows"])
            elif "records" in data and isinstance(data["records"], list):
                actual_rows = len(data["records"])
            else:
                actual_rows = 0
            if not isinstance(declared_rows, int) or isinstance(declared_rows, bool) or declared_rows != actual_rows:
                errors.append(f"{rel}: manifest rows={declared_rows!r} != actual {actual_rows}")

        # Table JSON Schema validation (Draft 2020-12)
        table_schema = CONTRACTS_DIR / "tables" / f"{name}.schema.json"
        if table_schema.is_file():
            _validate_with_schema(data, table_schema, rel, errors)
        elif require_table_schemas:
            errors.append(f"{rel}: missing contract schema contracts/tables/{name}.schema.json")

        # Iterative tree checks: depth, forbidden keys, causal prose, finite/6-decimal floats
        _inspect_tree(data, rel, errors)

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

        # No K_MIN-violating singleton tail bins in score_hist (even when non-strict)
        if name == "score_hist" and isinstance(data, dict) and isinstance(data.get("rows"), list):
            for i, row in enumerate(data["rows"]):
                cnt = row.get("count") if isinstance(row, dict) else None
                if isinstance(cnt, bool) or not isinstance(cnt, int) or (cnt != 0 and cnt < K_MIN):
                    errors.append(f"{rel}: rows[{i}].count={cnt!r} violates score_hist suppression (0 or >= {K_MIN})")

        # Discoveries epistemic & XSS/newline guardrail
        if name == "discoveries" and isinstance(data, dict):
            records = data.get("records", [])
            if not isinstance(records, list) or not records:
                errors.append(f"{rel}: records must be a non-empty list")
            else:
                for i, rec in enumerate(records):
                    if not isinstance(rec, dict):
                        errors.append(f"{rel}: records[{i}] must be an object")
                        continue
                    caveat = str(rec.get("caveat", "")).lower()
                    if "synthetic benchmark" not in caveat or "not causation" not in caveat:
                        errors.append(
                            f"{rel}: records[{i}].caveat must include 'synthetic benchmark' and 'not causation'"
                        )
                    did = str(rec.get("discovery_id", ""))
                    if any(ch in did for ch in ("\n", "\r")) or not re.fullmatch(r"D[0-9]{3}", did):
                        errors.append(f"{rel}: records[{i}].discovery_id invalid: {did!r}")
                    for field in ("title", "question", "method", "status_rationale", "caveat"):
                        val = rec.get(field)
                        if isinstance(val, str) and (UNSAFE_TEXT_RE.search(val) or any(ch in val for ch in ("\r", "\n"))):
                            errors.append(f"{rel}: records[{i}].{field} contains unsafe markup or control newlines")

    # 4. Cross-table consistency checks (GB-15)
    models_obj = loaded_tables.get("models")
    graph_obj = loaded_tables.get("model_graph")
    if isinstance(models_obj, dict) and isinstance(graph_obj, dict):
        model_auc = {
            r["model_id"]: float(r["oof_auc"])
            for r in models_obj.get("rows", [])
            if isinstance(r, dict) and "model_id" in r and "oof_auc" in r
        }
        for i, node in enumerate(graph_obj.get("nodes", [])):
            if isinstance(node, dict) and node.get("model_id") in model_auc:
                expected = model_auc[node["model_id"]]
                actual = node.get("oof_auc")
                if (
                    isinstance(actual, (int, float))
                    and not isinstance(actual, bool)
                    and abs(float(actual) - expected) > 1e-6
                ):
                    errors.append(
                        f"model_graph.json: nodes[{i}] {node['model_id']} oof_auc={actual} "
                        f"differs from models.json ({expected})"
                    )

    # 5. Bundle size cap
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
