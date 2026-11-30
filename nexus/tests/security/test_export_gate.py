"""
nexus/tests/security/test_export_gate.py — N2-2 / N1-2
======================================================
Security and contract tests for the export gate.
Every violation fixture must FAIL closed; clean fixtures and mock bundle must PASS.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from nexus.research.export_gate import K_MIN, check_bundle


def _make_minimal_bundle(tmp: Path, row_n: int = K_MIN + 10) -> Path:
    """Create a minimal passing bundle in *tmp*."""
    table_data = {"rows": [{"n": row_n, "metric": 0.123456}]}
    table_text = json.dumps(table_data)
    table_path = tmp / "sample.json"
    table_path.write_text(table_text, encoding="utf-8")
    sha = hashlib.sha256(table_text.encode()).hexdigest()
    manifest = {
        "bundle_version": "1.0.0",
        "generated_at": "2026-12-01T00:00:00+00:00",
        "git_commit": "abc1234",
        "input_hashes": {
            "train_csv":    "a" * 64,
            "test_csv":     "b" * 64,
            "external_csv": "c" * 64,
        },
        "tables": [{
            "name": "sample",
            "path": "sample.json",
            "kind": "cell",
            "rows": 1,
            "sha256": sha,
            "k_min": K_MIN,
        }],
        "discoveries": [],
        "gate": {"passed": True, "version": "1.1.0", "checks": ["all"]},
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp


class TestExportGateClean:
    def test_minimal_bundle_passes(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        errors = check_bundle(bundle)
        assert errors == [], f"Clean bundle should pass. Got: {errors}"

    def test_strict_schema_fails_when_contract_missing(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        errors = check_bundle(bundle, require_table_schemas=True)
        assert any("missing contract schema" in e for e in errors)


class TestExportGateViolations:
    def test_missing_manifest(self, tmp_path: Path):
        errors = check_bundle(tmp_path)
        assert any("manifest.json missing" in e for e in errors)

    def test_forbidden_key_id(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        tpath = tmp_path / "sample.json"
        data = json.loads(tpath.read_text(encoding="utf-8"))
        data["rows"][0]["id"] = "row-001"
        text = json.dumps(data)
        tpath.write_text(text, encoding="utf-8")
        mpath = tmp_path / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"][0]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("forbidden key" in e and "'id'" in e for e in errors)

    def test_n_below_kmin(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path, row_n=K_MIN - 1)
        errors = check_bundle(bundle)
        assert any(f"K_MIN={K_MIN}" in e for e in errors)

    def test_unlisted_file(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        (tmp_path / "secret_rows.json").write_text("{}", encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("not listed" in e for e in errors)

    def test_hash_mismatch(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        (tmp_path / "sample.json").write_text('{"rows":[{"n":999,"tampered":true}]}', encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("hash mismatch" in e for e in errors)

    def test_causal_language_rejected(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        tpath = tmp_path / "sample.json"
        data = {"rows": [{"n": K_MIN + 1, "note": "High amount causes fraud"}]}
        text = json.dumps(data)
        tpath.write_text(text, encoding="utf-8")
        mpath = tmp_path / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"][0]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("causal language" in e for e in errors)

    def test_precision_limit_rejected(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        tpath = tmp_path / "sample.json"
        data = {"rows": [{"n": K_MIN + 1, "metric": 0.123456789}]}
        text = json.dumps(data)
        tpath.write_text(text, encoding="utf-8")
        mpath = tmp_path / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"][0]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        errors = check_bundle(bundle)
        assert any("decimal places" in e or "precision" in e for e in errors)

    def test_scientific_notation_precision_and_nonfinite_rejected(self, tmp_path: Path):
        bundle = _make_minimal_bundle(tmp_path)
        tpath = tmp_path / "sample.json"
        mpath = tmp_path / "manifest.json"

        # 1.234567e-05 has 11 decimal places (must reject, unlike 5.1e-05 which has 6)
        bad_sci = '{"rows":[{"n":60,"metric":1.234567e-05}]}'
        tpath.write_text(bad_sci, encoding="utf-8")
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["tables"][0]["sha256"] = hashlib.sha256(bad_sci.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        assert any("exceeds 6 decimal places" in e for e in check_bundle(bundle))

        # 5.1e-05 has 6 decimal places -> allowed
        ok_sci = '{"rows":[{"n":60,"metric":5.1e-05}]}'
        tpath.write_text(ok_sci, encoding="utf-8")
        mdata["tables"][0]["sha256"] = hashlib.sha256(ok_sci.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        assert check_bundle(bundle) == []

        # NaN / Infinity must be rejected at strict JSON parse time
        nan_raw = '{"rows":[{"n":60,"metric":NaN}]}'
        tpath.write_text(nan_raw, encoding="utf-8")
        mdata["tables"][0]["sha256"] = hashlib.sha256(nan_raw.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        assert any("invalid strict JSON" in e for e in check_bundle(bundle))

    def test_traversal_deep_nesting_gate_flag_and_dups_rejected(self, tmp_path: Path):
        # Path traversal test in clean separate directory
        outside = tmp_path / "outside.json"
        out_text = '{"rows":[{"n":60}]}'
        outside.write_text(out_text, encoding="utf-8")

        seed_dir = tmp_path / "seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        trav_dir = tmp_path / "trav"
        trav_dir.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((_make_minimal_bundle(seed_dir) / "manifest.json").read_text(encoding="utf-8"))
        manifest["tables"][0]["path"] = "../outside.json"
        manifest["tables"][0]["sha256"] = hashlib.sha256(out_text.encode()).hexdigest()
        (trav_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        trav_errors = check_bundle(trav_dir)
        assert any("unsafe relative table path" in e or "does not match" in e for e in trav_errors)

        # gate.passed=False rejected
        bfalse_dir = tmp_path / "bfalse"
        bfalse_dir.mkdir(parents=True, exist_ok=True)
        b_false = _make_minimal_bundle(bfalse_dir)
        mpath = b_false / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["gate"]["passed"] = False
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        assert any("gate.passed must be true" in e for e in check_bundle(b_false))

        # Deep nesting 250 levels rejected cleanly without RecursionError
        bdeep_dir = tmp_path / "bdeep"
        bdeep_dir.mkdir(parents=True, exist_ok=True)
        b_deep = _make_minimal_bundle(bdeep_dir)
        old_limit = sys.getrecursionlimit()
        deep_text = '{"rows":[{"n":60,"nested":' + "[" * 250 + "1" + "]" * 250 + "}]}"
        (b_deep / "sample.json").write_text(deep_text, encoding="utf-8")
        m_deep = json.loads((b_deep / "manifest.json").read_text(encoding="utf-8"))
        m_deep["tables"][0]["sha256"] = hashlib.sha256(deep_text.encode()).hexdigest()
        (b_deep / "manifest.json").write_text(json.dumps(m_deep), encoding="utf-8")
        assert sys.getrecursionlimit() == old_limit
        assert any("MAX_JSON_DEPTH" in e for e in check_bundle(b_deep))

        # Duplicate JSON keys rejected
        bdup_dir = tmp_path / "bdup"
        bdup_dir.mkdir(parents=True, exist_ok=True)
        b_dup = _make_minimal_bundle(bdup_dir)
        dup_text = '{"rows":[{"n":60,"n":1}]}'
        (b_dup / "sample.json").write_text(dup_text, encoding="utf-8")
        m_dup = json.loads((b_dup / "manifest.json").read_text(encoding="utf-8"))
        m_dup["tables"][0]["sha256"] = hashlib.sha256(dup_text.encode()).hexdigest()
        (b_dup / "manifest.json").write_text(json.dumps(m_dup), encoding="utf-8")
        assert any("duplicate JSON object key" in e for e in check_bundle(b_dup))

    def test_score_hist_small_bin_empty_discoveries_and_graph_mismatch(self, tmp_path: Path):
        mock_src = ROOT / "nexus" / "mock" / "bundle"
        import shutil
        copy_dir = tmp_path / "mock_copy"
        shutil.copytree(mock_src, copy_dir)
        mpath = copy_dir / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))

        # score_hist count=1 rejected even without strict schemas
        sh_path = copy_dir / "score_hist.json"
        sh_data = json.loads(sh_path.read_text(encoding="utf-8"))
        sh_data["rows"][0]["count"] = 1
        sh_txt = json.dumps(sh_data)
        sh_path.write_text(sh_txt, encoding="utf-8")
        for entry in mdata["tables"]:
            if entry["name"] == "score_hist":
                entry["sha256"] = hashlib.sha256(sh_txt.encode()).hexdigest()

        # model_graph oof_auc divergence rejected
        mg_path = copy_dir / "model_graph.json"
        mg_data = json.loads(mg_path.read_text(encoding="utf-8"))
        mg_data["nodes"][0]["oof_auc"] = 0.85
        mg_txt = json.dumps(mg_data)
        mg_path.write_text(mg_txt, encoding="utf-8")
        for entry in mdata["tables"]:
            if entry["name"] == "model_graph":
                entry["sha256"] = hashlib.sha256(mg_txt.encode()).hexdigest()

        # discoveries empty or unsafe HTML rejected
        d_path = copy_dir / "discoveries.json"
        d_data = json.loads(d_path.read_text(encoding="utf-8"))
        d_data["records"][0]["title"] = "<script>alert(1)</script> synthetic pool"
        d_txt = json.dumps(d_data)
        d_path.write_text(d_txt, encoding="utf-8")
        for entry in mdata["tables"]:
            if entry["name"] == "discoveries":
                entry["sha256"] = hashlib.sha256(d_txt.encode()).hexdigest()

        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        errs = check_bundle(copy_dir, require_table_schemas=True)
        assert any("violates score_hist suppression" in e for e in errs)
        assert any("differs from models.json" in e for e in errs)
        assert any("unsafe markup" in e for e in errs)

    def test_manifest_disc_mismatch_all_string_xss_sim_gap_sym_corr_and_symlink(self, tmp_path: Path, monkeypatch):
        import shutil
        mock_src = ROOT / "nexus" / "mock" / "bundle"
        bdir = tmp_path / "full_copy"
        shutil.copytree(mock_src, bdir)
        mpath = bdir / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))

        # 1. manifest.discoveries mismatch
        mdata["discoveries"] = [{"id": "D999", "status": "Validated"}]

        # 2. XSS in discoveries.effect.unit & models.name
        dpath = bdir / "discoveries.json"
        ddata = json.loads(dpath.read_text(encoding="utf-8"))
        ddata["records"][0]["effect"]["unit"] = "<script>alert(1)</script>"
        dtxt = json.dumps(ddata)
        dpath.write_text(dtxt, encoding="utf-8")

        mopath = bdir / "models.json"
        modata = json.loads(mopath.read_text(encoding="utf-8"))
        modata["rows"][0]["name"] = "<img src=x onerror=alert(1)>"
        motxt = json.dumps(modata)
        mopath.write_text(motxt, encoding="utf-8")

        # 3. Non-contiguous simulator bin gap
        spath = bdir / "simulator.json"
        sdata = json.loads(spath.read_text(encoding="utf-8"))
        for r in sdata["rows"]:
            if r["feature"] == "amount_usd" and r["bin_index"] == 1:
                r["bin_low"] = 0.2
        stxt = json.dumps(sdata)
        spath.write_text(stxt, encoding="utf-8")

        # 4. Asymmetric correlation matrix
        cpath = bdir / "corr_matrix.json"
        cdata = json.loads(cpath.read_text(encoding="utf-8"))
        cdata["matrix"][0][1] = 0.81
        cdata["matrix"][1][0] = 0.99
        ctxt = json.dumps(cdata)
        cpath.write_text(ctxt, encoding="utf-8")

        for entry in mdata["tables"]:
            if entry["name"] == "discoveries":
                entry["sha256"] = hashlib.sha256(dtxt.encode()).hexdigest()
            elif entry["name"] == "models":
                entry["sha256"] = hashlib.sha256(motxt.encode()).hexdigest()
            elif entry["name"] == "simulator":
                entry["sha256"] = hashlib.sha256(stxt.encode()).hexdigest()
            elif entry["name"] == "corr_matrix":
                entry["sha256"] = hashlib.sha256(ctxt.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")

        errs = check_bundle(bdir, require_table_schemas=True)
        assert any("discoveries index does not match" in e for e in errs)
        assert any("effect.unit" in e and "unsafe markup" in e for e in errs)
        assert any("rows[0].name" in e and "unsafe markup" in e for e in errs)
        assert any("non-contiguous bins" in e for e in errs)
        assert any("matrix not symmetric" in e for e in errs)

        # 5. Symlink rejection guard (mocked for unprivileged Windows host compatibility)
        monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "manifest.json")
        sym_errs = check_bundle(mock_src)
        assert any("symlink" in e.lower() for e in sym_errs)

    def test_malformed_types_c0_tabs_svg_data_entities_and_microgap(self, tmp_path: Path, monkeypatch):
        import shutil
        mock_src = ROOT / "nexus" / "mock" / "bundle"
        bdir = tmp_path / "adv_copy"
        shutil.copytree(mock_src, bdir)
        mpath = bdir / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))

        # 1. Mixed bin_index type ('zero' str vs int) and non-numeric models.oof_auc must NOT crash
        sim_p = bdir / "simulator.json"
        sim_d = json.loads(sim_p.read_text(encoding="utf-8"))
        sim_d["rows"][0]["bin_index"] = "zero"
        sim_d["rows"][-1]["bin_low"] = 0.900001  # micro-gap (>1e-7)
        sim_txt = json.dumps(sim_d)
        sim_p.write_text(sim_txt, encoding="utf-8")

        mod_p = bdir / "models.json"
        mod_d = json.loads(mod_p.read_text(encoding="utf-8"))
        mod_d["rows"][0]["oof_auc"] = "bad"
        mod_txt = json.dumps(mod_d)
        mod_p.write_text(mod_txt, encoding="utf-8")

        # 2. C0 tab, vbscript:, data:image/svg+xml, and &#x3c; entity injection rejected globally
        val_p = bdir / "validity.json"
        val_d = json.loads(val_p.read_text(encoding="utf-8"))
        val_d["rows"][0]["note"] = "java\tscript:alert(1)"
        val_d["rows"][1]["note"] = "vbscript:msgbox(1) data:image/svg+xml;base64,PHN2Zz4="
        val_d["rows"][2]["note"] = "&#x3c;script&#x3e;alert(1)"
        val_txt = json.dumps(val_d)
        val_p.write_text(val_txt, encoding="utf-8")

        for entry in mdata["tables"]:
            if entry["name"] == "simulator":
                entry["sha256"] = hashlib.sha256(sim_txt.encode()).hexdigest()
            elif entry["name"] == "models":
                entry["sha256"] = hashlib.sha256(mod_txt.encode()).hexdigest()
            elif entry["name"] == "validity":
                entry["sha256"] = hashlib.sha256(val_txt.encode()).hexdigest()
        mpath.write_text(json.dumps(mdata), encoding="utf-8")

        errs = check_bundle(bdir, require_table_schemas=True)
        assert any("invalid feature or bin_index type" in e for e in errs)
        assert any("non-contiguous bins" in e for e in errs)
        assert any("validity.json: unsafe markup or control characters" in e for e in errs)
