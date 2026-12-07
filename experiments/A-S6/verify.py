"""Independent stdlib-only verifier for Phase 6 (A-S6).
Verifies:
1. All 4 publication figures exist in both PDF (valid %PDF header) and PNG (valid PNG header) and are non-empty.
2. tables/table1_to_4.tex exists, contains 4 booktabs tables, and all key anchor values
   computed dynamically from frozen experiments/A-S5/final_table1..4.csv match 100% exactly.
3. Root reproduction assets (README.md, AGENTS.md, manifest.json, SHA256SUMS) exist and pass integrity checks.
4. Frozen A-S4 params SHA-256 and A-S6 SHA256SUMS pass with 0 mismatches.

Pure Python standard library ONLY (zero third-party dependencies).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
A_S5_DIR = ROOT / "experiments" / "A-S5"
A_S6_DIR = ROOT / "experiments" / "A-S6"
FIG_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"

EXPECTED_FROZEN_PARAMS_SHA256 = "53a42ea20e3a1ed4cbdd19190a1dd657ccd1501bafecdf935d80e163d63c3967"

A_S6_MANIFEST_FILES = [
    "README.md",
    "AGENTS.md",
    "manifest.json",
    "SHA256SUMS",
    "docs/THEORY.md",
    "docs/ALGORITHM.md",
    "docs/REPRODUCIBILITY.md",
    "figures/fig1_direct_vs_cp_test.pdf",
    "figures/fig1_direct_vs_cp_test.png",
    "figures/fig2_t2_separation_test.pdf",
    "figures/fig2_t2_separation_test.png",
    "figures/fig3_shift_tv_and_reserve_test.pdf",
    "figures/fig3_shift_tv_and_reserve_test.png",
    "figures/fig4_routing_bootstrap_test.pdf",
    "figures/fig4_routing_bootstrap_test.png",
    "tables/table1_to_4.tex",
    "experiments/A-S6/make_figures.py",
    "experiments/A-S6/export_latex_tables.py",
    "experiments/A-S6/build_manifest.py",
    "experiments/A-S6/verify.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_figures() -> None:
    stems = [
        "fig1_direct_vs_cp_test",
        "fig2_t2_separation_test",
        "fig3_shift_tv_and_reserve_test",
        "fig4_routing_bootstrap_test",
    ]
    for stem in stems:
        pdf_p = FIG_DIR / f"{stem}.pdf"
        png_p = FIG_DIR / f"{stem}.png"
        assert pdf_p.exists() and pdf_p.stat().st_size > 10_000, f"Invalid/empty PDF: {pdf_p}"
        assert png_p.exists() and png_p.stat().st_size > 20_000, f"Invalid/empty PNG: {png_p}"
        assert pdf_p.read_bytes()[:5] == b"%PDF-", f"Bad PDF header: {pdf_p}"
        assert png_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"Bad PNG header: {png_p}"


def verify_latex_anchors() -> int:
    tex_path = TABLES_DIR / "table1_to_4.tex"
    assert tex_path.exists() and tex_path.stat().st_size > 2000, "Missing/empty table1_to_4.tex"
    tex = tex_path.read_text(encoding="utf-8")

    assert tex.count("\\begin{table*}") == 4, "Expected 4 table* blocks"
    assert tex.count("\\toprule") == 4, "Expected 4 booktabs toprule"
    assert tex.count("\\bottomrule") == 4, "Expected 4 booktabs bottomrule"

    checked = 0

    # Table 1 anchors dynamically computed from A-S5 CSV
    t1 = {(r["group"], r["model"], r["tau"], r["delta"]): r for r in load_csv(A_S5_DIR / "final_table1_direct_vs_cp_test.csv")}
    for grp, mdl, tau_s in [
        ("WMT23_24_ALL_POOLED", "F0_metricx_W1", "0.10"),
        ("WMT23_24_ALL_POOLED", "F0_metricx_W1", "0.20"),
        ("WMT23_zh-en", "F0_metricx_W1", "0.10"),
        ("WMT24_en-de", "F0_metricx_W1", "0.10"),
        ("WMT23_he-en", "F0_comet20_W1", "0.20"),
        ("TrackA_en-de_pooled", "F0_metricx_W1", "0.10"),
        ("MLQE-PE_ro-en", "F0_metricx_W1", "0.20"),
        ("MLQE-PE_ru-en", "F0_comet20_W1", "0.10"),
        ("MLQE-PE_ru-en", "F0_metricx_W1", "0.20"),
        ("MLQE-PE_en-zh", "F0_comet20_W1", "0.20"),
    ]:
        r = t1[(grp, mdl, tau_s, "0.05")]
        cp_risk_tok = f"{float(r['cp_test_fp_risk']) * 100.0:.2f}\\%"
        assert cp_risk_tok in tex, f"Missing Table 1 anchor {cp_risk_tok} for {grp}"
        checked += 1
        if r["m1_status"] == "OK":
            m1_cov_tok = f"{float(r['m1_test_cov']) * 100.0:.2f}\\%"
            m1_risk_tok = f"{float(r['m1_test_fp_risk']) * 100.0:.2f}\\%"
            assert m1_cov_tok in tex and m1_risk_tok in tex, f"Missing M=1 anchor for {grp}"
            checked += 2

    # Table 2 anchors dynamically computed from A-S5 CSV
    t2 = {(r["group"], r["strategy"], r["tau"], r["delta"]): r for r in load_csv(A_S5_DIR / "final_table2_fusion_t2_test.csv")}
    for grp, st, tau_s in [
        ("MLQE-PE_ru-en", "F2_pred_opt", "0.15"),
        ("MLQE-PE_ru-en", "F3_cert_opt", "0.15"),
        ("MLQE-PE_ru-en", "F1_cross_model_ens", "0.10"),
        ("MLQE-PE_en-zh", "F1_heuristic_W1_4", "0.20"),
        ("MLQE-PE_en-zh", "F0_metricx_W1", "0.20"),
    ]:
        r = t2[(grp, st, tau_s, "0.05")]
        auroc_tok = f"{float(r['test_auroc']):.4f}"
        cov_tok = f"{float(r['m1_test_cov']) * 100.0:.2f}\\%"
        assert auroc_tok in tex and cov_tok in tex, f"Missing Table 2 anchor for {grp}/{st}"
        checked += 2

    # Table 3 anchors dynamically computed from A-S5 CSV
    t3 = load_csv(A_S5_DIR / "final_table3_shift_and_tv_test.csv")
    res_ru = [r for r in t3 if r["cal_group"] == "MLQE-PE_ru-en" and r["tau"] == "0.20"][0]
    assert f"+{float(res_ru['hat_rho_max_cons']):.4f}" in tex, "Missing +0.0361 reserve in Table 3"
    assert f"{float(res_ru['rho_max_point']):.4f}" in tex, "Missing 0.0583 point reserve in Table 3"
    checked += 2
    for cal_g, test_g in [
        ("MLQE-PE_en-de", "MLQE-PE_ne-en"),
        ("MLQE-PE_en-de", "MLQE-PE_si-en"),
        ("MLQE-PE_en-de", "MLQE-PE_et-en"),
        ("MLQE-PE_en-de", "MLQE-PE_ro-en"),
        ("TrackA_en-de_pooled", "WMT23_he-en"),
    ]:
        r = [x for x in t3 if x["cal_group"] == cal_g and x["test_group"] == test_g and x["tau"] == "0.10"][0]
        tok10 = f"{float(r['rho_lb_k10']):.4f}"
        assert tok10 in tex, f"Missing Table 3 rho_lb_k10 {tok10} for {cal_g}->{test_g}"
        checked += 1

    # Table 4 anchors dynamically computed from A-S5 CSV
    t4 = {(r["group"], r["eta_human"], r["budget_ratio"]): r for r in load_csv(A_S5_DIR / "final_table4_routing_bootstrap_test.csv")}
    for grp, b_s in [
        ("WMT23_24_ALL_POOLED", "0.30"),
        ("WMT23_24_ALL_POOLED", "0.50"),
        ("WMT23_he-en", "0.30"),
        ("TrackA_en-de_pooled", "0.50"),
        ("TrackA_zh-en_pooled", "0.50"),
        ("MLQE-PE_si-en", "0.50"),
        ("MLQE-PE_ru-en", "0.30"),
    ]:
        r = t4[(grp, "0.00", b_s)]
        v2_tok = f"{float(r['v2_sys_err']):.4f}"
        gr = float(r["gain_vs_rand"]) * 100.0
        gr_lo = float(r["gain_vs_rand_ci95_lo"]) * 100.0
        gr_hi = float(r["gain_vs_rand_ci95_hi"]) * 100.0
        ci_tok = f"{'+' if gr >= 0 else ''}{gr:.2f} [{'+' if gr_lo >= 0 else ''}{gr_lo:.2f}, {'+' if gr_hi >= 0 else ''}{gr_hi:.2f}]"
        assert v2_tok in tex and ci_tok in tex, f"Missing Table 4 anchor {v2_tok} / {ci_tok} for {grp}"
        checked += 2

    return checked


def verify_sha256sums_file(sum_path: Path) -> int:
    assert sum_path.exists(), f"Missing SHA256SUMS: {sum_path}"
    count = 0
    for raw in sum_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        target = ROOT / rel.strip()
        assert target.exists(), f"Missing hashed file: {rel}"
        actual = sha256_file(target)
        assert actual == expected.lower(), f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}"
        count += 1
    return count


def write_a_s6_manifest() -> int:
    lines = []
    for rel in A_S6_MANIFEST_FILES:
        p = ROOT / rel
        assert p.exists(), f"Missing A-S6 file: {rel}"
        lines.append(f"{sha256_file(p)}  {rel}")
    out_p = A_S6_DIR / "SHA256SUMS"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE_MANIFEST: {out_p} ({len(lines)} entries)")
    return len(lines)


def main() -> None:
    write_mode = "--write-manifest" in sys.argv[1:]

    # 1. Frozen A-S4 parameter immutability check
    params_sha = sha256_file(ROOT / "experiments/A-S4/frozen_fusion_params.json")
    assert params_sha == EXPECTED_FROZEN_PARAMS_SHA256, "frozen_fusion_params.json modified!"

    # 2. Figures & LaTeX anchors
    verify_figures()
    n_anchors = verify_latex_anchors()

    # 3. Root assets & manifest.json
    assert (ROOT / "README.md").exists() and (ROOT / "README.md").stat().st_size > 1000
    assert (ROOT / "AGENTS.md").exists() and (ROOT / "AGENTS.md").stat().st_size > 500
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frozen_fusion_params_sha256"] == EXPECTED_FROZEN_PARAMS_SHA256
    assert "A-S6" in manifest["stages"] and "A-S5" in manifest["stages"]

    if write_mode:
        write_a_s6_manifest()

    n_root = verify_sha256sums_file(ROOT / "SHA256SUMS")
    n_s6 = verify_sha256sums_file(A_S6_DIR / "SHA256SUMS")

    print(
        f"PASS: A-S6 final verification succeeded "
        f"(8 figures PDF+PNG valid, 4 booktabs LaTeX tables with {n_anchors} dynamic CSV anchors exact-matched, "
        f"root SHA256SUMS {n_root} entries & A-S6 SHA256SUMS {n_s6} entries verified, stdlib-only)."
    )


if __name__ == "__main__":
    main()
