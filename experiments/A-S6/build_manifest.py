"""Build root manifest.json and root SHA256SUMS aggregating A-S0..A-S6 frozen assets
and self-contained GitHub delivery index. Pure Python standard library only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> Dict[str, str]:
    entries: Dict[str, str] = {}
    if not path.exists():
        return entries
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            entries[parts[1].strip().replace("\\", "/")] = parts[0].strip().lower()
    return entries


def main() -> None:
    stage_manifests = [
        ("A-S1", "experiments/A-S1/SHA256SUMS", "python experiments/A-S1/verify.py"),
        ("A-S2a", "experiments/A-S2a/SHA256SUMS", "python experiments/A-S2a/check_ts1_theory.py"),
        ("A-S2b", "experiments/A-S2b/SHA256SUMS", "python experiments/A-S2b/check_ts2_theory.py"),
        ("A-S2c", "experiments/A-S2c/SHA256SUMS", "python experiments/A-S2c/verify.py"),
        ("A-S2d", "experiments/A-S2d/SHA256SUMS", "python experiments/A-S2d/verify.py"),
        ("A-S3", "experiments/A-S3/SHA256SUMS", "python experiments/A-S3/check_tv2_theory.py"),
        ("A-S3_gpu", "experiments/A-S3_gpu/SHA256SUMS", "python experiments/A-S3_gpu/verify.py"),
        ("A-S4", "experiments/A-S4/SHA256SUMS", "python experiments/A-S4/verify.py"),
        ("A-S5", "experiments/A-S5/SHA256SUMS", "python experiments/A-S5/verify.py"),
    ]

    stages_summary: Dict[str, dict] = {
        "A-S0": {
            "status": "FROZEN",
            "verify_command": "python src/certiqe_core.py",
            "sha256sums_file": None,
            "entry_count": 0,
        }
    }

    for st_name, rel_sum, cmd in stage_manifests:
        p = ROOT / rel_sum
        parsed = parse_sha256sums(p)
        stages_summary[st_name] = {
            "status": "FROZEN",
            "sha256sums_file": rel_sum,
            "sha256sums_digest": sha256_file(p) if p.exists() else None,
            "entry_count": len(parsed),
            "verify_command": cmd,
        }

    stages_summary["A-S6"] = {
        "status": "FROZEN",
        "sha256sums_file": "experiments/A-S6/SHA256SUMS",
        "verify_command": "python experiments/A-S6/verify.py",
    }

    manifest = {
        "project": "CertiQE V2",
        "manuscript_id": "NOT_ASSIGNED",
        "track": "A-Track (Algorithm, Empirical Audit & Self-Contained Replication Package)",
        "date_frozen": "2026-12-07",
        "repository_url": "https://github.com/phr-devil/67",
        "route": "Route A (100% Apache-2.0 Open Models: google/metricx-24-hybrid-large-v2p6 + Unbabel/wmt20-comet-qe-da)",
        "frozen_fusion_params_sha256": sha256_file(ROOT / "experiments/A-S4/frozen_fusion_params.json"),
        "entry_documents": {
            "readme": "README.md",
            "agents": "AGENTS.md",
            "theory": "docs/THEORY.md",
            "algorithm": "docs/ALGORITHM.md",
            "reproducibility_and_handoff": "docs/REPRODUCIBILITY.md",
            "final_blind_test_report": "A-S5_FINAL_TEST_REPORT.md",
            "frozen_ledgers": ["HANDOFF.md", "CLAIMS.md", "KNOWLEDGE.md", "RUNS.tsv"],
        },
        "core_code": {
            "core_library": "src/certiqe_core.py",
            "core_library_version": "v3.1.1",
            "core_library_sha256": sha256_file(ROOT / "src/certiqe_core.py"),
            "theory_verifiers": [
                "experiments/A-S2a/check_ts1_theory.py",
                "experiments/A-S2b/check_ts2_theory.py",
                "experiments/A-S3/check_tv2_theory.py",
            ],
            "blind_test_evaluator": "experiments/A-S5/eval_final_test.py",
            "figure_generator": "experiments/A-S6/make_figures.py",
            "latex_table_exporter": "experiments/A-S6/export_latex_tables.py",
        },
        "claim_evidence_index": [
            {
                "claim_id": "C-004",
                "theory": "docs/THEORY.md (T-S1, T-S2, T1-T3)",
                "code": "src/certiqe_core.py",
                "runs": ["A-S2a", "A-S2b", "A-S2c", "A-S3"],
                "artifacts": ["experiments/A-S2c/cp_exact_20cells.csv"],
            },
            {
                "claim_id": "C-006a",
                "theory": "docs/THEORY.md#32-theorem-t1",
                "code": "src/certiqe_core.py::calibrate_direct_selective_risk",
                "runs": ["A-S5"],
                "artifacts": [
                    "experiments/A-S5/final_table1_direct_vs_cp_test.csv",
                    "tables/table1_to_4.tex",
                    "figures/fig1_direct_vs_cp_test.pdf",
                ],
            },
            {
                "claim_id": "C-006b",
                "theory": "docs/THEORY.md#33-theorem-t2",
                "code": "experiments/A-S4/run_fusion_study.py & experiments/A-S5/eval_final_test.py",
                "runs": ["A-S4", "A-S5"],
                "artifacts": [
                    "experiments/A-S4/frozen_fusion_params.json",
                    "experiments/A-S5/final_table2_fusion_t2_test.csv",
                    "tables/table1_to_4.tex",
                    "figures/fig2_t2_separation_test.pdf",
                ],
            },
            {
                "claim_id": "C-006c",
                "theory": "docs/THEORY.md#34-theorem-t3",
                "code": "src/certiqe_core.py::compute_unlabeled_shift_lower_bound & compute_joint_tv_contrast_reserve",
                "runs": ["A-S5"],
                "artifacts": [
                    "experiments/A-S5/final_table3_shift_and_tv_test.csv",
                    "tables/table1_to_4.tex",
                    "figures/fig3_shift_tv_and_reserve_test.pdf",
                ],
            },
            {
                "claim_id": "C-006d",
                "theory": "docs/THEORY.md#34-theorem-t3",
                "code": "src/certiqe_core.py::route_expected_loss_reduction",
                "runs": ["A-S5"],
                "artifacts": [
                    "experiments/A-S5/final_table4_routing_bootstrap_test.csv",
                    "tables/table1_to_4.tex",
                    "figures/fig4_routing_bootstrap_test.pdf",
                ],
            },
        ],
        "external_dependencies": {
            "offline_verification": "None (Python 3.12 standard library only; data/cache/ included in repo)",
            "figure_regeneration": "matplotlib, numpy",
            "gpu_inference_from_scratch": [
                "data/raw/ (excluded via .gitignore; re-download via experiments/A-S1/study.py from google/wmt-mqm-human-evaluation Apache-2.0 and MLQE-PE CC0-1.0)",
                "google/metricx-24-hybrid-large-v2p6 (Hugging Face, Apache-2.0)",
                "Unbabel/wmt20-comet-qe-da (Hugging Face, Apache-2.0)",
                "torch==2.6.0+cu124, transformers==4.57.6, unbabel-comet==2.2.7, datasets==3.6.0, pyarrow==19.0.1",
            ],
        },
        "missing_or_open_items": [
            "Full journal-formatted prose LaTeX proofs from the companion T-Track conversation are not bundled as a standalone .tex appendix (numerical/exact-Fraction verification and proof sketches are in docs/THEORY.md and check_*_theory.py).",
            "Full journal LaTeX manuscript body drafting (figures/ and tables/table1_to_4.tex are ready for direct inclusion).",
            "data/raw/ is excluded from Git due to raw corpus size; cached model scores (data/cache/) are included for offline verification.",
            "Unbabel/wmt22-cometkiwi-da was excluded (HTTP 403 gated checkpoint; logged in experiments/A-S4/cometkiwi22_manifest.json).",
        ],
        "one_click_stdlib_verification": [
            "python src/certiqe_core.py",
            "python experiments/A-S2a/check_ts1_theory.py",
            "python experiments/A-S2b/check_ts2_theory.py",
            "python experiments/A-S3/check_tv2_theory.py",
            "python experiments/A-S5/verify.py",
            "python experiments/A-S6/verify.py",
        ],
        "stages": stages_summary,
    }

    manifest_path = ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE: {manifest_path}")

    root_entries: List[str] = [
        "README.md",
        "AGENTS.md",
        "manifest.json",
        "docs/THEORY.md",
        "docs/ALGORITHM.md",
        "docs/REPRODUCIBILITY.md",
        "HANDOFF.md",
        "KNOWLEDGE.md",
        "RUNS.tsv",
        "CLAIMS.md",
        "A-S5_FINAL_TEST_REPORT.md",
        "src/certiqe_core.py",
        "experiments/A-S4/frozen_fusion_params.json",
        "experiments/A-S5/final_table1_direct_vs_cp_test.csv",
        "experiments/A-S5/final_table2_fusion_t2_test.csv",
        "experiments/A-S5/final_table3_shift_and_tv_test.csv",
        "experiments/A-S5/final_table4_routing_bootstrap_test.csv",
        "experiments/A-S5/SHA256SUMS",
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

    lines = []
    for rel in root_entries:
        p = ROOT / rel
        assert p.exists(), f"Missing file for root SHA256SUMS: {rel}"
        lines.append(f"{sha256_file(p)}  {rel}")

    root_sum_path = ROOT / "SHA256SUMS"
    root_sum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE: {root_sum_path} ({len(lines)} entries)")


if __name__ == "__main__":
    main()
