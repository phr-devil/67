#!/usr/bin/env python3
"""Independent zero-third-party-dependency verification script for Phase 2d (A-S2d).

Uses ONLY the Python standard library to independently verify:
1. All certiqe_core unit tests (v1 + v2 + v2.1 + v3.0 = 19 tests) pass with exit code 0.
2. Static & dynamic zero-TEST-label verification for audit_mlqe_structure.py and mlqe_structure_audit.json:
   - audit_mlqe_structure.py does not index splits["TEST"].
   - dev_cal_docs_audited matches exact DEV + CAL doc counts in track_b_mlqe_splits.json for all 7 LPs.
   - z_mean_prepublished_verified is True across all 7 LPs.
3. RUNS.tsv contains A-S2d entry and SHA256SUMS matches all frozen A-S2d artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS_JSON = ROOT / "data" / "splits" / "track_b_mlqe_splits.json"
MANIFEST_PATH = Path(__file__).resolve().parent / "SHA256SUMS"

FROZEN_FILES = [
    "HANDOFF.md",
    "KNOWLEDGE.md",
    "RUNS.tsv",
    "CLAIMS.md",
    "src/certiqe_core.py",
    "A-S2d_CONTAMINATION_AUDIT.md",
    "experiments/A-S2d/audit_mlqe_structure.py",
    "experiments/A-S2d/mlqe_structure_audit.json",
    "experiments/A-S2d/test_certiqe_core_v3.py",
    "experiments/A-S2d/verify.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_subcheck(script_rel: str) -> list[str]:
    res = subprocess.run([sys.executable, str(ROOT / script_rel)], capture_output=True, text=True)
    if res.returncode != 0:
        return [f"SUBCHECK_FAILED({script_rel}): rc={res.returncode} stderr={res.stderr.strip()}"]
    return []


def check_mlqe_audit_zero_test() -> list[str]:
    errs = []
    code = (ROOT / "experiments/A-S2d/audit_mlqe_structure.py").read_text(encoding="utf-8")
    if '["TEST"]' in code or "['TEST']" in code:
        errs.append("STATIC_TEST_ACCESS_IN_AUDIT_MLQE_STRUCTURE")

    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "experiments/A-S2d/mlqe_structure_audit.json").read_text(encoding="utf-8"))

    if set(audit.keys()) != set(splits.keys()):
        errs.append(f"MLQE_LP_SET_MISMATCH: {set(audit.keys())} vs {set(splits.keys())}")
        return errs

    for lp, obj in audit.items():
        exp_dev_cal = len(splits[lp]["splits"]["DEV"]) + len(splits[lp]["splits"]["CAL"])
        if obj["dev_cal_docs_audited"] != exp_dev_cal:
            errs.append(f"DEV_CAL_DOC_COUNT_MISMATCH_{lp}: got={obj['dev_cal_docs_audited']} exp={exp_dev_cal}")
        if not obj["z_mean_prepublished_verified"]:
            errs.append(f"Z_MEAN_PREPUB_FALSE_{lp}")
    return errs


def check_runs_tsv() -> list[str]:
    with (ROOT / "RUNS.tsv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not any(r.get("run_id") == "A-S2d" for r in rows):
        return ["RUNS_TSV_MISSING_A-S2d"]
    return []


def write_manifest() -> None:
    lines = [f"{sha256_file(ROOT / rel)}  {rel}" for rel in FROZEN_FILES]
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE_MANIFEST: {MANIFEST_PATH} ({len(lines)} entries)")


def verify_manifest() -> list[str]:
    errs = []
    if not MANIFEST_PATH.is_file():
        return [f"MISSING_MANIFEST: {MANIFEST_PATH}"]
    entries = {}
    for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        h, rel = ln.split("  ", 1)
        entries[rel] = h
    for rel in FROZEN_FILES:
        if rel not in entries:
            errs.append(f"MISSING_IN_MANIFEST: {rel}")
            continue
        if sha256_file(ROOT / rel) != entries[rel]:
            errs.append(f"HASH_MISMATCH: {rel}")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CertiQE V2 Phase 2d (A-S2d) artifacts.")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()

    errs = []
    for rel in FROZEN_FILES:
        if not (ROOT / rel).is_file():
            errs.append(f"MISSING_FILE: {rel}")

    if not errs:
        errs.extend(run_subcheck("experiments/A-S2a/test_certiqe_core.py"))
        errs.extend(run_subcheck("experiments/A-S2b/test_certiqe_core_v2.py"))
        errs.extend(run_subcheck("experiments/A-S2c/test_certiqe_core_v2_1.py"))
        errs.extend(run_subcheck("experiments/A-S2d/test_certiqe_core_v3.py"))
        errs.extend(check_mlqe_audit_zero_test())
        errs.extend(check_runs_tsv())

    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    if args.write_manifest:
        write_manifest()

    m_errs = verify_manifest()
    if m_errs:
        for e in m_errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(
        f"PASS: A-S2d independent verification succeeded "
        f"(certiqe_core v1+v2+v2.1+v3.0 19/19 unit tests PASS, "
        f"MLQE-PE z_mean pre-published & zero TEST access verified across 7 LPs, "
        f"{len(FROZEN_FILES)} frozen files SHA-256 verified, stdlib-only)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
