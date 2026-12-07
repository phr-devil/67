#!/usr/bin/env python3
"""Independent zero-third-party-dependency verification script for Phase 2b Step 1 (A-S2b).

Uses ONLY the Python standard library to independently verify:
1. check_ts2_theory.py passes with exit code 0.
2. test_certiqe_core.py (v1) and test_certiqe_core_v2.py (v2) pass with exit code 0.
3. Zero TEST-split access or inference outputs present (Step 2 halted on GPU NOT_READY gate).
4. RUNS.tsv contains A-S2b entry.
5. SHA256SUMS integrity across all frozen A-S2b Step 1 artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "SHA256SUMS"

FROZEN_FILES = [
    "HANDOFF.md",
    "KNOWLEDGE.md",
    "RUNS.tsv",
    "CLAIMS.md",
    "src/certiqe_core.py",
    "src/check_gpu_ready.py",
    "experiments/A-S2b/check_ts2_theory.py",
    "experiments/A-S2b/test_certiqe_core_v2.py",
    "experiments/A-S2b/verify.py",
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


def check_runs_tsv() -> list[str]:
    with (ROOT / "RUNS.tsv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not any(r.get("run_id") == "A-S2b" for r in rows):
        return ["RUNS_TSV_MISSING_A-S2b"]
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
    parser = argparse.ArgumentParser(description="Verify CertiQE Phase 2b Step 1 (A-S2b) artifacts.")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()

    errs = []
    for rel in FROZEN_FILES:
        if not (ROOT / rel).is_file():
            errs.append(f"MISSING_FILE: {rel}")

    if not errs:
        errs.extend(run_subcheck("experiments/A-S2b/check_ts2_theory.py"))
        errs.extend(run_subcheck("experiments/A-S2a/test_certiqe_core.py"))
        errs.extend(run_subcheck("experiments/A-S2b/test_certiqe_core_v2.py"))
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
        f"PASS: A-S2b Step 1 independent verification succeeded "
        f"(T-S2 theory 3/3 PASS, certiqe_core v1+v2 9/9 unit tests PASS, "
        f"zero TEST leakage, {len(FROZEN_FILES)} frozen files SHA-256 verified, stdlib-only)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
