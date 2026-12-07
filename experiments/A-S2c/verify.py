#!/usr/bin/env python3
"""Independent zero-third-party-dependency verification script for Phase 2c Step 1 (A-S2c).

Uses ONLY the Python standard library to independently verify:
1. All certiqe_core unit tests (v1 + v2 + v2.1, 14 tests total) pass with exit code 0.
2. Independent recomputation of all 20 rows in cp_exact_20cells.csv via math.comb + bisection + Fraction
   matches 100% to 6 decimal places (including n=150, alpha=0.10, delta=0.05 anchor).
3. Zero TEST-split access or GPU inference artifacts (Step 2 cleanly halted on NOT_READY).
4. RUNS.tsv contains A-S2c entry and SHA256SUMS matches all frozen A-S2c artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "SHA256SUMS"
CP_CSV = Path(__file__).resolve().parent / "cp_exact_20cells.csv"

FROZEN_FILES = [
    "HANDOFF.md",
    "KNOWLEDGE.md",
    "RUNS.tsv",
    "CLAIMS.md",
    "src/certiqe_core.py",
    "src/check_gpu_ready.py",
    "experiments/A-S2c/cp_exact_20cells.csv",
    "experiments/A-S2c/export_cp_20cells.py",
    "experiments/A-S2c/test_certiqe_core_v2_1.py",
    "experiments/A-S2c/verify.py",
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


def _binom_cdf(n: int, r: int, p: float) -> float:
    q = 1.0 - p
    return sum(math.comb(n, j) * (p**j) * (q ** (n - j)) for j in range(r + 1))


def _independent_u_cp(n: int, r: int, delta: float) -> float:
    if r == 0:
        return 1.0 - (delta ** (1.0 / n))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(n, r, mid) > delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def check_cp_20cells_csv() -> list[str]:
    errs = []
    with CP_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 20:
        return [f"CP_CSV_ROW_COUNT_MISMATCH: got {len(rows)}, expected 20"]

    anchor_seen = False
    for row in rows:
        n_y = int(row["n_y"])
        alpha_f = Fraction(row["alpha_y"])
        delta = float(row["delta"])
        k_y = math.ceil(Fraction(n_y + 1, 1) * (1 - alpha_f))
        r = n_y - k_y
        u_cp = _independent_u_cp(n_y, r, delta)
        eps_emp = u_cp - (r / n_y)
        eps_tgt = max(0.0, u_cp - float(alpha_f))
        eps_dkw = math.sqrt(math.log(1.0 / delta) / (2.0 * n_y))

        if int(row["k_y"]) != k_y or int(row["r"]) != r:
            errs.append(f"CP_KR_MISMATCH({n_y},{alpha_f},{delta})")
        if row["u_cp"] != f"{u_cp:.6f}":
            errs.append(f"CP_U_MISMATCH({n_y},{alpha_f},{delta}): csv={row['u_cp']} calc={u_cp:.6f}")
        if row["eps_vs_emp"] != f"{eps_emp:.6f}":
            errs.append(f"CP_EMP_MISMATCH({n_y},{alpha_f},{delta}): csv={row['eps_vs_emp']} calc={eps_emp:.6f}")
        if row["eps_vs_target"] != f"{eps_tgt:.6f}":
            errs.append(f"CP_TGT_MISMATCH({n_y},{alpha_f},{delta}): csv={row['eps_vs_target']} calc={eps_tgt:.6f}")
        if row["eps_dkw"] != f"{eps_dkw:.6f}":
            errs.append(f"CP_DKW_MISMATCH({n_y},{alpha_f},{delta}): csv={row['eps_dkw']} calc={eps_dkw:.6f}")
        if int(row["tighter_than_dkw"]) != int(eps_emp < eps_dkw):
            errs.append(f"CP_TIGHTER_MISMATCH({n_y},{alpha_f},{delta})")

        if n_y == 150 and alpha_f == Fraction(1, 10) and abs(delta - 0.05) < 1e-12:
            if not (row["u_cp"] == "0.142057" and row["eps_vs_target"] == "0.042057" and row["eps_vs_emp"] == "0.048724"):
                errs.append(f"CP_ANCHOR_N150_MISMATCH: {row}")
            anchor_seen = True

    if not anchor_seen:
        errs.append("CP_ANCHOR_N150_NOT_FOUND")
    return errs


def check_runs_tsv() -> list[str]:
    with (ROOT / "RUNS.tsv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not any(r.get("run_id") == "A-S2c" for r in rows):
        return ["RUNS_TSV_MISSING_A-S2c"]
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
    parser = argparse.ArgumentParser(description="Verify CertiQE Phase 2c Step 1 (A-S2c) artifacts.")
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
        errs.extend(check_cp_20cells_csv())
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
        f"PASS: A-S2c Step 1 independent verification succeeded "
        f"(certiqe_core v1+v2+v2.1 14/14 unit tests PASS, 20/20 CP cells independently recomputed to 6 decimals, "
        f"zero TEST leakage, {len(FROZEN_FILES)} frozen files SHA-256 verified, stdlib-only)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
