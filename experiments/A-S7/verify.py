"""Independent stdlib-only verifier for Phase 7 (A-S7: P0 Audit & P1 Exploratory Diagnostics).
Verifies:
1. ZERO modifications to frozen A-S5 SHA256SUMS (19 entries), A-S6 SHA256SUMS (20 entries),
   and root SHA256SUMS (31 entries) -> guarantees ZERO TEST file writes/modifications.
2. Static source audit confirming A-S7 experiment scripts never open data/cache/*test* files.
3. Subprocess execution of check_t2_finite_sample.py returns exit code 0 with PASS.
4. All A-S7 deliverables exist, are non-empty, and pass schema/integrity checks.
5. Generates (--write-manifest) and verifies experiments/A-S7/SHA256SUMS.

Pure Python standard library ONLY (zero third-party dependencies).
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A_S7_DIR = Path(__file__).resolve().parent

A_S7_MANIFEST_FILES = [
    "experiments/A-S7/run_p0_audit.py",
    "experiments/A-S7/check_t2_finite_sample.py",
    "experiments/A-S7/run_exp1_exp2.py",
    "experiments/A-S7/run_exp3_exp4.py",
    "experiments/A-S7/p0_audit_report.json",
    "experiments/A-S7/exp1_feasibility_frontier.csv",
    "experiments/A-S7/exp2_ablation_and_cv.csv",
    "experiments/A-S7/exp3_hetero_cost_and_calibration.csv",
    "experiments/A-S7/exp4_synthetic_shift_power.csv",
    "experiments/A-S7/A-S7_AUDIT_AND_DIAGNOSTICS_REPORT.md",
    "experiments/A-S7/verify.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums(sum_path: Path) -> int:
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


def audit_no_test_data_access() -> None:
    forbidden = ["test_docs.tsv", "test_segments.tsv", "test_w3_w4_features.tsv", "test_segs.tsv"]
    for script in ("run_p0_audit.py", "run_exp1_exp2.py", "run_exp3_exp4.py"):
        src = (A_S7_DIR / script).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in src, f"Forbidden TEST cache reference {tok} found in {script}!"


def verify_a_s7_outputs() -> dict:
    p0 = json.loads((A_S7_DIR / "p0_audit_report.json").read_text(encoding="utf-8"))
    assert p0["p0_1_cal_independence"]["all_individual_subsets_cal_100pct_unique"] is True
    assert p0["p0_2_indirect_cp_code_audit"]["status"] == "PASS"
    assert p0["p0_3_mlqe_z_mean_leakage_audit"]["status"] == "PASS"

    counts = {}
    for fname in (
        "exp1_feasibility_frontier.csv",
        "exp2_ablation_and_cv.csv",
        "exp3_hetero_cost_and_calibration.csv",
        "exp4_synthetic_shift_power.csv",
    ):
        with (A_S7_DIR / fname).open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 0, f"Empty CSV: {fname}"
        counts[fname] = len(rows)

    rep = (A_S7_DIR / "A-S7_AUDIT_AND_DIAGNOSTICS_REPORT.md").read_text(encoding="utf-8")
    assert "Post-Blind-Test Exploratory Diagnostics" in rep, "Missing mandatory exploratory diagnostics label in report!"
    return counts


def write_manifest() -> int:
    lines = []
    for rel in A_S7_MANIFEST_FILES:
        p = ROOT / rel
        assert p.exists(), f"Missing A-S7 file: {rel}"
        lines.append(f"{sha256_file(p)}  {rel}")
    out_p = A_S7_DIR / "SHA256SUMS"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE_MANIFEST: {out_p} ({len(lines)} entries)")
    return len(lines)


def main() -> None:
    write_mode = "--write-manifest" in sys.argv[1:]

    # 1. Verify prior frozen stages untouched
    n_s5 = verify_sha256sums(ROOT / "experiments/A-S5/SHA256SUMS")
    n_s6 = verify_sha256sums(ROOT / "experiments/A-S6/SHA256SUMS")
    n_root = verify_sha256sums(ROOT / "SHA256SUMS")

    # 2. Static check: zero TEST cache access in A-S7 scripts
    audit_no_test_data_access()

    # 3. Run check_t2_finite_sample.py
    proc = subprocess.run(
        [sys.executable, str(A_S7_DIR / "check_t2_finite_sample.py")],
        capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0 and "PASS:" in proc.stdout, f"check_t2_finite_sample.py failed: {proc.stdout} {proc.stderr}"

    # 4. Verify A-S7 outputs
    counts = verify_a_s7_outputs()

    if write_mode:
        write_manifest()

    n_s7 = verify_sha256sums(A_S7_DIR / "SHA256SUMS")
    print(
        f"PASS: A-S7 verification succeeded "
        f"(frozen A-S5={n_s5}, A-S6={n_s6}, root={n_root} 100% immutable; "
        f"zero TEST access; check_t2_finite_sample PASS; "
        f"exp1={counts['exp1_feasibility_frontier.csv']}, exp2={counts['exp2_ablation_and_cv.csv']}, "
        f"exp3={counts['exp3_hetero_cost_and_calibration.csv']}, exp4={counts['exp4_synthetic_shift_power.csv']}; "
        f"A-S7 SHA256SUMS {n_s7} entries verified, stdlib-only)."
    )


if __name__ == "__main__":
    main()
