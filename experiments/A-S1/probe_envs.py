#!/usr/bin/env python3
"""Read-only probe for local Conda and Python environments with torch+CUDA."""

from __future__ import annotations

import subprocess
from pathlib import Path

CANDIDATE_ROOTS = [
    Path(r"C:\Users\user\.conda"),
    Path(r"C:\Users\user\miniconda3"),
    Path(r"C:\Users\user\anaconda3"),
    Path(r"C:\Users\user\Miniconda3"),
    Path(r"C:\Users\user\Anaconda3"),
    Path(r"C:\ProgramData\miniconda3"),
    Path(r"C:\ProgramData\anaconda3"),
    Path(r"C:\ProgramData\Miniconda3"),
    Path(r"C:\ProgramData\Anaconda3"),
    Path(r"D:\miniconda3"),
    Path(r"D:\anaconda3"),
    Path(r"D:\conda"),
    Path(r"C:\Users\user\AppData\Local\Programs\Python"),
]


def find_pythons() -> list[Path]:
    found: set[Path] = set()
    env_txt = Path(r"C:\Users\user\.conda\environments.txt")
    if env_txt.is_file():
        print("=== C:\\Users\\user\\.conda\\environments.txt ===")
        for line in env_txt.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            print(" ", line)
            if line:
                p = Path(line) / "python.exe"
                if p.is_file():
                    found.add(p.resolve())
    else:
        print("No C:\\Users\\user\\.conda\\environments.txt found.")

    for root in CANDIDATE_ROOTS:
        if not root.exists():
            continue
        print(f"Found root: {root}")
        for sub in [root, root / "envs"]:
            if not sub.exists():
                continue
            direct = sub / "python.exe"
            if direct.is_file():
                found.add(direct.resolve())
            for child in sub.iterdir():
                if child.is_dir():
                    py = child / "python.exe"
                    if py.is_file():
                        found.add(py.resolve())
    return sorted(found)


def probe_python(py: Path) -> None:
    code = (
        "import sys; "
        "print('py=' + sys.version.split()[0], end=' | '); "
        "exec('''try:\n import torch\n print(f'torch={torch.__version__} cuda_build={torch.version.cuda} cuda_ok={torch.cuda.is_available()}')\nexcept Exception as e:\n print(f'torch=MISSING ({type(e).__name__}: {e})')''')"
    )
    try:
        res = subprocess.run(
            [str(py), "-c", code],
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = (res.stdout.strip() or res.stderr.strip()).replace("\n", " ")
        print(f"ENV: {py} -> {out}")
    except Exception as exc:
        print(f"ENV: {py} -> PROBE_ERROR: {exc}")


def main() -> int:
    pythons = find_pythons()
    print(f"\nTotal candidate python.exe found: {len(pythons)}")
    for py in pythons:
        probe_python(py)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
