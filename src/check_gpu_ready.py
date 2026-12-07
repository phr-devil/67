#!/usr/bin/env python3
"""One-click GPU readiness probe for CertiQE Phase 2b (A-S2b).

Run after upgrading NVIDIA driver (>= 550) and activating the Python 3.12 .venv:
    python src/check_gpu_ready.py
"""

from __future__ import annotations

import importlib
import platform
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform: {platform.platform()}")
    ok = True

    # 1. PyTorch & CUDA
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        print(f"torch: {torch.__version__} | cuda_build={torch.version.cuda} | cuda_available={cuda_ok}")
        if cuda_ok:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                free_b, total_b = torch.cuda.mem_get_info(i)
                print(
                    f"  GPU[{i}]: {props.name} | total={total_b / 1024**3:.2f} GiB | "
                    f"free={free_b / 1024**3:.2f} GiB | cc={props.major}.{props.minor}"
                )
        else:
            print("FAIL: torch.cuda.is_available() is False. Check NVIDIA driver (>= 550) and cu124 wheel.")
            ok = False
    except Exception as exc:
        print(f"FAIL: torch import error: {exc}")
        ok = False

    # 2. Required libraries
    for mod_name, pkg_hint in [
        ("transformers", "transformers"),
        ("comet", "unbabel-comet"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("bitsandbytes", "bitsandbytes"),
    ]:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"{pkg_hint} ({mod_name}): {ver}")
        except Exception as exc:
            print(f"FAIL: {pkg_hint} ({mod_name}) import error: {exc}")
            ok = False

    if ok:
        print("READY: GPU environment passed all A-S2b readiness checks.")
        return 0
    print("NOT_READY: Please complete driver upgrade (>= 550) and .venv installation.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
