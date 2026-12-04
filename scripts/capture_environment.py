#!/usr/bin/env python3
"""Capture the full execution environment into results/env/ (reproducibility)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    out_dir = Path(config_dir := Path(__file__).resolve().parents[1]) / "results" / "env"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    info = {
        "timestamp_utc": stamp,
        "python": sys.version,
        "platform": platform.platform(),
        "pip_freeze": subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True,
            text=True).stdout.splitlines(),
    }
    try:
        import torch
        info["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                         "cudnn": torch.backends.cudnn.version(),
                         "gpus": [torch.cuda.get_device_name(i)
                                  for i in range(torch.cuda.device_count())]}
    except Exception as e:  # noqa: BLE001
        info["torch"] = f"unavailable: {e}"
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
    info["git_sha"] = git_sha or "no-git"
    info["env_vars_of_record"] = {k: "set" for k in
                                  ("HF_TOKEN", "WANDB_API_KEY", "HF_USERNAME")
                                  if os.environ.get(k)}
    with open(out_dir / f"env_{stamp}.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"✅ environment captured -> {out_dir / f'env_{stamp}.json'}")


if __name__ == "__main__":
    main()
