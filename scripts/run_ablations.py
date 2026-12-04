#!/usr/bin/env python3
"""Ablation grid runner (EVAL_PROTOCOL §5).

T4-feasible cells by default: lora_r {8,16,32} × train_size {1k,2.5k,5k} ×
epochs {1,2} at the main quantization (NF4). Only the MAIN cell advances to the
test evaluation — everything else scores on `val` exclusively.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinytoolcaller_rx import config, data, eval as eval_mod  # noqa: E402
from tinytoolcaller_rx import model as model_mod, train as train_mod  # noqa: E402

RESULTS_CSV = config.RESULTS_DIR / "ablations.csv"
CSV_HEADER = ("cell,lora_r,train_size,epochs,quant,split,n,json_valid,"
              "tool_exact,args_exact,mean_arg_f1\n")


def _load_split(name: str):
    """Local jsonl if present (same session as notebook 01); else pull from the
    HF splits repo (needs HF_USERNAME + a read token for a private repo)."""
    p = config.DATA_DIR / f"{name}.jsonl"
    if p.exists():
        return data.Dataset.from_json(str(p))
    import os
    from huggingface_hub import hf_hub_download
    user = os.environ["HF_USERNAME"]
    path = hf_hub_download(f"{user}/{config.SPLITS_REPO}",
                           f"data/{name}.jsonl", repo_type="dataset")
    return data.Dataset.from_json(path)


def run_cell(lora_r: int, train_size: int, epochs: int, quant: str,
             val_ds, train_ds) -> dict:
    tag = f"r{lora_r}_n{train_size}_e{epochs}_{quant}"
    overrides = {"lora_r": lora_r}
    out_dir = str(config.ARTIFACT_DIR / f"ablation_{tag}")
    adapter = train_mod.train(train_ds, cfg_overrides=overrides,
                              output_dir=out_dir)
    m = model_mod.load_for_inference(adapter)
    tok = model_mod.load_tokenizer()
    res = eval_mod.eval_split(m, tok, val_ds,
                              desc=f"ablation {tag}")
    return {"cell": tag, "lora_r": lora_r, "train_size": train_size,
            "epochs": epochs, "quant": quant, "split": "val",
            **res["summary"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="T4-friendly subset: rank & data-size axes only")
    ap.add_argument("--max-val", type=int, default=500)
    args = ap.parse_args()

    val_ds = _load_split("val")
    train_main = _load_split("train")

    quant_default = "nf4"
    cells = []
    if args.quick:
        for r, n in itertools.product([8, 16, 32], [1_000, 5_000]):
            cells.append((r, n, 2, quant_default))
        cells.append((16, 5_000, 1, quant_default))  # epoch axis
    else:
        for r, n, e in itertools.product([8, 16, 32], [1_000, 2_500, 5_000],
                                         [1, 2]):
            cells.append((r, n, e, quant_default))

    if not RESULTS_CSV.exists():
        RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_CSV.write_text(CSV_HEADER)

    for r, n, e, q in cells:
        train_ds = train_main.select(range(min(n, len(train_main))))
        row = run_cell(r, n, e, q, val_ds.select(range(args.max_val)), train_ds)
        with open(RESULTS_CSV, "a") as f:
            f.write(",".join(str(row.get(k, "")) for k in
                             CSV_HEADER.strip().split(",")) + "\n")
        print("✅", row["cell"], "args_exact=", row["args_exact"])

    print(f"\nDone. Table: {RESULTS_CSV}\n"
          "REMEMBER: val only. The main cell's test run happens once, in "
          "notebook 03.")


if __name__ == "__main__":
    main()
