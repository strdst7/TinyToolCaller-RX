#!/usr/bin/env python3
"""Publish merged model + GGUF + dataset tags to the HF hub with version tags."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinytoolcaller_rx import config  # noqa: E402

MODEL_CARD = """---
license: apache-2.0
base_model: {base}
tags:
- function-calling
- qlora
- lora
- qwen2.5
- tool-calling
datasets:
- Salesforce/xlam-function-calling-60k
---

# {name}

QLoRA fine-tune of [{base}]({base_url}) for strict single-JSON tool calling
({none_sentinel} sentinel when no tool fits).

Part of **TinyToolCaller-RX** — a rigorous replication and extension of
[TinyToolCaller](https://app.readytensor.ai/publications/tinytoolcaller-qlora-fine-tuning-of-a-15b-llm-for-reliable-function-calling-a95jlwdioKYatbzl8OKNS)
(Ready Tensor LLM Certification, Capstone 1).

## Evaluation (held-out test, n={test_n}, greedy)

{results_table}

*All numbers are machine-generated from `results/*.json`; see the repository's
`docs/EVAL_PROTOCOL.md` for the pre-registered protocol.*

## Training

- Method: QLoRA (4-bit NF4, double quant), LoRA r={r}, α={alpha}, all linear projections
- Data: {train_n} xLAM examples, ChatML, completion-only loss
- Compute: single T4 (16 GB), fp16 compute, paged AdamW 8-bit, 2 epochs
- Seed: 42 everywhere

## Limitations

- Scoped to xLAM-style tool schemas; not a general agent model.
- Emits the call only — validation/permissions/execution belong to the calling
  system (see TinyToolCaller-Serve, Capstone 2).
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(config.ARTIFACT_DIR / "merged"))
    ap.add_argument("--results", default=str(config.RESULTS_DIR))
    ap.add_argument("--gguf", default=None, help="path to exported .gguf (optional)")
    args = ap.parse_args()

    token = os.environ["HF_TOKEN"]
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    user = api.whoami()["name"]

    repo = f"{user}/{config.MERGED_MODEL}"
    api.create_repo(repo, exist_ok=True, private=False)

    results_path = Path(args.results) / "test_eval.json"
    table = "| Level | Base (untrained) | RX tuned | 95% CI | McNemar p |\n|---|---|---|---|---|\n"
    if results_path.exists():
        with open(results_path) as f:
            res = json.load(f)
        for level, key in (("JSON valid", "json_valid"),
                           ("Tool exact", "tool_exact"),
                           ("Args exact (O-FME)", "args_exact")):
            a, b = res["summary"][key], res["summary_base"][key]
            ci = res["stats"][key]["ci_a"]
            table += (f"| {level} | {b:.1%} | {a:.1%} "
                      f"| [{ci[0]:.1%}, {ci[1]:.1%}] "
                      f"| {res['stats'][key].get('mcnemar_p', '—')} |\n")
    else:
        table = "_results pending — run notebook 03_"

    card = MODEL_CARD.format(
        base=config.BASE_MODEL, base_url=f"https://huggingface.co/{config.BASE_MODEL}",
        name=config.MERGED_MODEL, none_sentinel='{"name": "none"}',
        test_n=1000, r=16, alpha=32, train_n=5000, results_table=table)

    card_path = Path(args.model_dir) / "README.md"
    card_path.write_text(card)
    api.upload_file(path_or_fileobj=str(card_path), path_in_repo="README.md",
                    repo_id=repo, token=token)
    api.upload_folder(folder_path=args.model_dir, repo_id=repo, token=token)

    # tag the exact commit used in Capstone 2's deployment
    info = api.model_info(repo)
    api.create_tag(repo, tag="v1.0.0", revision=info.sha, repo_type="model")
    print(f"✅ model -> https://huggingface.co/{repo} @ v1.0.0 ({info.sha[:12]})")

    if args.gguf:
        ds_repo = f"{user}/{config.SPLITS_REPO}"
        gguf_name = Path(args.gguf).name
        api.upload_file(path_or_fileobj=args.gguf, path_in_repo=gguf_name,
                        repo_id=f"{user}/{config.MERGED_MODEL}-GGUF",
                        repo_type="model", token=token)
        api.create_repo(f"{user}/{config.MERGED_MODEL}-GGUF", repo_type="model",
                        exist_ok=True)
        print(f"✅ gguf -> {user}/{config.MERGED_MODEL}-GGUF/{gguf_name}")
    print("REMEMBER: Capstone 2 pins this model by tag v1.0.0, never by 'main'.")


if __name__ == "__main__":
    main()
