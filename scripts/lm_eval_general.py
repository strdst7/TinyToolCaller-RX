#!/usr/bin/env python3
"""General-ability regression check (EVAL_PROTOCOL §6).

lm-eval-harness on base vs merged tuned model — identical subsamples, seed 42.
Tasks: gsm8k (limit 500), hellaswag (limit 500). Cheap on T4 for a 1.5B model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinytoolcaller_rx import config  # noqa: E402

TASKS = {"gsm8k": 500, "hellaswag": 500}
DROP_THRESHOLD = 0.05  # 5 points absolute → mitigation cycle (protocol §6)


def run_eval(model_path: str, merged: bool) -> dict:
    from lm_eval import evaluator
    from lm_eval.tasks import TaskManager
    tm = TaskManager()
    results = evaluator.simple_evaluate(
        model="hf",
        model_args=(f"pretrained={model_path},dtype=float16,"
                    f"trust_remote_code=True"
                    + (",peft=none" if merged else "")),
        tasks=list(TASKS),
        num_fewshot=0,
        batch_size="auto",
        limit=TASKS,           # per-task subsample limit
        seed=[42, 42, 42],     # python/np/torch seeds
        task_manager=tm,
    )
    out = {}
    for task in TASKS:
        for key, val in results["results"].get(task, {}).items():
            if key.endswith("acc") or key.endswith("exact_match"):
                out[f"{task}.{key}"] = val
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=config.BASE_MODEL)
    ap.add_argument("--tuned", required=True,
                    help="merged model dir (artifacts/merged)")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "lm_eval.json"))
    args = ap.parse_args()

    base_scores = run_eval(args.base, merged=False)
    tuned_scores = run_eval(args.tuned, merged=True)

    report = {"base": base_scores, "tuned": tuned_scores, "delta": {},
              "drop_over_threshold": {}}
    for k in base_scores:
        d = tuned_scores.get(k, 0) - base_scores[k]
        report["delta"][k] = d
        report["drop_over_threshold"][k] = bool(-d > DROP_THRESHOLD)

    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    for k, d in report["delta"].items():
        flag = " ⚠️ DROP>5pts" if report["drop_over_threshold"][k] else ""
        print(f"{k}: {base_scores[k]:.3f} -> {tuned_scores.get(k):.3f} "
              f"({d:+.3f}){flag}")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
