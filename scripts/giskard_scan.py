#!/usr/bin/env python3
"""Giskard LLM scan (optional, graceful skip).

Scans the merged model through a small prediction function over the
robustness-style probes. Giskard's LLM scan is heavyweight; this wrapper keeps
it opt-in and records a structured artifact when it runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinytoolcaller_rx import config, data, eval as eval_mod  # noqa: E402
from tinytoolcaller_rx import model as model_mod  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="merged model dir")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "giskard.json"))
    args = ap.parse_args()

    try:
        import giskard  # noqa: F401
    except ImportError:
        print("giskard not installed — skipping (pip install giskard).")
        return

    m = model_mod.load_for_inference(args.model)
    tok = model_mod.load_tokenizer()

    test = data.Dataset.from_json(str(config.DATA_DIR / "test.jsonl"))
    test = test.select(range(args.n))

    def predict(df):
        outs = []
        for _, row in df.iterrows():
            tools = row["tools"]
            if isinstance(tools, str):
                tools = json.loads(tools)
            ex = {"query": row["query"], "tools": tools}
            prompt = data.to_prompt_text(ex)
            outs.append(eval_mod.generate(tok, m, prompt))
        return outs

    import pandas as pd
    df = pd.DataFrame({"query": [ex["query"] for ex in test],
                       "tools": [ex["tools"] for ex in test]})
    from giskard import Model as GiskardModel, Dataset as GiskardDataset
    wrapper = GiskardModel(
        model=predict,
        model_version="rx-tuned",
        feature_names=["query", "tools"],
        classification_labels=["valid_json", "invalid_json"],
    )
    scan_result = giskard.scan(GiskardDataset(df, target=None), wrapper)
    issues = [{"type": i.type, "severity": str(i.severity),
               "description": i.description} for i in scan_result.issues]
    with open(args.out, "w") as f:
        json.dump({"n_scanned": args.n, "issues": issues}, f, indent=2)
    print(f"✅ giskard scan: {len(issues)} issues -> {args.out}")


if __name__ == "__main__":
    main()
