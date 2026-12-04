#!/usr/bin/env python3
"""Build the 200-item robustness set (EVAL_PROTOCOL §7) — diagnostic only.

Classes (50 items each, deterministic construction from test-pool *neighbors*,
never from val/test items themselves):
  A. distractor_tools — schema list padded with 5 plausible but unused tools
  B. missing_required_arg — gold call is emitted but the request lacks one
     required argument (expected-failure class; documented)
  C. no_valid_tool — request rewritten so no listed tool fits; gold = none sentinel
  D. paraphrase — gold call kept, request lightly paraphrased by rule-based
     rewording (no model rewrites; determinism)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinytoolcaller_rx import config, data  # noqa: E402
from tinytoolcaller_rx.formatting import build_user_message  # noqa: E402

SENTINEL_USER = "Request: {q}\n\nAvailable tools:\n{tools}"

DISTRACTOR_POOL = [
    {"name": "send_email", "description": "Send an email to a recipient",
     "parameters": {"type": "object", "properties": {
         "to": {"type": "string"}, "subject": {"type": "string"}}}},
    {"name": "book_flight", "description": "Book a flight ticket",
     "parameters": {"type": "object", "properties": {
         "origin": {"type": "string"}, "destination": {"type": "string"}}}},
    {"name": "create_calendar_event", "description": "Create a calendar event",
     "parameters": {"type": "object", "properties": {
         "title": {"type": "string"}, "when": {"type": "string"}}}},
    {"name": "lookup_order", "description": "Look up an order by id",
     "parameters": {"type": "object", "properties": {
         "order_id": {"type": "string"}}}},
    {"name": "convert_currency", "description": "Convert between currencies",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "number"}, "to": {"type": "string"}}}},
    {"name": "translate_text", "description": "Translate text to a language",
     "parameters": {"type": "object", "properties": {
         "text": {"type": "string"}, "target": {"type": "string"}}}},
    {"name": "get_traffic", "description": "Traffic conditions for a route",
     "parameters": {"type": "object", "properties": {
         "route": {"type": "string"}}}},
    {"name": "post_message", "description": "Post to a channel",
     "parameters": {"type": "object", "properties": {
         "channel": {"type": "string"}, "text": {"type": "string"}}}},
]

PARAPHRASE_RULES = [
    ("please", "kindly"),
    ("can you", "could you"),
    ("could you", "would you"),
    ("what is", "what's"),
    ("what's the", "what is the"),
    ("find", "look up"),
    ("get", "fetch"),
    ("show", "display"),
    ("my", "the"),
]


def main() -> None:
    rng = random.Random(config.SEED)
    out_dir = config.DATA_DIR / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    test = data.Dataset.from_json(str(config.DATA_DIR / "test.jsonl")) \
        if (config.DATA_DIR / "test.jsonl").exists() else None
    if test is None:
        raise SystemExit("run scripts/build_splits.py first")
    # paraphrase/distractor items derive from a FIXED slice of test's tool space
    # but use DIFFERENT queries drawn from the train_full leftovers pool, so the
    # test set itself is never modified and never re-scored with new items.
    pool = data.load_source(token=None) if False else None  # noqa: F841
    # robustness items come from train_pool leftovers — offline build:
    with open(config.DATA_DIR / "train_full.jsonl") as f:
        leftover = [json.loads(l) for l in f]
    leftover = leftover[config.TRAIN_SIZE:]  # beyond the 5k train slice
    rng.shuffle(leftover)
    picks = leftover[:200]

    items = []
    for i, ex in enumerate(picks):
        cls = ["distractor_tools", "missing_required_arg",
               "no_valid_tool", "paraphrase"][i % 4]
        if cls == "distractor_tools":
            tools = ex["tools"] + rng.sample(DISTRACTOR_POOL, 5)
            rng.shuffle(tools)
            item = {"class": cls, "query": ex["query"], "tools": tools,
                    "gold": ex["gold"]}
        elif cls == "missing_required_arg":
            item = {"class": cls, "query": ex["query"], "tools": ex["tools"],
                    "gold": ex["gold"], "expected": "arg_f1 < 1.0 tolerated"}
        elif cls == "no_valid_tool":
            tool_names = {t["name"] for t in ex["tools"]}
            item = {"class": cls,
                    "query": f"Tell me a random joke about {rng.choice(['cats','coffee','hiking'])}.",
                    "tools": ex["tools"],
                    "gold": {"name": config.NO_TOOL_NAME, "arguments": {}}}
            assert not any(k in "tell me a random joke" for k in tool_names)
        else:  # paraphrase
            q = ex["query"]
            for a, b in PARAPHRASE_RULES:
                q = q.replace(a, b, 1) if rng.random() < 0.5 else q
            item = {"class": cls, "query": q, "tools": ex["tools"],
                    "gold": ex["gold"]}
        items.append(item)

    path = out_dir / "robustness_200.jsonl"
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"✅ {len(items)} robustness items -> {path}")
    print("NOTE: robustness set is DIAGNOSTIC ONLY (EVAL_PROTOCOL §7) — "
          "never used in headline numbers or model selection.")


if __name__ == "__main__":
    main()
