"""Greedy inference + O-FME evaluation over any split, with the repair loop.

Protocol-fixed decoding (EVAL_PROTOCOL §2): temperature=0, max_new_tokens=256.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from datasets import Dataset

from . import config, data, metrics, repair


@torch.no_grad()
def generate(tok, model, prompt: str, max_new_tokens: int = 256) -> str:
    inputs = tok(prompt, return_tensors="pt", truncation=True,
                 max_length=1024).to(model.device)
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        temperature=None, top_p=None, top_k=None,   # exact greedy
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=True)


def eval_split(model, tok, split: Dataset, n: int | None = None,
               use_repair: bool = True, desc: str = "eval",
               train_tool_names: set | None = None) -> dict:
    """Score a split; returns {summary, summary_repaired, rows}.

    With `train_tool_names` set (the tool universe the model saw in training),
    rows are stratified: items whose tool list contains ≥1 novel tool are
    scored separately (protocol amendment 2026-12-04 — ~15% of the test pool
    contains unseen-in-train tool names; both strata are always reported).
    """
    if n:
        split = split.select(range(min(n, len(split))))
    rows, rows_repaired, novel_flags = [], [], []

    for i, raw_ex in enumerate(split):
        ex = data.as_row(raw_ex)
        prompt = data.to_prompt_text(ex)
        raw = generate(tok, model, prompt)
        s = metrics.score_item(raw, ex["gold"])
        s["novel_tools"] = bool(
            train_tool_names is not None
            and ({t["name"] for t in ex["tools"]} - train_tool_names))
        novel_flags.append(s["novel_tools"])
        rows.append(s)

        if use_repair and repair.needs_repair(raw):
            msgs = repair.repair_prompt(ex, raw)
            text = repair.apply_chatml_template(tok, msgs)
            inputs = tok(text, return_tensors="pt",
                         truncation=True).to(model.device)
            out2 = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                  pad_token_id=tok.pad_token_id,
                                  eos_token_id=tok.eos_token_id)
            raw2 = tok.decode(out2[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True)
            rows_repaired.append(metrics.score_item(raw2, ex["gold"]))
        else:
            rows_repaired.append(s)
        if (i + 1) % 100 == 0:
            print(f"[{desc}] {i + 1}/{len(split)} "
                  f"args_exact={sum(r['args_exact'] for r in rows) / (i + 1):.3f}")

    summary = metrics.summarize(rows)
    summary_repaired = metrics.summarize(rows_repaired)
    out = {"summary": summary, "summary_repaired": summary_repaired,
           "rows": [{"json_valid": r["json_valid"],
                     "tool_exact": r["tool_exact"],
                     "args_exact": r["args_exact"],
                     "arg_f1": round(r["arg_f1"], 4),
                     "novel_tools": r["novel_tools"]} for r in rows]}
    if train_tool_names is not None:
        seen_idx = [i for i, f in enumerate(novel_flags) if not f]
        novel_idx = [i for i, f in enumerate(novel_flags) if f]
        out["stratum_seen_tools"] = {
            "n": len(seen_idx), **metrics.summarize([rows[i] for i in seen_idx])}
        out["stratum_novel_tools"] = {
            "n": len(novel_idx), **metrics.summarize([rows[i] for i in novel_idx])}
    return out


def save_results(result: dict, path: str, meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, **{k: v for k, v in result.items()
                                      if k != "rows"}}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
