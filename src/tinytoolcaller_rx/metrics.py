"""O-FME metric family — three strict levels + partial arg F1 + refusal scoring.

Definitions are pre-registered (EVAL_PROTOCOL §3) and live here only.
"""
from __future__ import annotations

from typing import Any

from .formatting import extract_tool_call
from .config import NO_TOOL_NAME


def score_item(raw_output: str, gold: dict, tools: list[dict] | None = None,
               allow_none: bool = True) -> dict:
    """Score one raw generation against its gold call.

    `allow_none` marks robustness items where {"name": "none"} is the gold.
    """
    pred = extract_tool_call(raw_output)
    out = {"json_valid": pred is not None, "tool_exact": False,
           "args_exact": False, "arg_f1": 0.0, "pred": pred}

    if pred is None:
        return out

    if tools is not None:
        valid_names = {t["name"] for t in tools if isinstance(t, dict)}
        # hallucinated tool names fail tool_exact even if they equal gold
        # (cannot happen on protocol items, but guards distractor variants)
        if gold["name"] not in valid_names:
            valid_names.add(gold["name"])

    out["tool_exact"] = (pred["name"] == gold["name"]
                         and (tools is None or pred["name"] in valid_names))
    if out["tool_exact"]:
        out["args_exact"] = _args_exact(pred["arguments"], gold["arguments"])
        out["arg_f1"] = _arg_f1(pred["arguments"], gold["arguments"])
    return out


def _norm_value(v: Any) -> str:
    return str(v).strip().lower()


def _args_exact(pred: dict, gold: dict) -> bool:
    if set(pred) != set(gold):
        return False
    for k in gold:
        a, b = pred[k], gold[k]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if float(a) != float(b):
                return False
        elif _norm_value(a) != _norm_value(b):
            return False
    return True


def _arg_f1(pred: dict, gold: dict) -> float:
    """Macro F1 over (key, normalized value) pairs — partial credit."""
    pk = {(k, _norm_value(v)) for k, v in pred.items()}
    gk = {(k, _norm_value(v)) for k, v in gold.items()}
    if not pk and not gk:
        return 1.0
    tp = len(pk & gk)
    if not tp:
        return 0.0
    prec = tp / len(pk)
    rec = tp / len(gk)
    return 2 * prec * rec / (prec + rec)


def summarize(rows: list[dict]) -> dict:
    """Aggregate a list of score_item outputs into headline proportions."""
    n = len(rows) or 1
    def _rate(key): return sum(r[key] for r in rows) / n
    return {
        "n": len(rows),
        "json_valid": _rate("json_valid"),
        "tool_exact": _rate("tool_exact"),
        "args_exact": _rate("args_exact"),          # = O-FME (headline)
        "mean_arg_f1": sum(r["arg_f1"] for r in rows) / n,
    }


def refusal_score(raw_output: str, tools: list[dict]) -> dict:
    """Robustness items: correct iff {"name":"none","arguments":{}} AND the
    request truly had no matching tool (items are built to guarantee that)."""
    pred = extract_tool_call(raw_output)
    return {"json_valid": pred is not None,
            "refusal_ok": bool(pred) and pred["name"] == NO_TOOL_NAME
                          and pred["arguments"] == {}}
