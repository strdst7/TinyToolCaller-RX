"""ChatML rendering and strict tool-call extraction.

Pure stdlib — importable without torch so tests run anywhere (incl. CI).
Extraction rules are part of the pre-registered protocol (EVAL_PROTOCOL §3):
they were fixed before training and must not change afterwards.
"""
from __future__ import annotations

import json
import re
from typing import Any

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


# --------------------------------------------------------------------- ChatML
def render_chatml(system: str, user: str, assistant: str | None = None) -> str:
    """Render a ChatML conversation (Qwen2.5 native template).

    With `assistant` set, returns the full training string ending in <|im_end|>;
    without it, returns the prompt ending with the assistant open tag for
    generation.
    """
    parts = [
        "<|im_start|>system\n" + system + "<|im_end|>",
        "<|im_start|>user\n" + user + "<|im_end|>",
        "<|im_start|>assistant\n",
    ]
    out = "".join(parts)
    if assistant is not None:
        out += assistant + "<|im_end|>"
    return out


def build_user_message(query: str, tools: list[dict] | str) -> str:
    """user turn = request + tool schemas (JSON-serialized, key order preserved)."""
    if not isinstance(tools, str):
        tools = json.dumps(tools, ensure_ascii=False)
    return f"Request: {query}\n\nAvailable tools:\n{tools}"


# ------------------------------------------------------------------ extraction
def _strip_noise(text: str) -> str:
    """Remove markdown fences / chat tags the model may emit despite training."""
    m = FENCE_RE.search(text)
    if m:
        text = m.group(1)
    for tag in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(tag, "")
    return text.strip()


def _jsonify_values(obj: Any) -> Any:
    """xLAM gold arguments often store numbers/bools as strings; normalize."""
    if isinstance(obj, dict):
        return {k: _jsonify_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify_values(v) for v in obj]
    if isinstance(obj, str):
        s = obj.strip()
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
        if s.lower() == "null":
            return None
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            return obj
    return obj


def extract_tool_call(text: str) -> dict | None:
    """Extract a single tool-call dict from raw output.

    Returns {"name": str, "arguments": dict} or None when no single JSON object
    with a "name" field can be recovered. Tolerates:
      * markdown code fences
      * leading commentary before the JSON
      * trailing text after the JSON
      * stringified numbers/bools in arguments (normalized via _jsonify_values)
    """
    text = _strip_noise(text)
    if not text:
        return None

    # try the whole string first, then the first {...} span
    candidates = [text]
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.insert(0, text[start:i + 1])
                    break

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", {})
            if not isinstance(args, dict):
                args = {}
            return {"name": str(obj["name"]), "arguments": _jsonify_values(args)}
    return None


def format_tool_call(name: str, arguments: dict) -> str:
    """Canonical single-line JSON string (gold rendering, key order fixed)."""
    return json.dumps({"name": name, "arguments": arguments},
                      ensure_ascii=False, separators=(",", ":"))
