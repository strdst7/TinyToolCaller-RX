"""One-shot JSON repair loop (kept from the original, reported separately).

Protocol: repair is attempted at most once, ONLY when level-1 extraction fails.
O-FME and O-FME+repair are separate columns in every results table.
"""
from __future__ import annotations

from .config import REPAIR_INSTRUCTION
from .formatting import extract_tool_call, build_user_message
from .config import SYSTEM_PROMPT


def needs_repair(raw_output: str) -> bool:
    return extract_tool_call(raw_output) is None


def repair_prompt(ex: dict, bad_output: str) -> list[dict]:
    """Build the ChatML messages for the retry turn. Accepts raw dataset rows
    (JSON-string fields) or decoded dicts."""
    from . import data
    ex = data.as_row(ex)
    user = build_user_message(ex["query"], ex["tools"])
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": bad_output},
        {"role": "user", "content": REPAIR_INSTRUCTION},
    ]


def apply_chatml_template(tok, messages: list[dict]) -> str:
    """Render multi-turn repair messages with the tokenizer's template.

    Qwen2.5 uses ChatML; add_generation_prompt=True appends the assistant tag.
    """
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)
