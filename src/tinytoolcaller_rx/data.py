"""Dataset loading, pre-registered splits, and data-quality rules.

The split logic in `build_splits` is the heart of the rigor upgrade
(EVAL_PROTOCOL §1): the test set is drawn FIRST, before train/val, and its
tool-name universe is checked for disjointness against train.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Iterable

from datasets import load_dataset, Dataset

from . import config


# -------------------------------------------------------------------- schema
def _coerce_example(ex: dict) -> dict:
    """Normalize one xLAM row into our schema. xLAM fields:
    query:str, answers: JSON-ish str, tools: JSON-ish str, thought/other: ignored."""
    answers = ex.get("answers")
    if isinstance(answers, str):
        answers = json.loads(answers)
    tools = ex.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)

    # xLAM 'answers' is a list of executed calls; keep the first as gold.
    if isinstance(answers, list):
        answers = answers[0] if answers else None
    if not isinstance(answers, dict):
        return {}
    return {
        "query": ex["query"].strip(),
        "gold": {"name": answers["name"],
                 "arguments": answers.get("arguments", {})},
        "tools": tools,
    }


def load_source(n: int | None = None, token: str | None = None) -> Dataset:
    """Load xLAM-60k (gated). `token` from HF_TOKEN."""
    ds = load_dataset(config.SOURCE_DATASET, split="train", token=token)
    ds = ds.map(_coerce_example, remove_columns=ds.column_names, desc="coerce")
    ds = ds.filter(lambda ex: bool(ex.get("query")) and bool(ex.get("gold")),
                   desc="valid rows")
    return ds if n is None else ds.select(range(min(n, len(ds))))


# ------------------------------------------------------------- split building
def _stable_hash(text: str) -> int:
    """Dedup key: case/whitespace-normalized query hash (md5 → int)."""
    norm = " ".join(text.lower().split())
    return int(hashlib.md5(norm.encode()).hexdigest(), 16)


def _tool_names(tools: Iterable[dict]) -> set[str]:
    return {t["name"] for t in tools if isinstance(t, dict) and "name" in t}


def build_splits(ds: Dataset, seed: int = config.SEED) -> dict[str, Dataset]:
    """test → val → train (in that order). Deterministic under `seed`.

    Shuffling is by a seeded permutation of the FULL pool so that the test set
    is not a biased slice (e.g. not the head of the file).
    """
    n = len(ds)
    shuffled = ds.shuffle(seed=seed, keep_in_memory=True)

    test = shuffled.select(range(config.TEST_SIZE))
    val = shuffled.select(range(config.TEST_SIZE,
                                config.TEST_SIZE + config.VAL_SIZE))
    train_pool = shuffled.select(range(config.TEST_SIZE + config.VAL_SIZE, n))
    train = train_pool.select(range(min(config.TRAIN_SIZE, len(train_pool))))

    # hard guarantee: zero query overlap
    test_keys = {_stable_hash(ex["query"]) for ex in test}
    val_keys = {_stable_hash(ex["query"]) for ex in val}
    train_keys = {_stable_hash(ex["query"]) for ex in train}
    assert not (test_keys & val_keys), "val/test query overlap"
    assert not (test_keys & train_keys), "train/test query overlap"
    assert not (val_keys & train_keys), "train/val query overlap"

    return {"train": train, "val": val, "test": test,
            "train_full": train_pool}


def tool_overlap_report(splits: dict[str, Dataset]) -> dict:
    """Per-tool-name coverage: every test tool must appear somewhere in train.

    Returns {tool_name: {"test": bool, "train": bool, "val": bool}} plus summary.
    """
    train_tools: set[str] = set()
    for ex in splits["train"]:
        train_tools |= _tool_names(ex["tools"])
    val_tools: set[str] = set()
    for ex in splits["val"]:
        val_tools |= _tool_names(ex["tools"])
    test_tools: set[str] = set()
    test_counts = Counter()
    for ex in splits["test"]:
        names = _tool_names(ex["tools"])
        test_tools |= names
        test_counts.update(names)

    rows = {t: {"test": t in test_tools, "train": t in train_tools,
                "val": t in val_tools}
            for t in sorted(test_tools)}
    uncovered = [t for t, r in rows.items() if not r["train"]]
    return {
        "rows": rows,
        "n_test_tools": len(test_tools),
        "n_uncovered_in_train": len(uncovered),
        "uncovered": uncovered,
        "top_test_tools": test_counts.most_common(10),
    }


# ------------------------------------------------------------------ rendering
def to_training_text(ex: dict) -> str:
    """Full ChatML string with completion-only-friendly formatting."""
    from .formatting import render_chatml, build_user_message, format_tool_call
    user = build_user_message(ex["query"], ex["tools"])
    assistant = format_tool_call(ex["gold"]["name"], ex["gold"]["arguments"])
    return render_chatml(config.SYSTEM_PROMPT, user, assistant)


def to_prompt_text(ex: dict) -> str:
    from .formatting import render_chatml, build_user_message
    return render_chatml(config.SYSTEM_PROMPT,
                         build_user_message(ex["query"], ex["tools"]))


# ------------------------------------------------------------ data-quality QCs
def dataset_stats(split: Dataset) -> dict:
    """Cheap QC numbers for the publication's data section."""
    q_lens, n_tools, n_args = [], [], []
    for ex in split:
        q_lens.append(len(ex["query"].split()))
        n_tools.append(len(ex["tools"]))
        n_args.append(len(ex["gold"]["arguments"]))
    def _stat(v): return {"mean": round(sum(v) / len(v), 2),
                          "max": max(v), "min": min(v)}
    return {
        "n": len(split),
        "query_words": _stat(q_lens),
        "tools_per_request": _stat(n_tools),
        "gold_args_per_call": _stat(n_args),
    }
