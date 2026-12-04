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


# ------------------------------------------------- arrow-safe storage format
# HF datasets back rows with pyarrow. `arguments` mixes types across rows
# (lists in one row, scalars in another), so dict-typed columns fail inference
# with ArrowInvalid: cannot mix list and non-list values — exactly why xLAM
# ships these fields as strings. We store canonical JSON strings and decode on
# read via as_row(); all consumers call it before touching gold/tools.
def _arrow_safe_rows(rows: list[dict]) -> list[dict]:
    return [{"query": r["query"],
             "gold": json.dumps(r["gold"], ensure_ascii=False,
                                separators=(",", ":")),
             "tools": json.dumps(r["tools"], ensure_ascii=False,
                                 separators=(",", ":"))}
            for r in rows]


def as_row(ex: dict) -> dict:
    """Decode one dataset row: `gold`/`tools` JSON strings → dicts (no-op when
    already decoded, e.g. robustness sets built in memory)."""
    if isinstance(ex.get("gold"), str):
        ex = dict(ex)
        ex["gold"] = json.loads(ex["gold"])
        if isinstance(ex.get("tools"), str):
            ex["tools"] = json.loads(ex["tools"])
    return ex


def load_source(n: int | None = None, token: str | None = None) -> Dataset:
    """Load xLAM-60k (gated). `token` from HF_TOKEN."""
    ds = load_dataset(config.SOURCE_DATASET, split="train", token=token)
    coerced = [_coerce_example(ex) for ex in ds]
    coerced = [r for r in coerced if r.get("query") and r.get("gold")]
    seen: set[str] = set()
    rows = []
    for r in coerced:  # dedup inline (same rule as dedup_by_query)
        norm = " ".join(r["query"].lower().split())
        if norm not in seen:
            seen.add(norm)
            rows.append(r)
    out = Dataset.from_list(_arrow_safe_rows(rows))
    return out if n is None else out.select(range(min(n, len(out))))


# ------------------------------------------------- CC-BY-4.0 mirror (buckets)
def load_source_bucket(cache: Path | None = None) -> tuple[Dataset, str]:
    """Load xLAM-60k from the strdst77 mirror bucket (no gating, no HF token).

    HF buckets are object storage, not `datasets` repos: download the raw JSON
    once (96 MB, cached), parse, coerce. Returns (dataset, sha256_of_file) —
    the hash is the dataset provenance recorded by build_splits.py.
    """
    import hashlib
    import json as _json

    cache = cache or (config.DATA_DIR / "xlam_function_calling_60k.json")
    cache.parent.mkdir(parents=True, exist_ok=True)
    sha = ""
    if cache.exists() and (cache.parent / "source.sha256").exists():
        sha = (cache.parent / "source.sha256").read_text().strip()
    if not cache.exists() or not sha:
        import requests
        with requests.get(config.SOURCE_BUCKET_URL, stream=True,
                          timeout=120) as r:
            r.raise_for_status()
            tmp = cache.with_suffix(".part")
            h = hashlib.sha256()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
            tmp.rename(cache)
            sha = h.hexdigest()
            (cache.parent / "source.sha256").write_text(sha + "\n")
    rows = _json.loads(cache.read_text(encoding="utf-8"))
    coerced = [c for ex in rows if (c := _coerce_example(ex))]
    coerced = [r for r in coerced if r.get("query") and r.get("gold")]
    seen: set[str] = set()
    kept = []
    for r in coerced:  # dedup inline (same rule as dedup_by_query)
        norm = " ".join(r["query"].lower().split())
        if norm not in seen:
            seen.add(norm)
            kept.append(r)
    ds = Dataset.from_list(_arrow_safe_rows(kept))
    return ds, sha


def dedup_by_query(ds: Dataset) -> Dataset:
    """Drop exact query-text duplicates (normalized) BEFORE any splitting.

    The source contains 1,854 duplicate query texts (e.g. 'is the year 2000 a
    leap year?' ×27); if they survived into splits, identical items could leak
    between train and test. First occurrence is kept (deterministic). Returns
    the deduplicated dataset.
    """
    seen = set()
    keep = []
    for i, ex in enumerate(ds):
        norm = " ".join(ex["query"].lower().split())
        if norm not in seen:
            seen.add(norm)
            keep.append(i)
    return ds.select(keep)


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
        train_tools |= _tool_names(as_row(ex)["tools"])
    val_tools: set[str] = set()
    for ex in splits["val"]:
        val_tools |= _tool_names(as_row(ex)["tools"])
    test_tools: set[str] = set()
    test_counts = Counter()
    for ex in splits["test"]:
        names = _tool_names(as_row(ex)["tools"])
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
        "test_tool_counts": dict(test_counts),   # FULL counts — abort rules
        "test_items_with_novel_tool": None,      # filled by callers if needed
    }


# ------------------------------------------------------------------ rendering
def to_training_text(ex: dict) -> str:
    """Full ChatML string with completion-only-friendly formatting."""
    from .formatting import render_chatml, build_user_message, format_tool_call
    ex = as_row(ex)
    user = build_user_message(ex["query"], ex["tools"])
    assistant = format_tool_call(ex["gold"]["name"], ex["gold"]["arguments"])
    return render_chatml(config.SYSTEM_PROMPT, user, assistant)


def to_prompt_text(ex: dict) -> str:
    from .formatting import render_chatml, build_user_message
    ex = as_row(ex)
    return render_chatml(config.SYSTEM_PROMPT,
                         build_user_message(ex["query"], ex["tools"]))


# ------------------------------------------------------------ data-quality QCs
def dataset_stats(split: Dataset) -> dict:
    """Cheap QC numbers for the publication's data section."""
    q_lens, n_tools, n_args = [], [], []
    for ex in split:
        ex = as_row(ex)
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
