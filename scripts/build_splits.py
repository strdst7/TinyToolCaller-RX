#!/usr/bin/env python3
"""Build the pre-registered splits (EVAL_PROTOCOL §1). RUN FIRST — before any training.

Downloads xLAM-60k (gated), draws test → val → train deterministically, enforces
query-disjointness and per-tool coverage, uploads splits to the HF hub, and
writes the tool-overlap report to results/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinytoolcaller_rx import config, data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.DATA_DIR))
    ap.add_argument("--push", action="store_true",
                    help="upload splits to HF hub as $HF_USERNAME/tinytoolcaller-rx-splits")
    ap.add_argument("--source", choices=["bucket", "gated"], default="bucket",
                    help="bucket = strdst77 CC-BY-4.0 mirror (no token needed); "
                         "gated = Salesforce repo via load_dataset")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")  # needed for --push in BOTH source paths

    if args.source == "bucket":
        ds, sha = data.load_source_bucket()
        source_desc = {"source": "bucket-mirror",
                       "url": config.SOURCE_BUCKET_URL,
                       "upstream": config.SOURCE_DATASET,
                       "license": "CC-BY-4.0",
                       "file_sha256": sha,
                       "mirror_synced": "2026-12-04"}
        print(f"loaded {len(ds)} rows from bucket mirror, sha256={sha[:12]}…")
    else:
        if not token:
            print("WARNING: HF_TOKEN not set — gated xLAM will fail to load.")
        ds = data.load_source(token=token)
        source_desc = {"source": "gated-hub", "url": config.SOURCE_DATASET,
                       "license": "CC-BY-4.0",
                       "file_sha256": None,
                       "mirror_synced": None}
    print(f"source rows: {len(ds)}")

    splits = data.build_splits(ds, seed=config.SEED)
    for name, s in splits.items():
        if name == "train_full" and not args.push:
            continue
        path = Path(args.out) / f"{name}.jsonl"
        s.to_json(path)
        print(f"{name}: {len(s)} rows -> {path}")

    overlap = data.tool_overlap_report(
        {k: s for k, s in splits.items() if k != "train_full"})
    uncovered = overlap["n_uncovered_in_train"]
    print(f"\ntest tool universe: {overlap['n_test_tools']} unique tools")
    print(f"tools NOT covered by train: {uncovered}")

    Path(config.RESULTS_DIR).mkdir(exist_ok=True, parents=True)
    with open(config.RESULTS_DIR / "tool_overlap_report.json", "w") as f:
        json.dump(overlap, f, indent=2, default=str)
    with open(config.RESULTS_DIR / "source_provenance.json", "w") as f:
        json.dump(source_desc, f, indent=2)
    print("provenance -> results/source_provenance.json")

    if uncovered:
        # Protocol rule (EVAL_PROTOCOL §1, amended 2026-12-04 before any run):
        # uncovered tool names are allowed ONLY if no single one appears in
        # ≥10 test items (≥1%); the check uses the FULL per-tool counts.
        freq = overlap["test_tool_counts"]
        bad = [t for t in overlap["uncovered"] if freq.get(t, 0) >= 10]
        novel_items = sum(1 for ex in splits["test"]
                          if {t["name"] for t in data.as_row(ex)["tools"]}
                          & set(overlap["uncovered"]))
        overlap["test_items_with_novel_tool"] = novel_items
        print(f"test items containing ≥1 unseen-in-train tool: "
              f"{novel_items}/{len(splits['test'])} (stratified in eval)")
        if bad:
            raise SystemExit(
                f"Protocol violation: tools {bad} appear ≥1% in test but never "
                "in train. Re-run with a different seed ONLY if you record it "
                "in results/DEVIATIONS.md (and never re-draw test after peeking).")
    print("✅ splits valid, overlap within protocol tolerance")

    for name, s in splits.items():
        stats = data.dataset_stats(s)
        print(f"stats[{name}]: {stats}")

    if args.push and not os.environ.get("HF_TOKEN"):
        print("\n⚠️ HF_TOKEN not set — splits BUILT but NOT pushed.")
        print("   Add the secret in Colab (key icon ▸ Add new secret): name HF_TOKEN,")
        print("   value = a Write-role token from https://huggingface.co/settings/tokens")
        print("   Then re-run this cell — everything else is skipped, only the push runs.")
        args.push = False

    if args.push:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            user = api.whoami()["name"]
            repo = f"{user}/{config.SPLITS_REPO}"
            api.create_repo(repo, repo_type="dataset", exist_ok=True, private=False)
            # newer hub versions default API-created datasets to gated="auto",
            # which blocks anonymous downloads — disable it explicitly
            try:
                api.update_repo_settings(repo, repo_type="dataset", gated=False)
            except Exception as e:  # noqa: BLE001
                print(f"(could not auto-disable gating: {e} — set it public/"
                      "ungated in the dataset's Settings if downloads 403)")
            # version-proof push: upload the JSONL files directly (push_to_hub's
            # split kwargs vary across `datasets` versions)
            for name in ("train", "val", "test"):
                src = Path(args.out) / f"{name}.jsonl"
                api.upload_file(path_or_fileobj=str(src),
                                path_in_repo=f"data/{name}.jsonl",
                                repo_id=repo, repo_type="dataset", token=token)
            card = "\n".join([
                "---", "license: cc-by-4.0", "---", "",
                "# TinyToolCaller-RX splits",
                "",
                "Pre-registered splits (EVAL_PROTOCOL §1) for QLoRA fine-tuning of",
                "Qwen2.5-1.5B-Instruct on xLAM function calling.",
                "",
                f"- source: {source_desc['source']} ({source_desc.get('upstream', '—')})",
                f"- raw file sha256: `{source_desc.get('file_sha256')}`",
                f"- mirror synced: {source_desc.get('mirror_synced')}",
                f"- splits: train 5,000 · val 500 · test 1,000 (test drawn FIRST, seed 42)",
                f"- test tool universe: {overlap['n_test_tools']} tools, "
                f"{overlap['n_uncovered_in_train']} uncovered in train, "
                f"{overlap.get('test_items_with_novel_tool')} test items contain a novel tool",
                "- dedup: exact query texts dropped before splitting",
                "- protocol: docs/EVAL_PROTOCOL.md in the project repo",
            ])
            api.upload_file(path_or_fileobj=card.encode(),
                            path_in_repo="README.md",
                            repo_id=repo, repo_type="dataset", token=token)
            api.upload_file(
                path_or_fileobj=str(config.RESULTS_DIR / "tool_overlap_report.json"),
                path_in_repo="tool_overlap_report.json",
                repo_id=repo, repo_type="dataset", token=token)
            api.upload_file(
                path_or_fileobj=str(config.RESULTS_DIR / "source_provenance.json"),
                path_in_repo="source_provenance.json",
                repo_id=repo, repo_type="dataset", token=token)
            print(f"✅ pushed to https://huggingface.co/datasets/{repo} (v1.0.0 — tag this)")
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            print("\n❌ PUSH FAILED:", msg[:600])
            if any(s in msg for s in ("403", "Permission", "not allowed", "forbidden")) \
                    or "write" in msg.lower():
                print("   Likely cause: HF_TOKEN is fine-grained WITHOUT repo write access.")
                print("   Fix: create a CLASSIC token with Write role at")
                print("   https://huggingface.co/settings/tokens → update the HF_TOKEN")
                print("   Colab secret → re-run this cell (everything else is cached).")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
