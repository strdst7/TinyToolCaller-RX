# TinyToolCaller-RX

**QLoRA fine-tuning of Qwen2.5-1.5B-Instruct for reliable function calling — a rigorous replication and extension of [TinyToolCaller](https://app.readytensor.ai/publications/tinytoolcaller-qlora-fine-tuning-of-a-15b-llm-for-reliable-function-calling-a95jlwdioKYatbzl8OKNS)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![Base model](https://img.shields.io/badge/Base-Qwen2.5--1.5B--Instruct-8A2BE2.svg)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Compute](https://img.shields.io/badge/Compute-1x%20T4%20(16GB)-0e7c7b.svg)](docs/EVAL_PROTOCOL.md)
[![Status](https://img.shields.io/badge/Results-pending%20training-orange.svg)](results/RESULTS_TEMPLATE.md)

> Given a natural-language request and a set of tool schemas, the model returns **one strict JSON tool call** — no markdown, no commentary. If no tool fits, it returns the sentinel `{"name": "none"}`.

**Capstone Project 1 — Model Fine-Tuning** · Ready Tensor LLM Certification program.

---

## Why this exists

TinyToolCaller showed that a 1.5B model fine-tuned with QLoRA jumps from **42% → 84%** argument-correct tool calls. It also honestly listed its own weaknesses:

| Weakness the original admitted | What RX does about it |
| --- | --- |
| Results from the same 200 examples used during development | **Test set built before any training**, 1,000 held-out examples, tool-name-disjoint from train — never used for model selection (`docs/EVAL_PROTOCOL.md`) |
| No statistical uncertainty | **95% Wilson CIs** on every metric, **McNemar's test** vs the untrained base model on identical items, bootstrap CIs (`src/tinytoolcaller_rx/stats.py`) |
| No ablations — one configuration, one run | **Pre-registered ablation grid**: LoRA rank {8,16,32}, data size {1k,2.5k,5k}, epochs {1,2} (`scripts/run_ablations.py`) |
| General-ability loss asserted from one math score | **lm-eval-harness regression check** (GSM8K + HellaSwag subsets) before/after (`scripts/lm_eval_general.py`) |
| All test items had a valid tool | **Refusal robustness suite**: distractor tools, missing-arg requests, and no-valid-tool cases expecting the `none` sentinel (`scripts/augment_refusals.py`) |
| Single run, no reproducibility story | Seed-42 everything, environment capture, pinned ranges, dataset + model published to HF with version tags, W&B run tracking |

The headline question RX answers with held-out evidence:

> *How much of the published 84% argument-accuracy is real, and how far above it can a better-trained 1.5B model reach on data it has never seen?*

## Method (unchanged core, upgraded edges)

- **Base:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0), ChatML template.
- **Data:** [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC-BY-4.0, gated — accept terms with your HF account). RX trains on 5,000 examples to stay comparable with the original, and holds out 1,000 **before** the train sample is drawn.
- **Method:** QLoRA — 4-bit NF4 quantized base + LoRA adapters (r=16, α=32, all linear projections), TRL `SFTTrainer`, completion-only loss masking.
- **Compute:** single Google Colab **T4 (16 GB)**, fp16 compute (Turing has no bf16), gradient checkpointing, paged AdamW. Full plan: `docs/EVAL_PROTOCOL.md`.
- **Target metric — O-FME** (Overall Function-call Match Exact), three strict levels:
  1. **JSON valid** — output parses as a single JSON object;
  2. **Tool exact** — correct tool selected;
  3. **Args exact** — every argument name+value correct (plus partial arg F1).
- **One-shot JSON repair** retry loop is kept from the original, but raw and repaired scores are always reported separately.

## Repository structure

```text
src/tinytoolcaller_rx/
    config.py            central CONFIG + ChatML system prompt
    formatting.py        ChatML rendering, strict JSON/tool-call extraction
    data.py              xLAM load, pre-registered splits, data-quality rules
    model.py             4-bit NF4 loading + LoRA attach (T4-safe fp16)
    metrics.py           O-FME levels, arg F1, refusal handling
    repair.py            one-shot JSON repair loop
    train.py             SFTTrainer wrapper, W&B, merge + publish
    eval.py              inference + O-FME evaluation over any split
    stats.py             Wilson CI, McNemar, bootstrap, Cohen's h (no scipy)
config/
    qlora_t4.yaml        canonical T4 training config (TRL SFT)
    axolotl.yml          equivalent Axolotl config (program skill: Axolotl)
    ds_zero2.json        DeepSpeed ZeRO-2 config (multi-GPU scale-out path)
    mergekit_ties.yaml   optional MergeKit experiment
scripts/
    build_splits.py      build the pre-registered splits (RUN FIRST, before training)
    augment_refusals.py  add no-valid-tool + distractor robustness cases
    run_ablations.py     ablation grid runner
    lm_eval_general.py   GSM8K/HellaSwag regression check, base vs tuned
    giskard_scan.py      Giskard LLM scan (optional)
    publish_to_hf.py     push merged model + dataset with tags
    make_figures.py      loss curves + results figures for the publication
notebooks/               thin Colab notebooks that call the scripts (01–05)
tests/                   pytest: formatting, metrics, splits
docs/EVAL_PROTOCOL.md    pre-registered protocol — read before running anything
results/                 all numbers land here; nothing is hard-coded
PUBLICATION.md           Ready Tensor publication draft (placeholders until training)
```

## Quick start (Google Colab, free T4)

```bash
# 1. Locally: run the test suite (pure CPU, no torch needed)
pip install -r requirements.txt && python -m pytest tests/ -v

# 2. Colab: open notebooks/01_data_prep.ipynb and run cells top-to-bottom.
#    It executes scripts/build_splits.py + augment_refusals.py and uploads
#    splits to your HF hub. Nothing about the test set is ever seen by training.
# 3. notebooks/02_train_qlora.ipynb  — QLoRA training (~2–4 h on T4)
# 4. notebooks/03_eval_and_stats.ipynb — held-out eval + significance tests
# 5. notebooks/04_ablations.ipynb     — ablation grid (subset, T4-friendly)
# 6. notebooks/05_merge_publish_gguf.ipynb — merge LoRA, publish, GGUF export
```

Required secrets (Colab *Secrets* tab or `.env`):

```bash
HF_TOKEN=...        # gated xLAM access + model/dataset push
WANDB_API_KEY=...   # experiment tracking (optional but graded by the program)
```

## Results

All numbers live in `results/` and are **placeholders until the training runs finish** — this repo is built to be run, and every claimed number must come from a logged artifact. See [`results/RESULTS_TEMPLATE.md`](results/RESULTS_TEMPLATE.md) for the exact tables the publication needs, and [`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md) for what was fixed before any training started.

## Links

| Artifact | Location |
| --- | --- |
| Reference publication | [TinyToolCaller (Ready Tensor)](https://app.readytensor.ai/publications/tinytoolcaller-qlora-fine-tuning-of-a-15b-llm-for-reliable-function-calling-a95jlwdioKYatbzl8OKNS) |
| Reference code | https://github.com/strdst7/TinyToolCaller |
| Base model | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct |
| Source dataset | https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k (canonical, gated) · [CC-BY-4.0 mirror bucket](https://huggingface.co/buckets/strdst77/xlam-function-calling-60k-bucket) (used by default, no token needed) |
| RX dataset (splits) | `strdst77/tinytoolcaller-rx-splits` *(published by notebook 01)* |
| RX model | `strdst77/tinytoolcaller-rx-qwen25-1.5b` *(published by notebook 05)* |

## Honest caveats (kept from the original, extended)

- Single base model, single dataset, single fine-tune family. Claims are scoped to Qwen2.5-1.5B + xLAM-style tool calling — not "SLMs beat LLMs".
- Ablations on a free T4 run a **subset** of the grid (rank and data-size axes at n=5k train); the full grid config is included and can be run on paid compute.
- lm-eval regression check uses subsampled GSM8K/HellaSwag (cheap on T4); direction of any change is reliable, exact deltas are not population-level estimates.
- The model emits the call; production software still owns validation, permissions and execution (see Capstone 2 — TinyToolCaller-Serve).

---

*Nur Amirah Mohd Kamil · 2026 · Ready Tensor LLM Certification — Capstone 1 of 2 · License: Apache-2.0*
