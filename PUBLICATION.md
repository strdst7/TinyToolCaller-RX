# TinyToolCaller-RX: QLoRA Fine-Tuning of a 1.5B LLM for Reliable Function Calling — A Rigorous Replication and Extension

**Ready Tensor publication draft — Capstone Project 1 (Model Fine-Tuning)**
*Status: draft. Every results number is `(pending)` until the matching artifact exists in `results/`; per this repo's policy, no number enters publication without a logged artifact.*

---

## 1. Abstract

Small language models are attractive for tool calling: cheap to run, easy to host, and — when fine-tuned for a single narrow behavior — surprisingly reliable. TinyToolCaller (Amirah Mohd Kamil, 2026) demonstrated that QLoRA fine-tuning of Qwen2.5-1.5B-Instruct lifts argument-exact tool-call accuracy from 42% to 84%, while honestly noting that its evaluation reused 200 examples seen during development. This work replicates that result under a **pre-registered evaluation protocol**: a 1,000-example held-out test set drawn *before* training, tool-name-disjointness checks, Wilson confidence intervals, exact McNemar tests against the untrained base model on identical items, a validation-only ablation grid (LoRA rank × data size × epochs), and an lm-eval-harness regression check on general ability. We further extend the task with a refusal sentinel (`{"name": "none"}`) and a 200-item robustness suite covering distractor tools, missing arguments, and no-valid-tool requests. Headline results (pending training): (pending).

## 2. Motivation and gap

Production tool calling demands a *deterministic contract*: the model must emit one parseable JSON object selecting a real tool with correct arguments — or abstain. The original work showed the feasibility of teaching this contract to a 1.5B model for under $1 of GPU time. But its own caveats left three questions open that matter to anyone adopting such a model:

1. **Was 84% a development-set number or a generalization number?** (The original: development.)
2. **How much does the result depend on hyperparameters** no one ablated?
3. **What happens when the request has no valid tool** — the failure mode every real agent system must handle?

RX answers all three with held-out evidence, on the same free-tier T4 compute the original used.

## 3. Method

### 3.1 Task and data

Given a natural-language request and a JSON list of tool schemas, emit exactly one JSON object `{"name": ..., "arguments": {...}}`. Source: Salesforce xLAM function-calling-60k (CC-BY-4.0). Splits (seed 42, drawn test-first):

| Split | n | Role |
| --- | ---: | --- |
| test | 1,000 | evaluated exactly once, after final checkpoint |
| val | 500 | checkpoint selection, ablations |
| train | 5,000 | SFT (comparable with the original run) |

Train/val/test share zero queries (hash-set asserted at build). Every test tool name must appear in train; violations ≥1% of test abort the build.

### 3.2 Fine-tuning

QLoRA on Qwen2.5-1.5B-Instruct: 4-bit NF4 with double quantization, fp16 compute (T4/Turing), LoRA r=16 α=32 over all linear projections, TRL-style SFT with completion-only loss (prompt tokens masked), effective batch 16 (per-device 2 × accumulation 8 — the original per-device 4 OOMs on a 14.6 GB T4 at the fp32 logits upcast; amendment 2026-12-04, before any completed run), lr 2e-4 cosine, 2 epochs, paged AdamW-8bit, gradient checkpointing (non-reentrant). Training text is ChatML with a fixed system prompt; the same prompt is used verbatim at inference. One-shot JSON repair (retry-on-invalid) is inherited from the original and always reported as a *separate* column from raw scores.

### 3.3 Metrics — O-FME family

Strictly ordered levels: `json_valid` (parses to one JSON object) → `tool_exact` (correct tool) → `args_exact` (all argument names and values correct; numeric/case normalization fixed pre-training). Headline metric: **O-FME = args_exact rate**. Partial credit via macro F1 over argument (key, value) pairs. Abstention scored via the `none` sentinel on robustness items.

### 3.4 Statistics

95% Wilson CIs on all proportions; exact McNemar tests (tuned vs untrained base on the same 1,000 test items, per level); bootstrap 95% CIs (10k resamples) for the O-FME delta; Cohen's h effect sizes. All computed by a dependency-free, unit-tested module (`src/tinytoolcaller_rx/stats.py`).

## 4. Experiments

- **E1 Replication under held-out protocol** — main config, base vs tuned.
- **E2 Ablations (validation only)** — rank {8,16,32} × data {1k,2.5k,5k} × epochs {1,2}; T4 subset marked; full grid config included for paid compute.
- **E3 General-ability regression** — GSM8K + HellaSwag subsamples (n=500 each), base vs merged model; >5-point absolute drop triggers a mitigation cycle per the protocol.
- **E4 Robustness suite** — distractor tools, missing required argument (expected-failure class), no-valid-tool → `none` sentinel, paraphrase stability.

## 5. Results

*(All tables quote `results/*.json` artifacts; see `results/RESULTS_TEMPLATE.md`.)*

**E1 headline (test, n=1,000, greedy):** (pending)

**E2 ablations (val):** (pending)

**E3 general ability:** (pending)

**E4 robustness:** (pending)

Figures: `results/figures/headline.png`, `loss_curves.png`, `ablations.png`.

## 6. What "top-rigor" changes in the story

The original reported deltas without uncertainty; under Wilson intervals even a 1,000-example test set gives ±2-3 percentage points at the O-FME scale, and a 200-example development eval gives roughly ±6 — meaning the original's "42% → 84%" and a replication could disagree by more than the delta itself. Pre-registering the protocol turns "we got X%" into "we got X% ± CI, on data the model never saw, chosen before training, under fixed decoding" — the standard a hiring rubric and a production sign-off both need.

## 7. Limitations

- Single base model, single dataset family; claims scoped to xLAM-style tool calling.
- Ablation grid subset run on free T4 (rank + data-size + epoch axes); quantization-axis ablation config included but marked paid-compute.
- lm-eval check uses subsamples; direction of change is reliable, exact deltas are not population estimates.
- The model emits calls; it does not validate, authorize, or execute. Production integration (validation, permissions, execution, monitoring) is Capstone 2 — TinyToolCaller-Serve.

## 8. Reproducibility

Seed 42 across split/shuffle/init/bootstrap; environment snapshots per run (`results/env/`); W&B runs linked; splits and model published to HF with immutable version tags (Capstone 2 pins the model by tag, never `main`); Axolotl and DeepSpeed ZeRO-2 configs included as cross-framework scale-out paths; pytest suite (formatting, metrics, stats, split guarantees) runs on CPU in any CI.

## 9. References

1. Amirah Mohd Kamil. *TinyToolCaller: QLoRA Fine-Tuning of a 1.5B LLM for Reliable Function Calling.* Ready Tensor, 2026.
2. Dettmers, T. et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023.
3. Hu, E. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
4. Salesforce. *xlam-function-calling-60k.* Hugging Face, CC-BY-4.0.
5. Wilson, E. B. *Probable inference, the law of succession, and statistical inference.* JASA 1927.
6. Newcombe, R. G. *Improved confidence intervals for the difference between binomial proportions.* Statistics in Medicine 1998.
7. Gao, L. et al. *A framework for few-shot language model evaluation.* (lm-evaluation-harness).
8. Qwen Team. *Qwen2.5 technical report.* 2024.
