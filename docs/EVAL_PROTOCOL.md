# Pre-registered evaluation protocol

**Written and committed before any training run.** Model selection uses ONLY the
validation split. The test split is evaluated once, after the final checkpoint is
chosen. If any deviation from this protocol becomes necessary, it must be listed
in `results/DEVIATIONS.md` with a reason.

## 1. Splits (built by `scripts/build_splits.py`, seed 42)

Source: `Salesforce/xlam-function-calling-60k` (CC-BY-4.0). Accessed via the
**CC-BY-4.0 mirror bucket** `strdst77/xlam-function-calling-60k-bucket`
(raw JSON, mirror synced 2026-12-04; the gated Salesforce repo remains the
canonical upstream and `--source gated` uses `load_dataset` directly).

Provenance is recorded at build time in `results/source_provenance.json`
(source URL, license, **sha256 of the raw JSON file**, mirror date) and pushed
alongside the splits — so any later re-sync that changes the data is detectable
and would invalidate existing splits.

| Split | Size | Drawn from | Usage |
| --- | ---: | --- | --- |
| `test` | 1,000 | whole 60k pool, **drawn first** | evaluated exactly once, after final checkpoint |
| `val` | 500 | remaining pool | checkpoint selection, early stopping, ablations |
| `train` | 5,000 | remaining pool | SFT training |
| `train_full` | 55,500 | remaining pool | optional scale-up experiment (paid compute) |

Note: the source contains 1,854 exact duplicate query texts (58,146 unique of
60,000; e.g. "is the year 2000 a leap year?" ×27). Deduplication happens at
**load time**, before any splitting (first occurrence kept); the duplicate
count is recorded in `results/source_provenance.json`.

Storage format: `gold` and `tools` are stored as **canonical JSON strings**
(Arrow-safe — argument values mix lists and scalars across rows, which breaks
pyarrow struct inference; this mirrors how xLAM itself ships these fields).
Rows decode via `tinytoolcaller_rx.data.as_row()` at every read site.

Constraints enforced at build time:

- **Tool-name disjointness:** every tool name appearing in `test` must appear in at
  least one train example (per-tool-name overlap check; report the reverse overlap
  table). Goal: measure *argument generalization and tool selection among familiar
  tools*, not zero-shot tool-name memorization — which matches how the original
  task is used in production.
- **No duplicate queries** across splits (exact query-text dedup, case-normalized).
- `val`/`test` never contribute gradient steps. Notebook 03 asserts this by
  hash-set comparison before inference.

## 2. Decoding (fixed for every evaluation)

- `temperature=0.0` (greedy), `top_p=1.0`, `do_sample=False`
- `max_new_tokens=256`, stop at `\n` beyond JSON, ChatML with `<|im_end|>` termination
- Prompt template: `src/tinytoolcaller_rx/config.py::SYSTEM_PROMPT` — fixed strings only

## 3. Metrics — O-FME family (`src/tinytoolcaller_rx/metrics.py`)

For each item, the raw model output is scored at three strict levels:

| Level | Passes when |
| --- | --- |
| `json_valid` | output parses to exactly one JSON object (after stripping markdown fences and trailing whitespace — the extraction rules are in `formatting.py` and are fixed before training) |
| `tool_exact` | `json_valid` AND `"name"` equals the gold tool name |
| `args_exact` | `tool_exact` AND `"arguments"` dict equals the gold arguments (key set AND values; numeric tolerance only for strings that normalize to identical floats) |

Derived: `O-FME = args_exact` rate (headline), `arg_f1` = macro F1 over
argument key-set prediction vs gold, `refusal_ok` = on no-valid-tool items the
model returns `{"name": "none"}` with empty arguments.

**Repair loop:** a second generation is allowed with the one-shot repair prompt
(`repair.py`) only when level-1 parsing fails. `O-FME` and `O-FME+repair` are
always reported as separate columns.

**Tool-familiarity stratification** (protocol amendment 2026-12-04, made
*before* any training run, after real-data validation of the splits): part of
the test pool contains items whose tool list includes tool names never seen in
train (no single novel tool exceeds 4 test items, within the §1 tolerance).
The exact counts are **build-time facts, recorded in
`results/tool_overlap_report.json`** (`n_uncovered_in_train`,
`test_items_with_novel_tool`), not hard-coded here. Every test evaluation
reports O-FME **overall** and **per stratum**: `seen tools` (all tool names in
the item appeared in train) and `novel tools` (≥1 name unseen in train).
Headline claims quote the overall number; the novel-tools stratum quantifies
generalization to new tools.

## 4. Statistical analysis (`src/tinytoolcaller_rx/stats.py`)

- 95% **Wilson score intervals** on all headline proportions (test n=1,000).
- **McNemar's exact test** (binomial on discordant pairs) comparing the tuned model
  vs the untrained base model on the *same* test items, per metric level.
- **Bootstrap 95% CI** (10,000 resamples, seed 42) for the O-FME delta
  (tuned − base).
- **Cohen's h** for paired proportion effect sizes.
- Multiple-comparison note: 3 metric levels × 1 comparison → no correction beyond
  reporting all raw p-values.

## 5. Ablations (`scripts/run_ablations.py`)

Grid (T4-feasible subset marked ✅):

| Axis | Values |
| --- | --- |
| LoRA rank | 8 ✅, 16 ✅ (main), 32 ✅ |
| Train size | 1,000 ✅, 2,500 ✅, 5,000 ✅ (main) |
| Epochs | 1 ✅, 2 ✅ (main) |
| NF4 vs full-bf16 LoRA | NF4 ✅ (main), bf16 (A100 only — config included, marked paid) |

Each ablation reports `val` O-FME. Only the main configuration (rank 16, 5k, 2
epochs, NF4) advances to the single test evaluation. Ablation cells other than the
main config never touch `test`.

## 6. General-ability regression check (`scripts/lm_eval_general.py`)

`lm-eval-harness` on the base model and the merged tuned model, identical items:

- `gsm8k` — `limit=500`, 5-shot disabled (0-shot per harness default), seed 42
- `hellaswag` — `limit=500`, seed 42

Decision rule (fixed now): a drop of > 5 points absolute on either task vs base
counts as catastrophic forgetting worth a mitigation cycle (more diverse data or
lower LR); ≤ 5 points is reported as "no meaningful loss".

## 7. Robustness suite (extension; original had none)

Built by `scripts/augment_refusals.py` into a dedicated 200-item set, never in
train/val/test: (a) requests with **distractor tools** added to the schema list,
(b) requests **missing one required argument** (model must still emit the call —
arg F1 penalizes; documented as expected-failure class), (c) **no valid tool**
(gold = `none` sentinel). This set is diagnostic-only and labeled as such.

## 8. Reproducibility

- Seed 42 for: split draw, shuffling, LoRA init, generation (greedy → seed only
  affects numeric fallbacks), bootstrap.
- `scripts/capture_environment.py` (from the original project, reused) snapshots
  `pip freeze`, GPU info, and git SHA into `results/env/` per run.
- Every training run logs to W&B (project `tinytoolcaller-rx`), with config YAML
  attached. Offline mode if no key.
- Dataset splits are pushed to HF as `tinytoolcaller-rx-splits` v1.0.0 and
  re-downloaded by notebooks 02–04 — no in-memory split drift possible.

## 9. Reporting

All tables in `results/RESULTS_TEMPLATE.md` must be filled from machine-generated
JSON (`results/*.json`), not by hand. `PUBLICATION.md` quotes those tables. Any
number not backed by an artifact in `results/` must not appear in the publication.
