# Results — fill ONLY from machine artifacts

Every number below must come from a `results/*.json` produced by a script in
this repo. Hand-typed numbers are not allowed in `PUBLICATION.md`.
Until training runs finish, everything reads `(pending)`.

## 1. Headline — held-out test set (n=1,000, greedy)

Artifact: `results/test_eval.json` (notebook 03)

| Metric | Base (untrained) | RX tuned | 95% CI (tuned) | McNemar p | Cohen's h | Bootstrap Δ 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON valid | (pending) | (pending) | (pending) | (pending) | (pending) | (pending) |
| Tool exact | (pending) | (pending) | (pending) | (pending) | (pending) | (pending) |
| **Args exact (O-FME)** | (pending) | (pending) | (pending) | (pending) | (pending) | (pending) |
| O-FME + one-shot repair | (pending) | (pending) | (pending) | — | — | — |
| Mean arg F1 | (pending) | (pending) | (pending) | — | — | — |

**Tool-familiarity strata (amendment 2026-12-04, pre-run)** — artifact: `results/test_eval.json`

| Stratum | n | JSON valid | Tool exact | O-FME |
| --- | ---: | ---: | ---: | ---: |
| seen tools (all names in train) | (pending) | | | |
| novel tools (≥1 name unseen) | (pending) | | | |

Reference points from the original publication (200 *development* examples —
NOT comparable 1:1; ours are held-out, n=1,000): valid JSON 78.5→98.0%,
tool 65→92.5%, args 42→84%.

## 2. Ablations (validation only)

Artifact: `results/ablations.csv` (notebook 04 / `scripts/run_ablations.py`)

| lora_r | train_size | epochs | quant | val O-FME |
| ---: | ---: | ---: | --- | ---: |
| (pending) | | | nf4 | |

## 3. General-ability regression

Artifact: `results/lm_eval.json` (`scripts/lm_eval_general.py`)

| Task | Base | Tuned | Δ | >5pt drop? |
| --- | ---: | ---: | ---: | --- |
| gsm8k (0-shot, n=500) | (pending) | | | |
| hellaswag (0-shot, n=500) | (pending) | | | |

## 4. Robustness (diagnostic, n=200)

Artifact: `results/robustness.json`

| Class | n | JSON valid | Expected behavior | Result |
| --- | ---: | ---: | --- | --- |
| distractor tools | 50 | (pending) | still picks correct tool | |
| missing required arg | 50 | (pending) | call emitted, arg F1 < 1 | expected-failure class |
| no valid tool | 50 | (pending) | `{"name":"none"}` sentinel | |
| paraphrase | 50 | (pending) | unchanged accuracy | |

## 5. Splits & data quality

Artifact: `results/tool_overlap_report.json` (`scripts/build_splits.py`)

- test tool universe: (pending) unique tools, (pending) uncovered in train
- train/val/test query overlap: 0 / 0 / 0 (asserted at build time)

## 6. Reproducibility

- W&B run URLs: (pending)
- Environment snapshots: `results/env/env_*.json`
- Splits version: HF `tinytoolcaller-rx-splits` @ tag v1.0.0
- Model version: HF `tinytoolcaller-rx-qwen25-1.5b` @ tag v1.0.0 (pinned by Capstone 2)
- Deviations from protocol: see `results/DEVIATIONS.md` (empty = none)
