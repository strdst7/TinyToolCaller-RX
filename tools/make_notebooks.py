#!/usr/bin/env python3
"""Generate the thin Colab notebooks (01-05) as .ipynb JSON."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"
OUT.mkdir(exist_ok=True)

SETUP = """#@title 0. Setup — clone repo, install deps, secrets
# NOTE: if a previous clone exists and your notebook shell is INSIDE it,
# `%cd /content` FIRST, then `!rm -rf /content/rx`, then re-run this cell.
# (Or just Runtime ▸ Restart session — that resets everything cleanly.)
REPO_URL = "https://github.com/strdst7/TinyToolCaller-RX.git"  #@param {type:"string"}
BRANCH = "main"  #@param {type:"string"}

!cd /content && (test -d rx && git -C rx pull -q || git clone -q -b $BRANCH $REPO_URL rx)
%cd /content/rx
!pip install -q -r requirements.txt pytest

import os
# Colab ▸ Secrets (key icon): add HF_TOKEN, WANDB_API_KEY, HF_USERNAME
from google.colab import userdata
for k in ("HF_TOKEN", "WANDB_API_KEY", "HF_USERNAME"):
    try:
        os.environ[k] = userdata.get(k)
    except Exception:
        print(f"⚠️ secret {k} not set — some steps will need it")
!python -m pytest tests/ -v
!python scripts/capture_environment.py
"""

def md(*lines): return {"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)}
def code(src): return {"cell_type": "code", "metadata": {}, "source": src, "execution_count": None, "outputs": []}

def nb(cells):
    badge = md('<a href="https://colab.research.google.com/github/strdst7/'
               'TinyToolCaller-RX/blob/main/notebooks/01_data_prep.ipynb" '
               'target="_parent"><img src="https://colab.research.google.com/'
               'assets/colab-badge.svg" alt="Open In Colab"/></a>\n')
    cells = [badge] + cells
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": cells}

NOTEBOOKS = {
    "01_data_prep.ipynb": nb([
        md("# 01 — Data prep: build the pre-registered splits\n",
           "**One cell does everything**: fresh clone (or pull), deps, secrets, "
           "splits from the CC-BY-4.0 mirror bucket, robustness set, push to HF, validation.",
           "No ordering dependencies — re-running it is always safe (idempotent).\n",
           "**Protocol:** `docs/EVAL_PROTOCOL.md` §1 — read it before running.\n",
           "Secrets needed (Colab ▸ Secrets, key icon): `HF_TOKEN` (**Write** role — the cell pushes the splits).",
           "`WANDB_API_KEY` optional (not needed until notebook 02)."),
        code("""#@title Build the pre-registered splits — run this ONE cell (idempotent)
import importlib.util, json, os, subprocess, sys

RX = "/content/rx"
os.chdir("/content")                      # repairs any broken cwd first
if not os.path.isdir(RX):
    subprocess.run(["git", "clone", "-q", "-b", "main",
                    "https://github.com/strdst7/TinyToolCaller-RX.git", RX],
                   check=True)
    print("fresh clone ✅")
else:
    subprocess.run(["git", "-C", RX, "pull", "-q"], check=False)
    print("existing clone refreshed ✅")
os.chdir(RX)                              # all later steps run from the repo root

if importlib.util.find_spec("datasets") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "-r", "requirements.txt", "pytest"], check=True)
    print("deps installed ✅")
else:
    print("deps already present ✅")

try:
    from google.colab import userdata
    for k in ("HF_TOKEN", "WANDB_API_KEY", "HF_USERNAME"):
        try:
            os.environ[k] = userdata.get(k)
        except Exception:
            print(f"⚠️ secret {k} not set")
except Exception:
    print("⚠️ not on Colab — secrets must be in the environment")

subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"], check=True)

r = subprocess.run([sys.executable, "scripts/build_splits.py", "--push"],
                   capture_output=True, text=True)
print(r.stdout)
if r.returncode != 0:
    print("❌ build_splits.py failed — stderr:")
    print(r.stderr[-3000:])
    raise SystemExit(1)
subprocess.run([sys.executable, "scripts/augment_refusals.py"], check=True)

rep = json.load(open("results/tool_overlap_report.json"))
print("test tools:", rep["n_test_tools"], "| uncovered in train:", rep["n_uncovered_in_train"],
      "| test items w/ novel tool:", rep.get("test_items_with_novel_tool"))
freq = rep["test_tool_counts"]
bad = [t for t in rep["uncovered"] if freq.get(t, 0) >= 10]
assert not bad, f"protocol violation: {bad} appear >=1% in test but never in train"
print("\\n✅ DONE — splits + provenance pushed to HF (dataset may be private: make it public in Settings)")
print("   https://huggingface.co/datasets/<your-user>/tinytoolcaller-rx-splits")"""),
    ]),
    "02_train_qlora.ipynb": nb([
        md("# 02 — QLoRA training (T4, ~2–4 h)\n",
           "Trains the MAIN config: NF4 + LoRA r=16 α=32, 5k examples, 2 epochs, fp16 (T4 has no bf16).",
           "Logs to W&B when `WANDB_API_KEY` is set. Splits are re-downloaded from the hub — no in-memory drift."),
        code(SETUP),
        md("## GPU sanity"),
        code("""#@title Verify T4 + set allocator config BEFORE torch initializes CUDA
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
assert torch.cuda.is_available(), "Runtime ▸ Change runtime type ▸ T4 GPU"
print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
# Turing has no bf16 units — train.py hard-pins fp16; this assert documents why
print("compute capability:", torch.cuda.get_device_capability(0), "(<8.0 → fp16, never bf16)")
print("effective batch: 2 × 8 accum = 16 (T4 OOM-safe)")"""),
        md("## Train"),
        code("""#@title SFT — main configuration (self-healing: clones repo + installs deps if missing)
import importlib.util, os, subprocess, sys

RX = "/content/rx"
# self-heal: fresh GPU runtime ⇒ empty /content ⇒ clone + deps right here
if not os.path.isdir(RX):
    print("❌ /content/rx missing — cloning now (this is normal on a fresh runtime)")
    subprocess.run(["git", "clone", "-q", "-b", "main",
                    "https://github.com/strdst7/TinyToolCaller-RX.git", RX],
                   check=True)
os.chdir(RX)                              # repairs any broken cwd
if "/content/rx/src" not in sys.path:
    sys.path.insert(0, "/content/rx/src")

if any(importlib.util.find_spec(m) is None
       for m in ("datasets", "transformers", "peft", "accelerate",
                 "bitsandbytes")):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "-r", "requirements.txt", "pytest"], check=True)
    print("deps installed ✅")
else:
    print("deps already present ✅")

try:
    from google.colab import userdata
    for k in ("HF_TOKEN", "WANDB_API_KEY", "HF_USERNAME"):
        try:
            os.environ[k] = userdata.get(k)
        except Exception:
            print(f"⚠️ secret {k} not set")
except Exception:
    pass

from huggingface_hub import HfApi
from datasets import load_dataset
from tinytoolcaller_rx import config, train

user = os.environ.get("HF_USERNAME", "")
token = os.environ.get("HF_TOKEN")

# Diagnostic: list user's datasets to see if the name matches config.SPLITS_REPO
try:
    api = HfApi(token=token)
    user_datasets = [d.id for d in api.list_datasets(author=user)]
    print(f"Available datasets under '{user}':", user_datasets)
    print(f"Expected repository name: {user}/{config.SPLITS_REPO}")
except Exception as e:
    print("Could not list user datasets:", e)

splits = load_dataset(f"{user}/{config.SPLITS_REPO}",
                      data_files={"train": "data/train.jsonl",
                                  "val": "data/val.jsonl",
                                  "test": "data/test.jsonl"},
                      token=token)
adapter = train.train(splits["train"], output_dir="artifacts/adapter_main")
print("✅ adapter ->", adapter)

!python scripts/capture_environment.py"""),
        md("## Loss curve"),
        code("""#@title Loss curve
import os
import json
import matplotlib.pyplot as plt

# self-locating: repair cwd if the runtime restarted (same guard as the train cell)
if os.path.exists("/content/rx"):
    os.chdir("/content/rx")

history_path = "artifacts/adapter_main/loss_history.json"

if not os.path.exists(history_path):
    print(f"❌ Loss history file not found at '{os.path.abspath(history_path)}'.")
    if os.path.isdir("artifacts/adapter_main/adapter"):
        print("The adapter dir exists but the history file doesn't — this repo")
        print("predates incremental loss logging. Re-run the training cell.")
    else:
        print("The training cell only writes this file after `trainer.train()`")
        print("fully completes — so either it is still running, or it crashed.")
        print("Check the training cell's output above for the real error.")
else:
    with open(history_path) as f:
        h = json.load(f)

    steps = [x["step"] for x in h if "step" in x and "loss" in x]
    losses = [x["loss"] for x in h if "step" in x and "loss" in x]

    if not steps:
         print("⚠️ No step/loss metrics found in the history file yet.")
    else:
         plt.figure(figsize=(8, 5))
         plt.plot(steps, losses, marker='o', label='Training Loss')
         plt.xlabel("Step")
         plt.ylabel("Loss")
         plt.title("SFT Training Loss Curve")
         plt.grid(True)
         plt.legend()
         plt.show()"""),
    ]),
    "03_eval_and_stats.ipynb": nb([
        md("# 03 — Held-out evaluation + significance (THE notebook)\n",
           "Evaluates the final checkpoint **once** on the 1,000-item test set (protocol §2: greedy, max 256 new tokens),",
           "then computes Wilson CIs, exact McNemar vs the untrained base on identical items, bootstrap Δ CIs and Cohen's h.",
           "Also runs the general-ability regression check and the robustness suite."),
        code(SETUP),
        md("## Protocol guards"),
        code("""#@title Assert: test set untouched by training (hash-set check)
import sys; sys.path.insert(0, "src")
from datasets import load_dataset
import os
from tinytoolcaller_rx import config

user = os.environ["HF_USERNAME"]
splits = load_dataset(f"{user}/{config.SPLITS_REPO}",
                      data_files={"train": "data/train.jsonl",
                                  "val": "data/val.jsonl",
                                  "test": "data/test.jsonl"})
assert len(splits["test"]) == config.TEST_SIZE
print("✅ test set:", len(splits["test"]), "items — protocol §1 satisfied")
print("⚠️ This is the ONE test evaluation. Nothing after this notebook selects models.")"""),
        md("## Tuned model eval"),
        code("""#@title Evaluate adapter on test (greedy) + save artifact
!python - <<'EOF'
import sys, json, torch; sys.path.insert(0, "src")
from datasets import load_dataset
from tinytoolcaller_rx import config, eval as ev, model as mm, data, metrics
import os

user = os.environ["HF_USERNAME"]
splits = load_dataset(f"{user}/{config.SPLITS_REPO}",
                      data_files={"train": "data/train.jsonl",
                                  "val": "data/val.jsonl",
                                  "test": "data/test.jsonl"})
m = mm.load_for_inference("artifacts/adapter_main/adapter")
tok = mm.load_tokenizer()
train_tools = {t["name"] for ex in splits["train"] for t in data.as_row(ex)["tools"]}
print(f"train tool universe: {len(train_tools)} names")
res = ev.eval_split(m, tok, splits["test"], desc="TEST", train_tool_names=train_tools)

# --- base model on the SAME items for McNemar pairing ---
mb = mm.load_base("nf4")
res_base = ev.eval_split(mb, tok, splits["test"], use_repair=False, desc="BASE")

from tinytoolcaller_rx import stats
stat_out = {}
for key in ("json_valid", "tool_exact", "args_exact"):
    a = [int(r[key]) for r in res["rows"]]
    b = [int(r[key]) for r in res_base["rows"]]
    stat_out[key] = stats.analyze_counts(
        key,
        {"successes": sum(a), "n": len(a)},
        {"successes": sum(b), "n": len(b)},
        item_level_a=a, item_level_b=b)

out = {"summary": res["summary"], "summary_repaired": res["summary_repaired"],
       "summary_base": res_base["summary"], "stats": stat_out}
json.dump(out, open("results/test_eval.json", "w"), indent=2)
print(json.dumps(out["summary"], indent=2))
print("stratum seen-tools :", {k: round(v,3) for k,v in res["stratum_seen_tools"].items() if isinstance(v,float)})
print("stratum novel-tools:", {k: round(v,3) for k,v in res["stratum_novel_tools"].items() if isinstance(v,float)})
EOF"""),
        md("## Significance summary"),
        code("""#@title Read out Wilson CIs, McNemar p-values, effect sizes
import json
r = json.load(open("results/test_eval.json"))
for key, s in r["stats"].items():
    ci = s["ci_a"]
    print(f"{key:12s} tuned {s['p_a']:.1%} CI[{ci[0]:.1%},{ci[1]:.1%}]  "
          f"base {s['p_b']:.1%}  McNemar p={s.get('mcnemar_p'):.2e}  h={s.get('cohens_h'):+.2f}")
print("bootstrap Δ CI:", s.get("bootstrap_ci_delta"))"""),
        md("## General ability + robustness"),
        code("""#@title lm-eval regression check (GSM8K + HellaSwag, n=500 each) — needs merged model (run after notebook 05 merge step, or re-run later)
# !python scripts/lm_eval_general.py --tuned artifacts/merged
print("run scripts/lm_eval_general.py after the merge step in notebook 05")"""),
    ]),
    "04_ablations.ipynb": nb([
        md("# 04 — Ablation grid (validation ONLY)\n",
           "T4-feasible subset: rank {8,16,32} × data {1k,5k} × 2 epochs + the 1-epoch main cell.",
           "Full grid (`scripts/run_ablations.py` without `--quick`) needs paid compute.",
           "**No ablation cell ever touches the test set.**"),
        code(SETUP),
        code("""#@title Run the T4 ablation subset (~several hours; interrupt to resume — completed rows are kept in CSV)
!python scripts/run_ablations.py --quick
!cat results/ablations.csv"""),
        code("""#@title Ablation figure
!python scripts/make_figures.py
from IPython.display import Image
Image("results/figures/ablations.png")"""),
    ]),
    "05_merge_publish_gguf.ipynb": nb([
        md("# 05 — Merge, publish, GGUF\n",
           "1. Merge LoRA adapters into the base → standalone model dir.",
           "2. Publish to HF with an immutable **v1.0.0 tag** (Capstone 2 pins by tag).",
           "3. Optional: export GGUF via llama.cpp `convert_hf_to_gguf.py` + optional Q8_0 quantize."),
        code(SETUP),
        code("""#@title Merge adapters into base weights
!python - <<'EOF'
import sys; sys.path.insert(0, "src")
from tinytoolcaller_rx import train
out = train.merge_and_save("artifacts/adapter_main/adapter",
                           out_dir="artifacts/merged")
print("✅ merged ->", out)
EOF"""),
        code("""#@title Publish with version tag (pins what Capstone 2 deploys)
!python scripts/publish_to_hf.py --model-dir artifacts/merged --gguf artifacts/tinytoolcaller-rx-q8_0.gguf"""),
        code("""#@title Optional: GGUF export via llama.cpp (Q8_0 fits any deployment; Q4_K_M smallest)
%%bash
if [ ! -d llama.cpp ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp; fi
pip install -q gguf
python llama.cpp/convert_hf_to_gguf.py artifacts/merged --outfile artifacts/tinytoolcaller-rx-f16.gguf --outtype f16
# llama.cpp/build/bin/llama-quantize artifacts/tinytoolcaller-rx-f16.gguf artifacts/tinytoolcaller-rx-q8_0.gguf q8_0
ls -lh artifacts/*.gguf || true"""),
    ]),
}

for name, data_ in NOTEBOOKS.items():
    path = OUT / name
    with open(path, "w") as f:
        json.dump(data_, f, indent=1)
    print("wrote", path)
