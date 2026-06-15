"""build_notebook.py -- assemble phase1_colab.ipynb from the canonical modules.

The .py files + config.yaml are the single source of truth; the notebook embeds them
verbatim via %%writefile cells so a Colab user can just "Run all" with no upload/git.
Re-run this whenever a module changes:  python build_notebook.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).parent
MODULES = ["config.yaml", "generators.py", "extract.py", "probe.py", "run_phase1.py"]


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": _src(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _src(lines)}


def _src(lines):
    text = "\n".join(lines)
    parts = text.splitlines(keepends=True)
    return parts if parts else [""]


def writefile_cell(fname):
    content = (HERE / fname).read_text()
    body = f"%%writefile phase1/{fname}\n" + content
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": body.splitlines(keepends=True)}


cells = [
    md(
        "# Phase 1 — Compositional failure in TSFMs (Chronos-T5-Base)",
        "",
        "**One experiment, one decision.** Compare three linear probes per generative parameter —",
        "atomic-baseline, transfer (train atomic → test composite), and in-distribution (train",
        "composite → test composite) — to decide whether Pandey's compositional probe degradation is",
        "**distribution shift** (STOP) or a real **accessibility gap** (GREEN). Deliverable: one figure",
        "+ one JSON.",
        "",
        "**Setup:** Runtime → Change runtime type → **T4 GPU**, then **Run all**.",
        "",
        "> ⚠️ **Caveat verified against the paper:** the \"2–5× transfer gap\" is *not* a number Pandey",
        "> reports (their headline is near-linear composition, cosine≈1.0; the lone non-linear anomaly",
        "> they name is *spectral+level shift*). So `ratio_transfer` here is a **diagnostic, not a hard",
        "> precondition.** Default config uses **no per-series normalization** to keep magnitude targets",
        "> recoverable (a deliberate deviation from Pandey App D). See README.",
    ),
    md("## 1. Install + GPU check"),
    code(
        "# chronos pins only transformers>=4.41 (no upper cap) -> no conflict with a fresh install.",
        "!pip -q install chronos-forecasting",
        "# If pip downgrades pandas/numpy, Colab may ask to RESTART RUNTIME once, then re-run from here.",
    ),
    code(
        "import torch, subprocess",
        "print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())",
        "if torch.cuda.is_available():",
        "    print(torch.cuda.get_device_name(0))",
        "else:",
        "    print('WARNING: no GPU. Set Runtime -> Change runtime type -> T4 GPU. (CPU works but is slow.)')",
    ),
    md("## 2. Write the project files",
       "Every module is written to `phase1/` verbatim from the canonical sources."),
    code("import os; os.makedirs('phase1/artifacts/activations', exist_ok=True); "
         "os.makedirs('phase1/artifacts/data', exist_ok=True); print('phase1/ ready')"),
]

for m in MODULES:
    cells.append(writefile_cell(m))

cells += [
    code("import os; os.chdir('phase1'); print('cwd =', os.getcwd())"),
    md("## 3. Extraction self-test (≈10 s)",
       "Forwards 4 hand-built series and checks layer count, pooled shape, determinism, and that the",
       "model responds to structure. **This catches interface bugs before the expensive run.**"),
    code("import yaml, extract as E",
         "cfg = yaml.safe_load(open('config.yaml'))",
         "E.selftest(cfg)"),
    md("## 4. Generators acceptance test",
       "Checks shapes, finiteness, and that θ₁/θ₂ are sampled independently (corr ≈ 0)."),
    code("import generators as gen", "gen.acceptance_test(cfg)"),
    md("## 5. Run Phase 1",
       "`QUICK = True` does a small-n, 1-seed smoke run first (≈2 min). Set `QUICK = False` for the",
       "full run (≈10–20 min on T4): n=5000/1000, 3 seeds."),
    code("QUICK = True   # set False for the full, paper-strength run",
         "flag = '--quick' if QUICK else ''",
         "!python run_phase1.py --config config.yaml $flag"),
    md("## 6. Results: figure + gate verdict"),
    code("import json",
         "from IPython.display import Image, display",
         "res = json.load(open('artifacts/results_phase1.json'))",
         "print('best layer per concept:', res['best_layer'])",
         "for pair, g in res['gate'].items():",
         "    print(f\"\\n[{pair}] -> {g['verdict'].upper()}\")",
         "    print('   per-target:', g['per_target'])",
         "    print('   ', g['reason'])",
         "display(Image('artifacts/fig_phase1.png'))"),
    md("---",
       "**Reading the figure.** Per (pair, target): if the **in-dist** bar climbs back to the **atomic**",
       "bar → *distribution shift* → **STOP**. If it stays down near the **transfer** bar → *accessibility",
       "gap* → **GREEN**. Pairs can disagree (the expected result: trend+level clean, spectral+level",
       "gapped). Download `artifacts/results_phase1.json` and `artifacts/fig_phase1.pdf` for the writeup."),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = HERE / "phase1_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out}  ({len(cells)} cells, embeds {len(MODULES)} modules)")
