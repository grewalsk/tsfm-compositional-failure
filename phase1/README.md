# Phase 1 — Readout, Dictionary, or Representation? Compositional failure in TSFMs

**The one decision Phase 1 produces.** Pandey et al. ([arXiv 2511.15324](https://arxiv.org/abs/2511.15324))
observe that a linear probe recovering a generative parameter θ behaves differently inside
composite series. That difference has two possible causes:

1. **Distribution shift** — the probe fails on composites only because composites are off the
   atomic training manifold. A probe trained *directly on composites* would recover θ fine.
   No accessibility gap. → **STOP** the downstream build.
2. **Accessibility gap** — composition itself makes θ harder to read off linearly, even for a
   probe trained in-distribution on composites. → **GREEN**, proceed to Phase 2.

Phase 1 decides which, by comparing three probes per target parameter, at that parameter's
best layer, for two concept pairs:

| protocol | train on | test on | yields |
|---|---|---|---|
| **atomic baseline** | atomic | held-out atomic | `mse_atomic`, `r2_atomic` |
| **transfer** (Pandey) | atomic | composite | `mse_transfer`, `r2_transfer` |
| **in-distribution** | composite | held-out composite | `mse_indist`, `r2_indist` |

The gate compares `ratio_indist = mse_indist/mse_atomic` (and R²) against the atomic baseline.
**Deliverable: one figure (`artifacts/fig_phase1.png`) and one JSON (`artifacts/results_phase1.json`).**

---

## ⚠️ Read this before interpreting results (primary-source findings)

We verified both load-bearing sources against the originals. Two things differ from the spec:

1. **The "2–5× transfer gap" is *not* a number Pandey reports.** The paper's headline
   compositionality result is the *opposite*: atomic concept embeddings combine **near-linearly**
   (cosine ≈ 1.0 across most layers), measured via vector arithmetic — not probe-transfer MSE
   ratios. There is no per-concept atomic-vs-composite MSE table in the paper. The **one**
   exception the paper names is **spectral + level shift**, which shows "non-linear interactions
   between concepts with fundamentally different temporal characteristics" (no magnitude given).
   → Therefore `ratio_transfer` is reported as a **diagnostic, not a hard precondition.** Failing
   to hit 2–5× is *not* evidence your pipeline is broken; it may be the truth. The paper's
   qualitative finding actually *predicts* the Phase 1 outcome: trend+level clean, spectral+level
   gapped.

2. **Composition rule & normalization.** Pandey's realized functional composite is a plain sum
   `T̃₁ + T̃₂` (no α coefficient, no added noise), and they **z-score trend/spectral/AR per-series**
   at the atomic level. Per-series z-scoring *destroys* magnitude targets (slope, δ). The spec
   deliberately turns normalization **off** to keep magnitude targets recoverable, and that is our
   default. Both behaviors are config flags (`data.composition.alpha`, `data.composition.comp_noise_sigma`,
   `data.per_generator_normalize`, `data.normalize_components`).

The Chronos API in the spec was verified **correct** in every detail (object map, EOS appending,
13 hidden-states with only the last RMSNorm'd, bool attention mask).

---

## Run on Google Colab (T4 GPU)

Open **`phase1_colab.ipynb`** in Colab, set **Runtime → Change runtime type → T4 GPU**, then
**Run all**. The notebook:

1. `pip install chronos-forecasting` (pulls a compatible torch/transformers; restart only if pip
   downgrades pandas/numpy).
2. Writes every module to disk (`%%writefile`) — no upload or git remote needed.
3. Runs the **extraction self-test** on 4 hand-built series (≈10 s) — catches interface bugs before
   the expensive run.
4. Runs the **generators acceptance test** (θ-independence check).
5. Runs `run_phase1.py` (full run ≈10–20 min on T4) and displays the figure + gate verdict.

A `QUICK = True` switch in the notebook does a small-n, 1-seed smoke run first (≈2 min).

## Run locally without a GPU (plumbing only)

```bash
python generators.py            # generators acceptance test
python probe.py                 # probe acceptance test
python run_phase1.py --mock --quick   # full pipeline with a SYNTHETIC extractor
```

`--mock` replaces Chronos with synthetic activations that linearly encode the true θ (with a
tunable nonlinear entanglement) so the orchestration, gate, JSON, and figure can be validated with
no model. **Mock results are not science** — they only prove the plumbing. Real numbers require the
Colab run with `mock.enabled: false`.

---

## The gate (defaults in `config.yaml`, per (pair, target) at its best layer)

The gate keys on **ΔR² = R²_atomic − R²_indist** (scale-free, robust), **not** the MSE ratio. The
ratio is reported as a diagnostic but is unstable when the atomic baseline saturates (R²→1 ⇒ MSE→0
⇒ ratio explodes). On the real Chronos validation run `ratio_indist` hit 13–178× while ΔR² was
≈0.00 — in-distribution recovery was essentially perfect, a clean STOP the old ratio gate
mislabeled PARTIAL. (This is exactly the kind of plain-but-wrong verdict the local run was built to
catch before you burn Colab time.)

- **ΔR² ≤ 0.10** → **STOP** — in-dist training recovers θ; the transfer drop was distribution
  shift; no accessibility gap.
- **ΔR² ≥ 0.20** → **GREEN** — the gap survives in-dist training; real accessibility gap →
  Phase 2.
- otherwise → **PARTIAL** (power up: more samples / wider θ grid / more layers, then re-run).
- **R²_atomic < 0.50** → **PARTIAL (low-confidence)** — the baseline never fit, so the gate cannot
  adjudicate (guards the documented `trend_slope` scale-erasure case).

Pairs can disagree (additive clean, spectral gapped) — reported per pair, never averaged into one
verdict. A verdict that **flips across the 3 dataset seeds is forced to PARTIAL** (unstable).

## Tuning experiment difficulty (read if you get all-STOP)

The default setup — single-component atomic signals, **additive** composition, **no**
normalization — is *easy*: on the real validation run Chronos recovered every atomic parameter at
R² ≈ 0.99–1.00 and in-distribution probes recovered them **fully** inside composites (all STOP).
That is a legitimate result ("the transfer drop is distribution shift, not an accessibility gap",
consistent with Pandey's near-linear-composition headline), but if you want to *stress* the model
to surface a gap where one might hide, increase difficulty via `config.yaml`:

- harder spectral target: multi-sinusoid mixtures (lower per-component amplitude, recover dominant `f`);
- smaller relative amplitude of the target component vs its partner (shrink `spectral.amp`, widen `level.delta`);
- turn on `data.per_generator_normalize` / `data.normalize_components` to mirror Pandey App D
  (then switch magnitude targets → scale-free ones: `spectral_freq`, `level_tau`);
- a structured (segment-interleaved) composition family (Pandey's other family; not built in Phase 1).

The harness is correct either way; the verdict reflects the difficulty you choose.

## Known target caveat

`trend_slope` with `intercept = 0` (the spec's choice) is **scale-invariant under Chronos
mean-scaling** at the atomic level: a ramp `b·t/(L−1)` divided by `mean(|x|) = |b|/2` becomes
`sign(b)·2·t/(L−1)` — only the *sign* of the slope survives. Expect weak atomic `trend_slope` R².
`level_delta` (the shared coordinate across both pairs) is the more reliable target. To break the
invariance, widen `generators.trend.intercept` to e.g. `[-1, 1]`.

## Files

```
config.yaml        every knob (seeds, n, θ ranges, layers, pooling, gate thresholds, flags)
generators.py      atomic + composite series; θ-independence acceptance test
extract.py         Chronos load (frozen) + per-layer residual extraction + pooling + self-test
                   + MockExtractor for GPU-free local runs
probe.py           ridge probes, the three protocols, metrics, gate logic, acceptance test
run_phase1.py      orchestration: datasets→activations→sweep→protocols→gate→JSON→figure
build_notebook.py  assembles phase1_colab.ipynb from the modules (single source of truth)
artifacts/         results_phase1.json, fig_phase1.png/pdf, run.log, cached data + activations
```
