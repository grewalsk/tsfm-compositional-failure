# Readout, Dictionary, or Representation? Characterizing Compositional Failure in TSFMs

A mechanistic-interpretability study of **whether the compositional probe degradation reported for
Time-Series Foundation Models is a *distribution-shift* artifact or a genuine *linear-accessibility
gap*** — on Chronos-T5-Base, frozen.

This repo is **Phase 1**: the single make-or-break experiment that decides whether the rest of the
project (SAEs, oracle dictionaries, whitened geometry, steering) is worth building. Those later
phases are deliberately *gated* on a green Phase 1 and are out of scope here.

> **Headline result (validation run):** the large atomic→composite probe-transfer drop is **pure
> distribution shift**, not an accessibility gap. A probe *retrained in-distribution on composites*
> recovers every generative parameter to near-atomic R² (0.96–1.00). **Verdict: STOP** for both
> concept pairs at the default difficulty. See [Results](#results).

---

## The question, precisely

Pandey et al. ([arXiv:2511.15324](https://arxiv.org/abs/2511.15324)) observe that a linear probe
recovering a generative parameter θ behaves differently when the concept appears inside a *composite*
series. A drop in a probe trained on atomic series and tested on composites has **two possible
causes that the transfer number alone cannot separate**:

1. **Distribution shift** — composites are simply off the atomic training manifold. A probe trained
   *directly on composites* would recover θ fine. There is **no** accessibility gap. → the
   downstream dictionary/geometry program is **not motivated**. **STOP.**
2. **Accessibility gap** — composition itself makes θ harder to read off *linearly*, even for a
   probe trained in-distribution on composites. → a real phenomenon to dissect. **GREEN.**

Phase 1 separates them with **three probes per parameter**, at that parameter's best encoder layer,
for two concept pairs:

| protocol | train on | test on | what it measures |
|---|---|---|---|
| **atomic baseline** | atomic | held-out atomic | how well θ is linearly encoded at all |
| **transfer** (Pandey) | atomic | composite | the reported degradation (reproduction check) |
| **in-distribution** | composite | held-out composite | **the decisive test** — is θ accessible *in-distribution*? |

If the in-distribution probe climbs back to the atomic baseline → distribution shift → **STOP**.
If it stays down near the transfer probe → accessibility gap → **GREEN**.

### The two pairs (both functional/additive compositions)

- **`trend + level` (easy):** both local, time-domain, additively separable. Pandey localizes these
  in early encoder layers. Hypothesis: little/no in-distribution gap.
- **`spectral + level` (hard):** frequency is the hardest concept to read linearly, and it is the
  *one pair Pandey explicitly flags as a non-linear anomaly*. Hypothesis: if a gap exists anywhere,
  here.

`level` appears in both pairs as the shared coordinate, letting us compare an easy partner (trend)
against a hard partner (spectral).

---

## Results

![Phase 1: transfer gap vs in-distribution gap](phase1/artifacts/fig_phase1.png)

**Validation run** — Chronos-T5-Base, frozen, `n_train=800`, `n_test=300`, 1 seed, CPU
(`--quick`). Best layer chosen per concept = argmax atomic R² over all 13 hidden states.

| pair | target | layer | R²_atomic | R²_transfer | R²_indist | **ΔR²** | MSE ratio (transfer / in-dist) | **verdict** |
|---|---|---|---|---|---|---|---|---|
| trend+level | trend_slope | 7 | 0.997 | 0.553 | 0.991 | **+0.006** | 132× / 2.6× | **STOP** |
| trend+level | level_delta | 7 | 0.995 | 0.586 | 0.988 | **+0.007** | 87× / 2.5× | **STOP** |
| spectral+level | spectral_freq | 7 | 1.000 | 0.151 | 0.997 | **+0.003** | 3652× / 13.1× | **STOP** |
| spectral+level | level_delta | 7 | 0.995 | 0.063 | 0.958 | **+0.037** | 178× / 7.9× | **STOP** |

### How to read this

1. **Atomic recovery is essentially perfect** (R² 0.99–1.00). Chronos linearly encodes trend slope,
   level magnitude, and sinusoid frequency cleanly — and across *all* layers (the per-layer curves
   are flat at ≈1.0 from layer 1; the "best layer 7" is a near-tie, so concept *localization* is not
   sharp at this difficulty).
2. **The transfer drop is large** — exactly the Pandey-style degradation, and then some: R² falls to
   0.15–0.59, with MSE ratios up to **3652×**. Taken alone this looks like a dramatic compositional
   failure.
3. **But the in-distribution probe recovers everything** (R² 0.96–1.00, ΔR² ≤ 0.04). Retraining the
   probe on composites fully restores accessibility. The atomic-trained probe failed *only* because
   the composite activations live on a shifted manifold — **distribution shift, not an accessibility
   gap.**

**Conclusion at default difficulty: STOP for both pairs.** The generative parameters remain linearly
accessible inside composites; the transfer degradation is a property of the *probe's training
distribution*, not of the *representation's linear structure*. Under the project's decision rule, the
downstream SAE/dictionary/geometry program is **not motivated by these pairs as configured** — which
is a clean, useful negative result, exactly the kind Phase 1 is designed to deliver cheaply.

### Why ΔR² and not the MSE ratio — a bug the build caught

The original spec gates on `ratio_indist = MSE_indist / MSE_atomic` (expecting ≈2–5× → gap). On real
data that metric is **treacherous**: when the atomic baseline saturates (R²→1 ⇒ MSE→0), the ratio
*explodes* even when in-distribution recovery is essentially perfect. Here `spectral_freq` has
`ratio_indist = 13.1×` yet `R²_indist = 0.997` vs atomic `1.000` — an unmistakable STOP that a
ratio-threshold gate would have mislabeled GREEN/PARTIAL.

So the gate keys on **ΔR² = R²_atomic − R²_indist** (scale-free, bounded, robust); the MSE ratios are
reported as diagnostics only. This was discovered by running the pipeline locally on real Chronos
weights *before* committing to the Colab run, and corroborated independently by an adversarial code
review (see [Engineering](#engineering--validation)).

### Important caveats (do not over-read this)

- **This is a low-power validation run** (n=800, 1 seed, CPU). The committed figure/JSON exist to
  prove the pipeline end-to-end. The **paper-strength run is `n=5000`, 3 seeds, on a Colab T4 GPU**
  (`QUICK=False`); run it before drawing final conclusions. That said, with in-distribution R² already
  at 0.96–1.00, a flip to GREEN is unlikely without harder settings.
- **The default difficulty is intentionally easy** (single-component signals, additive composition,
  no per-series normalization). Everything is linearly recoverable, so STOP is the *expected* outcome.
  To stress the model for a gap that might hide at higher difficulty, see
  [`phase1/README.md` → Tuning experiment difficulty](phase1/README.md) (multi-sinusoid spectral,
  smaller relative amplitudes, Pandey-style normalization, structured composition).
- **Relationship to Pandey.** Two things we verified against the paper change the framing:
  - The widely-cited "**2–5× transfer gap**" is **not a number the paper reports.** Pandey's headline
    is the *opposite* — atomic concept embeddings combine **near-linearly** (cosine ≈ 1.0), measured
    via vector arithmetic, not probe-transfer MSE. So `ratio_transfer` here is a **diagnostic, not a
    precondition.**
  - The **one** pair Pandey flags as a non-linear anomaly is **spectral+level shift** — yet here its
    frequency parameter is *fully* recovered in-distribution (R²_indist = 0.997). This is a useful
    refinement: Pandey's embedding-*arithmetic* anomaly does **not** manifest as a reduced *linear
    accessibility* of the frequency parameter (at least at this difficulty).

---

## Run it

### Google Colab (recommended — T4 GPU, the intended environment)

Open [`phase1/phase1_colab.ipynb`](phase1/phase1_colab.ipynb) in Colab → **Runtime → Change runtime
type → T4 GPU** → **Run all**. The notebook is self-contained: it `pip install`s `chronos-forecasting`,
writes every module to disk via `%%writefile` (no upload/clone needed), runs an extraction self-test,
then the full pipeline, and displays the figure + verdict. A `QUICK = True` switch does a ~2-minute
smoke run first; set it `False` for the paper-strength run (~10–20 min).

### Locally without a GPU (plumbing only)

```bash
cd phase1
python generators.py                  # generators acceptance test (θ-independence)
python probe.py                       # probe acceptance test
python run_phase1.py --mock --quick   # full pipeline with a SYNTHETIC extractor (no model)
# real extraction on CPU/MPS (slow, validates the true path):
python run_phase1.py --quick --device cpu
```

`--mock` swaps Chronos for synthetic activations that encode the true θ (with a tunable nonlinear
entanglement) so the orchestration, gate, JSON, and figure can be validated with no model. **Mock
numbers are not science** — only the real run produces results.

---

## Engineering & validation

This codebase was built defensively because a *plausible-but-wrong gate verdict is worse than a
crash*. What was verified:

- **Chronos API verified against source** (`amazon-science/chronos-forecasting@main` +
  HF T5Stack): `hidden_states` has `num_layers+1=13` entries (idx 0 = post-embedding, idx 12 = the
  only RMSNorm'd one == `last_hidden_state`); the tokenizer appends EOS at the *end* (so the last
  real observation is position −2); `attention_mask` is bool; mean-scaling is the only normalization.
- **Real self-test passed on actual `chronos-t5-base` weights** (CPU): 13 hidden states, pooled
  `(B, 768)`, fully deterministic, model distinguishes structure (cos(ramp, sine) = 0.93).
- **θ-independence enforced** in composites (corr(θ₁, θ₂) ≈ 0.00) so an in-distribution probe cannot
  cheat by reading the partner concept.
- **No feature/target leakage** — feature standardization is fit on train splits only (sklearn
  `Pipeline`), per protocol.
- **Adversarial multi-agent code review** against the spec's failure modes surfaced and fixed: a
  missing per-seed verdict-flip → PARTIAL rule, a false-STOP when the atomic baseline is weak, a
  mock/real activation-cache collision, and figure/cache hygiene issues. The MSE-ratio instability
  (above) was found by the real run and independently confirmed by the review.

---

## Repository layout

```
phase1/
  config.yaml          every knob: seeds, n, θ ranges, layers, pooling, gate thresholds, flags
  generators.py        atomic + composite synthetic series; θ-independence acceptance test
  extract.py           Chronos load (frozen) + per-layer residual extraction + pooling + self-test;
                       MockExtractor for GPU-free local runs
  probe.py             ridge probes, the three protocols, metrics, the ΔR² gate, acceptance test
  run_phase1.py        orchestration: datasets → activations → layer sweep → protocols → gate → JSON → figure
  build_notebook.py    assembles phase1_colab.ipynb from the modules (single source of truth)
  phase1_colab.ipynb   self-contained Colab notebook ("Run all")
  requirements.txt
  README.md            Phase-1 operational detail (gate spec, difficulty tuning, target caveats)
  artifacts/
    results_phase1.json  every number + the gate verdict per pair/target/layer
    fig_phase1.png/pdf   the one figure
    run.log
```

## References

- Pandey, Neog, Jajoo. *On the Internal Semantics of Time-Series Foundation Models.*
  [arXiv:2511.15324](https://arxiv.org/abs/2511.15324).
- Ansari et al. *Chronos: Learning the Language of Time Series.*
  [arXiv:2403.07815](https://arxiv.org/abs/2403.07815) ·
  [code](https://github.com/amazon-science/chronos-forecasting) ·
  [model](https://huggingface.co/amazon/chronos-t5-base).
- Barin Pacela et al. *Stop Probing, Start Coding: Why Linear Probes and Sparse Autoencoders Fail at
  Compositional Generalisation.* [arXiv:2603.28744](https://arxiv.org/abs/2603.28744) — the
  linear-representation-vs-linear-accessibility framing this phase operationalizes.
