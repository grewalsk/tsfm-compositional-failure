"""generators.py -- synthetic atomic + composite time series for Phase 1.

Atomic concepts : trend (linear), level shift (step), spectral (sinusoid), AR(1) [optional].
Composite       : functional additive mixing  x = s1 + alpha*s2 + obs_noise.

Design (spec Section 6, reconciled with Pandey arXiv 2511.15324 App D):
  * theta1, theta2 sampled INDEPENDENTLY across the composite dataset (non-negotiable:
    correlated thetas let an in-distribution probe cheat and fake a "no gap" verdict).
  * Default NO per-series normalization -> keeps magnitude targets (slope, delta)
    recoverable. The paper z-scores trend/spectral/AR per-series, which would erase
    those; we deviate deliberately and expose the flag (`per_generator_normalize`).
  * Chronos' own mean-scaling is the only normalization the model is meant to see.

Target naming (used everywhere downstream):
    trend    -> trend_slope        (also: trend_intercept)
    level    -> level_delta        (also: level_tau)
    spectral -> spectral_freq      (also: spectral_amp, spectral_phase)
    ar       -> ar_phi
"""
from __future__ import annotations

import numpy as np

# Which scalar parameter is the *primary continuous target* for each concept.
PRIMARY_TARGET = {
    "trend": "trend_slope",
    "level": "level_delta",
    "spectral": "spectral_freq",
    "ar": "ar_phi",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _u(rng, lo, hi, n):
    """Uniform draws; if lo == hi return a constant (used for fixed intercept)."""
    if lo == hi:
        return np.full(n, lo, dtype=np.float64)
    return rng.uniform(lo, hi, size=n)


def _maybe_norm(sig: np.ndarray, do_norm: bool) -> np.ndarray:
    """Optional per-series z-score (matches paper when enabled; OFF by default)."""
    if not do_norm:
        return sig
    mu = sig.mean(axis=1, keepdims=True)
    sd = sig.std(axis=1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    return (sig - mu) / sd


# ---------------------------------------------------------------------------
# clean signal samplers: return (clean_signal (n,L), params dict of (n,))
# clean = noise-free; observation noise is added once by the dataset builders.
# ---------------------------------------------------------------------------
def sample_trend(n, L, cfg, rng):
    g = cfg["generators"]["trend"]
    slope = _u(rng, *g["slope"], n)
    intercept = _u(rng, *g.get("intercept", [0.0, 0.0]), n)
    t = np.arange(L) / (L - 1)                       # 0..1
    sig = slope[:, None] * t[None, :] + intercept[:, None]
    return sig, {"trend_slope": slope, "trend_intercept": intercept}


def sample_level(n, L, cfg, rng):
    g = cfg["generators"]["level"]
    delta = _u(rng, *g["delta"], n)
    tau_frac = _u(rng, *g["tau"], n)
    tau_idx = np.round(tau_frac * L).astype(int)
    tau_idx = np.clip(tau_idx, 1, L - 1)
    t = np.arange(L)[None, :]
    step = (t >= tau_idx[:, None]).astype(np.float64)
    sig = delta[:, None] * step
    return sig, {"level_delta": delta, "level_tau": tau_idx.astype(np.float64)}


def sample_spectral(n, L, cfg, rng):
    g = cfg["generators"]["spectral"]
    freq = _u(rng, *g["freq"], n)        # cycles over the window
    amp = _u(rng, *g["amp"], n)
    phase = _u(rng, *g["phase"], n)
    t = np.arange(L)[None, :]
    sig = amp[:, None] * np.sin(2 * np.pi * freq[:, None] * t / L + phase[:, None])
    return sig, {"spectral_freq": freq, "spectral_amp": amp, "spectral_phase": phase}


def sample_ar(n, L, cfg, rng):
    g = cfg["generators"]["ar"]
    phi = _u(rng, *g["phi"], n)
    sigma = cfg["data"]["sigma_obs"]
    x = np.zeros((n, L))
    eps = rng.normal(0.0, max(sigma, 1e-3), size=(n, L))
    for tt in range(1, L):
        x[:, tt] = phi * x[:, tt - 1] + eps[:, tt]
    return x, {"ar_phi": phi}


SAMPLERS = {
    "trend": sample_trend,
    "level": sample_level,
    "spectral": sample_spectral,
    "ar": sample_ar,
}


# ---------------------------------------------------------------------------
# dataset builders
# ---------------------------------------------------------------------------
def build_atomic(concept, n, cfg, rng):
    """Atomic dataset for a single concept. Returns dict(X, targets)."""
    L = cfg["data"]["L"]
    sig, params = SAMPLERS[concept](n, L, cfg, rng)
    sig = _maybe_norm(sig, cfg["data"]["per_generator_normalize"])
    noise = rng.normal(0.0, cfg["data"]["sigma_obs"], size=sig.shape)
    X = (sig + noise).astype(np.float32)
    return {"X": X, "targets": {k: v.astype(np.float64) for k, v in params.items()}}


def _draw_alpha(cfg, n, rng):
    a = cfg["data"]["composition"]["alpha"]
    if isinstance(a, (list, tuple)):
        return rng.uniform(a[0], a[1], size=n)          # sampled independently
    return np.full(n, float(a))                          # fixed


def build_composite(components, n, cfg, rng):
    """Functional additive composite of two concepts.

    x = s1 + alpha*s2 + obs_noise, with theta1, theta2, alpha drawn INDEPENDENTLY.
    Returns dict(X, targets) where targets holds BOTH components' params (+ alpha).
    """
    c1, c2 = components
    L = cfg["data"]["L"]
    norm_comp = cfg["data"]["normalize_components"]

    sig1, p1 = SAMPLERS[c1](n, L, cfg, rng)
    sig2, p2 = SAMPLERS[c2](n, L, cfg, rng)            # independent rng draws
    sig1 = _maybe_norm(sig1, cfg["data"]["per_generator_normalize"] or norm_comp)
    sig2 = _maybe_norm(sig2, cfg["data"]["per_generator_normalize"] or norm_comp)

    alpha = _draw_alpha(cfg, n, rng)
    comp_sigma = cfg["data"]["composition"]["comp_noise_sigma"]
    noise = rng.normal(0.0, comp_sigma, size=sig1.shape) if comp_sigma > 0 else 0.0
    X = (sig1 + alpha[:, None] * sig2 + noise).astype(np.float32)

    targets = {k: v.astype(np.float64) for k, v in {**p1, **p2}.items()}
    targets["alpha"] = alpha.astype(np.float64)
    return {"X": X, "targets": targets}


# ---------------------------------------------------------------------------
# acceptance test (spec Section 6.5) -- runs without any GPU/model
# ---------------------------------------------------------------------------
def acceptance_test(cfg, verbose=True):
    """Verify shapes, finiteness, and theta independence in composites."""
    rng = np.random.default_rng(cfg["seed"])
    ok = True
    msgs = []

    # atomic shapes + finiteness
    for concept in ["trend", "level", "spectral", "ar"]:
        d = build_atomic(concept, 256, cfg, np.random.default_rng(1))
        assert d["X"].shape == (256, cfg["data"]["L"]), concept
        assert np.isfinite(d["X"]).all(), f"NaN in {concept}"
        msgs.append(f"  atomic {concept:9s} X={d['X'].shape} targets={list(d['targets'])}")

    # composite independence: corr(theta1, theta2) ~ 0 and corr(theta_i, alpha) ~ 0
    for pair in cfg["pairs"]:
        comp = build_composite(pair["components"], 4000, cfg, np.random.default_rng(7))
        t1, t2 = pair["targets"]
        y1, y2, al = comp["targets"][t1], comp["targets"][t2], comp["targets"]["alpha"]
        c12 = float(np.corrcoef(y1, y2)[0, 1])
        ok_pair = abs(c12) < 0.06
        line = f"  composite {pair['name']:16s} corr({t1},{t2})={c12:+.3f}"
        if al.std() > 0:
            c1a = float(np.corrcoef(y1, al)[0, 1])
            line += f"  corr({t1},alpha)={c1a:+.3f}"
            ok_pair = ok_pair and abs(c1a) < 0.06
        msgs.append(line + ("  OK" if ok_pair else "  *** FAIL: thetas not independent ***"))
        ok = ok and ok_pair

    if verbose:
        print("[generators] acceptance test:")
        print("\n".join(msgs))
        print(f"[generators] {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import yaml, sys, pathlib
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).parent / "config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    acceptance_test(cfg)
