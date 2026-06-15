"""probe.py -- ridge linear probes and the three Phase 1 protocols.

Continuous targets only (slope, delta, frequency, phi). Ridge regression with a
small alpha grid (RidgeCV). Features z-scored on TRAIN statistics only (no leakage);
target kept on raw scale and R2 reported (scale-invariant).

The three protocols (spec Section 7.2), for a target concept c present in pair P:
  1. atomic baseline : train atomic-c,   test atomic-c   -> mse_atomic,  r2_atomic
  2. transfer        : train atomic-c,   test composite-P-> mse_transfer,r2_transfer  (Pandey setup)
  3. in-distribution : train composite-P,test composite-P-> mse_indist,  r2_indist

Note on the transfer protocol: the probe is the SAME estimator as the atomic baseline
(same train data, refit deterministically), only the *evaluation* set differs.
"""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score


def make_probe(cfg):
    lo, hi, k = cfg["probe"]["alphas_logspace"]
    alphas = np.logspace(lo, hi, int(k))
    steps = []
    if cfg["probe"]["standardize_features"]:
        steps.append(StandardScaler())
    steps.append(RidgeCV(alphas=alphas))
    return make_pipeline(*steps)


def _metrics(y_true, y_pred):
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "var": float(np.var(y_true)),
    }


def fit_eval(Z_tr, y_tr, Z_te, y_te, cfg):
    """Fit a probe on (Z_tr, y_tr); evaluate on (Z_te, y_te)."""
    p = make_probe(cfg)
    p.fit(Z_tr, y_tr)
    m = _metrics(y_te, p.predict(Z_te))
    m["alpha"] = float(p[-1].alpha_)
    return p, m


def run_protocols(act_atomic_tr, y_atomic_tr, act_atomic_te, y_atomic_te,
                  act_comp_tr, y_comp_tr, act_comp_te, y_comp_te, cfg):
    """Run the three protocols at a single layer for one target. Returns a flat dict."""
    # 1. atomic baseline
    probe_atomic, base = fit_eval(act_atomic_tr, y_atomic_tr, act_atomic_te, y_atomic_te, cfg)
    # 2. transfer: reuse the atomic-trained probe, evaluate on composite test
    transfer = _metrics(y_comp_te, probe_atomic.predict(act_comp_te))
    # 3. in-distribution: fresh probe trained on composite
    _, indist = fit_eval(act_comp_tr, y_comp_tr, act_comp_te, y_comp_te, cfg)

    eps = 1e-12
    return {
        "mse_atomic": base["mse"], "r2_atomic": base["r2"],
        "mse_transfer": transfer["mse"], "r2_transfer": transfer["r2"],
        "mse_indist": indist["mse"], "r2_indist": indist["r2"],
        "ratio_transfer": transfer["mse"] / (base["mse"] + eps),
        "ratio_indist": indist["mse"] / (base["mse"] + eps),
        "alpha_atomic": base["alpha"], "alpha_indist": indist["alpha"],
        "var_atomic_test": base["var"], "var_comp_test": transfer["var"],
    }


def layer_sweep_atomic_r2(act_atomic_tr_by_layer, y_atomic_tr,
                          act_atomic_te_by_layer, y_atomic_te, cfg):
    """Atomic-baseline R2 at every layer (for picking the best layer per concept)."""
    out = {}
    for layer in sorted(act_atomic_tr_by_layer):
        _, m = fit_eval(act_atomic_tr_by_layer[layer], y_atomic_tr,
                        act_atomic_te_by_layer[layer], y_atomic_te, cfg)
        out[layer] = {"r2": m["r2"], "mse": m["mse"]}
    return out


# ---------------------------------------------------------------------------
# gate (spec Section 1) -- per (pair, target) at the target's best layer
# ---------------------------------------------------------------------------
def gate_verdict(r2_atomic, r2_indist, cfg):
    """Decide STOP / GREEN / PARTIAL from R2 alone (scale-free, robust).

    dR2 = R2_atomic - R2_indist is the accessibility gap. The MSE ratio is deliberately NOT used
    here: it explodes when the atomic baseline saturates (R2->1, MSE->0), which would mislabel a
    clean STOP. Ratios are still computed and reported as diagnostics. A weak atomic baseline
    (R2_atomic < floor) cannot adjudicate either direction -> PARTIAL (low confidence).
    """
    g = cfg["gate"]
    floor = g.get("r2_atomic_floor", 0.5)
    d = r2_atomic - r2_indist
    if r2_atomic < floor:
        return "partial", (f"atomic baseline too weak to adjudicate (R2_atomic={r2_atomic:.3f} < "
                           f"floor {floor}); target may be unrecoverable (e.g. scale-erased). "
                           f"Pick a better target / power up before trusting any verdict.")
    if d <= g["r2_close"]:
        return "stop", (f"in-dist recovers theta (dR2={d:+.3f} <= {g['r2_close']}; "
                        f"R2 atomic/indist={r2_atomic:.3f}/{r2_indist:.3f}). "
                        f"Transfer gap was distribution shift; no accessibility gap.")
    if d >= g["r2_gap_green"]:
        return "green", (f"accessibility gap survives in-dist training (dR2={d:+.3f} >= "
                         f"{g['r2_gap_green']}; R2 indist={r2_indist:.3f} << atomic={r2_atomic:.3f}). "
                         f"Proceed to Phase 2.")
    return "partial", (f"in-between (dR2={d:+.3f}; R2 atomic/indist={r2_atomic:.3f}/{r2_indist:.3f}). "
                       f"Power up (more samples / wider theta grid / more layers) and re-run.")


# ---------------------------------------------------------------------------
# acceptance test (spec Section 7.4) -- synthetic features, no GPU/model
# ---------------------------------------------------------------------------
def acceptance_test(cfg, verbose=True):
    """A feature trivially linear in a known target must be recovered with high R2,
    and a deliberately-entangled composite must drop the in-distribution R2."""
    rng = np.random.default_rng(0)
    n, d = 3000, 64
    w = rng.normal(size=d); w /= np.linalg.norm(w)

    # linearly-encoded target -> near-perfect recovery (sanity that probing works)
    y_tr, y_te = rng.uniform(-3, 3, n), rng.uniform(-3, 3, 1000)
    Z_tr = y_tr[:, None] * w + 0.05 * rng.normal(size=(n, d))
    Z_te = y_te[:, None] * w + 0.05 * rng.normal(size=(1000, d))
    _, m = fit_eval(Z_tr, y_tr, Z_te, y_te, cfg)
    sane = m["r2"] > 0.98

    # entangled composite: y1 direction modulated by y2 -> linear probe cannot read y1
    y2_tr, y2_te = rng.uniform(-3, 3, n), rng.uniform(-3, 3, 1000)
    Zc_tr = (y_tr * y2_tr)[:, None] * w + 0.3 * rng.normal(size=(n, d))
    Zc_te = (y_te * y2_te)[:, None] * w + 0.3 * rng.normal(size=(1000, d))
    _, mc = fit_eval(Zc_tr, y_tr, Zc_te, y_te, cfg)
    entangled = mc["r2"] < 0.5

    ok = sane and entangled
    if verbose:
        print("[probe] acceptance test:")
        print(f"  linear-encoded target  R2={m['r2']:.3f}  (expect >0.98)  {'OK' if sane else 'FAIL'}")
        print(f"  entangled composite R2 R2={mc['r2']:.3f}  (expect <0.50)  {'OK' if entangled else 'FAIL'}")
        print(f"[probe] {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import yaml, sys, pathlib
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).parent / "config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    acceptance_test(cfg)
