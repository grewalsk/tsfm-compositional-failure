"""run_phase1.py -- orchestrate the one Phase 1 experiment and ship one figure + one JSON.

Pipeline:
  config -> build datasets (cache) -> load Chronos frozen (or mock) -> extract & pool
  activations for every (dataset, layer) (cache) -> layer sweep to pick per-concept best
  layer -> run the three probe protocols -> ratios + gate verdict -> results_phase1.json
  -> fig_phase1.png/pdf.

Usage:
  python run_phase1.py --config config.yaml
  python run_phase1.py --config config.yaml --quick     # fast smoke (small n, 1 seed)
  python run_phase1.py --config config.yaml --mock      # GPU-free synthetic extractor
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time

import numpy as np
import yaml

import generators as gen
import probe as P
import extract as E

# target -> atomic concept that carries it (probe trains on this atomic dataset)
TARGET_CONCEPT = {v: k for k, v in gen.PRIMARY_TARGET.items()}


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _sint(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:4], "big")


def rng_for(master, seed_idx, name, split):
    return np.random.default_rng([int(master), int(seed_idx), _sint(name), _sint(split)])


def de_hash(cfg) -> str:
    """Hash of the config slices that affect datasets (cache key).

    Pooling is intentionally EXCLUDED: it does not change the generated series or the raw forward
    pass. The activation cache filename includes the pooling method separately, so pooled vectors
    stay distinct per method while datasets are not needlessly regenerated when pooling changes.
    """
    sub = {k: cfg[k] for k in ["seed", "model", "data", "generators", "pairs"]}
    return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:10]


def full_hash(cfg) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")
    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        self.f.write(msg + "\n"); self.f.flush()


# ---------------------------------------------------------------------------
# datasets + activations (with caching)
# ---------------------------------------------------------------------------
def get_dataset(cfg, kind, name, split, seed_idx, ddir, log):
    """kind in {'atomic','composite'}; name = concept or pair name; split in {'train','test'}."""
    n = cfg["data"][f"n_{'atomic' if kind == 'atomic' else 'comp'}_{split}"]
    key = f"{name}_{split}_s{seed_idx}"
    fp = ddir / f"{key}_{de_hash(cfg)}.npz"
    if cfg["artifacts"]["cache_datasets"] and fp.exists():
        z = np.load(fp, allow_pickle=True)
        ds = {"X": z["X"], "targets": {k: z[f"t_{k}"] for k in z["target_keys"]}}
    else:
        rng = rng_for(cfg["seed"], seed_idx, name, split)
        if kind == "atomic":
            ds = gen.build_atomic(name, n, cfg, rng)
        else:
            comps = next(p["components"] for p in cfg["pairs"] if p["name"] == name)
            ds = gen.build_composite(comps, n, cfg, rng)
        if cfg["artifacts"]["cache_datasets"]:
            np.savez(fp, X=ds["X"], target_keys=list(ds["targets"]),
                     **{f"t_{k}": v for k, v in ds["targets"].items()})
    ds["_key"] = key
    return ds


def get_activations(cfg, extractor, kind, name, split, seed_idx, ddir, adir, log):
    key = f"{name}_{split}_s{seed_idx}"
    # extractor tag MUST be in the activation key: mock and real share de_hash (datasets are
    # identical regardless of extractor) but produce completely different activations.
    tag = "mock" if cfg.get("mock", {}).get("enabled", False) else "real"
    fp = adir / f"{key}_{tag}_{cfg['pooling']['method']}_{de_hash(cfg)}.npz"
    ds = get_dataset(cfg, kind, name, split, seed_idx, ddir, log)
    if cfg["artifacts"]["cache_activations"] and fp.exists():
        z = np.load(fp)
        acts = {int(k[1:]): z[k] for k in z.files}
    else:
        t0 = time.time()
        acts = extractor.extract(ds["X"], ds)
        log(f"[extract] {key:28s} n={ds['X'].shape[0]:5d} layers={len(acts)} "
            f"({time.time()-t0:.1f}s)")
        if cfg["artifacts"]["cache_activations"]:
            np.savez(fp, **{f"L{l}": a for l, a in acts.items()})
    return acts, ds["targets"]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(pathlib.Path(__file__).parent / "config.yaml"))
    ap.add_argument("--quick", action="store_true", help="fast smoke: small n, 1 seed")
    ap.add_argument("--mock", action="store_true", help="GPU-free synthetic extractor")
    ap.add_argument("--device", default=None, help="override model.device (cuda|mps|cpu|auto)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.mock:
        cfg.setdefault("mock", {})["enabled"] = True
    if args.device:
        cfg["model"]["device"] = args.device
    if args.quick:
        cfg["data"].update(n_atomic_train=800, n_atomic_test=300,
                           n_comp_train=800, n_comp_test=300, n_seeds=1)

    art = pathlib.Path(__file__).parent / cfg["artifacts"]["dir"]
    ddir, adir = art / "data", art / "activations"
    for d in (art, ddir, adir):
        d.mkdir(parents=True, exist_ok=True)
    log = Logger(art / "run.log")
    log(f"\n===== Phase 1 run {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    log(f"[cfg] de_hash={de_hash(cfg)} full_hash={full_hash(cfg)} "
        f"mock={cfg.get('mock', {}).get('enabled', False)} quick={args.quick}")

    extractor = E.build_extractor(cfg, log=log)
    num_layers = extractor.num_layers
    d_model = extractor.d_model
    layers = extractor.layers

    # atomic concepts actually needed by the pairs (+ their carried targets)
    needed_targets = sorted({t for p in cfg["pairs"] for t in p["targets"]})
    needed_concepts = sorted({TARGET_CONCEPT[t] for t in needed_targets})
    n_seeds = cfg["data"]["n_seeds"]

    # ---- layer sweep per atomic concept (atomic-baseline R2 at every layer) ----
    log(f"[sweep] concepts={needed_concepts} over {len(layers)} layers x {n_seeds} seeds")
    sweep = {c: {l: [] for l in layers} for c in needed_concepts}     # concept->layer->[r2 per seed]
    atomic_cache = {}                                                 # (concept,split,seed)->(acts,tgts)
    for s in range(n_seeds):
        for c in needed_concepts:
            tr_a, tr_t = get_activations(cfg, extractor, "atomic", c, "train", s, ddir, adir, log)
            te_a, te_t = get_activations(cfg, extractor, "atomic", c, "test", s, ddir, adir, log)
            atomic_cache[(c, "train", s)] = (tr_a, tr_t)
            atomic_cache[(c, "test", s)] = (te_a, te_t)
            tgt = gen.PRIMARY_TARGET[c]
            res = P.layer_sweep_atomic_r2(tr_a, tr_t[tgt], te_a, te_t[tgt], cfg)
            for l in layers:
                sweep[c][l].append(res[l]["r2"])

    per_layer_atomic_r2 = {c: [float(np.mean(sweep[c][l])) for l in layers] for c in needed_concepts}
    best_layer = {c: int(layers[int(np.argmax(per_layer_atomic_r2[c]))]) for c in needed_concepts}
    for c in needed_concepts:
        log(f"[sweep] {c:9s} best_layer={best_layer[c]:2d} "
            f"r2={per_layer_atomic_r2[c][best_layer[c]]:.3f}  curve={[round(x,2) for x in per_layer_atomic_r2[c]]}")

    # ---- three protocols per (pair, target) at that target's best layer ----
    results = []
    for pair in cfg["pairs"]:
        for tgt in pair["targets"]:
            concept = TARGET_CONCEPT[tgt]
            l = best_layer[concept]
            per_seed = []
            for s in range(n_seeds):
                a_tr, t_tr = atomic_cache[(concept, "train", s)]
                a_te, t_te = atomic_cache[(concept, "test", s)]
                c_tr_a, c_tr_t = get_activations(cfg, extractor, "composite", pair["name"], "train", s, ddir, adir, log)
                c_te_a, c_te_t = get_activations(cfg, extractor, "composite", pair["name"], "test", s, ddir, adir, log)
                r = P.run_protocols(
                    a_tr[l], t_tr[tgt], a_te[l], t_te[tgt],
                    c_tr_a[l], c_tr_t[tgt], c_te_a[l], c_te_t[tgt], cfg)
                per_seed.append(r)

            agg = _aggregate(per_seed)
            # gate on aggregated means, but also per-seed: a verdict that FLIPS across seeds is
            # reported PARTIAL (unstable), per the spec -- the mean can hide genuine disagreement.
            per_seed_verdicts = [P.gate_verdict(r["r2_atomic"], r["r2_indist"], cfg)[0] for r in per_seed]
            verdict, reason = P.gate_verdict(agg["r2_atomic"]["mean"], agg["r2_indist"]["mean"], cfg)
            if len(set(per_seed_verdicts)) > 1:
                reason = (f"verdict FLIPS across seeds {per_seed_verdicts} -> reported PARTIAL "
                          f"(unstable; mean-based verdict would be '{verdict}'). {reason}")
                verdict = "partial"
            lo, hi = cfg["gate"]["ratio_transfer_expected"]
            transfer_in_range = lo <= agg["ratio_transfer"]["mean"] <= hi
            row = {
                "pair": pair["name"], "target": tgt, "concept": concept, "layer": l,
                "n_seeds": n_seeds,
                **{k: agg[k]["mean"] for k in agg},
                "spread": {k: agg[k]["std"] for k in agg},
                "verdict": verdict, "reason": reason,
                "per_seed_verdicts": per_seed_verdicts,
                "delta_r2": agg["r2_atomic"]["mean"] - agg["r2_indist"]["mean"],
                "ratio_transfer_in_expected_range": bool(transfer_in_range),
            }
            results.append(row)
            log(f"[gate] {pair['name']:16s} {tgt:13s} L{l:<2d} "
                f"R2 atomic/transfer/indist = {row['r2_atomic']:.3f}/{row['r2_transfer']:.3f}/{row['r2_indist']:.3f}  "
                f"ratio_t/i = {row['ratio_transfer']:.2f}/{row['ratio_indist']:.2f}  -> {verdict.upper()}")

    # ---- pair-level verdict: strongest signal across the pair's targets (green > partial > stop).
    #      A real accessibility gap in EITHER target is grounds to proceed to Phase 2; per-target
    #      verdicts are preserved in JSON so nothing is hidden by this roll-up. ----
    gate = {}
    order = {"stop": 0, "partial": 1, "green": 2}
    for pair in cfg["pairs"]:
        rows = [r for r in results if r["pair"] == pair["name"]]
        v = max(rows, key=lambda r: order[r["verdict"]])
        gate[pair["name"]] = {
            "verdict": v["verdict"],
            "reason": f"driven by target '{v['target']}': {v['reason']}",
            "per_target": {r["target"]: r["verdict"] for r in rows},
        }

    out = {
        "model": cfg["model"]["name"],
        "config_hash": full_hash(cfg), "de_hash": de_hash(cfg),
        "mock": cfg.get("mock", {}).get("enabled", False),
        "d_model": d_model, "num_layers": num_layers,
        "hidden_state_indexing": "hidden_states[l]=output of block l-1 (idx0=post-embedding); "
                                 "final idx=post-final-RMSNorm==last_hidden_state",
        "pooling": cfg["pooling"]["method"],
        "n_seeds": n_seeds,
        "per_layer_atomic_r2": per_layer_atomic_r2,
        "best_layer": best_layer,
        "results": results,
        "gate": gate,
        "notes": [
            "ratio_transfer is a DIAGNOSTIC, not a hard precondition: Pandey 2511.15324 does not "
            "report a 2-5x probe-transfer number (it reports near-linear composition, cosine~1.0, "
            "with spectral+level-shift as the lone non-linear anomaly). See README.",
            "Default config uses NO per-series normalization to keep magnitude targets recoverable; "
            "this deliberately deviates from Pandey App D (which z-scores trend/spectral/AR).",
            "trend_slope with intercept fixed at 0 is largely scale-erased by Chronos mean-scaling "
            "at the atomic level; level_delta is the more reliable target.",
        ],
    }
    res_path = art / cfg["artifacts"]["results_name"]
    with open(res_path, "w") as f:
        json.dump(out, f, indent=2)
    log(f"[done] wrote {res_path}")

    make_figure(out, cfg, art, log)
    log("[done] Phase 1 complete.")
    return out


def _aggregate(per_seed):
    keys = [k for k in per_seed[0] if isinstance(per_seed[0][k], (int, float))]
    return {k: {"mean": float(np.mean([r[k] for r in per_seed])),
                "std": float(np.std([r[k] for r in per_seed]))} for k in keys}


# ---------------------------------------------------------------------------
# the one figure (spec Section 8): atomic vs transfer vs in-dist R2 per (pair, target)
# ---------------------------------------------------------------------------
def make_figure(out, cfg, art, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [p["name"] for p in cfg["pairs"]]
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs), 5.2), squeeze=False)
    axes = axes[0]
    bar_labels = ["atomic\n(train atom→test atom)", "transfer\n(train atom→test comp)",
                  "in-dist\n(train comp→test comp)"]
    colors = ["#2b6cb0", "#dd6b20", "#718096"]

    for ax, pname in zip(axes, pairs):
        rows = [r for r in out["results"] if r["pair"] == pname]
        targets = [r["target"] for r in rows]
        x = np.arange(len(targets)); w = 0.26
        for j, (key, lab, col) in enumerate(zip(["r2_atomic", "r2_transfer", "r2_indist"], bar_labels, colors)):
            vals = [r[key] for r in rows]
            errs = [r["spread"][key] for r in rows]
            ax.bar(x + (j - 1) * w, vals, w, yerr=errs, capsize=3, label=lab, color=col)
        for i, r in enumerate(rows):
            top = max(r["r2_atomic"], r["r2_transfer"], r["r2_indist"])
            dr2 = r["r2_atomic"] - r["r2_indist"]
            ax.annotate(f"$\\Delta R^2$={dr2:+.2f}\n[{r['verdict'].upper()}]  L{r['layer']}\n"
                        f"($r_t${r['ratio_transfer']:.0f} $r_i${r['ratio_indist']:.1f})",
                        (x[i], max(top, 0) + 0.04), ha="center", va="bottom", fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels(targets)
        min_val = min(min(r[k] for r in rows) for k in ("r2_atomic", "r2_transfer", "r2_indist"))
        ax.set_ylim(min(0, min_val) - 0.1, 1.22)
        ax.set_ylabel("probe $R^2$"); ax.set_title(pname, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle("Phase 1: transfer gap vs in-distribution gap  "
                 "(in-dist climbs to atomic = STOP / distribution shift;  stays down = GREEN / accessibility gap)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    base = art / cfg["artifacts"]["fig_name"]
    fig.savefig(f"{base}.png", dpi=150)
    fig.savefig(f"{base}.pdf")
    plt.close(fig)
    log(f"[done] wrote {base}.png / .pdf")


if __name__ == "__main__":
    main()
