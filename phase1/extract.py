"""extract.py -- Chronos-T5 frozen forward + residual-stream extraction + pooling.

Highest-risk module. The interface below is verified against amazon-science/
chronos-forecasting@main and huggingface/transformers T5Stack source:

  * pipeline.tokenizer = MeanScaleUniformBins; context_input_transform(context)
    returns (token_ids, attention_mask, scale). It APPENDS one EOS at the END
    (use_eos_token + seq2seq) -> token_ids/attention_mask are (B, L+1), EOS is the
    last column, attention_mask is BOOL, scale = mean(|x|) over observed steps.
  * pipeline.model.model = HF T5ForConditionalGeneration; .encoder is the T5Stack;
    .encoder.block[i] are the encoder blocks.
  * encoder(..., output_hidden_states=True) -> hidden_states tuple of len num_layers+1 (=13).
      idx 0      : post-embedding input to block 0 (raw residual)
      idx 1..11  : output of block l-1 == input to block l (raw residual)
      idx 12     : final-RMSNorm'd output == last_hidden_state (the ONLY normed entry)
    The last *real* observation is position -2; position -1 is the EOS token.

A MockExtractor (no GPU/model) lets the full pipeline be verified locally.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import torch


# ---------------------------------------------------------------------------
# device / dtype
# ---------------------------------------------------------------------------
def resolve_device(spec: str) -> str:
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(name: str):
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


# ---------------------------------------------------------------------------
# real Chronos extractor
# ---------------------------------------------------------------------------
class ChronosExtractor:
    def __init__(self, cfg, log=print):
        from chronos import ChronosPipeline  # imported lazily so mock mode needs no chronos

        self.cfg = cfg
        self.device = resolve_device(cfg["model"]["device"])
        self.dtype = resolve_dtype(cfg["model"]["dtype"])
        self.log = log

        self.pipeline = ChronosPipeline.from_pretrained(
            cfg["model"]["name"],
            device_map=self.device,
            torch_dtype=self.dtype,
        )
        self.tokenizer = self.pipeline.tokenizer
        self.hf = self.pipeline.model.model           # HF T5ForConditionalGeneration
        self.hf.eval()
        for p in self.hf.parameters():
            p.requires_grad_(False)

        self.num_layers = int(self.hf.config.num_layers)
        self.d_model = int(self.hf.config.d_model)
        # hidden_states has num_layers+1 entries; we expose all of them as "layers".
        self.layers = list(range(self.num_layers + 1))
        self.log(f"[extract] device={self.device} dtype={cfg['model']['dtype']} "
                 f"num_layers={self.num_layers} d_model={self.d_model} "
                 f"n_hidden_states={self.num_layers + 1}")

    @torch.no_grad()
    def _hidden_states(self, token_ids, attention_mask):
        out = self.hf.encoder(
            input_ids=token_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        return out.hidden_states                       # tuple len num_layers+1, each (B, T+1, d)

    @torch.no_grad()
    def extract(self, X: np.ndarray, dataset=None):
        """X: (n, L) float32. Returns {layer_index: (n, d_model) float32 ndarray}."""
        cap = self.cfg["model"]["context_length_cap"]
        if X.shape[1] > cap:
            self.log(f"[extract] WARNING series len {X.shape[1]} > cap {cap}; tokenizer keeps last {cap}")
        bs = self.cfg["model"]["batch_size"]
        method = self.cfg["pooling"]["method"]
        pooled = {l: [] for l in self.layers}

        for i in range(0, X.shape[0], bs):
            ctx = torch.tensor(X[i:i + bs], dtype=torch.float32)
            token_ids, attn, _scale = self.tokenizer.context_input_transform(ctx)
            token_ids = token_ids.to(self.device)
            attn = attn.to(self.device)                # bool mask, (B, T+1)
            hs = self._hidden_states(token_ids, attn)
            for l in self.layers:
                z = pool(hs[l], attn, method)          # (B, d)
                pooled[l].append(z.float().cpu().numpy())
        return {l: np.concatenate(pooled[l], axis=0).astype(np.float32) for l in self.layers}


# ---------------------------------------------------------------------------
# pooling (operates on a single layer's hidden states)
# ---------------------------------------------------------------------------
def pool(hidden, attention_mask, method):
    """hidden: (B, T+1, d) tensor; attention_mask: (B, T+1) bool incl. EOS=True at the end.

    masked_mean_excl_eos (default): mean over real context positions, excluding the
    appended EOS (always the last column due to right-appended EOS / left padding)
    and any pad (mask False).
    """
    mask = attention_mask.clone().bool()
    if method == "masked_mean_excl_eos":
        mask[:, -1] = False                            # drop EOS (last column)
        return _masked_mean(hidden, mask)
    if method == "masked_mean_incl_eos":
        return _masked_mean(hidden, mask)
    if method == "last_token":
        return hidden[:, -1, :]                         # the EOS position
    if method == "max":
        m = mask.clone(); m[:, -1] = False
        neg = torch.finfo(hidden.dtype).min
        masked = hidden.masked_fill(~m.unsqueeze(-1), neg)
        return masked.max(dim=1).values
    raise ValueError(f"unknown pooling method: {method}")


def _masked_mean(hidden, mask):
    m = mask.unsqueeze(-1).to(hidden.dtype)            # (B, T+1, 1)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)


# ---------------------------------------------------------------------------
# mock extractor -- synthetic activations for GPU-free local verification ONLY
# ---------------------------------------------------------------------------
class MockExtractor:
    """Activations that linearly encode the true thetas, with a per-target nonlinear
    entanglement so both gate verdicts can be exercised. NOT for science -- only for
    validating the orchestration / gate / figure / JSON plumbing without a GPU.
    """
    # "home" layer where each target's signal peaks (mimics early/mid localization)
    HOME = {"trend_slope": 2, "level_delta": 3, "spectral_freq": 6, "ar_phi": 2}
    # entanglement strength applied ONLY in composites: high -> in-dist gap (green),
    # ~0 -> composite stays linear -> in-dist recovers (stop).
    ENTANGLE = {"spectral_freq": 0.9, "trend_slope": 0.0, "level_delta": 0.0}

    def __init__(self, cfg, log=print):
        self.cfg = cfg
        self.d_model = 768
        self.num_layers = 12
        self.layers = list(range(self.num_layers + 1))
        self.log = log
        rng = np.random.default_rng(12345)
        # fixed random encoding directions per target + an interaction direction
        self._w = {t: _unit(rng, self.d_model) for t in self.HOME}
        self._w_int = _unit(rng, self.d_model)
        self.log("[extract] MOCK extractor active (no model). Set mock.enabled=false for Colab.")

    def _bump(self, layer, target):
        c = self.HOME[target]
        return float(np.exp(-((layer - c) ** 2) / (2 * 2.0 ** 2)))   # gaussian over layers

    def extract(self, X, dataset):
        n = X.shape[0]
        rng = np.random.default_rng(abs(hash(dataset.get("_key", "?"))) % (2 ** 32))
        tgts = dataset["targets"]
        is_comp = "alpha" in tgts
        out = {}
        for l in self.layers:
            Z = 0.20 * rng.normal(size=(n, self.d_model))
            for t, y in tgts.items():
                if t not in self._w:
                    continue
                yc = (y - np.mean(y)) / (np.std(y) + 1e-9)
                s = self._bump(l, t)
                if is_comp and self.ENTANGLE.get(t, 0.0) > 0:
                    # entangle: shrink linear term, add y*other interaction the probe can't invert
                    other = next((tgts[o] for o in tgts if o in self._w and o != t), np.ones(n))
                    oc = (other - np.mean(other)) / (np.std(other) + 1e-9)
                    e = self.ENTANGLE[t]
                    Z += s * (1 - e) * yc[:, None] * self._w[t]
                    Z += s * e * (yc * oc)[:, None] * self._w_int
                else:
                    Z += s * yc[:, None] * self._w[t]
            out[l] = Z.astype(np.float32)
        return out


def _unit(rng, d):
    w = rng.normal(size=d)
    return w / np.linalg.norm(w)


def build_extractor(cfg, log=print):
    if cfg.get("mock", {}).get("enabled", False):
        return MockExtractor(cfg, log=log)
    return ChronosExtractor(cfg, log=log)


# ---------------------------------------------------------------------------
# config hash (for cache invalidation)
# ---------------------------------------------------------------------------
def config_hash(cfg) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


# ---------------------------------------------------------------------------
# self-test (spec Section 5.5) -- REAL model; run as the first Colab cell
# ---------------------------------------------------------------------------
def selftest(cfg, log=print):
    """Forward 4 hand-built series; check tuple length, pooled shape, determinism,
    and that distinct structures give distinct pooled vectors."""
    ext = ChronosExtractor(cfg, log=log)
    L = cfg["data"]["L"]
    t = np.arange(L)
    series = np.stack([
        2.0 * t / (L - 1),                              # ramp
        (t >= L // 2).astype(float),                    # step
        np.sin(2 * np.pi * 5 * t / L),                  # sine
        np.zeros(L),                                    # flat
    ]).astype(np.float32)

    a = ext.extract(series)
    b = ext.extract(series)
    assert len(a) == ext.num_layers + 1, f"expected {ext.num_layers+1} layers, got {len(a)}"
    mid = ext.num_layers // 2
    assert a[mid].shape == (4, ext.d_model), a[mid].shape
    assert np.isfinite(a[mid]).all(), "NaN in pooled activations"
    det = max(np.abs(a[l] - b[l]).max() for l in a)
    assert det < 1e-4, f"non-deterministic: max abs diff {det}"

    # ramp vs sine should be clearly distinct
    z = a[mid]
    cos = float(z[0] @ z[2] / (np.linalg.norm(z[0]) * np.linalg.norm(z[2]) + 1e-9))
    log(f"[selftest] layers={len(a)} pooled={a[mid].shape} determinism_maxdiff={det:.2e} "
        f"cos(ramp,sine)@L{mid}={cos:.3f}")
    assert cos < 0.999, "pooled vectors not responding to structure"
    log("[selftest] PASS")
    return True


if __name__ == "__main__":
    import yaml, sys
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).parent / "config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    selftest(cfg)
