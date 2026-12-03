"""Static-shape JAX + Optax TPU (Colab v5e-1 / Kaggle v5e-8 & v3-8) trainer for Small-TwoTower Phase 3.

1:1 mathematical and `.safetensors` key-contract parity across TPU JAX and Apple Silicon MLX:

  - Pure JAX + Optax + `safetensors.flax` (ZERO PyTorch / `torch_xla` dependency -> zero TPU lock conflicts).
  - Auto-scales seamlessly from `1` chip (Colab `v5e-1`) to `8` chips (Kaggle `v5e-8` / `v3-8`) via `jax.pmap`.
  - 100% static shapes inside XLA (ONLY 3 total compilations for an entire 500M-token run: `B=4`, `B=8`, `B=16`!):
      * Block-factored Tower B attention (separate `[L]` prefix + `[slot_len]` local self-attention with
        broadcasted D4 bias, zero `d4_zero`/`jnp.repeat`, zero-copy CM KV sharing across views: `>2.2x` fewer
        attention FLOPs and `~4x` less HBM traffic!).
      * Native BF16 MXU matmuls in Tower A causal `DilutionAttention` (`preferred_element_type=jnp.float32`,
        preserving exact FP32 scores, softmax, `c_excl` cumsum, and `c_blk`).
      * `80%` frozen Tower-A Top-5 plausible CDLM runs fused on-device with static `K_CORR_MAX` padding.
      * Clamped `lm_head` + FP32 cross-entropy gathers only static-padded supervised positions (`~25%` less
        LM-head compute with `>= +12 sigma` zero-overflow safety) and scans bounded `<= 1024`-token chunks
        (`~205 MB` peak logit HBM).
      * Activation checkpointing (`jax.checkpoint`) per Tower B block (`< 9.5 GB` HBM/chip at `micro_u=4` on 16 GB TPU).
  - Controlled 4-arm Phase 3 ablation presets:
      * `arm1_rope`:     softmax-rope, unshifted, d0, slot=none, 7,629 steps (500M den-tok)
      * `arm2_nope`:     softmax-nope, unshifted, d0, slot=dct_resid, 7,629 steps (500M den-tok)
      * `arm3_dilution`: dilution-nope, option2c, d4 (tau_init=0.05), slot=dct_resid, 7,629 steps (500M den-tok)
      * `case_b`:        dilution-nope A -> softmax-rope B, unshifted, b2_r64_d4 (r=256), slot=dct_resid,
                         warm-started from `probe_b2_r256_d4_frozen_b_ema.safetensors` (or auto-trained 381 steps),
                         7,248 steps (475M + 25M warm-start = exact 500M iso-token!)
  - Cross-topology Hugging Face auto-resume (start on Colab `v5e-1`, finish on Kaggle `v5e-8` seamlessly!)
  - Exports exact `SmallTwoTowerMLX` `.safetensors` (`BF16` trunk + `FP32` sensitive scalars, zero key remapping).
"""

from __future__ import annotations

import concurrent.futures
import copy
import gc
import json
import math
import os
import pathlib
import shutil
import time
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optax

# =============================================================================
# 1. Locked Phase 3 Arm Specifications & Config Dataclasses
# =============================================================================

FINEWEB_EDU_GPT2_REPO = "karpathy/fineweb-edu-100B-gpt2-token-shards"
FINEWEB_VAL_SHARD = "edu_fineweb_val_000000.bin"
LLMC_MAGIC = 20240520
LLMC_HEADER_INTS = 256
GPT2_EOT_ID = 50256
GPT2_V_REAL = 50257

GATE0_AR_NLL_REFS: dict[str, float] = {
    "Royer-Research-Labs/softmax-209m-1k-rope-s1337": 2.98809,
    "Royer-Research-Labs/dilution-209m-1k-nope-s1337": 3.03132,
}

ARM_PRESETS: dict[str, dict[str, Any]] = {
    "arm1_rope": {
        "repo_a": "Royer-Research-Labs/softmax-209m-1k-rope-s1337",
        "repo_b": "Royer-Research-Labs/softmax-209m-1k-rope-s1337",
        "logit_mode": "unshifted",
        "dilution_mode": "d0",
        "slot_mode": "none",
        "bridge_mode": "none",
        "bridge_rank": 64,
        "d4_tau_init": 0.05,
        "cdlm_plausible_frac": 0.80,
        "default_steps": 7629,  # 500M den-tok
    },
    "arm2_nope": {
        "repo_a": "Royer-Research-Labs/softmax-209m-1k-nope-s1337",
        "repo_b": "Royer-Research-Labs/softmax-209m-1k-nope-s1337",
        "logit_mode": "unshifted",
        "dilution_mode": "d0",
        "slot_mode": "dct_resid",
        "bridge_mode": "none",
        "bridge_rank": 64,
        "d4_tau_init": 0.05,
        "cdlm_plausible_frac": 0.80,
        "default_steps": 7629,  # 500M den-tok
    },
    "arm3_dilution": {
        "repo_a": "Royer-Research-Labs/dilution-209m-1k-nope-s1337",
        "repo_b": "Royer-Research-Labs/dilution-209m-1k-nope-s1337",
        "logit_mode": "option2c",
        "dilution_mode": "d4",
        "slot_mode": "dct_resid",
        "bridge_mode": "none",
        "bridge_rank": 64,
        "d4_tau_init": 0.05,
        "cdlm_plausible_frac": 0.80,
        "default_steps": 7629,  # 500M den-tok
    },
    "case_b": {
        "repo_a": "Royer-Research-Labs/dilution-209m-1k-nope-s1337",
        "repo_b": "Royer-Research-Labs/softmax-209m-1k-rope-s1337",
        "logit_mode": "unshifted",
        "dilution_mode": "d0",
        "slot_mode": "dct_resid",
        "bridge_mode": "b2_r64_d4",
        "bridge_rank": 256,
        "d4_tau_init": 0.05,
        "cdlm_plausible_frac": 0.80,
        "default_steps": 7248,  # 475M + 25M warm-start = exact 500M iso-token!
    },
}


@dataclass(frozen=True)
class SmallTransformerConfig:
    vocab_size: int = 50304
    n_layers: int = 24
    d_model: int = 768
    n_heads: int = 12
    context_length: int = 1024
    dropout: float = 0.0
    bias: bool = False
    attention: str = "softmax"
    layer_attention: tuple[str, ...] | None = None
    mlp: str = "swiglu"
    ffn_hidden: int | None = None
    positional: str = "none"
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    norm_type: str = "layernorm"
    rope_traditional: bool = True
    tie_word_embeddings: bool = True
    bid: str = "softmax"
    share_cumsum: bool | str = True
    v_real: int = 50257
    eot_id: int = 50256
    mask_id: int = 50257

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        return self.d_model // self.n_heads

    @property
    def resolved_ffn_hidden(self) -> int:
        if self.ffn_hidden is not None:
            return int(self.ffn_hidden)
        return (8 * self.d_model) // 3 if self.mlp == "swiglu" else 4 * self.d_model

    def layer_kinds(self) -> tuple[str, ...]:
        if self.layer_attention is not None:
            return tuple(self.layer_attention)
        return tuple(self.attention for _ in range(self.n_layers))

    def layer_uses_rope(self, layer_idx: int) -> bool:
        if self.positional == "rope":
            return True
        if self.positional == "rope_alt":
            return layer_idx % 2 == 0
        return False

    @classmethod
    def from_royer_config(cls, raw: Mapping[str, Any]) -> "SmallTransformerConfig":
        mc = raw.get("model_config", raw)
        la = mc.get("layer_attention")
        return cls(
            vocab_size=int(mc["vocab_size"]),
            n_layers=int(mc["n_layers"]),
            d_model=int(mc["d_model"]),
            n_heads=int(mc["n_heads"]),
            context_length=int(mc["context_length"]),
            dropout=float(mc.get("dropout", 0.0)),
            bias=bool(mc.get("bias", False)),
            attention=str(mc.get("attention", "softmax")),
            layer_attention=tuple(la) if la is not None else None,
            mlp=str(mc.get("mlp", "swiglu")),
            ffn_hidden=int(mc["ffn_hidden"]) if mc.get("ffn_hidden") is not None else None,
            positional=str(mc.get("positional", "none")),
            rope_theta=float(mc.get("rope_theta", 10000.0)),
            norm_eps=1e-5,
            norm_type="layernorm",
            rope_traditional=True,
            tie_word_embeddings=True,
            bid=str(mc.get("bid", "softmax")),
            share_cumsum=mc.get("share_cumsum", True),
            v_real=50257,
            eot_id=50256,
            mask_id=50257,
        )


@dataclass(frozen=True)
class TwoTowerConfig:
    tower_a: SmallTransformerConfig = field(default_factory=SmallTransformerConfig)
    tower_b: SmallTransformerConfig = field(default_factory=SmallTransformerConfig)
    block_size: int = 16
    max_block_size: int = 16
    mask_token_id: int = 50257
    v_real: int = 50257
    eot_id: int = 50256
    freeze_tower_a: bool = True
    logit_mode: str = "unshifted"
    dilution_mode: str = "d0"
    slot_mode: str = "none"
    bridge_mode: str = "none"
    bridge_rank: int = 64
    bridge_norm_mode: str = "pre_head_rms"
    d4_tau_init: float = 0.05


@dataclass
class TrainConfig:
    run_name: str
    total_steps: int = 7629
    seq_len: int = 1024
    block_size: int = 16
    block_schedule: tuple[tuple[int, int], ...] | None = None
    unique_seqs_per_step: int = 32
    micro_batch_unique_per_dev: int = 4
    complementary_masking: bool = True
    cdlm_alpha: float = 0.1
    cdlm_lambda: float = 0.5
    cdlm_clean_weight: float = 1.0
    cdlm_clean_subsample: float = 0.25
    cdlm_plausible_frac: float = 0.80
    p_splice: float = 0.5
    use_prerope_reindex: bool = True
    lr_backbone: float = 1.0e-4
    lr_slot_mult: float = 5.0
    lr_d4: float = 5.0e-4
    lr_bridge_alpha: float = 3.0e-4
    lr_bridge_alpha_min: float = 3.0e-5
    lr_bridge_ab: float = 2.0e-4
    lr_bridge_ab_min: float = 2.0e-5
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    ema_max: float = 0.999
    seed: int = 1337
    log_every: int = 25
    checkpoint_every: int = 500
    upload_resume_every: int = 1000
    upload_resume_every_min: float = 20.0
    hf_squash_every_uploads: int = 5
    max_hours: float = 8.0
    remat: bool = True
    case_b_stage1_ar: bool = False
    copy_align_steps: int = 152
    copy_align_prob: float = 0.10


# =============================================================================
# 2. Data Loading, Block-Aligned Doc Packer & Static-Shape Batch Prep (NumPy)
# =============================================================================

def fineweb_train_shard_name(shard_idx: int = 1) -> str:
    if shard_idx < 1 or shard_idx > 1001:
        raise ValueError(f"shard_idx must be in 1..1001, got {shard_idx}")
    return f"edu_fineweb_train_{shard_idx:06d}.bin"


def download_fineweb_shard(
    filename: str = FINEWEB_VAL_SHARD,
    repo_id: str = FINEWEB_EDU_GPT2_REPO,
) -> pathlib.Path:
    from huggingface_hub import hf_hub_download

    return pathlib.Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))


def open_llmc_uint16_shard(path: str | pathlib.Path) -> np.ndarray:
    p = pathlib.Path(path)
    header = np.fromfile(p, dtype=np.int32, count=LLMC_HEADER_INTS)
    magic, version, n_tokens = int(header[0]), int(header[1]), int(header[2])
    if magic != LLMC_MAGIC:
        raise ValueError(f"Unexpected llm.c magic in {p}: {magic}")
    if version != 1:
        raise ValueError(f"Unsupported llm.c version in {p}: {version}")
    return np.memmap(p, dtype=np.uint16, mode="r", offset=LLMC_HEADER_INTS * 4, shape=(n_tokens,))


class BlockAlignedDocPacker:
    """Exact port of `data_fineweb.py:BlockAlignedDocPacker` with portable resume state."""

    def __init__(
        self,
        tokens_u16: np.ndarray,
        *,
        eot_id: int = GPT2_EOT_ID,
        v_real: int = GPT2_V_REAL,
        seq_len: int = 1024,
        align: int = 16,
        seed: int = 1337,
        max_scan_tokens: int | None = None,
    ):
        if seq_len % align != 0:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by align ({align})")
        self.eot_id = eot_id
        self.v_real = v_real
        self.seq_len = seq_len
        self.align = align
        self.rng = np.random.default_rng(seed)

        scan_n = len(tokens_u16) if max_scan_tokens is None else min(len(tokens_u16), max_scan_tokens)
        arr = np.asarray(tokens_u16[:scan_n], dtype=np.int32)
        eot_pos = np.flatnonzero(arr == eot_id)
        docs: list[np.ndarray] = []
        start = 0
        for pos in eot_pos:
            end = int(pos)
            if end - start >= align:
                d = arr[start:end]
                if int(d.max()) < v_real:
                    docs.append(d)
            start = end + 1
        if not docs:
            raise ValueError("No valid documents found for BlockAlignedDocPacker")
        self.docs = docs
        self._order = self.rng.permutation(len(self.docs))
        self._cursor = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "order": self._order.astype(np.int32),
            "cursor": int(self._cursor),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if len(state["order"]) == len(self.docs):
            self._order = np.asarray(state["order"], dtype=self._order.dtype)
            self._cursor = int(state["cursor"])
        self.rng.bit_generator.state = state["rng_state"]

    def _next_doc(self) -> np.ndarray:
        if self._cursor >= len(self._order):
            self._order = self.rng.permutation(len(self.docs))
            self._cursor = 0
        d = self.docs[int(self._order[self._cursor])]
        self._cursor += 1
        return d

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_out = np.full((batch_size, self.seq_len), self.eot_id, dtype=np.int32)
        doc_out = np.full((batch_size, self.seq_len), -1, dtype=np.int32)
        val_out = np.zeros((batch_size, self.seq_len), dtype=np.bool_)

        for u in range(batch_size):
            pos = 0
            cur_doc_id = 0
            while pos < self.seq_len:
                rem = self.seq_len - pos
                doc = self._next_doc()
                if len(doc) >= rem:
                    x_out[u, pos : pos + rem] = doc[:rem]
                    doc_out[u, pos : pos + rem] = cur_doc_id
                    val_out[u, pos : pos + rem] = True
                    pos += rem
                else:
                    n_tok = len(doc)
                    x_out[u, pos : pos + n_tok] = doc
                    doc_out[u, pos : pos + n_tok] = cur_doc_id
                    val_out[u, pos : pos + n_tok] = True
                    n_used = n_tok
                    if pos + n_used < self.seq_len:
                        x_out[u, pos + n_used] = self.eot_id
                        doc_out[u, pos + n_used] = cur_doc_id
                        val_out[u, pos + n_used] = True
                        n_used += 1
                    padded = ((n_used + self.align - 1) // self.align) * self.align
                    padded = min(padded, rem)
                    pos += padded
                cur_doc_id += 1
        return x_out, doc_out, val_out


def make_aligned_chunk_ids_numpy(
    bs_u: int,
    seq_len: int,
    rng: np.random.Generator,
    *,
    p_splice: float = 0.5,
    align: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    is_spliced = rng.random(bs_u) < p_splice
    chunk_id = np.zeros((bs_u, seq_len), dtype=np.int32)
    for u in range(bs_u):
        if not is_spliced[u]:
            continue
        m_chunks = 2 if (rng.random() < 0.5) else 4
        n_units = seq_len // align
        base = n_units // m_chunks
        rem = n_units % m_chunks
        cur = 0
        for c in range(m_chunks):
            c_len = (base + (1 if c < rem else 0)) * align
            chunk_id[u, cur : cur + c_len] = c
            cur += c_len
    return chunk_id, is_spliced


def build_dct2_basis_numpy(max_block_size: int = 16) -> np.ndarray:
    n = np.arange(max_block_size, dtype=np.float64)[:, None]
    k = np.arange(max_block_size, dtype=np.float64)[None, :]
    c = np.ones((1, max_block_size), dtype=np.float64)
    c[0, 0] = 1.0 / math.sqrt(2.0)
    phi = c * math.sqrt(2.0 / max_block_size) * np.cos(math.pi * (n + 0.5) * k / max_block_size)
    return phi.astype(np.float32)


def sample_exact_count_cm_numpy(
    valid_blocks: np.ndarray,
    rng: np.random.Generator,
    p_clip: float = 0.85,
    p_edge: float = 0.10,
    p_all: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    bs_u, n_b, b_sz = valid_blocks.shape
    m1 = np.zeros((bs_u, n_b, b_sz), dtype=np.bool_)
    m2 = np.zeros((bs_u, n_b, b_sz), dtype=np.bool_)

    for u in range(bs_u):
        for b in range(n_b):
            v_idx = np.flatnonzero(valid_blocks[u, b])
            n_v = int(v_idx.size)
            if n_v == 0:
                continue
            if n_v == 1:
                m1[u, b, v_idx[0]] = True
                m2[u, b, v_idx[0]] = True
                continue

            lo = max(1, int(math.ceil(0.2 * n_v)))
            hi = min(n_v - 1, int(math.floor(0.8 * n_v)))
            if lo > hi:
                lo, hi = 1, n_v - 1
            clip_counts = np.arange(lo, hi + 1, dtype=np.int32)
            edge_counts = np.array([k for k in range(1, n_v) if k < lo or k > hi], dtype=np.int32)

            draw = float(rng.random())
            if draw < p_all:
                m1[u, b, v_idx] = True
                k2 = int(rng.choice(clip_counts))
                perm2 = rng.permutation(v_idx)
                m2[u, b, perm2[:k2]] = True
            elif draw < p_all + p_edge and edge_counts.size > 0:
                k1 = int(rng.choice(edge_counts))
                perm = rng.permutation(v_idx)
                m1[u, b, perm[:k1]] = True
                m2[u, b, perm[k1:]] = True
            else:
                k1 = int(rng.choice(clip_counts))
                perm = rng.permutation(v_idx)
                m1[u, b, perm[:k1]] = True
                m2[u, b, perm[k1:]] = True

    return m1, m2


def build_option2c_anchor_numpy(x: np.ndarray, doc_id: np.ndarray, eot_id: int) -> np.ndarray:
    bs_u = x.shape[0]
    is_doc_start = np.concatenate(
        [np.ones((bs_u, 1), dtype=np.bool_), doc_id[:, 1:] != doc_id[:, :-1]], axis=1
    )
    shifted_x = np.concatenate([np.full((bs_u, 1), eot_id, dtype=np.int32), x[:, :-1]], axis=1)
    return np.where(is_doc_start, eot_id, shifted_x).astype(np.int32)


def build_eval_batches(
    val_tokens_u16: np.ndarray,
    *,
    eot_id: int = GPT2_EOT_ID,
    v_real: int = GPT2_V_REAL,
    n_seqs: int = 256,
    seq_len: int = 1024,
    seed: int = 9999,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    packer = BlockAlignedDocPacker(
        val_tokens_u16,
        eot_id=eot_id,
        v_real=v_real,
        seq_len=seq_len,
        align=16,
        seed=seed,
        max_scan_tokens=min(len(val_tokens_u16), 5_000_000),
    )
    return packer.sample_batch(n_seqs)


def static_corr_capacity(micro_u: int, seq_len: int) -> int:
    """Static padded capacity for `80%` Tower-A Top-5 plausible CDLM rows (~mean + 18 sigma -> 704 at micro_u=4, L=1024)."""
    n_tot = 2 * micro_u * seq_len
    mu = n_tot * 0.039
    sigma = math.sqrt(max(mu, 1.0))
    raw = max(32, int(math.ceil(mu + 18.0 * sigma)))
    return min(n_tot, ((raw + 63) // 64) * 64)


def static_sup_capacity(
    micro_u: int,
    seq_len: int,
    *,
    cdlm_alpha: float = 0.1,
    cdlm_clean_weight: float = 1.0,
    cdlm_clean_subsample: float = 0.25,
) -> int:
    """Static padded capacity for supervised LM-head tokens (~all-valid mean + 12 sigma, <= 2*micro_u*seq_len)."""
    n_tot = 2 * micro_u * seq_len
    if cdlm_alpha > 0.0:
        p_clean_sub = float(cdlm_clean_subsample) if cdlm_clean_weight > 0.0 else 0.0
        p_vis_sup = float(cdlm_alpha) + (1.0 - float(cdlm_alpha)) * p_clean_sub
    else:
        p_vis_sup = 0.0
    # Exact-Count CM: 95% complementary (50% masked) + 5% p_all (75% masked) -> 51.25% masked
    p_mask = 0.5125
    p_sup = p_mask + (1.0 - p_mask) * p_vis_sup
    # Conservative worst-case std at max B=16 and 100% valid tokens
    n_blocks = max(1, (micro_u * seq_len) // 16)
    var_all = n_blocks * 0.05 * 0.95 * (8.0 * (1.0 - p_vis_sup)) ** 2
    var_vis = (micro_u * seq_len) * p_vis_sup * (1.0 - p_vis_sup)
    sigma = math.sqrt(max(var_all + var_vis, 1.0))
    raw = int(math.ceil(n_tot * p_sup + 12.0 * sigma))
    # Align to 512 (or 128 for small test sequences) so scan chunks hit 128x128 TPU MXU tiles cleanly
    align = 512 if n_tot >= 2048 else 128
    cap = ((raw + align - 1) // align) * align
    return min(n_tot, max(align if n_tot >= align else n_tot, cap))


def prepare_stage1_microbatch_static_np(
    x: np.ndarray,
    doc_id: np.ndarray,
    valid: np.ndarray,
    *,
    block_size: int,
    v_real: int,
    mask_id: int,
    eot_id: int,
    logit_mode: str,
    p_splice: float,
    cdlm_alpha: float,
    cdlm_plausible_frac: float,
    rng: np.random.Generator,
    cdlm_clean_weight: float = 1.0,
    cdlm_clean_subsample: float = 0.25,
) -> dict[str, np.ndarray]:
    """100% static-shape microbatch matching `trainer.py` + padded plausible-CDLM & supervised gather arrays."""
    bs_u, seq_len = x.shape
    n_b = seq_len // block_size
    chunk_id, is_spliced = make_aligned_chunk_ids_numpy(bs_u, seq_len, rng, p_splice=p_splice, align=16)

    m1, m2 = sample_exact_count_cm_numpy(valid.reshape(bs_u, n_b, block_size), rng=rng)
    m_all = np.concatenate([m1.reshape(bs_u, seq_len), m2.reshape(bs_u, seq_len)], axis=0)
    x_all = np.concatenate([x, x], axis=0)
    d_all = np.concatenate([doc_id, doc_id], axis=0)
    v_all = np.concatenate([valid, valid], axis=0)

    vis_clean = (~m_all) & v_all
    if cdlm_alpha > 0.0:
        n_corrupt = vis_clean & (rng.random(m_all.shape) < cdlm_alpha)
        u_rand = rng.integers(0, v_real - 1, size=m_all.shape, dtype=np.int32)
        r_tok = u_rand + (u_rand >= x_all).astype(np.int32)
        if cdlm_clean_weight > 0.0:
            n_clean_vis = vis_clean & (~n_corrupt) & (rng.random(m_all.shape) < cdlm_clean_subsample)
        else:
            n_clean_vis = np.zeros_like(m_all, dtype=np.bool_)
    else:
        n_corrupt = np.zeros_like(m_all, dtype=np.bool_)
        n_clean_vis = np.zeros_like(m_all, dtype=np.bool_)
        r_tok = x_all

    z_in = np.where(m_all, mask_id, np.where(n_corrupt, r_tok, x_all)).astype(np.int32)

    mask_w = m_all.astype(np.float32)
    clean_ht_w = float(cdlm_clean_weight) / max(float(cdlm_clean_subsample), 1e-6)
    corr_w = n_corrupt.astype(np.float32) + clean_ht_w * n_clean_vis.astype(np.float32)

    # Static padded supervised gather indices for the 50,257-way LM head (zero unsupervised FLOPs!)
    mw_flat = mask_w.reshape(-1)
    cw_flat = corr_w.reshape(-1)
    x_flat = x_all.reshape(-1)
    sup_idx_real = np.flatnonzero((mw_flat > 0.0) | (cw_flat > 0.0))
    n_sup = int(sup_idx_real.size)
    k_sup_cap = static_sup_capacity(
        bs_u,
        seq_len,
        cdlm_alpha=cdlm_alpha,
        cdlm_clean_weight=cdlm_clean_weight,
        cdlm_clean_subsample=cdlm_clean_subsample,
    )
    if n_sup > k_sup_cap:
        raise RuntimeError(
            f"Supervised token count ({n_sup}) exceeded static_sup_capacity ({k_sup_cap}); "
            "increase safety margin in static_sup_capacity."
        )
    sup_flat_idx = np.zeros((k_sup_cap,), dtype=np.int32)
    sup_targets = np.zeros((k_sup_cap,), dtype=np.int32)
    sup_mask_w = np.zeros((k_sup_cap,), dtype=np.float32)
    sup_corr_w = np.zeros((k_sup_cap,), dtype=np.float32)
    if n_sup > 0:
        sup_flat_idx[:n_sup] = sup_idx_real.astype(np.int32)
        sup_targets[:n_sup] = x_flat[sup_idx_real].astype(np.int32)
        sup_mask_w[:n_sup] = mw_flat[sup_idx_real]
        sup_corr_w[:n_sup] = cw_flat[sup_idx_real]

    is_opt2c = logit_mode == "option2c"
    a_in = build_option2c_anchor_numpy(x, doc_id, eot_id) if is_opt2c else x
    a_in_2 = np.concatenate([a_in, a_in], axis=0)

    # Static padded arrays for on-TPU `80%` Tower-A Top-5 plausible corruption (zero XLA recompiles!)
    k_cap = static_corr_capacity(bs_u, seq_len)
    corr_prev_flat = np.zeros((k_cap,), dtype=np.int32)
    corr_z_flat = np.zeros((k_cap,), dtype=np.int32)
    corr_orig = np.zeros((k_cap,), dtype=np.int32)
    corr_pick = np.zeros((k_cap,), dtype=np.int32)
    corr_valid = np.zeros((k_cap,), dtype=np.bool_)

    if cdlm_plausible_frac > 0.0 and cdlm_alpha > 0.0:
        v_coords, t_coords = np.nonzero(n_corrupt)
        idx_out = 0
        for vi, ti in zip(v_coords.tolist(), t_coords.tolist()):
            ui = vi % bs_u
            has_prev = is_opt2c or (ti >= 1 and doc_id[ui, ti] == doc_id[ui, ti - 1])
            if has_prev and rng.random() < cdlm_plausible_frac:
                if idx_out >= k_cap:
                    raise RuntimeError(
                        f"Plausible CDLM count exceeded static_corr_capacity ({k_cap}); increase safety margin."
                    )
                corr_prev_flat[idx_out] = ui * seq_len + (ti if is_opt2c else ti - 1)
                corr_z_flat[idx_out] = vi * seq_len + ti
                corr_orig[idx_out] = int(x[ui, ti])
                corr_pick[idx_out] = int(rng.integers(0, 5))
                corr_valid[idx_out] = True
                idx_out += 1

    return {
        "a_in": a_in,
        "a_in_2": a_in_2,
        "doc_u": doc_id,
        "val_u": valid,
        "chunk_id": chunk_id,
        "is_spliced": is_spliced,
        "z_in": z_in,
        "d_all": d_all,
        "v_all": v_all,
        "sup_flat_idx": sup_flat_idx,
        "sup_targets": sup_targets,
        "sup_mask_w": sup_mask_w,
        "sup_corr_w": sup_corr_w,
        "corr_prev_flat": corr_prev_flat,
        "corr_z_flat": corr_z_flat,
        "corr_orig": corr_orig,
        "corr_pick": corr_pick,
        "corr_valid": corr_valid,
    }


def prepare_case_b_ar_microbatch_static_np(
    x: np.ndarray,
    doc_id: np.ndarray,
    valid: np.ndarray,
    *,
    block_size: int,
    apply_copy_align: bool,
    copy_align_prob: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """100% static-shape Case B Stage-1 Parallel 64-Block Causal AR warm-start microbatch."""
    bs, seq_len = x.shape
    x_mod = x.copy()
    d_mod = doc_id.copy()
    v_mod = valid.copy()

    if apply_copy_align and copy_align_prob > 0.0:
        half = seq_len // 2
        for u in range(bs):
            if rng.random() < copy_align_prob and bool(np.all(v_mod[u, :half])):
                x_mod[u, half:] = x_mod[u, :half]
                d_mod[u, :] = 0
                v_mod[u, :] = True

    b_starts = (np.arange(seq_len, dtype=np.int32) // block_size) * block_size
    ok_adj = np.zeros((bs, seq_len), dtype=np.bool_)
    ok_adj[:, :-1] = v_mod[:, :-1] & v_mod[:, 1:] & (d_mod[:, :-1] == d_mod[:, 1:])
    ok_adj[:, :block_size] = False
    sup_w = np.zeros((bs, seq_len), dtype=np.float32)
    for u in range(bs):
        if not np.any(ok_adj[u]):
            continue
        d_u, v_u = d_mod[u], v_mod[u]
        valid_pos = np.flatnonzero(v_u)
        if valid_pos.size == 0:
            continue
        uniq_docs, first_idx = np.unique(d_u[valid_pos], return_index=True)
        first_pos_map = valid_pos[first_idx]
        lu = np.searchsorted(uniq_docs, d_u)
        lu_safe = np.minimum(lu, uniq_docs.size - 1)
        earliest = np.where(uniq_docs[lu_safe] == d_u, first_pos_map[lu_safe], seq_len)
        sup_w[u] = (ok_adj[u] & (earliest < b_starts)).astype(np.float32)

    # Shifted targets `(bs, seq_len)` where pos t predicts x_mod[:, t+1]; last pos has sup_w == 0
    targets = np.concatenate([x_mod[:, 1:], np.zeros((bs, 1), dtype=np.int32)], axis=1)
    return {
        "x": x_mod,
        "doc": d_mod,
        "val": v_mod,
        "chunk_id": np.zeros((bs, seq_len), dtype=np.int32),
        "is_spliced": np.zeros((bs,), dtype=np.bool_),
        "targets": targets,
        "sup_w": sup_w,
    }


# =============================================================================
# 3. 1:1 Pure Functional JAX Model (Exact `SmallTwoTowerMLX` Keys & Math)
# =============================================================================

def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(float(y)))


_HAS_BF16_F32_PRESET = hasattr(jax.lax, "DotAlgorithmPreset") and hasattr(
    jax.lax.DotAlgorithmPreset, "BF16_BF16_F32"
)


def _linear(x: jax.Array, w: jax.Array, b: jax.Array | None = None, compute_dtype: Any = jnp.bfloat16) -> jax.Array:
    """Exact `x @ w.T (+ b)` using explicit `BF16_BF16_F32` MXU preset when in BF16 (exact FP32 when compute_dtype=float32)."""
    xd = x.astype(compute_dtype)
    wd = w.astype(compute_dtype)
    if compute_dtype == jnp.bfloat16:
        if _HAS_BF16_F32_PRESET:
            y = jax.lax.dot_general(
                xd,
                wd,
                (((xd.ndim - 1,), (1,)), ((), ())),
                precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
                preferred_element_type=jnp.bfloat16,
            )
        else:
            y = jnp.einsum("...i,oi->...o", xd, wd, preferred_element_type=jnp.float32).astype(compute_dtype)
    else:
        y = jnp.einsum("...i,oi->...o", xd, wd)
    if b is not None:
        y = y + b.astype(y.dtype)
    return y


def _bmm_attn(a: jax.Array, b: jax.Array, eq: str, compute_dtype: Any, *, out_f32: bool = True) -> jax.Array:
    """Attention matmul helper preserving exact FP32 scores/value accumulation (BF16_BF16_F32 in BF16, exact FP32 in FP32)."""
    ad = a.astype(compute_dtype)
    bd = b.astype(compute_dtype)
    if compute_dtype == jnp.bfloat16:
        if _HAS_BF16_F32_PRESET:
            return jnp.einsum(
                eq,
                ad,
                bd,
                preferred_element_type=jnp.float32 if out_f32 else jnp.bfloat16,
                precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
            )
        out = jnp.einsum(eq, ad, bd, preferred_element_type=jnp.float32)
        return out if out_f32 else out.astype(jnp.bfloat16)
    return jnp.einsum(eq, ad, bd)


def _layer_norm(x: jax.Array, weight: jax.Array, bias: jax.Array | None, eps: float) -> jax.Array:
    orig = x.dtype
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) * jax.lax.rsqrt(var + eps) * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(orig)


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    orig = x.dtype
    xf = x.astype(jnp.float32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps) * weight.astype(jnp.float32)
    return y.astype(orig)


def _apply_norm(x: jax.Array, params: dict[str, jax.Array], prefix: str, cfg: SmallTransformerConfig) -> jax.Array:
    w = params[f"{prefix}.weight"]
    if cfg.norm_type == "rmsnorm":
        return _rms_norm(x, w, cfg.norm_eps)
    b = params.get(f"{prefix}.bias")
    return _layer_norm(x, w, b, cfg.norm_eps)


def precompute_rope_cos_sin_jax(pos_ids: jax.Array, head_dim: int, theta: float) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (float(theta) ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim)))
    angles = pos_ids.astype(jnp.float32)[:, None, :, None] * inv_freq[None, None, None, :]
    return jnp.cos(angles), jnp.sin(angles)


def apply_rope_with_positions_jax(
    x: jax.Array,
    pos_ids: jax.Array,
    head_dim: int,
    theta: float,
    traditional: bool = True,
    precomp_cos_sin: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Exact JAX port of `primitives.py:apply_rope_with_positions`."""
    orig = x.dtype
    half = head_dim // 2
    if precomp_cos_sin is not None:
        cos, sin = precomp_cos_sin
    else:
        cos, sin = precompute_rope_cos_sin_jax(pos_ids, head_dim, theta)
    xf = x.astype(jnp.float32)
    if traditional:
        x_pair = xf.reshape(xf.shape[:-1] + (half, 2))
        x_even = x_pair[..., 0]
        x_odd = x_pair[..., 1]
        y_even = x_even * cos - x_odd * sin
        y_odd = x_even * sin + x_odd * cos
        out = jnp.stack([y_even, y_odd], axis=-1).reshape(xf.shape)
    else:
        x1 = xf[..., :half]
        x2 = xf[..., half:]
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        out = jnp.concatenate([y1, y2], axis=-1)
    return out.astype(orig)


def _mxu_fp32_attn(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    scale: float,
    *,
    bool_mask: jax.Array | None = None,
    additive_bias_fp32: jax.Array | None = None,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """BF16/FP32 MXU matmuls with guaranteed FP32 attention logits, D4 bias & softmax."""
    qd = q.astype(compute_dtype)
    kd = k.astype(compute_dtype)
    vd = v.astype(compute_dtype)
    scores = jnp.einsum("bhqd,bhkd->bhqk", qd, kd, preferred_element_type=jnp.float32) * scale
    if additive_bias_fp32 is not None:
        scores = scores + additive_bias_fp32.astype(jnp.float32)
    if bool_mask is not None:
        scores = jnp.where(bool_mask, scores, jnp.float32(-1e9))
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum(
        "bhqk,bhkd->bhqd",
        attn.astype(compute_dtype),
        vd,
        preferred_element_type=jnp.float32,
    )
    return out.astype(compute_dtype)


def dilution_tower_a_layer_prefill_jax(
    q_a: jax.Array,
    k_a: jax.Array,
    v_a: jax.Array,
    doc_id: jax.Array,
    valid: jax.Array,
    chunk_id: jax.Array,
    is_spliced: jax.Array,
    block_size: int,
    eps: float = 1e-9,
    compute_dtype: Any = jnp.bfloat16,
    mask_a: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """VMEM-resident `bh_chunk_g2_unroll2` causal DilutionAttention prefill (`3.20x` TPU speedup, exact FP32 `c_blk`)."""
    bs_u, h_cnt, seq_len, d_h = q_a.shape
    n_b = seq_len // block_size
    scale = 1.0 / math.sqrt(d_h)

    if mask_a is None:
        idx = jnp.arange(seq_len, dtype=jnp.int32)
        tril = idx[:, None] >= idx[None, :]
        eye = idx[:, None] == idx[None, :]

        same_doc = doc_id[:, :, None] == doc_id[:, None, :]
        same_chunk = (chunk_id[:, :, None] == chunk_id[:, None, :]) | (~is_spliced[:, None, None])
        allow_real = tril[None] & same_doc & same_chunk & valid[:, :, None] & valid[:, None, :]
        mask_a = allow_real | (eye[None] & (~valid[:, :, None]))

    qd = q_a.astype(compute_dtype)
    kd = k_a.astype(compute_dtype)
    vd = v_a.astype(compute_dtype)

    # Flattened `(bs_u * H)` VMEM-resident chunking (`g = 2` heads/chunk = `8 MiB` per FP32 matrix, 0 HBM spills!)
    g = max(d for d in range(1, min(2, h_cnt) + 1) if h_cnt % d == 0)
    h_chunks = h_cnt // g
    n_chunks = bs_u * h_chunks
    qf = qd.reshape(n_chunks, g, seq_len, d_h)
    kf = kd.reshape(n_chunks, g, seq_len, d_h)
    vf = vd.reshape(n_chunks, g, seq_len, d_h)
    b_idx = jnp.arange(n_chunks, dtype=jnp.int32) // h_chunks
    unr = 2 if (n_chunks >= 2 and n_chunks % 2 == 0) else 1

    def _chunk_body(_carry: Any, item: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        q_i, k_i, v_i, bi = item
        m_i = mask_a[bi][None, :, :]
        val_i = valid[bi][None, :]
        sc = _bmm_attn(q_i, k_i, "gqd,gkd->gqk", compute_dtype, out_f32=True) * scale
        sc = jnp.where(m_i, sc, jnp.float32(-1e9))
        p_a = jax.nn.softmax(sc, axis=-1)
        p_clean = p_a * val_i[:, :, None].astype(jnp.float32)
        c_inc = jnp.cumsum(p_clean, axis=-2)
        s_a = p_a / ((c_inc - p_clean) + p_a + eps)
        a_a = s_a / (jnp.sum(s_a, axis=-1, keepdims=True) + eps)
        o_i = _bmm_attn(a_a.astype(compute_dtype), v_i, "gqk,gkd->gqd", compute_dtype, out_f32=False)
        if n_b == 1:
            cb_i = jnp.zeros((g, 1, seq_len), dtype=jnp.float32)
        else:
            c_tail = c_inc.reshape(g, n_b, block_size, seq_len)[:, :-1, block_size - 1, :]
            cb_i = jnp.concatenate([jnp.zeros((g, 1, seq_len), dtype=jnp.float32), c_tail], axis=1)
        return None, (o_i, cb_i)

    _, (of, cbf) = jax.lax.scan(_chunk_body, None, (qf, kf, vf, b_idx), unroll=unr)
    return of.reshape(bs_u, h_cnt, seq_len, d_h), cbf.reshape(bs_u, h_cnt, n_b, seq_len)


def _mlp_forward(x: jax.Array, params: dict[str, jax.Array], prefix: str, cfg: SmallTransformerConfig, compute_dtype: Any) -> jax.Array:
    if cfg.mlp == "swiglu":
        gate = _linear(x, params[f"{prefix}.gate_proj.weight"], params.get(f"{prefix}.gate_proj.bias"), compute_dtype)
        up = _linear(x, params[f"{prefix}.up_proj.weight"], params.get(f"{prefix}.up_proj.bias"), compute_dtype)
        act = jax.nn.silu(gate.astype(jnp.float32)).astype(compute_dtype) * up
        return _linear(act, params[f"{prefix}.down_proj.weight"], params.get(f"{prefix}.down_proj.bias"), compute_dtype)
    fc = _linear(x, params[f"{prefix}.c_fc.weight"], params.get(f"{prefix}.c_fc.bias"), compute_dtype)
    return _linear(jax.nn.gelu(fc, approximate=False), params[f"{prefix}.c_proj.weight"], params.get(f"{prefix}.c_proj.bias"), compute_dtype)


def tower_a_prefill_safe_jax(
    params_a: dict[str, jax.Array],
    cfg_a: SmallTransformerConfig,
    input_ids: jax.Array,
    doc_id: jax.Array,
    valid: jax.Array,
    chunk_id: jax.Array,
    is_spliced: jax.Array,
    block_size: int,
    *,
    use_prerope_reindex: bool = True,
    return_logits: bool = False,
    compute_dtype: Any = jnp.bfloat16,
) -> dict[str, Any]:
    """Exact JAX port of `DilutionLMMLX.prefill_safe`."""
    bs_u, seq = input_ids.shape
    d_model = cfg_a.d_model
    n_heads = cfg_a.n_heads
    head_dim = cfg_a.head_dim
    scale = 1.0 / math.sqrt(head_dim)

    x = params_a["transformer.wte.weight"][input_ids].astype(compute_dtype)

    idx = jnp.arange(seq, dtype=jnp.int32)
    tril = idx[:, None] >= idx[None, :]
    eye = idx[:, None] == idx[None, :]

    same_doc = doc_id[:, :, None] == doc_id[:, None, :]
    same_chunk = (chunk_id[:, :, None] == chunk_id[:, None, :]) | (~is_spliced[:, None, None])
    allow_real = tril[None] & same_doc & same_chunk & valid[:, :, None] & valid[:, None, :]
    mask_a = allow_real | (eye[None] & (~valid[:, :, None]))
    softmax_mask_a = mask_a[:, None, :, :]

    global_pos = jnp.broadcast_to(idx[None, :], (bs_u, seq))
    chunk_causal = tril[None] & (chunk_id[:, :, None] == chunk_id[:, None, :])
    chunk_local_pos = jnp.sum(chunk_causal.astype(jnp.int32), axis=-1) - 1
    local_pos = jnp.where(is_spliced[:, None], chunk_local_pos, global_pos)
    pre_loc_rope = (
        precompute_rope_cos_sin_jax(local_pos, head_dim, cfg_a.rope_theta) if cfg_a.positional != "none" else None
    )
    pre_glob_rope = (
        precompute_rope_cos_sin_jax(global_pos, head_dim, cfg_a.rope_theta)
        if (cfg_a.positional != "none" and use_prerope_reindex)
        else None
    )

    kinds = cfg_a.layer_kinds()
    kv_list: list[dict[str, jax.Array]] = []
    for i in range(cfg_a.n_layers):
        p = f"transformer.h.{i}"
        xn = _apply_norm(x, params_a, f"{p}.ln_1", cfg_a)
        qkv = _linear(xn, params_a[f"{p}.attn.c_attn.weight"], params_a.get(f"{p}.attn.c_attn.bias"), compute_dtype)
        q_pre, k_pre, v = jnp.split(qkv, 3, axis=-1)
        shape = (bs_u, seq, n_heads, head_dim)
        q_pre = q_pre.reshape(shape).transpose(0, 2, 1, 3)
        k_pre = k_pre.reshape(shape).transpose(0, 2, 1, 3)
        v = v.reshape(shape).transpose(0, 2, 1, 3)

        if cfg_a.layer_uses_rope(i):
            q = apply_rope_with_positions_jax(q_pre, local_pos, head_dim, cfg_a.rope_theta, cfg_a.rope_traditional, pre_loc_rope)
            k_attn = apply_rope_with_positions_jax(k_pre, local_pos, head_dim, cfg_a.rope_theta, cfg_a.rope_traditional, pre_loc_rope)
            if use_prerope_reindex:
                k_store = apply_rope_with_positions_jax(k_pre, global_pos, head_dim, cfg_a.rope_theta, cfg_a.rope_traditional, pre_glob_rope)
            else:
                k_store = k_attn
        else:
            q, k_attn, k_store = q_pre, k_pre, k_pre

        c_blk: jax.Array | None = None
        if kinds[i] == "dilution":
            y, c_blk = dilution_tower_a_layer_prefill_jax(
                q, k_attn, v, doc_id, valid, chunk_id, is_spliced,
                block_size=block_size, compute_dtype=compute_dtype, mask_a=mask_a,
            )
        else:
            y = _mxu_fp32_attn(q, k_attn, v, scale, bool_mask=softmax_mask_a, compute_dtype=compute_dtype)

        attn_out = _linear(
            y.transpose(0, 2, 1, 3).reshape(bs_u, seq, d_model),
            params_a[f"{p}.attn.c_proj.weight"],
            params_a.get(f"{p}.attn.c_proj.bias"),
            compute_dtype,
        )
        x = x + attn_out
        x = x + _mlp_forward(_apply_norm(x, params_a, f"{p}.ln_2", cfg_a), params_a, f"{p}.mlp", cfg_a, compute_dtype)

        entry: dict[str, jax.Array] = {"k": k_store, "v": v}
        if c_blk is not None:
            entry["c_blk"] = c_blk
        kv_list.append(entry)

    x = _apply_norm(x, params_a, "transformer.ln_f", cfg_a)
    out: dict[str, Any] = {"hidden": x, "kv": kv_list}
    if return_logits:
        w_out = params_a["lm_head.weight"] if not cfg_a.tie_word_embeddings else params_a["transformer.wte.weight"]
        out["logits"] = _linear(x, w_out, None, compute_dtype)
    return out


def _vpu_local_qk_skm(q_loc: jax.Array, k_loc: jax.Array, scale: float) -> jax.Array:
    """Pure-VPU local QK keeping `M = prod(leading dims)` (128-aligned) as minor axis: returns `(S_q, S_k, M)` FP32."""
    s_len, d_h = q_loc.shape[-2], q_loc.shape[-1]
    m_tot = int(np.prod(q_loc.shape[:-2]))
    q_sdm = q_loc.reshape(m_tot, s_len, d_h).transpose(1, 2, 0)
    k_sdm = k_loc.reshape(m_tot, s_len, d_h).transpose(1, 2, 0)

    def _body(_carry: Any, q_dm: jax.Array) -> tuple[Any, jax.Array]:
        return None, jnp.sum(q_dm[None, :, :].astype(jnp.float32) * k_sdm.astype(jnp.float32), axis=1) * scale

    _, sc_skm = jax.lax.scan(_body, None, q_sdm)
    return sc_skm


def _vpu_local_av_skm(a_skm: jax.Array, v_loc: jax.Array, compute_dtype: Any) -> jax.Array:
    """Pure-VPU local AV directly from `(S_q, S_k, M)` -> `(..., S_q, D)` FP32."""
    s_len, d_h = v_loc.shape[-2], v_loc.shape[-1]
    lead_shape = v_loc.shape[:-2]
    m_tot = int(np.prod(lead_shape))
    v_sdm = v_loc.reshape(m_tot, s_len, d_h).transpose(1, 2, 0)
    a_d = a_skm.astype(compute_dtype)

    def _body(_carry: Any, a_km: jax.Array) -> tuple[Any, jax.Array]:
        return None, jnp.sum(a_km[:, None, :].astype(jnp.float32) * v_sdm.astype(jnp.float32), axis=0)

    _, y_sdm = jax.lax.scan(_body, None, a_d)
    return y_sdm.transpose(2, 0, 1).reshape(lead_shape + (s_len, d_h))


def _bridge_forward_cross_layer_jax(
    q_unrot: jax.Array,
    k_a: jax.Array,
    v_a: jax.Array,
    allow_a_v: jax.Array,
    bridge_w: Mapping[str, jax.Array],
    cfg: TwoTowerConfig,
    scale: float,
    c_blk: jax.Array | None,
    n_b: int,
    slot_len: int,
    compute_dtype: Any,
    *,
    remat: bool = True,
) -> jax.Array:
    """Q-chunked VMEM-resident exact JAX port of `bridge.py:CrossHeadBridgeLayerMLX.forward_cross`."""
    bs, _, t_q, _ = q_unrot.shape
    bs_k, _, l_a, _ = k_a.shape
    if bs % bs_k != 0:
        raise ValueError(f"Tower B batch ({bs}) must be a multiple of Tower A KV batch ({bs_k})")
    n_views = bs // bs_k
    d_a = cfg.tower_a.d_model
    h_b = cfg.tower_b.n_heads
    d_hb = cfg.tower_b.head_dim
    eps = 1e-6

    def _norm_kv(t: jax.Array, gamma: jax.Array) -> jax.Array:
        tf = t.astype(jnp.float32)
        if cfg.bridge_norm_mode == "pre_head_rms":
            inv_rms = jax.lax.rsqrt(jnp.mean(tf * tf, axis=-1, keepdims=True) + eps)
        else:
            inv_rms = jax.lax.rsqrt(jnp.mean(tf * tf, axis=(0, 2, 3), keepdims=True) + eps)
        return (tf * inv_rms * gamma.astype(jnp.float32)).astype(compute_dtype)

    # Project K_A, V_A once on unique sequences `bs_k` (2x fewer bridge matmuls under CM!)
    k_flat = _norm_kv(k_a, bridge_w["gamma_k"]).transpose(0, 2, 1, 3).reshape(bs_k, l_a, d_a)
    v_flat = _norm_kv(v_a, bridge_w["gamma_v"]).transpose(0, 2, 1, 3).reshape(bs_k, l_a, d_a)

    k_mid = _linear(k_flat, bridge_w["a_k"].T, None, compute_dtype)
    k_tilde = _linear(k_mid, bridge_w["b_k"].T, None, compute_dtype).reshape(bs_k, l_a, h_b, d_hb).transpose(0, 2, 1, 3)
    v_mid = _linear(v_flat, bridge_w["a_v"].T, None, compute_dtype)
    v_tilde = _linear(v_mid, bridge_w["b_v"].T, None, compute_dtype).reshape(bs_k, l_a, h_b, d_hb).transpose(0, 2, 1, 3)

    bias_blk: jax.Array | None = None
    if cfg.bridge_mode == "b2_r64_d4" and c_blk is not None:
        _, h_a, nb_c, l_len = c_blk.shape
        u_tau_clip = jnp.clip(bridge_w["u_tau"].astype(jnp.float32), -6.0, 6.0)
        inv_tau = jnp.exp(-u_tau_clip)[None, :, None, None]
        u_a = jnp.log1p(jnp.maximum(c_blk.astype(jnp.float32), 0.0) * inv_tau)
        w_dil = jax.nn.softplus(bridge_w["u_dil"].astype(jnp.float32))  # (H_B, H_A)
        u_flat = u_a.reshape(bs_k, h_a, nb_c * l_len)
        bias_blk = (-jnp.matmul(w_dil[None, :, :], u_flat)).reshape(bs_k, h_b, nb_c, l_len)

    # Q-chunk along `n_b` (`<= 8` chunks) with inner checkpoint so `case_b` stays strictly VMEM/HBM-safe (< 10 GiB on v5e-8!)
    eff_c = max(d for d in range(1, min(8, n_b) + 1) if n_b % d == 0)
    b_c = n_b // eff_c
    q_ch = (
        q_unrot.astype(compute_dtype)
        .reshape(n_views, bs_k, h_b, eff_c, b_c, slot_len, d_hb)
        .transpose(3, 1, 2, 0, 4, 5, 6)
    )
    al_ch = allow_a_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, l_a).transpose(2, 0, 1, 3, 4, 5)
    bb_ch = (
        bias_blk.reshape(bs_k, h_b, eff_c, b_c, l_a).transpose(2, 0, 1, 3, 4)
        if bias_blk is not None
        else jnp.zeros((eff_c, 1), dtype=jnp.float32)
    )
    key0_mask = (jnp.arange(l_a) == 0)[None, None, :]
    gate = jnp.tanh(bridge_w["alpha"].astype(jnp.float32)).astype(compute_dtype)

    def _q_cross_body(
        qc: jax.Array, alc: jax.Array, bbc: jax.Array, kt: jax.Array, vt: jax.Array
    ) -> jax.Array:
        ql_c = n_views * b_c * slot_len
        sc = _bmm_attn(qc.reshape(bs_k, h_b, ql_c, d_hb), kt, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True) * scale
        if bias_blk is not None:
            sc = (
                sc.reshape(bs_k, h_b, n_views, b_c, slot_len, l_a) + bbc[:, :, None, :, None, :]
            ).reshape(bs_k, h_b, ql_c, l_a)
        alc_flat = alc.reshape(bs_k, ql_c, l_a)
        has_prior = jnp.any(alc_flat, axis=-1)
        safe_allow = alc_flat | ((~has_prior)[:, :, None] & key0_mask)
        sc = jnp.where(safe_allow[:, None, :, :], sc, jnp.float32(-1e9))
        attn = jax.nn.softmax(sc, axis=-1)
        o_c = _bmm_attn(attn.astype(compute_dtype), vt, "bhqk,bhkd->bhqd", compute_dtype, out_f32=False)
        out_c = has_prior[:, None, :, None].astype(compute_dtype) * gate * o_c
        return out_c.reshape(bs_k, h_b, n_views, b_c, slot_len, d_hb)

    q_fn = jax.checkpoint(_q_cross_body) if remat else _q_cross_body
    _, y_ch = jax.lax.scan(
        lambda _c, it: (None, q_fn(it[0], it[1], it[2], k_tilde, v_tilde)),
        None,
        (q_ch, al_ch, bb_ch),
    )
    # y_ch: (eff_c, bs_k, h_b, n_views, b_c, slot_len, d_hb) -> (bs, h_b, t_q, d_hb)
    return y_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, h_b, t_q, d_hb)


def _bridge_forward_cross_jax(
    q_unrot: jax.Array,
    k_a: jax.Array,
    v_a: jax.Array,
    cross_allow: jax.Array,
    params_b: dict[str, jax.Array],
    layer_idx: int,
    cfg: TwoTowerConfig,
    scale: float,
    c_blk: jax.Array | None,
    slot_len: int,
    compute_dtype: Any,
    *,
    remat: bool = True,
) -> jax.Array:
    """Backward-compatible wrapper around `_bridge_forward_cross_layer_jax`."""
    bp = f"bridges.{layer_idx}"
    bs, _, t_q, _ = q_unrot.shape
    bs_k, _, l_a, _ = k_a.shape
    n_views = bs // bs_k
    n_b = t_q // slot_len
    bw = {
        k: params_b[f"{bp}.{k}"]
        for k in ("gamma_k", "gamma_v", "a_k", "b_k", "a_v", "b_v", "alpha")
    }
    if cfg.bridge_mode == "b2_r64_d4":
        bw["u_dil"] = params_b[f"{bp}.u_dil"]
        bw["u_tau"] = params_b[f"{bp}.u_tau"]
    allow_a_v = cross_allow.reshape(n_views, bs_k, n_b, slot_len, l_a).transpose(1, 0, 2, 3, 4)
    return _bridge_forward_cross_layer_jax(
        q_unrot, k_a, v_a, allow_a_v, bw, cfg, scale, c_blk, n_b, slot_len, compute_dtype, remat=remat
    )


def _tower_b_vmem_qchunk16_attn_jax(
    q_r: jax.Array,
    k_r: jax.Array,
    v_b: jax.Array,
    k_c: jax.Array,
    v_c: jax.Array,
    c_b: jax.Array | None,
    d4_u_beta_i: jax.Array | None,
    d4_u_tau_i: jax.Array | None,
    allow_a_v: jax.Array,
    mask_b_v: jax.Array,
    *,
    bs_k: int,
    n_views: int,
    n_b: int,
    slot_len: int,
    seq_len: int,
    scale: float,
    use_d4: bool,
    remat: bool,
    compute_dtype: Any,
) -> jax.Array:
    """Live-TPU Pass 2 winner (`vmem_qchunk16`): `n_b`-chunked exact shared-denom split-softmax + VPU `(S,S,M)` local scan."""
    bs, n_heads, t_q, head_dim = q_r.shape
    q_bhv = q_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
    k_bhv = k_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
    v_bhv = v_b.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
    kd_c = k_c.astype(compute_dtype)
    vd_c = v_c.astype(compute_dtype)

    bias_blk: jax.Array | None = None
    if use_d4 and c_b is not None and d4_u_beta_i is not None and d4_u_tau_i is not None:
        beta = jax.nn.softplus(d4_u_beta_i.astype(jnp.float32))[None, :, None, None]
        inv_tau = jnp.exp(-jnp.clip(d4_u_tau_i.astype(jnp.float32), -6.0, 6.0))[None, :, None, None]
        bias_blk = -beta * jnp.log1p(jnp.maximum(c_b.astype(jnp.float32), 0.0) * inv_tau)

    eff_c = max(d for d in range(1, min(16, n_b) + 1) if n_b % d == 0)
    b_c = n_b // eff_c
    q_ch = q_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
    k_ch = k_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
    v_ch = v_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
    al_ch = allow_a_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, seq_len).transpose(2, 0, 1, 3, 4, 5)
    mb_ch = mask_b_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, slot_len).transpose(2, 0, 1, 3, 4, 5)
    bb_ch = (
        bias_blk.reshape(bs_k, n_heads, eff_c, b_c, seq_len).transpose(2, 0, 1, 3, 4)
        if bias_blk is not None
        else jnp.zeros((eff_c, 1), dtype=jnp.float32)
    )

    def _q_body(
        qc: jax.Array,
        kc: jax.Array,
        vc: jax.Array,
        alc: jax.Array,
        mbc: jax.Array,
        bbc: jax.Array,
        kd: jax.Array,
        vd: jax.Array,
    ) -> jax.Array:
        ql_c = n_views * b_c * slot_len
        nb_vc = n_views * b_c
        m_c = bs_k * n_heads * nb_vc

        sp = _bmm_attn(qc.reshape(bs_k, n_heads, ql_c, head_dim), kd, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True) * scale
        if bias_blk is not None:
            sp = (
                sp.reshape(bs_k, n_heads, n_views, b_c, slot_len, seq_len) + bbc[:, :, None, :, None, :]
            ).reshape(bs_k, n_heads, ql_c, seq_len)
        al4 = alc.reshape(bs_k, 1, ql_c, seq_len)
        sp_m = jnp.where(al4, sp, jnp.float32(-1e9))
        m_pref = jnp.max(sp_m, axis=-1, keepdims=True)

        ql = qc.reshape(bs_k, n_heads, nb_vc, slot_len, head_dim)
        kl = kc.reshape(bs_k, n_heads, nb_vc, slot_len, head_dim)
        vl = vc.reshape(bs_k, n_heads, nb_vc, slot_len, head_dim)
        sl_skm = _vpu_local_qk_skm(ql, kl, scale)
        mb_skm = (
            jnp.broadcast_to(mbc[:, None, :, :, :, :], (bs_k, n_heads, n_views, b_c, slot_len, slot_len))
            .reshape(m_c, slot_len, slot_len)
            .transpose(1, 2, 0)
        )
        sl_m = jnp.where(mb_skm, sl_skm, jnp.float32(-1e9))
        m_loc = jnp.max(sl_m, axis=1).T.reshape(bs_k, n_heads, ql_c, 1)

        m_max = jnp.maximum(m_pref, m_loc)
        m_sm = m_max.reshape(m_c, slot_len).T
        ep = jnp.where(al4, jnp.exp(sp_m - m_max), jnp.float32(0.0))
        el_skm = jnp.where(mb_skm, jnp.exp(sl_m - m_sm[:, None, :]), jnp.float32(0.0))
        denom = jnp.sum(ep, axis=-1, keepdims=True) + jnp.sum(el_skm, axis=1).T.reshape(bs_k, n_heads, ql_c, 1)
        ap = (ep / denom).astype(compute_dtype)
        al_skm = el_skm / denom.reshape(m_c, slot_len).T[:, None, :]

        yp = _bmm_attn(ap, vd, "bhqk,bhkd->bhqd", compute_dtype, out_f32=True)
        yl = _vpu_local_av_skm(al_skm, vl, compute_dtype).reshape(bs_k, n_heads, ql_c, head_dim)
        return (yp + yl).reshape(bs_k, n_heads, n_views, b_c, slot_len, head_dim).astype(compute_dtype)

    q_fn = jax.checkpoint(_q_body) if remat else _q_body
    _, y_ch = jax.lax.scan(
        lambda _c, it: (None, q_fn(it[0], it[1], it[2], it[3], it[4], it[5], kd_c, vd_c)),
        None,
        (q_ch, k_ch, v_ch, al_ch, mb_ch, bb_ch),
    )
    return y_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, n_heads, t_q, head_dim)


def tower_b_forward_blocks_hidden_jax(
    params_b: dict[str, jax.Array],
    cfg: TwoTowerConfig,
    dct_phi: jax.Array | None,
    z_in: jax.Array,
    kv_a: list[dict[str, jax.Array]],
    doc_id: jax.Array,
    valid: jax.Array,
    block_size: int,
    *,
    a_in_anchor: jax.Array | None = None,
    causal_in_block: bool = False,
    remat: bool = True,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """Exact VMEM-resident (`vmem_qchunk16` + `scan24`) JAX port of `SmallTwoTowerMLX.forward_blocks_hidden`.

    Uses `n_b`-chunked exact shared-denominator split-softmax + pure-VPU `(S,S,M)` local self-attention
    with `jax.lax.scan(..., unroll=1)` across stacked 24L weights (including Case B bridges, zero `.safetensors`
    key changes, 100% pure JAX with zero Pallas dependency for Kaggle/Colab TPU v5e/v6e portability).
    """
    bs, seq_len = z_in.shape
    n_b = seq_len // block_size
    cfg_b = cfg.tower_b
    d_model = cfg_b.d_model
    n_heads = cfg_b.n_heads
    head_dim = cfg_b.head_dim
    scale = 1.0 / math.sqrt(head_dim)
    use_bridge = cfg.bridge_mode in ("b2_r64_d0", "b2_r64_d4")
    use_d4 = (cfg.dilution_mode == "d4") and (not use_bridge)

    bs_k = int(kv_a[0]["k"].shape[0])
    if bs % bs_k != 0:
        raise ValueError(f"Tower B batch ({bs}) must be a multiple of Tower A KV batch ({bs_k})")
    n_views = bs // bs_k

    is_opt2c = a_in_anchor is not None
    if is_opt2c:
        slot_len = block_size + 1
        anc_blk = a_in_anchor.reshape(bs, n_b, block_size)[:, :, 0:1]
        z_blk = z_in.reshape(bs, n_b, block_size)
        b_ids = jnp.concatenate([anc_blk, z_blk], axis=2).reshape(bs, n_b * slot_len)

        d_blk = doc_id.reshape(bs, n_b, block_size)
        v_blk = valid.reshape(bs, n_b, block_size)
        q_doc = jnp.concatenate([d_blk[:, :, 0:1], d_blk], axis=2).reshape(bs, n_b * slot_len)
        q_val = jnp.concatenate([v_blk[:, :, 0:1], v_blk], axis=2).reshape(bs, n_b * slot_len)

        b_starts = (jnp.arange(n_b, dtype=jnp.int32) * block_size)[:, None]
        pos_1 = (b_starts + jnp.arange(slot_len, dtype=jnp.int32)[None, :]).reshape(1, n_b * slot_len)
    else:
        slot_len = block_size
        b_ids = z_in
        q_doc = doc_id
        q_val = valid
        if use_bridge:
            pos_1 = (jnp.arange(seq_len, dtype=jnp.int32) % block_size)[None, :]
        else:
            pos_1 = jnp.arange(seq_len, dtype=jnp.int32)[None, :]

    t_q = n_b * slot_len
    pos_ids_b = jnp.broadcast_to(pos_1, (bs, t_q))
    pre_rope_b = (
        precompute_rope_cos_sin_jax(pos_ids_b, head_dim, cfg_b.rope_theta) if cfg_b.positional != "none" else None
    )

    x = params_b["tower_b.transformer.wte.weight"][b_ids].astype(compute_dtype)

    if cfg.slot_mode == "dct_resid":
        assert dct_phi is not None
        slot_tbl = (
            jnp.matmul(dct_phi[:slot_len], params_b["dct_slot.w_slot"].astype(jnp.float32))
            + params_b["dct_slot.delta"][:slot_len].astype(jnp.float32)
        ).astype(compute_dtype)
        slot_idx = jnp.arange(t_q, dtype=jnp.int32) % slot_len
        x = x + slot_tbl[slot_idx][None, :, :]
    elif cfg.slot_mode == "naive":
        slot_tbl = params_b["slot_emb"][:slot_len].astype(compute_dtype)
        slot_idx = jnp.arange(t_q, dtype=jnp.int32) % slot_len
        x = x + slot_tbl[slot_idx][None, :, :]

    # Compact block-factored masks: prefix `(bs_k, n_views, n_b, slot_len, L)` + local `(bs_k, n_views, n_b, slot_len, slot_len)`
    q_doc_blk = q_doc.reshape(bs, n_b, slot_len)
    q_val_blk = q_val.reshape(bs, n_b, slot_len)

    q_blk_idx = jnp.arange(n_b, dtype=jnp.int32)[:, None]
    ka_blk_idx = (jnp.arange(seq_len, dtype=jnp.int32) // block_size)[None, :]
    prefix_struct = (ka_blk_idx < q_blk_idx)[None, :, None, :]
    same_doc_a = q_doc_blk[:, :, :, None] == doc_id[:, None, None, :]
    allow_a_blk = prefix_struct & same_doc_a & q_val_blk[:, :, :, None] & valid[:, None, None, :]

    s_ar = jnp.arange(slot_len, dtype=jnp.int32)
    eye_loc = s_ar[:, None] == s_ar[None, :]
    in_blk_loc = (s_ar[:, None] >= s_ar[None, :]) if causal_in_block else jnp.ones((slot_len, slot_len), dtype=jnp.bool_)
    same_doc_loc = q_doc_blk[:, :, :, None] == q_doc_blk[:, :, None, :]
    allow_b_loc_real = in_blk_loc[None, None, :, :] & same_doc_loc & q_val_blk[:, :, :, None] & q_val_blk[:, :, None, :]
    mask_b_loc = allow_b_loc_real | (eye_loc[None, None, :, :] & (~q_val_blk[:, :, :, None]))

    allow_a_v = allow_a_blk.reshape(n_views, bs_k, n_b, slot_len, seq_len).transpose(1, 0, 2, 3, 4)
    mask_b_v = mask_b_loc.reshape(n_views, bs_k, n_b, slot_len, slot_len).transpose(1, 0, 2, 3, 4)
    mask_b_loc_4d = mask_b_loc[:, None, :, :, :] if use_bridge else None

    def _norm_lw(h_in: jax.Array, w: jax.Array, b: jax.Array | None) -> jax.Array:
        if cfg_b.norm_type == "rmsnorm":
            return _rms_norm(h_in, w, cfg_b.norm_eps)
        return _layer_norm(h_in, w, b, cfg_b.norm_eps)

    def _mlp_lw(h_in: jax.Array, lw: Mapping[str, jax.Array]) -> jax.Array:
        if cfg_b.mlp == "swiglu":
            gate = _linear(h_in, lw["mlp.gate_proj.weight"], lw.get("mlp.gate_proj.bias"), compute_dtype)
            up = _linear(h_in, lw["mlp.up_proj.weight"], lw.get("mlp.up_proj.bias"), compute_dtype)
            act = jax.nn.silu(gate.astype(jnp.float32)).astype(compute_dtype) * up
            return _linear(act, lw["mlp.down_proj.weight"], lw.get("mlp.down_proj.bias"), compute_dtype)
        fc = _linear(h_in, lw["mlp.c_fc.weight"], lw.get("mlp.c_fc.bias"), compute_dtype)
        return _linear(jax.nn.gelu(fc, approximate=False), lw["mlp.c_proj.weight"], lw.get("mlp.c_proj.bias"), compute_dtype)

    def _block_core(
        x_in: jax.Array,
        lw: Mapping[str, jax.Array],
        bw: Mapping[str, jax.Array] | None,
        k_c: jax.Array,
        v_c: jax.Array,
        c_b: jax.Array | None,
        d4_b: jax.Array | None,
        d4_t: jax.Array | None,
        use_rope_i: bool,
    ) -> jax.Array:
        xn = _norm_lw(x_in, lw["ln_1.weight"], lw.get("ln_1.bias"))
        qkv = _linear(xn, lw["attn.c_attn.weight"], lw.get("attn.c_attn.bias"), compute_dtype)
        q_u, k_u, v_b = jnp.split(qkv, 3, axis=-1)
        shp = (bs, t_q, n_heads, head_dim)
        q_u = q_u.reshape(shp).transpose(0, 2, 1, 3)
        k_u = k_u.reshape(shp).transpose(0, 2, 1, 3)
        v_b = v_b.reshape(shp).transpose(0, 2, 1, 3)

        if use_rope_i:
            q_r = apply_rope_with_positions_jax(q_u, pos_ids_b, head_dim, cfg_b.rope_theta, cfg_b.rope_traditional, pre_rope_b)
            k_r = apply_rope_with_positions_jax(k_u, pos_ids_b, head_dim, cfg_b.rope_theta, cfg_b.rope_traditional, pre_rope_b)
        else:
            q_r, k_r = q_u, k_u

        if use_bridge:
            assert bw is not None and mask_b_loc_4d is not None
            q_loc = q_r.astype(compute_dtype).reshape(bs, n_heads, n_b, slot_len, head_dim)
            k_loc = k_r.astype(compute_dtype).reshape(bs, n_heads, n_b, slot_len, head_dim)
            v_loc = v_b.astype(compute_dtype).reshape(bs, n_heads, n_b, slot_len, head_dim)
            m_tot = bs * n_heads * n_b
            sl_skm = _vpu_local_qk_skm(q_loc, k_loc, scale)
            mb_skm = (
                jnp.broadcast_to(mask_b_loc_4d, (bs, n_heads, n_b, slot_len, slot_len))
                .reshape(m_tot, slot_len, slot_len)
                .transpose(1, 2, 0)
            )
            a_skm = jax.nn.softmax(jnp.where(mb_skm, sl_skm, jnp.float32(-1e9)), axis=1)
            y_self = _vpu_local_av_skm(a_skm, v_loc, compute_dtype).reshape(bs, n_heads, t_q, head_dim).astype(compute_dtype)
            y_cross = _bridge_forward_cross_layer_jax(
                q_u, k_c, v_c, allow_a_v, bw, cfg, scale, c_b, n_b, slot_len, compute_dtype, remat=remat
            )
            y = y_self + y_cross
        else:
            y = _tower_b_vmem_qchunk16_attn_jax(
                q_r,
                k_r,
                v_b,
                k_c,
                v_c,
                c_b,
                d4_b,
                d4_t,
                allow_a_v,
                mask_b_v,
                bs_k=bs_k,
                n_views=n_views,
                n_b=n_b,
                slot_len=slot_len,
                seq_len=seq_len,
                scale=scale,
                use_d4=use_d4,
                remat=remat,
                compute_dtype=compute_dtype,
            )

        attn_out = _linear(
            y.transpose(0, 2, 1, 3).reshape(bs, t_q, d_model),
            lw["attn.c_proj.weight"],
            lw.get("attn.c_proj.bias"),
            compute_dtype,
        )
        h = x_in + attn_out
        return h + _mlp_lw(_norm_lw(h, lw["ln_2.weight"], lw.get("ln_2.bias")), lw)

    mlp_sufs = (
        ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
        if cfg_b.mlp == "swiglu"
        else ("mlp.c_fc.weight", "mlp.c_proj.weight")
    )
    base_sufs = ("ln_1.weight", "attn.c_attn.weight", "attn.c_proj.weight", "ln_2.weight") + mlp_sufs
    has_any_bias = any(f"tower_b.transformer.h.0.{k}" in params_b for k in ("ln_1.bias", "ln_2.bias", "attn.c_attn.bias", "attn.c_proj.bias", "mlp.gate_proj.bias", "mlp.c_fc.bias"))
    can_scan = (cfg_b.positional in ("none", "rope")) and (not has_any_bias)

    if can_scan:
        stacked_lw = {
            s: jnp.stack([params_b[f"tower_b.transformer.h.{i}.{s}"] for i in range(cfg_b.n_layers)], axis=0)
            for s in base_sufs
        }
        ks = jnp.stack([kv_a[i]["k"] for i in range(cfg_b.n_layers)], axis=0)
        vs = jnp.stack([kv_a[i]["v"] for i in range(cfg_b.n_layers)], axis=0)
        has_cb = (use_d4 or cfg.bridge_mode == "b2_r64_d4") and ("c_blk" in kv_a[0])
        cbs = (
            jnp.stack([kv_a[i]["c_blk"] for i in range(cfg_b.n_layers)], axis=0)
            if has_cb
            else jnp.zeros((cfg_b.n_layers, 1), dtype=jnp.float32)
        )
        d4b = params_b["d4_u_beta"] if use_d4 else jnp.zeros((cfg_b.n_layers, 1), dtype=jnp.float32)
        d4t = params_b["d4_u_tau"] if use_d4 else jnp.zeros((cfg_b.n_layers, 1), dtype=jnp.float32)
        if use_bridge:
            b_sufs = ("gamma_k", "gamma_v", "a_k", "b_k", "a_v", "b_v", "alpha") + (
                ("u_dil", "u_tau") if cfg.bridge_mode == "b2_r64_d4" else ()
            )
            stacked_bw: Any = {
                s: jnp.stack([params_b[f"bridges.{i}.{s}"] for i in range(cfg_b.n_layers)], axis=0)
                for s in b_sufs
            }
        else:
            stacked_bw = jnp.zeros((cfg_b.n_layers, 1), dtype=jnp.float32)
        use_rope_all = cfg_b.positional == "rope"

        def _scan_body_fn(xc, lw_i, bw_i, ki, vi, cbi, dbi, dti):
            return _block_core(
                xc,
                lw_i,
                bw_i if use_bridge else None,
                ki,
                vi,
                cbi if has_cb else None,
                dbi if use_d4 else None,
                dti if use_d4 else None,
                use_rope_all,
            )

        step_fn = jax.checkpoint(_scan_body_fn) if remat else _scan_body_fn
        x, _ = jax.lax.scan(
            lambda xc, it: (step_fn(xc, *it), None),
            x,
            (stacked_lw, stacked_bw, ks, vs, cbs, d4b, d4t),
            unroll=1,
        )
    else:
        all_opt_sufs = base_sufs + (
            "ln_1.bias", "ln_2.bias", "attn.c_attn.bias", "attn.c_proj.bias",
            "mlp.gate_proj.bias", "mlp.up_proj.bias", "mlp.down_proj.bias", "mlp.c_fc.bias", "mlp.c_proj.bias",
        )
        for i in range(cfg_b.n_layers):
            pref = f"tower_b.transformer.h.{i}"
            lw_i = {s: params_b[f"{pref}.{s}"] for s in all_opt_sufs if f"{pref}.{s}" in params_b}
            bw_i = None
            if use_bridge:
                b_sufs = ("gamma_k", "gamma_v", "a_k", "b_k", "a_v", "b_v", "alpha") + (
                    ("u_dil", "u_tau") if cfg.bridge_mode == "b2_r64_d4" else ()
                )
                bw_i = {s: params_b[f"bridges.{i}.{s}"] for s in b_sufs}
            use_rope_i = cfg_b.layer_uses_rope(i)
            cb_i = kv_a[i].get("c_blk")
            db_i = params_b["d4_u_beta"][i] if use_d4 else None
            dt_i = params_b["d4_u_tau"][i] if use_d4 else None

            def _blk_fn(xc, lw_, bw_, kc_, vc_, cb_, db_, dt_, _ur=use_rope_i):
                return _block_core(xc, lw_, bw_, kc_, vc_, cb_, db_, dt_, _ur)

            fn_i = jax.checkpoint(_blk_fn) if remat else _blk_fn
            x = fn_i(x, lw_i, bw_i, kv_a[i]["k"], kv_a[i]["v"], cb_i, db_i, dt_i)

    x = _apply_norm(x, params_b, "tower_b.transformer.ln_f", cfg_b)
    if is_opt2c:
        x = x.reshape(bs, n_b, slot_len, d_model)[:, :, :block_size, :].reshape(bs, seq_len, d_model)
    return x


def _chunked_clamped_ce_loss_jax(
    hidden: jax.Array,
    targets: jax.Array,
    wte_b_vreal: jax.Array,
    compute_dtype: Any,
    remat: bool = True,
    max_chunk_tokens: int = 1024,
    v_real: int | None = None,
) -> jax.Array:
    """Compute exact FP32 real-vocab CE in bounded-HBM chunks (`remat4x_50304`, exact 0.0 grad on `[v_real:]`).

    Supports:
      - 3D dense `(bs, L, d_m)` -> `(bs, L)` (scans 1 sequence/chunk, e.g. Case B Stage-1 AR).
      - 2D gathered supervised `(K_sup, d_m)` -> `(K_sup,)` (scans `<= max_chunk_tokens`/chunk).
    """
    v_pad = int(wte_b_vreal.shape[0])
    need_v_mask = (v_real is not None) and (int(v_real) < v_pad)
    v_mask = (jnp.arange(v_pad, dtype=jnp.int32) < int(v_real))[None, :] if need_v_mask else None

    def _chunk_ce(h_blk: jax.Array, tgt_blk: jax.Array, w_mat: jax.Array) -> jax.Array:
        hd = h_blk.astype(compute_dtype)
        wd = w_mat.astype(compute_dtype)
        logits = jnp.einsum("ld,vd->lv", hd, wd, preferred_element_type=jnp.float32)
        if v_mask is not None:
            logits = jnp.where(v_mask, logits, jnp.float32(-jnp.inf))
        log_z = jax.scipy.special.logsumexp(logits, axis=-1)
        tgt_l = jnp.take_along_axis(logits, tgt_blk[:, None], axis=-1).squeeze(-1)
        return log_z - tgt_l

    fn = jax.checkpoint(_chunk_ce) if remat else _chunk_ce

    if hidden.ndim == 3:
        def _scan_body(carry: Any, pair: tuple[jax.Array, jax.Array]) -> tuple[Any, jax.Array]:
            h_s, t_s = pair
            return carry, fn(h_s, t_s, wte_b_vreal)

        _, ce_all = jax.lax.scan(_scan_body, None, (hidden, targets))
        return ce_all

    if hidden.ndim != 2:
        raise ValueError(f"Expected 2D or 3D hidden, got shape {hidden.shape}")

    k_tot, d_m = hidden.shape
    if k_tot <= max_chunk_tokens:
        return fn(hidden, targets, wte_b_vreal)

    c_len = k_tot
    for cand in (max_chunk_tokens, 1024, 512, 256, 128, 64):
        if cand <= max_chunk_tokens and k_tot % cand == 0:
            c_len = cand
            break
    if c_len == k_tot:
        return fn(hidden, targets, wte_b_vreal)

    n_chunks = k_tot // c_len
    h_chunks = hidden.reshape(n_chunks, c_len, d_m)
    t_chunks = targets.reshape(n_chunks, c_len)

    def _scan_flat(carry: Any, pair: tuple[jax.Array, jax.Array]) -> tuple[Any, jax.Array]:
        h_c, t_c = pair
        return carry, fn(h_c, t_c, wte_b_vreal)

    _, ce_chunks = jax.lax.scan(_scan_flat, None, (h_chunks, t_chunks))
    return ce_chunks.reshape(k_tot)


def apply_plausible_cdlm_on_device_jax(
    z_in: jax.Array,
    h_a: jax.Array,
    wte_a_vreal: jax.Array,
    corr_prev_flat: jax.Array,
    corr_z_flat: jax.Array,
    corr_orig: jax.Array,
    corr_pick: jax.Array,
    corr_valid: jax.Array,
    compute_dtype: Any,
    *,
    v_real: int | None = None,
) -> jax.Array:
    """100% static-shape `50304`-aligned on-device `80%` frozen Tower-A Top-5 corruption + Index-0 sentinel fix."""
    d_m = h_a.shape[-1]
    h_sel = h_a.reshape(-1, d_m)[corr_prev_flat].astype(compute_dtype)
    l_sel = jnp.einsum("kd,vd->kv", h_sel, wte_a_vreal.astype(compute_dtype), preferred_element_type=jnp.float32)
    v_pad = int(wte_a_vreal.shape[0])
    if v_real is not None and int(v_real) < v_pad:
        l_sel = jnp.where((jnp.arange(v_pad, dtype=jnp.int32) < int(v_real))[None, :], l_sel, jnp.float32(-jnp.inf))
    _, top6 = jax.lax.top_k(l_sel, k=6)  # (K_cap, 6)

    # Filter out original token cleanly without dynamic shapes:
    # If orig is at rank r in top6, shift ranks >= r by +1 (guaranteed 5 wrong tokens in top6!)
    is_orig = top6 == corr_orig[:, None]
    any_orig = jnp.any(is_orig, axis=-1)
    orig_pos = jnp.argmax(is_orig, axis=-1)
    eff_rank = jnp.where(any_orig & (corr_pick >= orig_pos), corr_pick + 1, corr_pick)
    chosen = jnp.take_along_axis(top6, eff_rank[:, None], axis=-1).squeeze(-1).astype(jnp.int32)

    # Dummy sentinel slot at index N guarantees padded rows (corr_valid=False, corr_z_flat=0) never clobber token 0!
    z_flat = z_in.reshape(-1)
    n_tot = z_flat.shape[0]
    safe_idx = jnp.where(corr_valid, corr_z_flat, jnp.int32(n_tot))
    z_pad = jnp.concatenate([z_flat, jnp.zeros((1,), dtype=z_flat.dtype)], axis=0)
    return z_pad.at[safe_idx].set(chosen)[:n_tot].reshape(z_in.shape)


def compute_stage1_cm_loss_jax(
    trainable_params: dict[str, jax.Array],
    frozen_params_a: dict[str, jax.Array],
    cfg: TwoTowerConfig,
    dct_phi: jax.Array | None,
    mb: dict[str, jax.Array],
    block_size: int,
    *,
    cdlm_lambda: float = 0.5,
    use_prerope_reindex: bool = True,
    apply_plausible: bool = True,
    remat: bool = True,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """Exact Stage-1 Exact-Count CM + Calibrated Plausible CDLM microbatch loss."""
    a_out = tower_a_prefill_safe_jax(
        frozen_params_a,
        cfg.tower_a,
        mb["a_in"],
        mb["doc_u"],
        mb["val_u"],
        mb["chunk_id"],
        mb["is_spliced"],
        block_size=block_size,
        use_prerope_reindex=use_prerope_reindex,
        return_logits=False,
        compute_dtype=compute_dtype,
    )
    kv_u = jax.lax.stop_gradient(a_out["kv"])
    z_in = mb["z_in"]
    if apply_plausible:
        wte_a_full = frozen_params_a["transformer.wte.weight"]
        z_in = jax.lax.stop_gradient(
            apply_plausible_cdlm_on_device_jax(
                z_in,
                jax.lax.stop_gradient(a_out["hidden"]),
                wte_a_full,
                mb["corr_prev_flat"],
                mb["corr_z_flat"],
                mb["corr_orig"],
                mb["corr_pick"],
                mb["corr_valid"],
                compute_dtype=compute_dtype,
                v_real=cfg.v_real,
            )
        )

    # Pass unique-sequence `kv_u` directly (zero-copy sharing across the 2 CM views!)
    a_anchor = mb["a_in_2"] if cfg.logit_mode == "option2c" else None
    hidden = tower_b_forward_blocks_hidden_jax(
        trainable_params,
        cfg,
        dct_phi,
        z_in,
        kv_u,
        mb["d_all"],
        mb["v_all"],
        block_size=block_size,
        a_in_anchor=a_anchor,
        causal_in_block=False,
        remat=remat,
        compute_dtype=compute_dtype,
    )
    w_out_full = (
        trainable_params["tower_b.lm_head.weight"]
        if not cfg.tower_b.tie_word_embeddings
        else trainable_params["tower_b.transformer.wte.weight"]
    )
    if "sup_flat_idx" in mb:
        d_m = hidden.shape[-1]
        h_sup = hidden.reshape(-1, d_m)[mb["sup_flat_idx"]]
        ce_sup = _chunked_clamped_ce_loss_jax(
            h_sup, mb["sup_targets"], w_out_full, compute_dtype, remat=remat, v_real=cfg.v_real
        )
        mw = mb["sup_mask_w"]
        cw = mb["sup_corr_w"]
        l_mask = jnp.sum(ce_sup * mw) / (jnp.sum(mw) + 1e-8)
        n_c = jnp.sum(cw)
        l_corr = jnp.where(n_c > 0.0, jnp.sum(ce_sup * cw) / (n_c + 1e-8), jnp.float32(0.0))
        return l_mask + float(cdlm_lambda) * l_corr

    ce_all = _chunked_clamped_ce_loss_jax(
        hidden, mb["x_all"], w_out_full, compute_dtype, remat=remat, v_real=cfg.v_real
    )
    mw = mb["mask_w"]
    cw = mb["corr_w"]
    l_mask = jnp.sum(ce_all * mw) / (jnp.sum(mw) + 1e-8)
    n_c = jnp.sum(cw)
    l_corr = jnp.where(n_c > 0.0, jnp.sum(ce_all * cw) / (n_c + 1e-8), jnp.float32(0.0))
    return l_mask + float(cdlm_lambda) * l_corr


def compute_case_b_ar_loss_jax(
    trainable_bridges: dict[str, jax.Array],
    frozen_tower_b: dict[str, jax.Array],
    frozen_params_a: dict[str, jax.Array],
    cfg: TwoTowerConfig,
    mb: dict[str, jax.Array],
    block_size: int,
    *,
    remat: bool = True,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """Exact Case B Stage-1 Parallel 64-Block Causal AR warm-start loss (Tower A & B frozen)."""
    a_out = tower_a_prefill_safe_jax(
        frozen_params_a,
        cfg.tower_a,
        mb["x"],
        mb["doc"],
        mb["val"],
        mb["chunk_id"],
        mb["is_spliced"],
        block_size=block_size,
        use_prerope_reindex=False,
        return_logits=False,
        compute_dtype=compute_dtype,
    )
    kv_a = jax.lax.stop_gradient(a_out["kv"])
    merged_b = {**frozen_tower_b, **trainable_bridges}
    hidden = tower_b_forward_blocks_hidden_jax(
        merged_b,
        cfg,
        None,
        mb["x"],
        kv_a,
        mb["doc"],
        mb["val"],
        block_size=block_size,
        a_in_anchor=None,
        causal_in_block=True,
        remat=remat,
        compute_dtype=compute_dtype,
    )
    w_out_full = frozen_tower_b["tower_b.transformer.wte.weight"]
    ce_all = _chunked_clamped_ce_loss_jax(
        hidden, mb["targets"], w_out_full, compute_dtype, remat=remat, v_real=cfg.v_real
    )
    sw = mb["sup_w"]
    return jnp.sum(ce_all * sw) / (jnp.sum(sw) + 1e-8)


# =============================================================================
# 4. Model Init, Parameter Groups, Optax Optimizer & Exact `.safetensors` Export
# =============================================================================

def export_dtype_for_key(name: str) -> Any:
    """Exact match to `trainer.py:_model_dtype_for_key` (`BF16` trunk + `FP32` sensitive scalars)."""
    if any(
        tok in name
        for tok in ("d4_u_beta", "d4_u_tau", "dct_slot", "slot_emb", ".alpha", ".u_dil", ".u_tau", ".gamma_k", ".gamma_v")
    ):
        return jnp.float32
    return jnp.bfloat16


def load_royer_pretrained_jax(repo_or_path: str | pathlib.Path) -> tuple[dict[str, np.ndarray], SmallTransformerConfig]:
    from safetensors.numpy import load_file

    path = pathlib.Path(repo_or_path)
    if not (path / "config.json").is_file():
        from huggingface_hub import snapshot_download

        path = pathlib.Path(
            snapshot_download(str(repo_or_path), allow_patterns=["config.json", "model.safetensors"])
        )
    raw_cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if raw_cfg.get("format") != "dilution-attention/1":
        raise ValueError(f"Unsupported format: {raw_cfg.get('format')!r}")
    cfg = SmallTransformerConfig.from_royer_config(raw_cfg)
    raw_sd = load_file(str(path / "model.safetensors"))
    sd = {k: np.asarray(v, dtype=np.float32) for k, v in raw_sd.items()}
    return sd, cfg


def init_twotower_params_np(
    cfg: TwoTowerConfig,
    sd_a: dict[str, np.ndarray],
    sd_b: dict[str, np.ndarray],
    *,
    seed: int = 1337,
    case_b_warm_ckpt: str = "",
    case_b_stage1_ar: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Initialize `(frozen_a, frozen_b_for_stage1_ar, trainable_fp32)` with exact MLX keys."""
    rng = np.random.default_rng(seed)
    frozen_a = {k: np.asarray(v, dtype=np.float32) for k, v in sd_a.items()}
    tower_b_all = {f"tower_b.{k}": np.asarray(v, dtype=np.float32) for k, v in sd_b.items()}

    extra: dict[str, np.ndarray] = {}
    slot_cap = cfg.max_block_size + (1 if cfg.logit_mode == "option2c" else 0)
    if cfg.slot_mode == "dct_resid":
        extra["dct_slot.w_slot"] = (rng.standard_normal((slot_cap, cfg.tower_b.d_model)) * 0.02).astype(np.float32)
        extra["dct_slot.delta"] = np.zeros((slot_cap, cfg.tower_b.d_model), dtype=np.float32)
    elif cfg.slot_mode == "naive":
        extra["slot_emb"] = (rng.standard_normal((slot_cap, cfg.tower_b.d_model)) * 0.02).astype(np.float32)

    if cfg.dilution_mode == "d4" and cfg.bridge_mode == "none":
        extra["d4_u_beta"] = np.full(
            (cfg.tower_b.n_layers, cfg.tower_b.n_heads), math.log(math.e - 1.0), dtype=np.float32
        )
        extra["d4_u_tau"] = np.full(
            (cfg.tower_b.n_layers, cfg.tower_b.n_heads), math.log(float(cfg.d4_tau_init)), dtype=np.float32
        )

    if cfg.bridge_mode in ("b2_r64_d0", "b2_r64_d4"):
        d_a, h_a, d_ha = cfg.tower_a.d_model, cfg.tower_a.n_heads, cfg.tower_a.head_dim
        d_b, h_b = cfg.tower_b.d_model, cfg.tower_b.n_heads
        rank = cfg.bridge_rank
        std_a = 1.0 / math.sqrt(float(d_a))
        std_b = 1.0 / math.sqrt(float(rank))
        use_cross_d4 = cfg.bridge_mode == "b2_r64_d4"
        base_u = _inv_softplus(1.0 / float(h_a))
        for i in range(cfg.tower_b.n_layers):
            bp = f"bridges.{i}"
            g_shape = (1, h_a, 1, d_ha) if cfg.bridge_norm_mode == "pre_head_rms" else (1, h_a, 1, 1)
            extra[f"{bp}.gamma_k"] = np.ones(g_shape, dtype=np.float32)
            extra[f"{bp}.gamma_v"] = np.ones(g_shape, dtype=np.float32)
            extra[f"{bp}.a_k"] = (rng.standard_normal((d_a, rank)) * std_a).astype(np.float32)
            extra[f"{bp}.b_k"] = (rng.standard_normal((rank, d_b)) * std_b).astype(np.float32)
            extra[f"{bp}.a_v"] = (rng.standard_normal((d_a, rank)) * std_a).astype(np.float32)
            extra[f"{bp}.b_v"] = (rng.standard_normal((rank, d_b)) * std_b).astype(np.float32)
            extra[f"{bp}.alpha"] = np.zeros((1, h_b, 1, 1), dtype=np.float32)
            if use_cross_d4:
                extra[f"{bp}.u_dil"] = (
                    np.full((h_b, h_a), base_u, dtype=np.float32)
                    + (rng.standard_normal((h_b, h_a)) * 0.01).astype(np.float32)
                )
                extra[f"{bp}.u_tau"] = np.full((h_a,), math.log(0.25), dtype=np.float32)

    if (not case_b_stage1_ar) and case_b_warm_ckpt:
        wp = pathlib.Path(case_b_warm_ckpt).expanduser()
        if wp.is_file():
            from safetensors.flax import load_file as flax_load_file

            warm_sd = flax_load_file(str(wp))
            n_loaded = 0
            for k, v in warm_sd.items():
                if k in extra:
                    extra[k] = np.asarray(v, dtype=np.float32)
                    n_loaded += 1
            print(f"[case_b] Loaded warm-start bridge ({n_loaded} tensors) from {wp}", flush=True)

    if case_b_stage1_ar:
        return frozen_a, tower_b_all, extra
    return frozen_a, {}, {**tower_b_all, **extra}


def _param_group_label(name: str, arr: Any) -> str:
    if "dct_slot" in name or "slot_emb" in name:
        return "slot"
    if "d4_u_beta" in name or "d4_u_tau" in name:
        return "d4"
    if name.startswith("bridges."):
        if name.endswith(".alpha"):
            return "bridge_alpha"
        if any(name.endswith(sfx) for sfx in (".gamma_k", ".gamma_v", ".u_dil", ".u_tau")):
            return "bridge_norm_d4"
        return "bridge_ab"
    is_no_decay = (arr.ndim < 2) or (".ln_" in name) or ("norm" in name)
    return "backbone_nd" if is_no_decay else "backbone_2d"


def make_cosine_schedule_jax(total_steps: int, lr_peak: float, lr_min: float, warmup_steps: int):
    warm = float(max(warmup_steps, 1))
    rem = float(max(total_steps - warmup_steps, 1))

    def _sched(step: jax.Array) -> jax.Array:
        s = step.astype(jnp.float32)
        warm_lr = lr_peak * (s + 1.0) / warm
        prog = jnp.minimum(1.0, (s - float(warmup_steps)) / rem)
        cos_lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + jnp.cos(math.pi * prog))
        return jnp.where(s < float(warmup_steps), warm_lr, cos_lr)

    return _sched


def build_optax_optimizer(trainable_params: dict[str, Any], cfg: TrainConfig) -> tuple[optax.GradientTransformation, dict[str, Any]]:
    """Exact Optax replica of `trainer.py` per-group AdamW + global L2 grad clip `1.0`."""
    base_warm = max(1, int(round(cfg.total_steps * cfg.warmup_frac)))
    slot_peak = cfg.lr_backbone * cfg.lr_slot_mult

    group_specs = {
        "backbone_2d": (cfg.lr_backbone, cfg.lr_backbone * 0.05, cfg.weight_decay, base_warm),
        "backbone_nd": (cfg.lr_backbone, cfg.lr_backbone * 0.05, 0.0, base_warm),
        "slot": (slot_peak, slot_peak * 0.05, 0.0, base_warm),
        "d4": (cfg.lr_d4, cfg.lr_d4 * 0.05, 0.0, base_warm),
        "bridge_alpha": (cfg.lr_bridge_alpha, cfg.lr_bridge_alpha_min, 0.0, 5 if cfg.case_b_stage1_ar else base_warm),
        "bridge_norm_d4": (cfg.lr_bridge_ab, cfg.lr_bridge_ab_min, 0.0, 20 if cfg.case_b_stage1_ar else base_warm),
        "bridge_ab": (cfg.lr_bridge_ab, cfg.lr_bridge_ab_min, cfg.weight_decay, 20 if cfg.case_b_stage1_ar else base_warm),
    }

    transforms = {}
    scheds = {}
    for gname, (lr_p, lr_m, wd, warm) in group_specs.items():
        sched = make_cosine_schedule_jax(cfg.total_steps, lr_p, lr_m, warm)
        scheds[gname] = sched
        transforms[gname] = optax.adamw(
            learning_rate=sched,
            b1=cfg.beta1,
            b2=cfg.beta2,
            eps=cfg.eps,
            weight_decay=wd,
        )

    labels = {k: _param_group_label(k, v) for k, v in trainable_params.items()}
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.multi_transform(transforms, labels),
    )
    return tx, scheds


def save_mlx_compatible_ema_safetensors_jax(
    ema_host_fp32: dict[str, np.ndarray | jax.Array],
    out_path: pathlib.Path,
) -> pathlib.Path:
    """Save trainable EMA weights in exact `SmallTwoTowerMLX` keys & BF16/FP32 dtypes (no PyTorch!)."""
    from safetensors.flax import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_dict = {
        k: jnp.asarray(v, dtype=export_dtype_for_key(k))
        for k, v in ema_host_fp32.items()
    }
    save_file(save_dict, str(tmp_path))
    os.replace(tmp_path, out_path)
    return out_path


# =============================================================================
# 5. Mandatory Gate 0 Parity Check & Hugging Face Sync Helpers
# =============================================================================

def eval_gate0_tower_a_ar_nll_jax(
    params_a: dict[str, np.ndarray],
    cfg_a: SmallTransformerConfig,
    x_val: np.ndarray,
    doc_val: np.ndarray,
    valid_val: np.ndarray,
    *,
    batch_size: int = 8,
    block_size: int = 16,
    compute_dtype: Any = jnp.bfloat16,
) -> dict[str, float]:
    """Exact JAX port of `eval_suite.py:eval_e1a_tower_a_ar_nll` for Gate 0 (< 0.005 nats)."""
    dev0 = jax.local_devices()[0]
    pa_dev = jax.device_put({k: jnp.asarray(v, dtype=compute_dtype) for k, v in params_a.items()}, dev0)
    v_real = cfg_a.v_real
    n_seqs, seq_len = x_val.shape

    @jax.jit
    def _batch_ce(pa, xb, db, vb):
        bs = xb.shape[0]
        cid = jnp.zeros((bs, seq_len), dtype=jnp.int32)
        isp = jnp.zeros((bs,), dtype=jnp.bool_)
        out = tower_a_prefill_safe_jax(
            pa, cfg_a, xb, db, vb, cid, isp,
            block_size=block_size, return_logits=True, compute_dtype=compute_dtype,
        )
        logits = out["logits"][:, :-1, :v_real].astype(jnp.float32)
        tgts = xb[:, 1:]
        log_z = jax.scipy.special.logsumexp(logits, axis=-1)
        tgt_l = jnp.take_along_axis(logits, tgts[:, :, None], axis=-1).squeeze(-1)
        return log_z - tgt_l

    all_nll_sum = 0.0
    all_cnt = 0
    blk_nll_sum = 0.0
    blk_cnt = 0

    for start in range(0, n_seqs, batch_size):
        xb = x_val[start : start + batch_size]
        db = doc_val[start : start + batch_size]
        vb = valid_val[start : start + batch_size]
        bs = xb.shape[0]
        ce = np.asarray(
            _batch_ce(
                pa_dev,
                jax.device_put(xb, dev0),
                jax.device_put(db, dev0),
                jax.device_put(vb, dev0),
            ),
            dtype=np.float64,
        )

        ok = vb[:, :-1] & vb[:, 1:] & (db[:, :-1] == db[:, 1:])
        all_nll_sum += float(np.sum(ce[ok]))
        all_cnt += int(np.sum(ok))

        blk_ok = ok.copy()
        blk_ok[:, :block_size] = False
        for u in range(bs):
            for b in range(1, seq_len // block_size):
                bs_t = b * block_size
                for t in range(bs_t, min(bs_t + block_size, seq_len - 1)):
                    if blk_ok[u, t] and not bool(np.any(vb[u, :bs_t] & (db[u, :bs_t] == db[u, t]))):
                        blk_ok[u, t] = False
        blk_nll_sum += float(np.sum(ce[blk_ok]))
        blk_cnt += int(np.sum(blk_ok))

    del pa_dev
    return {
        "n_seqs": n_seqs,
        "ar_nll_all": round(all_nll_sum / max(all_cnt, 1), 5),
        "ar_nll_b_ge_1": round(blk_nll_sum / max(blk_cnt, 1), 5),
        "n_tokens_b_ge_1": blk_cnt,
    }


def _hf_api(token: str | None):
    if not token:
        return None
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import HfApi

    return HfApi(token=token)


def hf_ensure_repo(repo_id: str, token: str | None) -> None:
    api = _hf_api(token)
    if api is not None and repo_id:
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)


def hf_commit_files_safe(
    files: list[tuple[pathlib.Path, str]],
    repo_id: str,
    token: str | None,
    commit_message: str,
    *,
    max_retries: int = 3,
) -> bool:
    """Atomically commit all `(local_path, path_in_repo)` files to HF in ONE single Git commit."""
    api = _hf_api(token)
    if api is None or not repo_id:
        return False
    from huggingface_hub import CommitOperationAdd

    ops = [
        CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path))
        for local_path, repo_path in files
        if local_path.is_file()
    ]
    if not ops:
        return False

    names = ", ".join(op.path_in_repo for op in ops)
    for attempt in range(1, max(1, max_retries) + 1):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=commit_message,
            )
            print(f"[HF] Atomic commit ({len(ops)} files) -> {repo_id}: [{names}]", flush=True)
            return True
        except Exception as exc:
            if attempt < max_retries:
                backoff = 5 * attempt
                print(
                    f"[HF][WARN] Atomic commit attempt {attempt}/{max_retries} failed ({exc}); retrying in {backoff}s...",
                    flush=True,
                )
                time.sleep(backoff)
            else:
                print(f"[HF][WARN] Atomic commit failed after {max_retries} attempts ({names}): {exc}", flush=True)
    return False


def hf_upload_file_safe(
    local_path: pathlib.Path,
    path_in_repo: str,
    repo_id: str,
    token: str | None,
    commit_message: str,
) -> bool:
    return hf_commit_files_safe([(local_path, path_in_repo)], repo_id, token, commit_message)


def hf_squash_history_safe(
    repo_id: str,
    token: str | None,
    commit_message: str,
) -> bool:
    """Squash superseded multi-GB resume commits so private HF repo storage stays compact."""
    api = _hf_api(token)
    if api is None or not repo_id or not hasattr(api, "super_squash_history"):
        return False
    try:
        api.super_squash_history(repo_id=repo_id, repo_type="model", commit_message=commit_message)
        print(f"[HF] Squashed repo history -> {repo_id} ({commit_message})", flush=True)
        return True
    except Exception as exc:
        print(f"[HF][WARN] History squash skipped ({exc})", flush=True)
        return False


def hf_try_download_file(
    path_in_repo: str,
    repo_id: str,
    token: str | None,
    dst_dir: pathlib.Path,
) -> pathlib.Path | None:
    if not token or not repo_id:
        return None
    from huggingface_hub import hf_hub_download

    try:
        p = hf_hub_download(
            repo_id=repo_id,
            filename=path_in_repo,
            repo_type="model",
            token=token,
            local_dir=str(dst_dir),
        )
        return pathlib.Path(p)
    except Exception:
        return None


# =============================================================================
# 6. Cross-Topology Resume Checkpoint Serialization (Zero Pickle! Works 1 <-> 8 Chips)
# =============================================================================

def save_jax_resume_checkpoint(
    weights_path: pathlib.Path,
    meta_path: pathlib.Path,
    *,
    step_done: int,
    total_den_tokens: int,
    params_host: dict[str, np.ndarray],
    ema_host: dict[str, np.ndarray],
    opt_state_host: Any,
    packer: BlockAlignedDocPacker,
    rng: np.random.Generator,
    loss_history: list[dict[str, Any]],
) -> str:
    """Save cross-topology resume checkpoint with embedded `meta::step` + `ckpt_uuid` integrity guards."""
    from safetensors.numpy import save_file as np_save_file

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    opt_leaves, _ = jax.tree_util.tree_flatten(opt_state_host)
    pk_st = packer.state_dict()
    ckpt_uuid = uuid.uuid4().hex[:16]

    tensors: dict[str, np.ndarray] = {}
    for k, v in params_host.items():
        tensors[f"p::{k}"] = np.asarray(v, dtype=np.float32)
    for k, v in ema_host.items():
        tensors[f"e::{k}"] = np.asarray(v, dtype=np.float32)
    for idx, leaf in enumerate(opt_leaves):
        arr = np.asarray(leaf)
        tensors[f"opt::{idx}"] = arr
    # Integrity + compact binary packer_order (shrinks meta.json from ~3.8 MB -> < 50 KB!)
    tensors["meta::step"] = np.asarray([int(step_done)], dtype=np.int64)
    tensors["meta::packer_order"] = np.asarray(pk_st["order"], dtype=np.int32)

    tmp_w = weights_path.with_suffix(".safetensors.tmp")
    np_save_file(
        tensors,
        str(tmp_w),
        metadata={"step": str(int(step_done)), "ckpt_uuid": ckpt_uuid},
    )
    os.replace(tmp_w, weights_path)

    tmp_m = meta_path.with_suffix(".json.tmp")
    meta_payload = {
        "step": int(step_done),
        "ckpt_uuid": ckpt_uuid,
        "n_opt_leaves": len(opt_leaves),
        "total_den_tokens": int(total_den_tokens),
        "packer_cursor": int(pk_st["cursor"]),
        "packer_order_in_weights": True,
        "packer_rng_state": pk_st["rng_state"],
        "train_rng_state": rng.bit_generator.state,
        "loss_history": loss_history,
    }
    tmp_m.write_text(json.dumps(meta_payload), encoding="utf-8")
    os.replace(tmp_m, meta_path)
    return ckpt_uuid


def load_jax_resume_checkpoint(
    weights_path: pathlib.Path,
    meta_path: pathlib.Path,
    *,
    params_template: dict[str, np.ndarray],
    opt_state_template: Any,
    packer: BlockAlignedDocPacker,
    rng: np.random.Generator,
) -> tuple[int, int, dict[str, np.ndarray], dict[str, np.ndarray], Any, list[dict[str, Any]]]:
    from safetensors import safe_open
    from safetensors.numpy import load_file as np_load_file

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with safe_open(str(weights_path), framework="numpy") as f:
        header_meta = f.metadata() or {}
    tensors = np_load_file(str(weights_path))

    meta_step = int(meta["step"])
    # Verify step + UUID consistency whenever present (backward-compatible with legacy step-249 checkpoints!)
    if "meta::step" in tensors:
        w_step = int(np.asarray(tensors["meta::step"]).reshape(-1)[0])
        if w_step != meta_step:
            raise RuntimeError(
                f"TORN RESUME CHECKPOINT DETECTED: meta.json says step={meta_step} "
                f"but weights.safetensors has meta::step={w_step}!"
            )
    if "step" in header_meta and int(header_meta["step"]) != meta_step:
        raise RuntimeError(
            f"TORN RESUME CHECKPOINT DETECTED: meta.json says step={meta_step} "
            f"but safetensors header says step={header_meta['step']}!"
        )
    if "ckpt_uuid" in meta and "ckpt_uuid" in header_meta and meta["ckpt_uuid"] != header_meta["ckpt_uuid"]:
        raise RuntimeError(
            f"TORN RESUME CHECKPOINT DETECTED: meta.json uuid={meta['ckpt_uuid']} "
            f"!= weights header uuid={header_meta['ckpt_uuid']}!"
        )

    params = {k: np.asarray(tensors[f"p::{k}"], dtype=np.float32) for k in params_template}
    ema = {k: np.asarray(tensors[f"e::{k}"], dtype=np.float32) for k in params_template}

    tmpl_leaves, tmpl_def = jax.tree_util.tree_flatten(opt_state_template)
    if len(tmpl_leaves) != int(meta["n_opt_leaves"]):
        raise RuntimeError(
            f"Optax state leaf count mismatch: resume has {meta['n_opt_leaves']}, current has {len(tmpl_leaves)}"
        )
    restored_leaves = [
        jnp.asarray(tensors[f"opt::{idx}"], dtype=tmpl_leaves[idx].dtype)
        for idx in range(len(tmpl_leaves))
    ]
    opt_state = jax.tree_util.tree_unflatten(tmpl_def, restored_leaves)

    if "meta::packer_order" in tensors:
        packer_order = np.asarray(tensors["meta::packer_order"], dtype=np.int32)
    else:
        packer_order = np.asarray(meta["packer_order"], dtype=np.int32)

    packer.load_state_dict(
        {
            "order": packer_order,
            "cursor": int(meta["packer_cursor"]),
            "rng_state": meta["packer_rng_state"],
        }
    )
    rng.bit_generator.state = meta["train_rng_state"]
    return (
        meta_step,
        int(meta["total_den_tokens"]),
        params,
        ema,
        opt_state,
        list(meta.get("loss_history", [])),
    )


# =============================================================================
# 7. Multi-Chip `jax.pmap` Training Loop (Static Shapes + Async Prefetch + TimeGuard)
# =============================================================================

def _resolve_block_size(step_0idx: int, cfg: TrainConfig) -> int:
    if not cfg.block_schedule:
        return cfg.block_size
    cur = cfg.block_schedule[0][1]
    for s_start, b_val in cfg.block_schedule:
        if step_0idx >= s_start:
            cur = b_val
    return cur


def _replicate(tree: Any, devices: list[Any]) -> Any:
    """Version-proof (JAX 0.4–0.12+) replication onto `devices` along leading `pmap` axis 0."""
    n_dev = len(devices)
    mesh = jax.sharding.Mesh(np.array(devices), ("data",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))

    def _rep_leaf(x: Any) -> Any:
        arr = np.asarray(x)
        one_slice = arr[None, ...]
        per_dev = [jax.device_put(one_slice, d) for d in devices]
        return jax.make_array_from_single_device_arrays((n_dev,) + arr.shape, sharding, per_dev)

    return jax.tree_util.tree_map(_rep_leaf, tree)


def _unreplicate(tree: Any) -> Any:
    return jax.device_get(jax.tree_util.tree_map(lambda x: x[0], tree))


def train_twotower_tpu_jax(
    cfg_model: TwoTowerConfig,
    frozen_a_np: dict[str, np.ndarray],
    frozen_b_np: dict[str, np.ndarray],
    trainable_init_np: dict[str, np.ndarray],
    packer: BlockAlignedDocPacker,
    cfg: TrainConfig,
    *,
    out_dir: pathlib.Path,
    ema_filename: str,
    resume_prefix: str,
    hf_repo: str = "",
    hf_token: str | None = None,
    compute_dtype: Any = jnp.bfloat16,
    session_start_time: float | None = None,
) -> dict[str, Any]:
    """Run static-shape `jax.pmap` training (1 chip Colab <-> 8 chips Kaggle seamless resume)."""
    t_start = time.perf_counter()
    t_sess0 = t_start if session_start_time is None else session_start_time
    devices = jax.local_devices()
    n_dev = len(devices)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Auto-pick `micro_u` cleanly if `unique_seqs_per_step` isn't divisible by `n_dev * micro_u`
    micro_u = cfg.micro_batch_unique_per_dev
    while micro_u > 1 and (cfg.unique_seqs_per_step % (n_dev * micro_u) != 0):
        micro_u -= 1
    if cfg.unique_seqs_per_step % (n_dev * micro_u) != 0:
        raise ValueError(
            f"unique_seqs_per_step ({cfg.unique_seqs_per_step}) must be divisible by n_dev ({n_dev})"
        )
    accum_steps = cfg.unique_seqs_per_step // (n_dev * micro_u)

    rng = np.random.default_rng(cfg.seed + 17)
    tx, scheds = build_optax_optimizer(trainable_init_np, cfg)

    params_host = {k: np.asarray(v, dtype=np.float32) for k, v in trainable_init_np.items()}
    ema_host = {k: v.copy() for k, v in params_host.items()}
    opt_state_host = tx.init({k: jnp.asarray(v, dtype=jnp.float32) for k, v in params_host.items()})

    ema_path = out_dir / ema_filename
    res_w_path = out_dir / f"{resume_prefix}_weights.safetensors"
    res_m_path = out_dir / f"{resume_prefix}_meta.json"
    metrics_path = out_dir / f"{cfg.run_name}_metrics.jsonl"

    # Try downloading cross-topology resume state from HF if not already local
    if (not (res_w_path.is_file() and res_m_path.is_file())) and hf_repo and hf_token:
        dl_m = hf_try_download_file(f"resume/{res_m_path.name}", hf_repo, hf_token, out_dir / "_hf_dl")
        dl_w = hf_try_download_file(f"resume/{res_w_path.name}", hf_repo, hf_token, out_dir / "_hf_dl")
        if dl_m is not None and dl_w is not None and dl_m.is_file() and dl_w.is_file():
            os.replace(dl_m, res_m_path)
            os.replace(dl_w, res_w_path)
            print(f"[Resume] Downloaded JAX resume checkpoint from {hf_repo}", flush=True)

    start_step = 0
    total_den_tokens = 0
    loss_history: list[dict[str, Any]] = []
    if res_w_path.is_file() and res_m_path.is_file():
        start_step, total_den_tokens, params_host, ema_host, opt_state_host, loss_history = load_jax_resume_checkpoint(
            res_w_path,
            res_m_path,
            params_template=params_host,
            opt_state_template=opt_state_host,
            packer=packer,
            rng=rng,
        )
        if loss_history and not metrics_path.is_file():
            with metrics_path.open("w", encoding="utf-8") as mf:
                for rec_old in loss_history:
                    mf.write(json.dumps(rec_old) + "\n")
        print(
            f"[Resume:{cfg.run_name}] Resuming from step {start_step}/{cfg.total_steps} "
            f"({total_den_tokens:,} den-tok) on {n_dev} device(s)!",
            flush=True,
        )

    # Replicate parameters & optimizer states across all TPU chips
    frozen_a_rep = _replicate({k: jnp.asarray(v, dtype=compute_dtype) for k, v in frozen_a_np.items()}, devices)
    frozen_b_rep = _replicate({k: jnp.asarray(v, dtype=compute_dtype) for k, v in frozen_b_np.items()}, devices)
    params_rep = _replicate({k: jnp.asarray(v, dtype=jnp.float32) for k, v in params_host.items()}, devices)
    ema_rep = _replicate({k: jnp.asarray(v, dtype=jnp.float32) for k, v in ema_host.items()}, devices)
    opt_rep = _replicate(opt_state_host, devices)
    slot_cap = cfg_model.max_block_size + (1 if cfg_model.logit_mode == "option2c" else 0)
    dct_phi = jnp.asarray(build_dct2_basis_numpy(slot_cap), dtype=jnp.float32) if cfg_model.slot_mode == "dct_resid" else None
    dct_phi_rep = _replicate(dct_phi, devices) if dct_phi is not None else None

    del params_host, ema_host, opt_state_host
    gc.collect()

    n_trainable = sum(int(v.size) for v in trainable_init_np.values())
    print(
        f"[train:{cfg.run_name}] devices={n_dev} ({devices[0].platform}) dtype={compute_dtype} "
        f"steps={start_step}->{cfg.total_steps} trainable={n_trainable:,} "
        f"accum={accum_steps}x{micro_u}/dev logit={cfg_model.logit_mode} dil={cfg_model.dilution_mode} "
        f"slot={cfg_model.slot_mode} bridge={cfg_model.bridge_mode} plausible={cfg.cdlm_plausible_frac}",
        flush=True,
    )

    # Build cached `pmap` step function per unique static `block_size` (only 3 compilations total: B=4, 8, 16!)
    compiled_steps: dict[int, Any] = {}

    def _get_pmap_step(b_sz: int):
        if b_sz in compiled_steps:
            return compiled_steps[b_sz]

        def _single_dev_step(params, ema, opt_state, fa, fb, phi, step_arr, microbatches):
            def _mb_loss(p, mb):
                if cfg.case_b_stage1_ar:
                    return compute_case_b_ar_loss_jax(
                        p, fb, fa, cfg_model, mb, block_size=b_sz,
                        remat=cfg.remat, compute_dtype=compute_dtype,
                    )
                return compute_stage1_cm_loss_jax(
                    p, fa, cfg_model, phi, mb, block_size=b_sz,
                    cdlm_lambda=cfg.cdlm_lambda,
                    use_prerope_reindex=cfg.use_prerope_reindex,
                    apply_plausible=(cfg.cdlm_plausible_frac > 0.0),
                    remat=cfg.remat,
                    compute_dtype=compute_dtype,
                )

            val_and_grad = jax.value_and_grad(_mb_loss)

            if accum_steps == 1:
                mb0 = jax.tree_util.tree_map(lambda a: a[0], microbatches)
                loss_val, grads = val_and_grad(params, mb0)
            else:
                def _accum_body(carry, mb):
                    g_acc, l_acc = carry
                    lv, g = val_and_grad(params, mb)
                    g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g)
                    return (g_acc, l_acc + lv), None

                init_g = jax.tree_util.tree_map(jnp.zeros_like, params)
                (g_sum, l_sum), _ = jax.lax.scan(_accum_body, (init_g, jnp.float32(0.0)), microbatches)
                inv_acc = jnp.float32(1.0 / float(accum_steps))
                grads = jax.tree_util.tree_map(lambda g: g * inv_acc, g_sum)
                loss_val = l_sum * inv_acc

            # Sync across all chips (no-op overhead on 1 chip, exact mean on 8 chips!)
            grads = jax.lax.pmean(grads, axis_name="data")
            loss_val = jax.lax.pmean(loss_val, axis_name="data")

            grad_norm = optax.global_norm(grads)
            updates, new_opt_state = tx.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)

            s1 = step_arr.astype(jnp.float32) + 1.0
            beta_ema = jnp.minimum(jnp.float32(cfg.ema_max), (1.0 + s1) / (10.0 + s1))
            new_ema = jax.tree_util.tree_map(
                lambda e, p: beta_ema * e + (1.0 - beta_ema) * p, ema, new_params
            )
            return new_params, new_ema, new_opt_state, loss_val, grad_norm

        pstep = jax.pmap(
            _single_dev_step,
            axis_name="data",
            donate_argnums=(0, 1, 2),
        )
        compiled_steps[b_sz] = pstep
        return pstep

    def _build_sharded_step_batch(step_0idx: int, b_sz: int) -> dict[str, np.ndarray]:
        """Build `(n_dev, accum_steps, micro_u, ...)` host arrays from deterministic single-stream packer."""
        mbs: list[dict[str, np.ndarray]] = []
        n_total_mbs = n_dev * accum_steps
        for _ in range(n_total_mbs):
            x_np, doc_np, val_np = packer.sample_batch(micro_u)
            if cfg.case_b_stage1_ar:
                mb = prepare_case_b_ar_microbatch_static_np(
                    x_np,
                    doc_np,
                    val_np,
                    block_size=b_sz,
                    apply_copy_align=(step_0idx < cfg.copy_align_steps),
                    copy_align_prob=cfg.copy_align_prob,
                    rng=rng,
                )
            else:
                mb = prepare_stage1_microbatch_static_np(
                    x_np,
                    doc_np,
                    val_np,
                    block_size=b_sz,
                    v_real=cfg_model.v_real,
                    mask_id=cfg_model.mask_token_id,
                    eot_id=cfg_model.eot_id,
                    logit_mode=cfg_model.logit_mode,
                    p_splice=cfg.p_splice,
                    cdlm_alpha=cfg.cdlm_alpha,
                    cdlm_plausible_frac=cfg.cdlm_plausible_frac,
                    cdlm_clean_weight=cfg.cdlm_clean_weight,
                    cdlm_clean_subsample=cfg.cdlm_clean_subsample,
                    rng=rng,
                )
            mbs.append(mb)
        keys = mbs[0].keys()
        out = {}
        for k in keys:
            stacked = np.stack([m[k] for m in mbs], axis=0)  # (n_dev * accum_steps, ...)
            out[k] = stacked.reshape((n_dev, accum_steps) + stacked.shape[1:])
        return out

    def _stage_file(src: pathlib.Path, dst: pathlib.Path, *, copy_bytes: bool = False) -> pathlib.Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        if not copy_bytes:
            try:
                os.link(src, dst)
                return dst
            except OSError:
                pass
        shutil.copy2(src, dst)
        return dst

    upload_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    upload_fut: concurrent.futures.Future | None = None
    resume_uploads_done = 0

    def _wait_inflight_upload() -> None:
        nonlocal upload_fut
        if upload_fut is not None:
            try:
                upload_fut.result()
            finally:
                upload_fut = None

    def _run_staged_commit(
        stage_dir: pathlib.Path,
        files_to_commit: list[tuple[pathlib.Path, str]],
        commit_msg: str,
        *,
        do_squash: bool,
        squash_msg: str,
    ) -> bool:
        try:
            ok = hf_commit_files_safe(files_to_commit, hf_repo, hf_token, commit_msg)
            if ok and do_squash:
                hf_squash_history_safe(hf_repo, hf_token, squash_msg)
            return ok
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def _save_all(
        step_done: int,
        *,
        upload_resume: bool,
        reason: str,
        blocking: bool = False,
        extra_files: list[tuple[pathlib.Path, str]] | None = None,
        force_squash: bool = False,
    ) -> None:
        nonlocal upload_fut, resume_uploads_done
        # Ensure any previous background upload finished before writing/staging the next snapshot
        _wait_inflight_upload()

        p_h = _unreplicate(params_rep)
        e_h = _unreplicate(ema_rep)
        o_h = _unreplicate(opt_rep)
        save_mlx_compatible_ema_safetensors_jax(e_h, ema_path)
        save_jax_resume_checkpoint(
            res_w_path,
            res_m_path,
            step_done=step_done,
            total_den_tokens=total_den_tokens,
            params_host=p_h,
            ema_host=e_h,
            opt_state_host=o_h,
            packer=packer,
            rng=rng,
            loss_history=loss_history,
        )
        del p_h, e_h, o_h
        print(
            f"[ckpt:{cfg.run_name}] Saved step {step_done}/{cfg.total_steps} ({reason}) -> {ema_path.name}",
            flush=True,
        )
        if not (hf_repo and hf_token):
            return

        # Immutable step-tagged staging dir (0-byte hardlinks for atomic-replaced safetensors, byte-copy for appended metrics.jsonl)
        stage_dir = out_dir / f"_hf_stage_step{step_done}_{uuid.uuid4().hex[:6]}"
        files_to_commit: list[tuple[pathlib.Path, str]] = [
            (_stage_file(ema_path, stage_dir / ema_path.name, copy_bytes=False), ema_filename),
        ]
        if metrics_path.is_file():
            files_to_commit.append(
                (_stage_file(metrics_path, stage_dir / metrics_path.name, copy_bytes=True), f"logs/{metrics_path.name}")
            )
        include_resume = bool(upload_resume and step_done < cfg.total_steps)
        if include_resume:
            files_to_commit.append(
                (_stage_file(res_m_path, stage_dir / res_m_path.name, copy_bytes=False), f"resume/{res_m_path.name}")
            )
            files_to_commit.append(
                (_stage_file(res_w_path, stage_dir / res_w_path.name, copy_bytes=False), f"resume/{res_w_path.name}")
            )
            resume_uploads_done += 1
        if extra_files:
            for lp, rp in extra_files:
                if lp.is_file():
                    files_to_commit.append((_stage_file(lp, stage_dir / lp.name, copy_bytes=True), rp))

        do_squash = bool(
            force_squash
            or (include_resume and cfg.hf_squash_every_uploads > 0 and resume_uploads_done % cfg.hf_squash_every_uploads == 0)
        )
        commit_msg = (
            f"{cfg.run_name}: step {step_done}/{cfg.total_steps} ({reason}"
            f"{', +resume' if include_resume else ''})"
        )
        squash_msg = f"{cfg.run_name}: squash history at step {step_done}/{cfg.total_steps}"

        if blocking:
            ok = _run_staged_commit(stage_dir, files_to_commit, commit_msg, do_squash=do_squash, squash_msg=squash_msg)
            if ok:
                print(
                    f"[HF][SAFE TO CLOSE] Step {step_done}/{cfg.total_steps} atomically committed to {hf_repo}!",
                    flush=True,
                )
        else:
            print(
                f"[HF] Queued background atomic commit for step {step_done} "
                f"({len(files_to_commit)} files; TPU continuing immediately)...",
                flush=True,
            )
            upload_fut = upload_pool.submit(
                _run_staged_commit, stage_dir, files_to_commit, commit_msg, do_squash=do_squash, squash_msg=squash_msg
            )

    def _snapshot_stream_state() -> tuple[int, np.ndarray, dict[str, Any], dict[str, Any]]:
        return (
            int(packer._cursor),
            packer._order,  # never mutated in-place (replaced on wraparound)
            copy.deepcopy(packer.rng.bit_generator.state),
            copy.deepcopy(rng.bit_generator.state),
        )

    def _restore_stream_state(snap: tuple[int, np.ndarray, dict[str, Any], dict[str, Any]]) -> None:
        cur, order, pk_rng_st, tr_rng_st = snap
        packer._cursor = cur
        packer._order = order
        packer.rng.bit_generator.state = pk_rng_st
        rng.bit_generator.state = tr_rng_st

    step_den_toks = (
        cfg.unique_seqs_per_step * cfg.seq_len
        if cfg.case_b_stage1_ar
        else 2 * cfg.unique_seqs_per_step * cfg.seq_len
    )
    t_window = time.perf_counter()
    t_last_resume_upload = time.perf_counter()
    toks_window = 0
    stopped_for_time = False
    stopped_for_interrupt = False
    stopped_for_sentinel = False
    stop_sentinel_path = out_dir / "STOP_NOW"
    last_completed_step = start_step
    last_completed_stream_state = _snapshot_stream_state()
    prev_b_sz = -1

    # Overlap CPU NumPy batch preparation 1 step ahead with TPU execution!
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            next_fut = None
            if start_step < cfg.total_steps:
                b0 = _resolve_block_size(start_step, cfg)
                next_fut = pool.submit(_build_sharded_step_batch, start_step, b0)

            for step in range(start_step, cfg.total_steps):
                b_sz = _resolve_block_size(step, cfg)
                assert next_fut is not None
                batch_np = next_fut.result()
                # Exact packer/rng state right after preparing step `step` (= state for step `s1`)
                post_step_stream_state = _snapshot_stream_state()

                # Check whether we will pause/save on this step; only prefetch step+1 if continuing!
                s1 = step + 1
                now_t = time.perf_counter()
                hit_time_guard = cfg.max_hours > 0 and (now_t - t_sess0) >= cfg.max_hours * 3600.0
                hit_stop_sentinel = stop_sentinel_path.is_file()
                hit_periodic_step = cfg.checkpoint_every > 0 and s1 % cfg.checkpoint_every == 0
                hit_periodic_min = (
                    cfg.upload_resume_every_min > 0
                    and (now_t - t_last_resume_upload) >= cfg.upload_resume_every_min * 60.0
                )
                will_save_or_stop = (
                    (s1 == cfg.total_steps)
                    or hit_periodic_step
                    or hit_periodic_min
                    or hit_time_guard
                    or hit_stop_sentinel
                )
                # Note: wait to prefetch if saving so packer/rng state matches exact step_done!
                if (s1 < cfg.total_steps) and (not will_save_or_stop):
                    next_fut = pool.submit(_build_sharded_step_batch, s1, _resolve_block_size(s1, cfg))
                else:
                    next_fut = None

                if b_sz != prev_b_sz:
                    print(f"[XLA:{cfg.run_name}] Compiling/running static graph for block_size B={b_sz} (step {s1})...", flush=True)
                    prev_b_sz = b_sz

                pstep = _get_pmap_step(b_sz)
                step_rep = jnp.full((n_dev,), step, dtype=jnp.int32)
                params_rep, ema_rep, opt_rep, loss_rep, gnorm_rep = pstep(
                    params_rep, ema_rep, opt_rep, frozen_a_rep, frozen_b_rep, dct_phi_rep, step_rep, batch_np
                )

                total_den_tokens += step_den_toks
                toks_window += step_den_toks
                last_completed_step = s1
                last_completed_stream_state = post_step_stream_state

                should_log = (s1 == start_step + 1) or (s1 % cfg.log_every == 0) or (s1 == cfg.total_steps) or will_save_or_stop
                if should_log:
                    lv = float(np.asarray(loss_rep[0]))
                    gn = float(np.asarray(gnorm_rep[0]))
                    if not math.isfinite(lv) or not math.isfinite(gn):
                        raise RuntimeError(f"KILL CANARY: Non-finite loss ({lv}) or grad_norm ({gn}) at step {s1}")
                    dt_w = max(time.perf_counter() - t_window, 1e-6)
                    tps = toks_window / dt_w
                    lr_key = "bridge_alpha" if cfg.case_b_stage1_ar else "backbone_2d"
                    lr_now = float(scheds[lr_key](jnp.asarray(step, dtype=jnp.int32)))

                    rec: dict[str, Any] = {
                        "step": s1,
                        "den_tokens": total_den_tokens,
                        "B": b_sz,
                        "loss": round(lv, 5),
                        "grad_norm": round(gn, 4),
                        "tok_per_s": round(tps, 1),
                        "lr_backbone": round(lr_now, 8),
                        "elapsed_h": round((time.perf_counter() - t_sess0) / 3600.0, 3),
                        "n_devices": n_dev,
                    }
                    if "d4_u_beta" in params_rep and "d4_u_tau" in params_rep:
                        b_arr = np.asarray(jax.nn.softplus(params_rep["d4_u_beta"][0]))
                        t_arr = np.asarray(jnp.exp(jnp.clip(params_rep["d4_u_tau"][0], -6.0, 6.0)))
                        rec["d4_beta_mean"] = round(float(np.mean(b_arr)), 4)
                        rec["d4_beta_lt_005_frac"] = round(float(np.mean(b_arr < 0.05)), 4)
                        rec["d4_tau_mean"] = round(float(np.mean(t_arr)), 4)
                    if cfg_model.bridge_mode in ("b2_r64_d0", "b2_r64_d4"):
                        alphas = [
                            float(np.mean(np.abs(np.tanh(np.asarray(params_rep[f"bridges.{i}.alpha"][0])))))
                            for i in range(cfg_model.tower_b.n_layers)
                        ]
                        rec["mean_abs_tanh_alpha"] = round(float(np.mean(alphas)), 4)

                    loss_history.append(rec)
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                    print(f"[train:{cfg.run_name}] {rec}", flush=True)
                    t_window = time.perf_counter()
                    toks_window = 0

                # Re-check wall-clock after step execution for clean TimeGuard / sentinel exit
                now_after = time.perf_counter()
                hit_time_guard = hit_time_guard or (cfg.max_hours > 0 and (now_after - t_sess0) >= cfg.max_hours * 3600.0)
                hit_stop_sentinel = hit_stop_sentinel or stop_sentinel_path.is_file()

                if s1 < cfg.total_steps and (hit_time_guard or hit_stop_sentinel):
                    if next_fut is not None:
                        next_fut.result()
                        _restore_stream_state(last_completed_stream_state)
                    if hit_stop_sentinel:
                        stopped_for_sentinel = True
                        stop_sentinel_path.unlink(missing_ok=True)
                        print(
                            f"[StopSentinel] Detected {stop_sentinel_path} at step {s1}/{cfg.total_steps}. "
                            "Saving & atomically uploading resume checkpoint...",
                            flush=True,
                        )
                    else:
                        stopped_for_time = True
                        print(
                            f"[TimeGuard] Reached MAX_HOURS={cfg.max_hours}h at step {s1}/{cfg.total_steps}. "
                            "Saving & atomically uploading cross-topology resume checkpoint...",
                            flush=True,
                        )
                    break

                # Periodic non-blocking background checkpoint + atomic resume upload (step OR wall-clock trigger!)
                hit_periodic_min = hit_periodic_min or (
                    cfg.upload_resume_every_min > 0
                    and (now_after - t_last_resume_upload) >= cfg.upload_resume_every_min * 60.0
                )
                if s1 < cfg.total_steps and (hit_periodic_step or hit_periodic_min):
                    if next_fut is not None:
                        next_fut.result()
                        _restore_stream_state(last_completed_stream_state)
                        next_fut = None
                    do_up_res = hit_periodic_min or (cfg.upload_resume_every > 0 and s1 % cfg.upload_resume_every == 0)
                    _save_all(
                        s1,
                        upload_resume=do_up_res,
                        reason=("periodic_timer" if hit_periodic_min else "periodic"),
                        blocking=False,
                    )
                    if do_up_res:
                        t_last_resume_upload = time.perf_counter()
                    # Exclude local NVMe save latency (~3s) from next tok/s window
                    t_window = time.perf_counter()
                    toks_window = 0

                # If we deferred prefetching because of a periodic save, submit step+1 now
                if (s1 < cfg.total_steps) and (next_fut is None):
                    next_fut = pool.submit(_build_sharded_step_batch, s1, _resolve_block_size(s1, cfg))
    except KeyboardInterrupt:
        stopped_for_interrupt = True
        print(
            f"\n[Interrupt] Caught KeyboardInterrupt at step {last_completed_step}/{cfg.total_steps}. "
            "Restoring exact stream state & saving atomic resume checkpoint (please wait)...",
            flush=True,
        )
        _restore_stream_state(last_completed_stream_state)

    wall_s = round(time.perf_counter() - t_start, 2)
    completed = last_completed_step >= cfg.total_steps
    summary = {
        "run_name": cfg.run_name,
        "completed": completed,
        "last_step": last_completed_step,
        "total_steps": cfg.total_steps,
        "total_den_tokens": total_den_tokens,
        "trainable_params": n_trainable,
        "n_devices": n_dev,
        "wall_seconds_this_session": wall_s,
        "stopped_for_time": stopped_for_time,
        "stopped_for_sentinel": stopped_for_sentinel,
        "stopped_for_interrupt": stopped_for_interrupt,
        "ema_checkpoint": str(ema_path),
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
    }
    sum_path = out_dir / f"{cfg.run_name}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    try:
        if last_completed_step > start_step:
            exit_reason = (
                "interrupt"
                if stopped_for_interrupt
                else ("stop_sentinel" if stopped_for_sentinel else ("time_guard" if stopped_for_time else "final"))
            )
            _save_all(
                last_completed_step,
                upload_resume=(not completed),
                reason=exit_reason,
                blocking=True,
                extra_files=[(sum_path, f"logs/{sum_path.name}")],
                force_squash=completed,
            )
        elif stopped_for_interrupt:
            print(
                f"[Interrupt] Stopped before completing any new step past {start_step}; "
                "leaving existing checkpoint untouched.",
                flush=True,
            )
    finally:
        _wait_inflight_upload()
        upload_pool.shutdown(wait=True)

    return summary


# =============================================================================
# 8. High-Level Entrypoint (Called Directly Inside Colab/Kaggle TPU Notebook!)
# =============================================================================

def run_phase3_tpu(
    *,
    arm: str,
    hf_repo: str = "",
    hf_token: str | None = None,
    total_steps: int | None = None,
    n_train_shards: int = 5,
    micro_batch_per_dev: int = 4,
    max_hours: float = 8.0,
    run_gate0: bool = True,
    auto_case_b_warmstart: bool = True,
    case_b_warm_ckpt_local: str = "",
    case_b_warm_steps: int = 381,
    log_every: int = 25,
    checkpoint_every: int = 500,
    upload_resume_every: int = 1000,
    upload_resume_every_min: float = 20.0,
    hf_squash_every_uploads: int = 5,
    out_dir: str = "./twotower_tpu_out",
    seed: int = 1337,
    remat: bool = True,
) -> dict[str, Any]:
    """End-to-end press-play TPU runner (Gate 0 -> optional Case B warm-start -> Phase 3 arm)."""
    session_t0 = time.perf_counter()
    preset = ARM_PRESETS[arm]
    eff_steps = int(preset["default_steps"]) if total_steps is None else int(total_steps)
    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    devs = jax.local_devices()
    plat = devs[0].platform
    compute_dtype = jnp.bfloat16 if plat in ("tpu", "gpu") else jnp.float32
    print(f"=== Small-TwoTower JAX+Optax TPU Runner ({arm}) ===", flush=True)
    print(f"Devices: {len(devs)}x {devs[0].device_kind} ({plat}) | Compute dtype: {compute_dtype}", flush=True)
    print(f"Target steps: {eff_steps} ({eff_steps * 65536 / 1e6:.1f}M den-tok) | Max hours: {max_hours}h", flush=True)

    if hf_repo and hf_token:
        hf_ensure_repo(hf_repo, hf_token)
        print(f"HF Sync ENABLED -> {hf_repo} (private)", flush=True)
    else:
        print("HF Sync DISABLED -> saving locally only", flush=True)

    # Download FineWeb-Edu shards & Royer pretrained backbones
    val_u16 = open_llmc_uint16_shard(download_fineweb_shard(FINEWEB_VAL_SHARD))
    train_arrs = [
        np.asarray(open_llmc_uint16_shard(download_fineweb_shard(fineweb_train_shard_name(i))))
        for i in range(1, n_train_shards + 1)
    ]
    train_u16 = np.concatenate(train_arrs, axis=0)
    del train_arrs

    sd_a, cfg_a = load_royer_pretrained_jax(preset["repo_a"])
    if preset["repo_b"] == preset["repo_a"]:
        sd_b, cfg_b = sd_a, cfg_a
    else:
        sd_b, cfg_b = load_royer_pretrained_jax(preset["repo_b"])

    # Mandatory Gate 0 AR NLL parity check
    if run_gate0:
        print("[Gate 0] Running untuned Tower A AR NLL parity check (256 val seqs, seed=9999)...", flush=True)
        x_val, doc_val, valid_val = build_eval_batches(val_u16, n_seqs=256, seed=9999)
        g0 = eval_gate0_tower_a_ar_nll_jax(
            sd_a, cfg_a, x_val, doc_val, valid_val, batch_size=8, block_size=16, compute_dtype=compute_dtype
        )
        ref = GATE0_AR_NLL_REFS.get(preset["repo_a"])
        if ref is not None:
            diff = abs(g0["ar_nll_all"] - ref)
            print(f"[Gate 0] Measured ar_nll_all={g0['ar_nll_all']:.5f} vs Mac Studio ref={ref:.5f} (|diff|={diff:.5f})", flush=True)
            if diff >= 0.005:
                raise RuntimeError(f"GATE 0 PARITY FAILED: |diff|={diff:.5f} >= 0.005 nats!")
            print("[Gate 0] PASS (< 0.005 nats parity confirmed!)", flush=True)
        else:
            print(f"[Gate 0] Measured ar_nll_all={g0['ar_nll_all']:.5f} (no locked ref for {preset['repo_a']})", flush=True)
            if not (2.5 < g0["ar_nll_all"] < 3.5):
                raise RuntimeError(f"GATE 0 SANITY FAILED: {g0['ar_nll_all']}")
        (out_p / f"gate0_{arm}.json").write_text(json.dumps(g0, indent=2) + "\n", encoding="utf-8")

    # Case B: locate or auto-train 381-step Stage-1 AR warm-start bridge
    warm_ckpt_path = case_b_warm_ckpt_local
    if arm == "case_b":
        default_warm = out_p / "probe_b2_r256_d4_frozen_b_ema.safetensors"
        if (not warm_ckpt_path) and default_warm.is_file():
            warm_ckpt_path = str(default_warm)
        if (not warm_ckpt_path) and hf_repo and hf_token:
            dl_w = hf_try_download_file(
                "probe_b2_r256_d4_frozen_b_ema.safetensors", hf_repo, hf_token, out_p / "_hf_dl"
            )
            if dl_w is not None and dl_w.is_file():
                os.replace(dl_w, default_warm)
                warm_ckpt_path = str(default_warm)
                print(f"[case_b] Downloaded warm-start bridge from HF -> {default_warm}", flush=True)

        if (not warm_ckpt_path) and auto_case_b_warmstart:
            print(
                f"[case_b] Warm-start ckpt not found; running exact {case_b_warm_steps}-step "
                "Stage-1 Parallel 64-Block Causal AR warm-start first...",
                flush=True,
            )
            w_model_cfg = TwoTowerConfig(
                tower_a=cfg_a, tower_b=cfg_b, block_size=16, max_block_size=16,
                mask_token_id=cfg_b.mask_id, v_real=cfg_b.v_real, eot_id=cfg_b.eot_id,
                freeze_tower_a=True, logit_mode="unshifted", dilution_mode="d0",
                slot_mode="none", bridge_mode="b2_r64_d4", bridge_rank=256,
            )
            fa_w, fb_w, tr_w = init_twotower_params_np(w_model_cfg, sd_a, sd_b, seed=seed, case_b_stage1_ar=True)
            warm_packer = BlockAlignedDocPacker(train_u16, eot_id=GPT2_EOT_ID, v_real=GPT2_V_REAL, seq_len=1024, align=16, seed=seed)
            warm_tcfg = TrainConfig(
                run_name="probe_b2_r256_d4_frozen_b",
                total_steps=case_b_warm_steps,
                seq_len=1024,
                block_size=16,
                unique_seqs_per_step=64,
                micro_batch_unique_per_dev=max(2, micro_batch_per_dev * 2),
                complementary_masking=False,
                lr_backbone=1.0e-4,
                lr_bridge_alpha=1.0e-2,
                lr_bridge_alpha_min=5.0e-4,
                lr_bridge_ab=1.0e-3,
                lr_bridge_ab_min=1.0e-4,
                ema_max=0.990,
                seed=seed,
                log_every=25,
                checkpoint_every=200,
                upload_resume_every=200,
                upload_resume_every_min=upload_resume_every_min,
                hf_squash_every_uploads=hf_squash_every_uploads,
                max_hours=max_hours,
                remat=remat,
                case_b_stage1_ar=True,
                copy_align_steps=152,
                copy_align_prob=0.10,
            )
            w_sum = train_twotower_tpu_jax(
                w_model_cfg, fa_w, fb_w, tr_w, warm_packer, warm_tcfg,
                out_dir=out_p,
                ema_filename="probe_b2_r256_d4_frozen_b_ema.safetensors",
                resume_prefix="probe_b2_r256_d4_frozen_b_jax_resume",
                hf_repo=hf_repo,
                hf_token=hf_token,
                compute_dtype=compute_dtype,
                session_start_time=session_t0,
            )
            if not w_sum["completed"]:
                print("[case_b] Warm-start paused cleanly for TimeGuard; rerun to finish!", flush=True)
                return w_sum
            warm_ckpt_path = str(default_warm)

    # Build Phase 3 Flagship model & exact `run_phase3_flagship.py` block schedule
    tt_cfg = TwoTowerConfig(
        tower_a=cfg_a,
        tower_b=cfg_b,
        block_size=16,
        max_block_size=16,
        mask_token_id=cfg_b.mask_id,
        v_real=cfg_b.v_real,
        eot_id=cfg_b.eot_id,
        freeze_tower_a=True,
        logit_mode=preset["logit_mode"],
        dilution_mode=preset["dilution_mode"],
        slot_mode=preset["slot_mode"],
        bridge_mode=preset["bridge_mode"],
        bridge_rank=int(preset["bridge_rank"]),
        d4_tau_init=float(preset["d4_tau_init"]),
    )
    fa_np, fb_np, tr_np = init_twotower_params_np(
        tt_cfg, sd_a, sd_b, seed=seed, case_b_warm_ckpt=warm_ckpt_path, case_b_stage1_ar=False
    )
    del sd_a, sd_b
    gc.collect()

    s_b8 = max(1, int(round(eff_steps * 0.10)))
    s_b16 = max(s_b8 + 1, int(round(eff_steps * 0.30)))
    packer = BlockAlignedDocPacker(train_u16, eot_id=GPT2_EOT_ID, v_real=GPT2_V_REAL, seq_len=1024, align=16, seed=seed)

    tcfg = TrainConfig(
        run_name=f"phase3_{arm}_s1",
        total_steps=eff_steps,
        seq_len=1024,
        block_size=16,
        block_schedule=((0, 4), (s_b8, 8), (s_b16, 16)),
        unique_seqs_per_step=32,
        micro_batch_unique_per_dev=micro_batch_per_dev,
        complementary_masking=True,
        cdlm_alpha=0.1,
        cdlm_lambda=0.5,
        cdlm_clean_weight=1.0,
        cdlm_clean_subsample=0.25,
        cdlm_plausible_frac=float(preset["cdlm_plausible_frac"]),
        p_splice=0.5,
        use_prerope_reindex=True,
        lr_backbone=1.0e-4,
        lr_slot_mult=5.0,
        lr_d4=5.0e-4,
        lr_bridge_alpha=3.0e-4,
        lr_bridge_alpha_min=3.0e-5,
        lr_bridge_ab=2.0e-4,
        lr_bridge_ab_min=2.0e-5,
        ema_max=0.999,
        seed=seed,
        log_every=log_every,
        checkpoint_every=checkpoint_every,
        upload_resume_every=upload_resume_every,
        upload_resume_every_min=upload_resume_every_min,
        hf_squash_every_uploads=hf_squash_every_uploads,
        max_hours=max_hours,
        remat=remat,
    )

    return train_twotower_tpu_jax(
        tt_cfg, fa_np, fb_np, tr_np, packer, tcfg,
        out_dir=out_p,
        ema_filename=f"phase3_{arm}_stage1_ema.safetensors",
        resume_prefix=f"phase3_{arm}_stage1_jax_resume",
        hf_repo=hf_repo,
        hf_token=hf_token,
        compute_dtype=compute_dtype,
        session_start_time=session_t0,
    )
