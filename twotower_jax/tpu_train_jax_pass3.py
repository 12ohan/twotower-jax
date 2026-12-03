"""Small-TwoTower Track 1 Pure-JAX/XLA Pass 3 Speedups & Opt-In TPU Trainer.

100% Pure JAX + Optax (ZERO Pallas/Tokamax dependency — compatible with Kaggle TPU VM v5e-8
June 2025 `libtpu` + JAX 0.11.0 as well as Colab v5e-1 and GCP/TRC v5e/v6e JAX 0.12+).

Promotes all CPU-verified & adversarially audited Track 1 pure-JAX optimizations against
locked baseline `tpu_train_jax.py @ 5d53ace` while keeping `tpu_train_jax.py` untouched and
preserving exact `.safetensors` key-contract & mathematical parity:
  - T1-7:  1-line `DotAlgorithmPreset.BF16_BF16_F32` on `_chunked_clamped_ce_loss_pass3_jax`
           (eliminates slow `f32 x f32` LM-head backward GEMMs; exact `0.0` `[50257:]` grad).
  - T1-4/5/6: Tower A `jax.lax.scan(..., unroll=1)` across 24L (`return_stacked_kv=True`,
           eliminating the `1.41 GiB` `jnp.stack` transient) + VMEM-resident causal Q-tiled
           (`B_q=128`) Softmax (`arm1`/`arm2`, fixes `192 MiB` VMEM spill) and forward-only
           VMEM-tiled `DilutionAttention` (`arm3`/`case_b`, `-43.75%` causal FLOPs, exact FP32 `c_blk`).
  - T1-11: Standalone 1-line `stop_gradient(m_max)` fallback (`convert_reduce_fusion` fix).
  - T1-1:  Pure-JAX FlashAttention-2 `@jax.custom_vjp` (`exp2`/`log2`, saves ONLY `(O, lse2)`,
           explicitly skips frozen Tower A `dK_a`/`dV_a`, analytical FP32 `(H,)` D4 carry).
  - T1-2:  Anchor-Split 8-Band / 4-Band static causal `K`-slicing (`0.00%` MXU Q-padding on
           `option2c` real tokens + `-43.75%` / `-37.5%` prefix FLOPs) + pure-VPU FMA `fori_loop`
           local attention (0 tiny MXU `dot_general`, 0 `reduce`, 0 `dynamic_update_slice`).
  - T1-3:  Case B independent cross-attention FA2 `@jax.custom_vjp` (`compute_dkv=True` for
           trainable `dK_tilde`/`dV_tilde`, strict `alc_4d` double-`where` NaN guard on block 0).
  - T1-9:  Internal `checkpoint_name("attn_y", "attn_lse2")` inside `_fwd` + outer
           `save_only_these_names("attn_y", "attn_lse2")` (drops prefix GEMMs `7 -> 5/L`).
  - T1-8:  `jax.jit` + GSPMD (`NamedSharding` auto) + `vmap(per_chip_loss)` hoisting per-layer
           `%all-reduce` inside the 24L backward `while` loop (`0.00e+00` vs `pmap` parity).
  - T1-10: Opt-in JAX persistent compilation cache (`enable_persistent_compile_cache`).
  - Also adds the `"arm2_nope_option2c"` preset saving to its own distinct EMA/log paths
    (`phase3_arm2_nope_option2c_stage1_ema.safetensors`) for the exact 2x2 ablation.
"""

from __future__ import annotations

import concurrent.futures
import copy
from dataclasses import dataclass
import gc
import json
import math
import os
import pathlib
import shutil
import time
from typing import Any, Mapping
import uuid

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
import optax

try:
    from twotower_jax import tpu_train_jax as base
except ImportError:
    import tpu_train_jax as base  # type: ignore[no-redef]


LOG2E = float(1.0 / math.log(2.0))


# =============================================================================
# 1. Pass 3 Configuration & Extended Arm Presets
# =============================================================================

ARM_PRESETS_PASS3: dict[str, dict[str, Any]] = {
    **base.ARM_PRESETS,
    "arm2_nope_option2c": {
        "repo_a": "Royer-Research-Labs/softmax-209m-1k-nope-s1337",
        "repo_b": "Royer-Research-Labs/softmax-209m-1k-nope-s1337",
        "logit_mode": "option2c",
        "dilution_mode": "d0",
        "slot_mode": "dct_resid",
        "bridge_mode": "none",
        "bridge_rank": 64,
        "d4_tau_init": 0.05,
        "cdlm_plausible_frac": 0.80,
        "default_steps": 7629,  # 500M den-tok, isolated from canonical arm2_nope!
    },
}


@dataclass(frozen=True)
class Pass3Config:
    """Modular switchboard for Track 1 Pure-JAX/XLA Pass 3 rungs."""

    name: str = "r4_full_gspmd"
    ce_bf16_preset: bool = True                # T1-7
    tower_a_mode: str = "scan24_qtiled"        # "baseline" | "scan24_bhchunk" | "scan24_qtiled"
    tower_b_mode: str = "anchor_split_8band_fma"  # "baseline" | "stopgrad_mmax" | "fa2_qchunk16" | "anchor_split_4band_fma" | "anchor_split_8band_fma"
    case_b_fa2: bool = True                    # T1-3
    use_attn_io_remat: bool = True             # T1-9
    use_gspmd: bool = True                     # T1-8
    prevent_cse: bool = False                  # Prevent remat CSE barriers inside scan
    tower_a_bq: int = 128                      # VMEM tile for Tower A causal_qtiled
    k_align: int = 128                         # 128 for v5e, 256 for v6e

    @classmethod
    def from_preset(cls, preset: str) -> "Pass3Config":
        presets: dict[str, Pass3Config] = {
            "baseline": cls(
                name="baseline",
                ce_bf16_preset=False,
                tower_a_mode="baseline",
                tower_b_mode="baseline",
                case_b_fa2=False,
                use_attn_io_remat=False,
                use_gspmd=False,
                prevent_cse=True,
            ),
            "r1a_ce_bf16": cls(
                name="r1a_ce_bf16",
                ce_bf16_preset=True,
                tower_a_mode="baseline",
                tower_b_mode="baseline",
                case_b_fa2=False,
                use_attn_io_remat=False,
                use_gspmd=False,
            ),
            "r1b_tower_a": cls(
                name="r1b_tower_a",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="baseline",
                case_b_fa2=False,
                use_attn_io_remat=False,
                use_gspmd=False,
            ),
            "r2_stopgrad_mmax": cls(
                name="r2_stopgrad_mmax",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="stopgrad_mmax",
                case_b_fa2=False,
                use_attn_io_remat=False,
                use_gspmd=False,
            ),
            "r2_fa2_qchunk16": cls(
                name="r2_fa2_qchunk16",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="fa2_qchunk16",
                case_b_fa2=True,
                use_attn_io_remat=False,
                use_gspmd=False,
            ),
            "r2_fa2_4band_fma": cls(
                name="r2_fa2_4band_fma",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="anchor_split_4band_fma",
                case_b_fa2=True,
                use_attn_io_remat=False,
                use_gspmd=False,
            ),
            "r2_fa2_8band_fma": cls(
                name="r2_fa2_8band_fma",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="anchor_split_8band_fma",
                case_b_fa2=True,
                use_attn_io_remat=False,
                use_gspmd=False,
            ),
            "r3_4band_attn_io_remat": cls(
                name="r3_4band_attn_io_remat",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="anchor_split_4band_fma",
                case_b_fa2=True,
                use_attn_io_remat=True,
                use_gspmd=False,
            ),
            "r3_attn_io_remat": cls(
                name="r3_attn_io_remat",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="anchor_split_8band_fma",
                case_b_fa2=True,
                use_attn_io_remat=True,
                use_gspmd=False,
            ),
            "r4_4band_gspmd": cls(
                name="r4_4band_gspmd",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="anchor_split_4band_fma",
                case_b_fa2=True,
                use_attn_io_remat=True,
                use_gspmd=True,
            ),
            "r4_full_gspmd": cls(
                name="r4_full_gspmd",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="anchor_split_8band_fma",
                case_b_fa2=True,
                use_attn_io_remat=True,
                use_gspmd=True,
            ),
            "r4_qchunk16_gspmd": cls(
                name="r4_qchunk16_gspmd",
                ce_bf16_preset=True,
                tower_a_mode="scan24_qtiled",
                tower_b_mode="fa2_qchunk16",
                case_b_fa2=True,
                use_attn_io_remat=True,
                use_gspmd=True,
            ),
        }
        if preset not in presets:
            raise ValueError(f"Unknown Pass 3 preset {preset!r}. Available: {sorted(presets)}")
        return presets[preset]


def enable_persistent_compile_cache(cache_dir: str = "/kaggle/working/jax_cache") -> None:
    """Enable JAX persistent compilation cache (`T1-10`, safe across JAX 0.5-0.12+)."""
    if not cache_dir:
        return
    pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
    for k, v in (
        ("jax_compilation_cache_dir", cache_dir),
        ("jax_persistent_cache_min_entry_size_bytes", -1),
        ("jax_persistent_cache_min_compile_time_secs", 1.0),
        ("jax_persistent_cache_enable_xla_caches", "all"),
    ):
        try:
            jax.config.update(k, v)
        except Exception:
            pass


# =============================================================================
# 2. T1-7: Fixed BF16_BF16_F32 LM-Head CE & Plausible CDLM
# =============================================================================

def chunked_clamped_ce_loss_pass3_jax(
    hidden: jax.Array,
    targets: jax.Array,
    wte_b_vreal: jax.Array,
    compute_dtype: Any,
    remat: bool = True,
    max_chunk_tokens: int = 1024,
    v_real: int | None = None,
    *,
    ce_bf16_preset: bool = True,
    prevent_cse: bool = False,
) -> jax.Array:
    """Exact FP32 real-vocab CE (`remat4x_50304`) with `T1-7` `BF16_BF16_F32` backward GEMM fix."""
    v_pad = int(wte_b_vreal.shape[0])
    need_v_mask = (v_real is not None) and (int(v_real) < v_pad)
    v_mask = (jnp.arange(v_pad, dtype=jnp.int32) < int(v_real))[None, :] if need_v_mask else None
    prec = (
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32
        if (ce_bf16_preset and compute_dtype == jnp.bfloat16 and hasattr(jax.lax, "DotAlgorithmPreset") and hasattr(jax.lax.DotAlgorithmPreset, "BF16_BF16_F32"))
        else None
    )

    def _chunk_ce(h_blk: jax.Array, tgt_blk: jax.Array, w_mat: jax.Array) -> jax.Array:
        hd = h_blk.astype(compute_dtype)
        wd = w_mat.astype(compute_dtype)
        if prec is not None:
            logits = jnp.einsum("ld,vd->lv", hd, wd, preferred_element_type=jnp.float32, precision=prec)
        else:
            logits = jnp.einsum("ld,vd->lv", hd, wd, preferred_element_type=jnp.float32)
        if v_mask is not None:
            logits = jnp.where(v_mask, logits, jnp.float32(-jnp.inf))
        log_z = jax.scipy.special.logsumexp(logits, axis=-1)
        tgt_l = jnp.take_along_axis(logits, tgt_blk[:, None], axis=-1).squeeze(-1)
        return log_z - tgt_l

    fn = jax.checkpoint(_chunk_ce, prevent_cse=prevent_cse) if remat else _chunk_ce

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


# =============================================================================
# 3. T1-4 / T1-5 / T1-6: Tower A `scan24` + VMEM-Resident Q-Tiled Softmax & Dilution
# =============================================================================

def softmax_tower_a_bh_chunk_g2_jax(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask_a: jax.Array,
    scale: float,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """VMEM-resident `bh_chunk_g2` causal softmax (`8 MiB` score tensor vs `192 MiB`)."""
    bs_u, h_cnt, seq_len, d_h = q.shape
    qd, kd, vd = q.astype(compute_dtype), k.astype(compute_dtype), v.astype(compute_dtype)

    g = max(d for d in range(1, min(2, h_cnt) + 1) if h_cnt % d == 0)
    h_chunks = h_cnt // g
    n_chunks = bs_u * h_chunks
    qf = qd.reshape(n_chunks, g, seq_len, d_h)
    kf = kd.reshape(n_chunks, g, seq_len, d_h)
    vf = vd.reshape(n_chunks, g, seq_len, d_h)
    b_idx = jnp.arange(n_chunks, dtype=jnp.int32) // h_chunks
    unr = 2 if (n_chunks >= 2 and n_chunks % 2 == 0) else 1

    def _chunk(_c: Any, it: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        qi, ki, vi, bi = it
        m_i = mask_a[bi][None, :, :]
        sc = base._bmm_attn(qi, ki, "gqd,gkd->gqk", compute_dtype, out_f32=True) * scale
        sc = jnp.where(m_i, sc, jnp.float32(-1e9))
        a_i = jax.nn.softmax(sc, axis=-1)
        o_i = base._bmm_attn(a_i.astype(compute_dtype), vi, "gqk,gkd->gqd", compute_dtype, out_f32=False)
        return None, o_i

    _, of = jax.lax.scan(_chunk, None, (qf, kf, vf, b_idx), unroll=unr)
    return of.reshape(bs_u, h_cnt, seq_len, d_h).astype(compute_dtype)


def softmax_tower_a_causal_qtiled_jax(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask_a: jax.Array,
    scale: float,
    *,
    b_q: int = 128,
    compute_dtype: Any = jnp.bfloat16,
) -> jax.Array:
    """Static causal Q-tiled softmax (`B_q=128` -> `6 MiB` peak score, `-43.75%` causal FLOPs)."""
    bs_u, h_cnt, seq_len, d_h = q.shape
    eff_bq = min(b_q, seq_len)
    while eff_bq > 1 and (seq_len % eff_bq != 0):
        eff_bq //= 2
    n_bands = seq_len // eff_bq

    qd, kd, vd = q.astype(compute_dtype), k.astype(compute_dtype), v.astype(compute_dtype)

    def _seq_body(_c: Any, item: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
        q_u, k_u, v_u, m_u = item
        outs = []
        for j in range(n_bands):
            q0, q1 = j * eff_bq, (j + 1) * eff_bq
            sc = base._bmm_attn(q_u[:, q0:q1, :], k_u[:, :q1, :], "hqd,hkd->hqk", compute_dtype, out_f32=True) * scale
            sc = jnp.where(m_u[None, q0:q1, :q1], sc, jnp.float32(-1e9))
            a_j = jax.nn.softmax(sc, axis=-1)
            o_j = base._bmm_attn(a_j.astype(compute_dtype), v_u[:, :q1, :], "hqk,hkd->hqd", compute_dtype, out_f32=False)
            outs.append(o_j)
        return None, jnp.concatenate(outs, axis=1)

    _, o_all = jax.lax.scan(_seq_body, None, (qd, kd, vd, mask_a))
    return o_all.astype(compute_dtype)


def dilution_tower_a_causal_qtiled_jax(
    q_a: jax.Array,
    k_a: jax.Array,
    v_a: jax.Array,
    valid: jax.Array,
    block_size: int,
    mask_a: jax.Array,
    *,
    b_q: int = 128,
    eps: float = 1e-9,
    compute_dtype: Any = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array]:
    """Forward-only VMEM-tiled `DilutionAttention` (`-43.75%` FLOPs/VPU, `6 MiB` peak score, exact FP32 `c_blk`)."""
    bs_u, h_cnt, seq_len, d_h = q_a.shape
    n_b = seq_len // block_size
    scale = 1.0 / math.sqrt(d_h)

    eff_bq = min(b_q, seq_len)
    if eff_bq < block_size:
        eff_bq = block_size
    while (seq_len % eff_bq != 0) or (eff_bq % block_size != 0):
        eff_bq -= block_size
        if eff_bq <= block_size:
            eff_bq = block_size
            break
    n_bands = seq_len // eff_bq
    nb_band = eff_bq // block_size

    qd, kd, vd = q_a.astype(compute_dtype), k_a.astype(compute_dtype), v_a.astype(compute_dtype)

    def _seq_body(_c: Any, item: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]):
        q_u, k_u, v_u, m_u, val_u = item
        c_run = jnp.zeros((h_cnt, seq_len), dtype=jnp.float32)
        cb_out = jnp.zeros((h_cnt, n_b, seq_len), dtype=jnp.float32)
        o_parts = []

        for j in range(n_bands):
            q0, q1 = j * eff_bq, (j + 1) * eff_bq
            b0, b1 = j * nb_band, (j + 1) * nb_band
            val_j = val_u[q0:q1]

            sc = base._bmm_attn(q_u[:, q0:q1, :], k_u[:, :q1, :], "hqd,hkd->hqk", compute_dtype, out_f32=True) * scale
            sc = jnp.where(m_u[None, q0:q1, :q1], sc, jnp.float32(-1e9))
            p_a = jax.nn.softmax(sc, axis=-1)
            p_clean = p_a * val_j[None, :, None].astype(jnp.float32)

            c_inc_j = c_run[:, None, :q1] + jnp.cumsum(p_clean, axis=-2)
            denom_s = jnp.where(val_j[None, :, None], c_inc_j, c_inc_j + p_a) + eps
            s_a = p_a / denom_s
            a_a = s_a / (jnp.sum(s_a, axis=-1, keepdims=True) + eps)
            o_j = base._bmm_attn(a_a.astype(compute_dtype), v_u[:, :q1, :], "hqk,hkd->hqd", compute_dtype, out_f32=False)
            o_parts.append(o_j)

            if j > 0:
                cb_out = cb_out.at[:, b0, :q0].set(c_run[:, :q0])
            if nb_band > 1:
                tails = c_inc_j.reshape(h_cnt, nb_band, block_size, q1)[:, :-1, block_size - 1, :]
                cb_out = cb_out.at[:, b0 + 1 : b1, :q1].set(tails)
            if j < n_bands - 1:
                c_run = c_run.at[:, :q1].set(c_inc_j[:, -1, :])

        return None, (jnp.concatenate(o_parts, axis=1), cb_out)

    _, (o_all, cb_all) = jax.lax.scan(_seq_body, None, (qd, kd, vd, mask_a, valid))
    return o_all.astype(compute_dtype), cb_all.astype(jnp.float32)


def tower_a_prefill_pass3_jax(
    params_a: dict[str, jax.Array],
    cfg_a: base.SmallTransformerConfig,
    input_ids: jax.Array,
    doc_id: jax.Array,
    valid: jax.Array,
    chunk_id: jax.Array,
    is_spliced: jax.Array,
    block_size: int,
    *,
    use_prerope_reindex: bool = True,
    return_logits: bool = False,
    return_stacked_kv: bool = True,
    tower_a_mode: str = "scan24_qtiled",
    b_q: int = 128,
    compute_dtype: Any = jnp.bfloat16,
) -> dict[str, Any]:
    """Pass 3 Tower A prefill (`scan24` + VMEM-safe Q-tiled/bh_chunk Softmax & Dilution)."""
    if tower_a_mode == "baseline":
        out = base.tower_a_prefill_safe_jax(
            params_a,
            cfg_a,
            input_ids,
            doc_id,
            valid,
            chunk_id,
            is_spliced,
            block_size=block_size,
            use_prerope_reindex=use_prerope_reindex,
            return_logits=return_logits,
            compute_dtype=compute_dtype,
        )
        if return_stacked_kv:
            kv = out["kv"]
            packed: dict[str, jax.Array] = {
                "k": jnp.stack([e["k"] for e in kv], axis=0),
                "v": jnp.stack([e["v"] for e in kv], axis=0),
            }
            if "c_blk" in kv[0]:
                packed["c_blk"] = jnp.stack([e["c_blk"] for e in kv], axis=0)
            out["kv_stacked"] = packed
        return out

    bs_u, seq = input_ids.shape
    d_model, n_heads, head_dim = cfg_a.d_model, cfg_a.n_heads, cfg_a.head_dim
    scale = 1.0 / math.sqrt(head_dim)
    x = params_a["transformer.wte.weight"][input_ids].astype(compute_dtype)

    idx = jnp.arange(seq, dtype=jnp.int32)
    tril = idx[:, None] >= idx[None, :]
    eye = idx[:, None] == idx[None, :]
    same_doc = doc_id[:, :, None] == doc_id[:, None, :]
    same_chunk = (chunk_id[:, :, None] == chunk_id[:, None, :]) | (~is_spliced[:, None, None])
    allow_real = tril[None] & same_doc & same_chunk & valid[:, :, None] & valid[:, None, :]
    mask_a = allow_real | (eye[None] & (~valid[:, :, None]))

    global_pos = jnp.broadcast_to(idx[None, :], (bs_u, seq))
    chunk_causal = tril[None] & (chunk_id[:, :, None] == chunk_id[:, None, :])
    chunk_local_pos = jnp.sum(chunk_causal.astype(jnp.int32), axis=-1) - 1
    local_pos = jnp.where(is_spliced[:, None], chunk_local_pos, global_pos)
    pre_loc_rope = (
        base.precompute_rope_cos_sin_jax(local_pos, head_dim, cfg_a.rope_theta) if cfg_a.positional != "none" else None
    )
    pre_glob_rope = (
        base.precompute_rope_cos_sin_jax(global_pos, head_dim, cfg_a.rope_theta)
        if (cfg_a.positional != "none" and use_prerope_reindex)
        else None
    )

    kinds = cfg_a.layer_kinds()
    mlp_sufs = (
        ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
        if cfg_a.mlp == "swiglu"
        else ("mlp.c_fc.weight", "mlp.c_proj.weight")
    )
    base_sufs = ("ln_1.weight", "attn.c_attn.weight", "attn.c_proj.weight", "ln_2.weight") + mlp_sufs
    has_any_bias_a = any(
        f"transformer.h.0.{k}" in params_a
        for k in ("ln_1.bias", "ln_2.bias", "attn.c_attn.bias", "attn.c_proj.bias", "mlp.gate_proj.bias", "mlp.c_fc.bias")
    )
    can_scan_a = (len(set(kinds)) == 1) and (cfg_a.positional in ("none", "rope")) and (not has_any_bias_a)
    use_qtiled = (tower_a_mode == "scan24_qtiled")

    def _norm_lw(h_in: jax.Array, w: jax.Array, b: jax.Array | None = None) -> jax.Array:
        if cfg_a.norm_type == "rmsnorm":
            return base._rms_norm(h_in, w, cfg_a.norm_eps)
        return base._layer_norm(h_in, w, b, cfg_a.norm_eps)

    def _mlp_lw(h_in: jax.Array, lw: Mapping[str, jax.Array]) -> jax.Array:
        if cfg_a.mlp == "swiglu":
            gate = base._linear(h_in, lw["mlp.gate_proj.weight"], lw.get("mlp.gate_proj.bias"), compute_dtype)
            up = base._linear(h_in, lw["mlp.up_proj.weight"], lw.get("mlp.up_proj.bias"), compute_dtype)
            act = jax.nn.silu(gate.astype(jnp.float32)).astype(compute_dtype) * up
            return base._linear(act, lw["mlp.down_proj.weight"], lw.get("mlp.down_proj.bias"), compute_dtype)
        fc = base._linear(h_in, lw["mlp.c_fc.weight"], lw.get("mlp.c_fc.bias"), compute_dtype)
        return base._linear(jax.nn.gelu(fc, approximate=False), lw["mlp.c_proj.weight"], lw.get("mlp.c_proj.bias"), compute_dtype)

    def _layer_body(x_in: jax.Array, lw: Mapping[str, jax.Array], *, is_dil: bool, use_rope_i: bool):
        xn = _norm_lw(x_in, lw["ln_1.weight"], lw.get("ln_1.bias"))
        qkv = base._linear(xn, lw["attn.c_attn.weight"], lw.get("attn.c_attn.bias"), compute_dtype)
        q_pre, k_pre, v = jnp.split(qkv, 3, axis=-1)
        shp = (bs_u, seq, n_heads, head_dim)
        q_pre = q_pre.reshape(shp).transpose(0, 2, 1, 3)
        k_pre = k_pre.reshape(shp).transpose(0, 2, 1, 3)
        v = v.reshape(shp).transpose(0, 2, 1, 3)

        if use_rope_i:
            q = base.apply_rope_with_positions_jax(q_pre, local_pos, head_dim, cfg_a.rope_theta, cfg_a.rope_traditional, pre_loc_rope)
            k_attn = base.apply_rope_with_positions_jax(k_pre, local_pos, head_dim, cfg_a.rope_theta, cfg_a.rope_traditional, pre_loc_rope)
            k_store = (
                base.apply_rope_with_positions_jax(k_pre, global_pos, head_dim, cfg_a.rope_theta, cfg_a.rope_traditional, pre_glob_rope)
                if use_prerope_reindex
                else k_attn
            )
        else:
            q, k_attn, k_store = q_pre, k_pre, k_pre

        c_blk: jax.Array | None = None
        if is_dil:
            if use_qtiled:
                y, c_blk = dilution_tower_a_causal_qtiled_jax(
                    q, k_attn, v, valid, block_size, mask_a, b_q=b_q, compute_dtype=compute_dtype
                )
            else:
                y, c_blk = base.dilution_tower_a_layer_prefill_jax(
                    q, k_attn, v, doc_id, valid, chunk_id, is_spliced,
                    block_size=block_size, compute_dtype=compute_dtype, mask_a=mask_a,
                )
        else:
            if use_qtiled:
                y = softmax_tower_a_causal_qtiled_jax(q, k_attn, v, mask_a, scale, b_q=b_q, compute_dtype=compute_dtype)
            else:
                y = softmax_tower_a_bh_chunk_g2_jax(q, k_attn, v, mask_a, scale, compute_dtype=compute_dtype)

        attn_out = base._linear(
            y.transpose(0, 2, 1, 3).reshape(bs_u, seq, d_model),
            lw["attn.c_proj.weight"],
            lw.get("attn.c_proj.bias"),
            compute_dtype,
        )
        h = x_in + attn_out
        x_out = h + _mlp_lw(_norm_lw(h, lw["ln_2.weight"], lw.get("ln_2.bias")), lw)
        return x_out, k_store, v, c_blk

    if can_scan_a:
        is_dil_all = kinds[0] == "dilution"
        use_rope_all = cfg_a.positional == "rope"
        stacked_lw = {
            s: (
                jnp.stack([params_a[f"transformer.h.{i}.{s}"] for i in range(cfg_a.n_layers)], axis=0).astype(compute_dtype)
                if not s.startswith("ln_")
                else jnp.stack([params_a[f"transformer.h.{i}.{s}"] for i in range(cfg_a.n_layers)], axis=0)
            )
            for s in base_sufs
        }

        def _scan_step(xc: jax.Array, lw_i: dict[str, jax.Array]):
            x_next, ks_i, v_i, cb_i = _layer_body(xc, lw_i, is_dil=is_dil_all, use_rope_i=use_rope_all)
            if is_dil_all:
                return x_next, (ks_i, v_i, cb_i)
            return x_next, (ks_i, v_i)

        x, outs = jax.lax.scan(_scan_step, x, stacked_lw, unroll=1)
        if is_dil_all:
            k_stack, v_stack, cb_stack = outs
            kv_stacked: dict[str, jax.Array] = {"k": k_stack, "v": v_stack, "c_blk": cb_stack}
        else:
            k_stack, v_stack = outs
            kv_stacked = {"k": k_stack, "v": v_stack}

        x = base._apply_norm(x, params_a, "transformer.ln_f", cfg_a)
        out_d: dict[str, Any] = {"hidden": x}
        if return_stacked_kv:
            out_d["kv_stacked"] = kv_stacked
        else:
            kv_list = []
            for i in range(cfg_a.n_layers):
                e = {"k": k_stack[i], "v": v_stack[i]}
                if is_dil_all:
                    e["c_blk"] = cb_stack[i]
                kv_list.append(e)
            out_d["kv"] = kv_list
    else:
        all_opt_sufs = base_sufs + (
            "ln_1.bias", "ln_2.bias", "attn.c_attn.bias", "attn.c_proj.bias",
            "mlp.gate_proj.bias", "mlp.up_proj.bias", "mlp.down_proj.bias", "mlp.c_fc.bias", "mlp.c_proj.bias",
        )
        kv_list = []
        for i in range(cfg_a.n_layers):
            pref = f"transformer.h.{i}"
            lw_i = {s: params_a[f"{pref}.{s}"] for s in all_opt_sufs if f"{pref}.{s}" in params_a}
            x, ks_i, v_i, cb_i = _layer_body(
                x, lw_i, is_dil=(kinds[i] == "dilution"), use_rope_i=cfg_a.layer_uses_rope(i)
            )
            e = {"k": ks_i, "v": v_i}
            if cb_i is not None:
                e["c_blk"] = cb_i
            kv_list.append(e)
        x = base._apply_norm(x, params_a, "transformer.ln_f", cfg_a)
        out_d = {"hidden": x, "kv": kv_list}
        if return_stacked_kv:
            packed = {
                "k": jnp.stack([e["k"] for e in kv_list], axis=0),
                "v": jnp.stack([e["v"] for e in kv_list], axis=0),
            }
            if "c_blk" in kv_list[0]:
                packed["c_blk"] = jnp.stack([e["c_blk"] for e in kv_list], axis=0)
            out_d["kv_stacked"] = packed

    if return_logits:
        w_out = params_a["lm_head.weight"] if not cfg_a.tie_word_embeddings else params_a["transformer.wte.weight"]
        out_d["logits"] = base._linear(x, w_out, None, compute_dtype)
    return out_d


# =============================================================================
# 4. T1-11 / T1-1 / T1-2 / T1-3 / T1-9: Tower B Pure-JAX Attention Engines
# =============================================================================

# --- Pure-VPU Local Helpers (FMA `fori_loop` -> 0 dot_general, 0 reduce, 0 DUS) ---

def _vpu_qk_fma_f32(q_sdm: jax.Array, k_sdm: jax.Array, scale_factor: float) -> jax.Array:
    s_len, d_h, m_tot = q_sdm.shape
    qf = q_sdm.astype(jnp.float32)
    kf = k_sdm.astype(jnp.float32)
    init = jnp.zeros((s_len, s_len, m_tot), dtype=jnp.float32)
    if d_h % 4 == 0:
        def _body4(i: jax.Array, acc: jax.Array) -> jax.Array:
            q4 = jax.lax.dynamic_slice_in_dim(qf, i * 4, 4, axis=1)
            k4 = jax.lax.dynamic_slice_in_dim(kf, i * 4, 4, axis=1)
            acc = acc + q4[:, 0:1, :] * k4[None, :, 0, :]
            acc = acc + q4[:, 1:2, :] * k4[None, :, 1, :]
            acc = acc + q4[:, 2:3, :] * k4[None, :, 2, :]
            acc = acc + q4[:, 3:4, :] * k4[None, :, 3, :]
            return acc
        return jax.lax.fori_loop(0, d_h // 4, _body4, init) * scale_factor

    def _body1(i: jax.Array, acc: jax.Array) -> jax.Array:
        qi = jax.lax.dynamic_index_in_dim(qf, i, axis=1, keepdims=False)
        ki = jax.lax.dynamic_index_in_dim(kf, i, axis=1, keepdims=False)
        return acc + qi[:, None, :] * ki[None, :, :]
    return jax.lax.fori_loop(0, d_h, _body1, init) * scale_factor


def _vpu_av_fma_f32(a_skm: jax.Array, v_sdm: jax.Array, compute_dtype: Any) -> jax.Array:
    s_q, s_k, m_tot = a_skm.shape
    d_h = v_sdm.shape[1]
    af = a_skm.astype(compute_dtype).astype(jnp.float32)
    vf = v_sdm.astype(jnp.float32)
    init = jnp.zeros((s_q, d_h, m_tot), dtype=jnp.float32)

    def _body(sk: jax.Array, acc: jax.Array) -> jax.Array:
        a_col = jax.lax.dynamic_index_in_dim(af, sk, axis=1, keepdims=False)
        v_row = jax.lax.dynamic_index_in_dim(vf, sk, axis=0, keepdims=False)
        return acc + a_col[:, None, :] * v_row[None, :, :]

    return jax.lax.fori_loop(0, s_k, _body, init)


def _vpu_at_do_fma_f32(p_skm: jax.Array, do_sdm: jax.Array) -> jax.Array:
    s_q, s_k, m_tot = p_skm.shape
    d_h = do_sdm.shape[1]
    dof = do_sdm.astype(jnp.float32)
    init = jnp.zeros((s_k, d_h, m_tot), dtype=jnp.float32)

    def _body(sq: jax.Array, acc: jax.Array) -> jax.Array:
        p_row = jax.lax.dynamic_index_in_dim(p_skm, sq, axis=0, keepdims=False)
        do_row = jax.lax.dynamic_index_in_dim(dof, sq, axis=0, keepdims=False)
        return acc + p_row[:, None, :] * do_row[None, :, :]

    return jax.lax.fori_loop(0, s_q, _body, init)


def _vpu_ds_k_fma_f32(ds_skm: jax.Array, k_sdm: jax.Array, scale: float) -> jax.Array:
    s_q, s_k, m_tot = ds_skm.shape
    d_h = k_sdm.shape[1]
    kf = k_sdm.astype(jnp.float32)
    init = jnp.zeros((s_q, d_h, m_tot), dtype=jnp.float32)

    def _body(sk: jax.Array, acc: jax.Array) -> jax.Array:
        ds_col = jax.lax.dynamic_index_in_dim(ds_skm, sk, axis=1, keepdims=False)
        k_row = jax.lax.dynamic_index_in_dim(kf, sk, axis=0, keepdims=False)
        return acc + ds_col[:, None, :] * k_row[None, :, :]

    return jax.lax.fori_loop(0, s_k, _body, init) * scale


def _vpu_dst_q_fma_f32(ds_skm: jax.Array, q_sdm: jax.Array, scale: float) -> jax.Array:
    s_q, s_k, m_tot = ds_skm.shape
    d_h = q_sdm.shape[1]
    qf = q_sdm.astype(jnp.float32)
    init = jnp.zeros((s_k, d_h, m_tot), dtype=jnp.float32)

    def _body(sq: jax.Array, acc: jax.Array) -> jax.Array:
        ds_row = jax.lax.dynamic_index_in_dim(ds_skm, sq, axis=0, keepdims=False)
        q_row = jax.lax.dynamic_index_in_dim(qf, sq, axis=0, keepdims=False)
        return acc + ds_row[:, None, :] * q_row[None, :, :]

    return jax.lax.fori_loop(0, s_q, _body, init) * scale


# --- T1-11: Ultra-safe minimal fallback (`stop_gradient(m_max)` on `vmem_qchunk16`) ---

def _tower_b_stopgrad_mmax_attn_jax(
    q_r, k_r, v_b, k_c, v_c, c_b, d4_u_beta_i, d4_u_tau_i, allow_a_v, mask_b_v,
    *, bs_k: int, n_views: int, n_b: int, slot_len: int, seq_len: int,
    scale: float, use_d4: bool, remat: bool, compute_dtype: Any, prevent_cse: bool = False,
) -> jax.Array:
    bs, n_heads, t_q, head_dim = q_r.shape
    q_bhv = q_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
    k_bhv = k_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
    v_bhv = v_b.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
    kd_c, vd_c = k_c.astype(compute_dtype), v_c.astype(compute_dtype)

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

    def _q_body(qc, kc, vc, alc, mbc, bbc, kd, vd) -> jax.Array:
        ql_c = n_views * b_c * slot_len
        nb_vc = n_views * b_c
        m_c = bs_k * n_heads * nb_vc

        sp = base._bmm_attn(qc.reshape(bs_k, n_heads, ql_c, head_dim), kd, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True) * scale
        if bias_blk is not None:
            sp = (
                sp.reshape(bs_k, n_heads, n_views, b_c, slot_len, seq_len) + bbc[:, :, None, :, None, :]
            ).reshape(bs_k, n_heads, ql_c, seq_len)
        al4 = alc.reshape(bs_k, 1, ql_c, seq_len)
        sp_m = jnp.where(al4, sp, jnp.float32(-1e9))
        m_pref = jax.lax.stop_gradient(jnp.max(sp_m, axis=-1, keepdims=True))

        ql = qc.reshape(bs_k, n_heads, nb_vc, slot_len, head_dim)
        kl = kc.reshape(bs_k, n_heads, nb_vc, slot_len, head_dim)
        vl = vc.reshape(bs_k, n_heads, nb_vc, slot_len, head_dim)
        sl_skm = base._vpu_local_qk_skm(ql, kl, scale)
        mb_skm = (
            jnp.broadcast_to(mbc[:, None, :, :, :, :], (bs_k, n_heads, n_views, b_c, slot_len, slot_len))
            .reshape(m_c, slot_len, slot_len)
            .transpose(1, 2, 0)
        )
        sl_m = jnp.where(mb_skm, sl_skm, jnp.float32(-1e9))
        m_loc = jax.lax.stop_gradient(jnp.max(sl_m, axis=1).T.reshape(bs_k, n_heads, ql_c, 1))

        m_max = jax.lax.stop_gradient(jnp.maximum(m_pref, m_loc))
        m_sm = m_max.reshape(m_c, slot_len).T
        ep = jnp.where(al4, jnp.exp(sp_m - m_max), jnp.float32(0.0))
        el_skm = jnp.where(mb_skm, jnp.exp(sl_m - m_sm[:, None, :]), jnp.float32(0.0))
        denom = jnp.sum(ep, axis=-1, keepdims=True) + jnp.sum(el_skm, axis=1).T.reshape(bs_k, n_heads, ql_c, 1)
        ap = (ep / denom).astype(compute_dtype)
        al_skm = el_skm / denom.reshape(m_c, slot_len).T[:, None, :]

        yp = base._bmm_attn(ap, vd, "bhqk,bhkd->bhqd", compute_dtype, out_f32=True)
        yl = base._vpu_local_av_skm(al_skm, vl, compute_dtype).reshape(bs_k, n_heads, ql_c, head_dim)
        return (yp + yl).reshape(bs_k, n_heads, n_views, b_c, slot_len, head_dim).astype(compute_dtype)

    q_fn = jax.checkpoint(_q_body, prevent_cse=prevent_cse) if remat else _q_body
    _, y_ch = jax.lax.scan(
        lambda _c, it: (None, q_fn(it[0], it[1], it[2], it[3], it[4], it[5], kd_c, vd_c)),
        None,
        (q_ch, k_ch, v_ch, al_ch, mb_ch, bb_ch),
    )
    return y_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, n_heads, t_q, head_dim)


# --- T1-1: Uniform qchunk16 FA2 `@jax.custom_vjp` (with FMA local + internal `checkpoint_name`) ---

def _make_tower_b_fa2_qchunk16_fn(
    *, bs_k: int, n_views: int, n_b: int, slot_len: int, seq_len: int,
    scale: float, use_d4: bool, compute_dtype: Any, n_qchunks: int = 16,
):
    eff_c = max(d for d in range(1, min(n_qchunks, n_b) + 1) if n_b % d == 0)
    b_c = n_b // eff_c
    scale_log2 = scale * LOG2E

    @jax.custom_vjp
    def _fa2_attn(q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v):
        out, _ = _fwd(q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v)
        return out

    def _fwd(q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v):
        bs, n_heads, t_q, head_dim = q_r.shape
        q_bhv = q_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        k_bhv = k_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        v_bhv = v_b.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        kd_c, vd_c = k_c.astype(compute_dtype), v_c.astype(compute_dtype)

        if use_d4:
            beta_4d = beta_1d.astype(jnp.float32)[None, :, None, None]
            inv_tau_4d = inv_tau_1d.astype(jnp.float32)[None, :, None, None]
            bias_l2 = (-beta_4d * LOG2E) * jnp.log1p(jnp.maximum(c_b.astype(jnp.float32), 0.0) * inv_tau_4d)
            bb_ch = bias_l2.reshape(bs_k, n_heads, eff_c, b_c, seq_len).transpose(2, 0, 1, 3, 4)
        else:
            bb_ch = jnp.zeros((eff_c, 1), dtype=jnp.float32)

        q_ch = q_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
        k_ch = k_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
        v_ch = v_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
        al_ch = allow_a_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, seq_len).transpose(2, 0, 1, 3, 4, 5)
        mb_ch = mask_b_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, slot_len).transpose(2, 0, 1, 3, 4, 5)

        ql_c = n_views * b_c * slot_len
        m_c = bs_k * n_heads * n_views * b_c

        def _fwd_chunk(_c, it):
            qc, kc, vc, alc, mbc, bbc = it
            sp2 = base._bmm_attn(
                qc.reshape(bs_k, n_heads, ql_c, head_dim), kd_c, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True
            ) * scale_log2
            if use_d4:
                sp2 = (
                    sp2.reshape(bs_k, n_heads, n_views, b_c, slot_len, seq_len) + bbc[:, :, None, :, None, :]
                ).reshape(bs_k, n_heads, ql_c, seq_len)
            al4 = alc.reshape(bs_k, 1, ql_c, seq_len)
            sp2_m = jnp.where(al4, sp2, jnp.float32(-1e9))
            m_pref2 = jnp.max(sp2_m, axis=-1, keepdims=True)

            q_sdm = qc.reshape(m_c, slot_len, head_dim).transpose(1, 2, 0)
            k_sdm = kc.reshape(m_c, slot_len, head_dim).transpose(1, 2, 0)
            v_sdm = vc.reshape(m_c, slot_len, head_dim).transpose(1, 2, 0)
            sl2_skm = _vpu_qk_fma_f32(q_sdm, k_sdm, scale_log2)
            mb_skm = (
                jnp.broadcast_to(mbc[:, None, :, :, :, :], (bs_k, n_heads, n_views, b_c, slot_len, slot_len))
                .reshape(m_c, slot_len, slot_len)
                .transpose(1, 2, 0)
            )
            sl2_m = jnp.where(mb_skm, sl2_skm, jnp.float32(-1e9))
            m_loc2 = jnp.max(sl2_m, axis=1).T.reshape(bs_k, n_heads, ql_c, 1)

            m_max2 = jnp.maximum(m_pref2, m_loc2)
            m_sm2 = m_max2.reshape(m_c, slot_len).T
            ep = jnp.where(al4, jnp.exp2(jnp.where(al4, sp2_m - m_max2, jnp.float32(-1e30))), jnp.float32(0.0))
            el_skm = jnp.where(mb_skm, jnp.exp2(jnp.where(mb_skm, sl2_m - m_sm2[:, None, :], jnp.float32(-1e30))), jnp.float32(0.0))
            denom = jnp.sum(ep, axis=-1, keepdims=True) + jnp.sum(el_skm, axis=1).T.reshape(bs_k, n_heads, ql_c, 1)
            lse2_c = (m_max2 + jnp.log2(denom)).squeeze(-1)

            inv_denom = 1.0 / denom
            ap = (ep * inv_denom).astype(compute_dtype)
            al_skm = el_skm * inv_denom.reshape(m_c, slot_len).T[:, None, :]

            yp = base._bmm_attn(ap, vd_c, "bhqk,bhkd->bhqd", compute_dtype, out_f32=True)
            yl = _vpu_av_fma_f32(al_skm, v_sdm, compute_dtype).transpose(2, 0, 1).reshape(bs_k, n_heads, ql_c, head_dim)
            o_c = (yp + yl).reshape(bs_k, n_heads, n_views, b_c, slot_len, head_dim).astype(compute_dtype)
            return None, (o_c, lse2_c)

        _, (y_ch, lse2_ch) = jax.lax.scan(_fwd_chunk, None, (q_ch, k_ch, v_ch, al_ch, mb_ch, bb_ch))
        out = y_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, n_heads, t_q, head_dim)
        out = checkpoint_name(out, "attn_y")
        lse2_ch = checkpoint_name(lse2_ch, "attn_lse2")
        return out, (q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v, out, lse2_ch)

    def _bwd(res, do):
        q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v, out, lse2_ch = res
        bs, n_heads, t_q, head_dim = q_r.shape
        q_bhv = q_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        k_bhv = k_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        v_bhv = v_b.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        o_bhv = out.astype(jnp.float32).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        do_f32 = do.astype(jnp.float32).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        do_c = do.astype(compute_dtype).reshape(n_views, bs_k, n_heads, t_q, head_dim).transpose(1, 2, 0, 3, 4)
        kd_c, vd_c = k_c.astype(compute_dtype), v_c.astype(compute_dtype)
        d_vec = jnp.sum(do_f32 * o_bhv, axis=-1)

        q_ch = q_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
        k_ch = k_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
        v_ch = v_bhv.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
        do_ch = do_c.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len, head_dim).transpose(3, 0, 1, 2, 4, 5, 6)
        d_ch = d_vec.reshape(bs_k, n_heads, n_views, eff_c, b_c, slot_len).transpose(3, 0, 1, 2, 4, 5)
        al_ch = allow_a_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, seq_len).transpose(2, 0, 1, 3, 4, 5)
        mb_ch = mask_b_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, slot_len).transpose(2, 0, 1, 3, 4, 5)

        beta_f, inv_tau_f = beta_1d.astype(jnp.float32), inv_tau_1d.astype(jnp.float32)
        cb_ch = (
            c_b.astype(jnp.float32).reshape(bs_k, n_heads, eff_c, b_c, seq_len).transpose(2, 0, 1, 3, 4)
            if use_d4
            else jnp.zeros((eff_c, 1), dtype=jnp.float32)
        )
        ql_c = n_views * b_c * slot_len
        m_c = bs_k * n_heads * n_views * b_c

        def _bwd_chunk(carry, it):
            acc_dbeta, acc_dinv_tau = carry
            qc, kc, vc, doc, dc, lse2c, alc, mbc, cbc = it
            q_flat = qc.reshape(bs_k, n_heads, ql_c, head_dim)
            do_flat = doc.reshape(bs_k, n_heads, ql_c, head_dim)

            sp2 = base._bmm_attn(q_flat, kd_c, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True) * scale_log2
            if use_d4:
                c_pos = jnp.maximum(cbc, 0.0)
                x_d4 = c_pos * inv_tau_f[None, :, None, None]
                log1p_x = jnp.log1p(x_d4)
                bbc_l2 = (-beta_f[None, :, None, None] * LOG2E) * log1p_x
                sp2 = (
                    sp2.reshape(bs_k, n_heads, n_views, b_c, slot_len, seq_len) + bbc_l2[:, :, None, :, None, :]
                ).reshape(bs_k, n_heads, ql_c, seq_len)

            al4 = alc.reshape(bs_k, 1, ql_c, seq_len)
            p_pref = jnp.where(
                al4, jnp.exp2(jnp.where(al4, sp2 - lse2c[:, :, :, None], jnp.float32(-1e30))), jnp.float32(0.0)
            )
            dp_pref = base._bmm_attn(do_flat, vd_c, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True)
            ds_pref = p_pref * (dp_pref - dc.reshape(bs_k, n_heads, ql_c, 1))
            dq_pref = base._bmm_attn(ds_pref, kd_c, "bhqk,bhkd->bhqd", compute_dtype, out_f32=True) * scale

            if use_d4:
                g_bias = jnp.sum(ds_pref.reshape(bs_k, n_heads, n_views, b_c, slot_len, seq_len), axis=(2, 4))
                acc_dbeta = acc_dbeta - jnp.sum(g_bias * log1p_x, axis=(0, 2, 3))
                acc_dinv_tau = acc_dinv_tau - beta_f * jnp.sum(g_bias * (c_pos / (1.0 + x_d4)), axis=(0, 2, 3))

            q_sdm = qc.reshape(m_c, slot_len, head_dim).transpose(1, 2, 0)
            k_sdm = kc.reshape(m_c, slot_len, head_dim).transpose(1, 2, 0)
            v_sdm = vc.reshape(m_c, slot_len, head_dim).transpose(1, 2, 0)
            do_sdm = doc.reshape(m_c, slot_len, head_dim).transpose(1, 2, 0)
            sl2_skm = _vpu_qk_fma_f32(q_sdm, k_sdm, scale_log2)
            mb_skm = (
                jnp.broadcast_to(mbc[:, None, :, :, :, :], (bs_k, n_heads, n_views, b_c, slot_len, slot_len))
                .reshape(m_c, slot_len, slot_len)
                .transpose(1, 2, 0)
            )
            lse2_sm = lse2c.reshape(m_c, slot_len).T
            d_sm = dc.reshape(m_c, slot_len).T
            p_loc = jnp.where(
                mb_skm, jnp.exp2(jnp.where(mb_skm, sl2_skm - lse2_sm[:, None, :], jnp.float32(-1e30))), jnp.float32(0.0)
            )
            dv_sdm = _vpu_at_do_fma_f32(p_loc, do_sdm)
            dp_loc = _vpu_qk_fma_f32(do_sdm, v_sdm, 1.0)
            ds_loc = p_loc * (dp_loc - d_sm[:, None, :])
            dq_loc = _vpu_ds_k_fma_f32(ds_loc, k_sdm, scale).transpose(2, 0, 1).reshape(bs_k, n_heads, ql_c, head_dim)
            dk_c = _vpu_dst_q_fma_f32(ds_loc, q_sdm, scale).transpose(2, 0, 1).reshape(bs_k, n_heads, n_views, b_c, slot_len, head_dim).astype(k_r.dtype)
            dv_c = dv_sdm.transpose(2, 0, 1).reshape(bs_k, n_heads, n_views, b_c, slot_len, head_dim).astype(v_b.dtype)
            dq_c = (dq_pref + dq_loc).reshape(bs_k, n_heads, n_views, b_c, slot_len, head_dim).astype(q_r.dtype)
            return (acc_dbeta, acc_dinv_tau), (dq_c, dk_c, dv_c)

        init_c = (jnp.zeros((n_heads,), dtype=jnp.float32), jnp.zeros((n_heads,), dtype=jnp.float32))
        (d_beta_tot, d_inv_tau_tot), (dq_ch, dk_ch, dv_ch) = jax.lax.scan(
            _bwd_chunk, init_c, (q_ch, k_ch, v_ch, do_ch, d_ch, lse2_ch, al_ch, mb_ch, cb_ch)
        )
        dq = dq_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, n_heads, t_q, head_dim)
        dk = dk_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, n_heads, t_q, head_dim)
        dv = dv_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, n_heads, t_q, head_dim)
        return (
            dq, dk, dv,
            jnp.zeros_like(k_c), jnp.zeros_like(v_c), jnp.zeros_like(c_b),
            d_beta_tot.astype(beta_1d.dtype), d_inv_tau_tot.astype(inv_tau_1d.dtype),
            jnp.zeros(allow_a_v.shape, dtype=jax.dtypes.float0),
            jnp.zeros(mask_b_v.shape, dtype=jax.dtypes.float0),
        )

    _fa2_attn.defvjp(_fwd, _bwd)
    return _fa2_attn


# --- T1-2: Anchor-Split 8-Band / 4-Band Causal K-Slicing + Pure-VPU FMA FA2 ---

def _plan_anchor_split_bands(
    *, seq_len: int, block_size: int, slot_len: int, n_views: int, n_real_bands: int = 8, k_align: int = 128,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    n_b = seq_len // block_size
    eff_align = min(k_align, seq_len)

    def _align_k(k_max: int) -> int:
        return min(seq_len, ((k_max + eff_align - 1) // eff_align) * eff_align)

    eff_rb = max(d for d in range(1, min(n_real_bands, n_b) + 1) if n_b % d == 0)
    rb_blks = n_b // eff_rb
    real_bands = [(j * rb_blks, (j + 1) * rb_blks, _align_k((j + 1) * rb_blks * block_size)) for j in range(eff_rb)]
    if slot_len == block_size:
        return real_bands, []

    target_ab = max(1, (n_views * n_b) // 128)
    eff_ab = max(d for d in range(1, min(target_ab, n_b) + 1) if n_b % d == 0)
    ab_blks = n_b // eff_ab
    anc_bands = [(j * ab_blks, (j + 1) * ab_blks, _align_k((j + 1) * ab_blks * block_size)) for j in range(eff_ab)]
    return real_bands, anc_bands


def _make_tower_b_anchor_split_fa2_fn(
    *, bs_k: int, n_views: int, n_b: int, block_size: int, slot_len: int, seq_len: int,
    scale: float, use_d4: bool, compute_dtype: Any, n_real_bands: int = 8, k_align: int = 128,
):
    real_bands, anc_bands = _plan_anchor_split_bands(
        seq_len=seq_len, block_size=block_size, slot_len=slot_len, n_views=n_views,
        n_real_bands=n_real_bands, k_align=k_align,
    )
    scale_log2 = scale * LOG2E

    def _run_pref_band_fwd(qs_sl, kcs, vcs, cbs, als_sl, m_loc2_sl, sl2_m_sl, mb_sl, b0, b1, k_end, beta_f, inv_tau_f):
        n_heads, _, _, s_sub, head_dim = qs_sl.shape
        b_len = b1 - b0
        ql = n_views * b_len * s_sub
        qb = qs_sl[:, :, b0:b1, :, :].reshape(n_heads, ql, head_dim)
        kb_slice, vb_slice = kcs[:, :k_end, :], vcs[:, :k_end, :]

        sp2 = base._bmm_attn(qb, kb_slice, "hqd,hkd->hqk", compute_dtype, out_f32=True) * scale_log2
        if use_d4:
            c_pos = jnp.maximum(cbs[:, b0:b1, :k_end], 0.0)
            bb_l2 = (-beta_f[:, None, None] * LOG2E) * jnp.log1p(c_pos * inv_tau_f[:, None, None])
            sp2 = (sp2.reshape(n_heads, n_views, b_len, s_sub, k_end) + bb_l2[:, None, :, None, :]).reshape(n_heads, ql, k_end)

        al_b = als_sl[:, b0:b1, :, :k_end].reshape(1, ql, k_end)
        sp2_m = jnp.where(al_b, sp2, jnp.float32(-1e9))
        m_pref2 = jnp.max(sp2_m, axis=-1, keepdims=True)
        m_loc2 = m_loc2_sl[:, :, b0:b1, :].reshape(n_heads, ql, 1)
        m_max2 = jnp.maximum(m_pref2, m_loc2)

        ep = jnp.where(al_b, jnp.exp2(jnp.where(al_b, sp2_m - m_max2, jnp.float32(-1e30))), jnp.float32(0.0))
        el_b = jnp.where(
            mb_sl[:, :, b0:b1],
            jnp.exp2(jnp.where(mb_sl[:, :, b0:b1], sl2_m_sl[:, :, b0:b1] - m_max2.reshape(n_heads, n_views, b_len, s_sub, 1), jnp.float32(-1e30))),
            jnp.float32(0.0),
        )
        denom = jnp.sum(ep, axis=-1, keepdims=True) + jnp.sum(el_b, axis=-1).reshape(n_heads, ql, 1)
        lse2_b = (m_max2 + jnp.log2(denom)).reshape(n_heads, n_views, b_len, s_sub)
        ap = (ep / denom).astype(compute_dtype)
        yp_b = base._bmm_attn(ap, vb_slice, "hqk,hkd->hqd", compute_dtype, out_f32=True).reshape(
            n_heads, n_views, b_len, s_sub, head_dim
        )
        return lse2_b, yp_b

    def _run_pref_band_bwd(qs_sl, doc_sl, ds_sl, lse2_sl, kcs, vcs, cbs, als_sl, b0, b1, k_end, beta_f, inv_tau_f, acc_dbeta, acc_dinv_tau):
        n_heads, _, _, s_sub, head_dim = qs_sl.shape
        b_len = b1 - b0
        ql = n_views * b_len * s_sub
        qb = qs_sl[:, :, b0:b1, :, :].reshape(n_heads, ql, head_dim)
        dob = doc_sl[:, :, b0:b1, :, :].reshape(n_heads, ql, head_dim)
        db = ds_sl[:, :, b0:b1, :].reshape(n_heads, ql, 1)
        lse2b = lse2_sl[:, :, b0:b1, :].reshape(n_heads, ql, 1)
        kb_slice, vb_slice = kcs[:, :k_end, :], vcs[:, :k_end, :]

        sp2 = base._bmm_attn(qb, kb_slice, "hqd,hkd->hqk", compute_dtype, out_f32=True) * scale_log2
        if use_d4:
            c_pos = jnp.maximum(cbs[:, b0:b1, :k_end], 0.0)
            x_d4 = c_pos * inv_tau_f[:, None, None]
            log1p_x = jnp.log1p(x_d4)
            bb_l2 = (-beta_f[:, None, None] * LOG2E) * log1p_x
            sp2 = (sp2.reshape(n_heads, n_views, b_len, s_sub, k_end) + bb_l2[:, None, :, None, :]).reshape(n_heads, ql, k_end)

        al_b = als_sl[:, b0:b1, :, :k_end].reshape(1, ql, k_end)
        p_pref = jnp.where(al_b, jnp.exp2(jnp.where(al_b, sp2 - lse2b, jnp.float32(-1e30))), jnp.float32(0.0))
        dp_pref = base._bmm_attn(dob, vb_slice, "hqd,hkd->hqk", compute_dtype, out_f32=True)
        ds_pref = p_pref * (dp_pref - db)
        dq_p = (base._bmm_attn(ds_pref, kb_slice, "hqk,hkd->hqd", compute_dtype, out_f32=True) * scale).reshape(
            n_heads, n_views, b_len, s_sub, head_dim
        )
        if use_d4:
            g_bias = jnp.sum(ds_pref.reshape(n_heads, n_views, b_len, s_sub, k_end), axis=(1, 3))
            acc_dbeta = acc_dbeta - jnp.sum(g_bias * log1p_x, axis=(1, 2))
            acc_dinv_tau = acc_dinv_tau - beta_f * jnp.sum(g_bias * (c_pos / (1.0 + x_d4)), axis=(1, 2))
        return dq_p, acc_dbeta, acc_dinv_tau

    @jax.custom_vjp
    def _banded_fa2(q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v):
        out, _ = _fwd(q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v)
        return out

    def _fwd(q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v):
        bs, n_heads, t_q, head_dim = q_r.shape
        q_seq = q_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        k_seq = k_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        v_seq = v_b.astype(compute_dtype).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        kc_seq, vc_seq = k_c.astype(compute_dtype), v_c.astype(compute_dtype)
        beta_f, inv_tau_f = beta_1d.astype(jnp.float32), inv_tau_1d.astype(jnp.float32)
        cb_seq = c_b.astype(jnp.float32) if use_d4 else jnp.zeros((bs_k, 1), dtype=jnp.float32)

        def _seq_fwd(_c, seq_item):
            qs, ks, vs, kcs, vcs, cbs, als, mbs = seq_item
            m_seq = n_heads * n_views * n_b
            q_sdm = qs.reshape(m_seq, slot_len, head_dim).transpose(1, 2, 0)
            k_sdm = ks.reshape(m_seq, slot_len, head_dim).transpose(1, 2, 0)
            v_sdm = vs.reshape(m_seq, slot_len, head_dim).transpose(1, 2, 0)
            sl2_skm = _vpu_qk_fma_f32(q_sdm, k_sdm, scale_log2)
            mb_skm = (
                jnp.broadcast_to(mbs[None, :, :, :, :], (n_heads, n_views, n_b, slot_len, slot_len))
                .reshape(m_seq, slot_len, slot_len)
                .transpose(1, 2, 0)
            )
            sl2_m = jnp.where(mb_skm, sl2_skm, jnp.float32(-1e9))
            m_loc2_all = jnp.max(sl2_m, axis=1).T.reshape(n_heads, n_views, n_b, slot_len)
            sl2_m_5d = sl2_m.transpose(2, 0, 1).reshape(n_heads, n_views, n_b, slot_len, slot_len)
            mb_5d = mb_skm.transpose(2, 0, 1).reshape(n_heads, n_views, n_b, slot_len, slot_len)

            if slot_len > block_size:
                lse2_r_parts, yp_r_parts = [], []
                for b0, b1, k_end in real_bands:
                    lb, yb = _run_pref_band_fwd(
                        qs[:, :, :, 1:, :], kcs, vcs, cbs, als[:, :, 1:, :],
                        m_loc2_all[:, :, :, 1:], sl2_m_5d[:, :, :, 1:, :], mb_5d[:, :, :, 1:, :],
                        b0, b1, k_end, beta_f, inv_tau_f,
                    )
                    lse2_r_parts.append(lb)
                    yp_r_parts.append(yb)
                lse2_a_parts, yp_a_parts = [], []
                for b0, b1, k_end in anc_bands:
                    lb, yb = _run_pref_band_fwd(
                        qs[:, :, :, 0:1, :], kcs, vcs, cbs, als[:, :, 0:1, :],
                        m_loc2_all[:, :, :, 0:1], sl2_m_5d[:, :, :, 0:1, :], mb_5d[:, :, :, 0:1, :],
                        b0, b1, k_end, beta_f, inv_tau_f,
                    )
                    lse2_a_parts.append(lb)
                    yp_a_parts.append(yb)
                lse2_seq = jnp.concatenate([jnp.concatenate(lse2_a_parts, axis=2), jnp.concatenate(lse2_r_parts, axis=2)], axis=3)
                yp_seq = jnp.concatenate([jnp.concatenate(yp_a_parts, axis=2), jnp.concatenate(yp_r_parts, axis=2)], axis=3)
            else:
                lse2_parts, yp_parts = [], []
                for b0, b1, k_end in real_bands:
                    lb, yb = _run_pref_band_fwd(
                        qs, kcs, vcs, cbs, als, m_loc2_all, sl2_m_5d, mb_5d, b0, b1, k_end, beta_f, inv_tau_f
                    )
                    lse2_parts.append(lb)
                    yp_parts.append(yb)
                lse2_seq = jnp.concatenate(lse2_parts, axis=2)
                yp_seq = jnp.concatenate(yp_parts, axis=2)

            lse2_sm = lse2_seq.reshape(m_seq, slot_len).T
            al_skm = jnp.where(mb_skm, jnp.exp2(jnp.where(mb_skm, sl2_m - lse2_sm[:, None, :], jnp.float32(-1e30))), jnp.float32(0.0))
            yl_seq = _vpu_av_fma_f32(al_skm, v_sdm, compute_dtype).transpose(2, 0, 1).reshape(
                n_heads, n_views, n_b, slot_len, head_dim
            )
            return None, ((yp_seq + yl_seq).astype(compute_dtype), lse2_seq)

        _, (o_all, lse2_all) = jax.lax.scan(_seq_fwd, None, (q_seq, k_seq, v_seq, kc_seq, vc_seq, cb_seq, allow_a_v, mask_b_v))
        out = o_all.transpose(2, 0, 1, 3, 4, 5).reshape(bs, n_heads, t_q, head_dim)
        out = checkpoint_name(out, "attn_y")
        lse2_all = checkpoint_name(lse2_all, "attn_lse2")
        return out, (q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v, out, lse2_all)

    def _bwd(res, do):
        q_r, k_r, v_b, k_c, v_c, c_b, beta_1d, inv_tau_1d, allow_a_v, mask_b_v, out, lse2_all = res
        bs, n_heads, t_q, head_dim = q_r.shape
        q_seq = q_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        k_seq = k_r.astype(compute_dtype).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        v_seq = v_b.astype(compute_dtype).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        o_seq = out.astype(jnp.float32).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        do_f32_seq = do.astype(jnp.float32).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        do_c_seq = do.astype(compute_dtype).reshape(n_views, bs_k, n_heads, n_b, slot_len, head_dim).transpose(1, 2, 0, 3, 4, 5)
        d_seq = jnp.sum(do_f32_seq * o_seq, axis=-1)

        kc_seq, vc_seq = k_c.astype(compute_dtype), v_c.astype(compute_dtype)
        beta_f, inv_tau_f = beta_1d.astype(jnp.float32), inv_tau_1d.astype(jnp.float32)
        cb_seq = c_b.astype(jnp.float32) if use_d4 else jnp.zeros((bs_k, 1), dtype=jnp.float32)

        def _seq_bwd(carry, seq_item):
            acc_dbeta, acc_dinv_tau = carry
            qs, ks, vs, doc, ds, lse2s, kcs, vcs, cbs, als, mbs = seq_item

            if slot_len > block_size:
                dq_r_parts, dq_a_parts = [], []
                for b0, b1, k_end in real_bands:
                    dqp, acc_dbeta, acc_dinv_tau = _run_pref_band_bwd(
                        qs[:, :, :, 1:, :], doc[:, :, :, 1:, :], ds[:, :, :, 1:], lse2s[:, :, :, 1:],
                        kcs, vcs, cbs, als[:, :, 1:, :], b0, b1, k_end, beta_f, inv_tau_f, acc_dbeta, acc_dinv_tau,
                    )
                    dq_r_parts.append(dqp)
                for b0, b1, k_end in anc_bands:
                    dqp, acc_dbeta, acc_dinv_tau = _run_pref_band_bwd(
                        qs[:, :, :, 0:1, :], doc[:, :, :, 0:1, :], ds[:, :, :, 0:1], lse2s[:, :, :, 0:1],
                        kcs, vcs, cbs, als[:, :, 0:1, :], b0, b1, k_end, beta_f, inv_tau_f, acc_dbeta, acc_dinv_tau,
                    )
                    dq_a_parts.append(dqp)
                dq_pref_all = jnp.concatenate([jnp.concatenate(dq_a_parts, axis=2), jnp.concatenate(dq_r_parts, axis=2)], axis=3)
            else:
                dq_pref_parts = []
                for b0, b1, k_end in real_bands:
                    dqp, acc_dbeta, acc_dinv_tau = _run_pref_band_bwd(
                        qs, doc, ds, lse2s, kcs, vcs, cbs, als, b0, b1, k_end, beta_f, inv_tau_f, acc_dbeta, acc_dinv_tau
                    )
                    dq_pref_parts.append(dqp)
                dq_pref_all = jnp.concatenate(dq_pref_parts, axis=2)

            m_seq = n_heads * n_views * n_b
            q_sdm = qs.reshape(m_seq, slot_len, head_dim).transpose(1, 2, 0)
            k_sdm = ks.reshape(m_seq, slot_len, head_dim).transpose(1, 2, 0)
            v_sdm = vs.reshape(m_seq, slot_len, head_dim).transpose(1, 2, 0)
            do_sdm = doc.reshape(m_seq, slot_len, head_dim).transpose(1, 2, 0)
            mb_skm = (
                jnp.broadcast_to(mbs[None, :, :, :, :], (n_heads, n_views, n_b, slot_len, slot_len))
                .reshape(m_seq, slot_len, slot_len)
                .transpose(1, 2, 0)
            )
            sl2_skm = _vpu_qk_fma_f32(q_sdm, k_sdm, scale_log2)
            lse2_sm = lse2s.reshape(m_seq, slot_len).T
            d_sm = ds.reshape(m_seq, slot_len).T
            p_loc = jnp.where(
                mb_skm, jnp.exp2(jnp.where(mb_skm, sl2_skm - lse2_sm[:, None, :], jnp.float32(-1e30))), jnp.float32(0.0)
            )
            dv_sdm = _vpu_at_do_fma_f32(p_loc, do_sdm)
            dp_loc = _vpu_qk_fma_f32(do_sdm, v_sdm, 1.0)
            ds_loc = p_loc * (dp_loc - d_sm[:, None, :])
            dq_loc = _vpu_ds_k_fma_f32(ds_loc, k_sdm, scale).transpose(2, 0, 1).reshape(n_heads, n_views, n_b, slot_len, head_dim)
            dk_s = _vpu_dst_q_fma_f32(ds_loc, q_sdm, scale).transpose(2, 0, 1).reshape(n_heads, n_views, n_b, slot_len, head_dim).astype(k_r.dtype)
            dv_s = dv_sdm.transpose(2, 0, 1).reshape(n_heads, n_views, n_b, slot_len, head_dim).astype(v_b.dtype)
            dq_s = (dq_pref_all + dq_loc).astype(q_r.dtype)
            return (acc_dbeta, acc_dinv_tau), (dq_s, dk_s, dv_s)

        init_c = (jnp.zeros((n_heads,), dtype=jnp.float32), jnp.zeros((n_heads,), dtype=jnp.float32))
        (d_beta_tot, d_inv_tau_tot), (dq_all, dk_all, dv_all) = jax.lax.scan(
            _seq_bwd, init_c, (q_seq, k_seq, v_seq, do_c_seq, d_seq, lse2_all, kc_seq, vc_seq, cb_seq, allow_a_v, mask_b_v)
        )
        dq = dq_all.transpose(2, 0, 1, 3, 4, 5).reshape(bs, n_heads, t_q, head_dim)
        dk = dk_all.transpose(2, 0, 1, 3, 4, 5).reshape(bs, n_heads, t_q, head_dim)
        dv = dv_all.transpose(2, 0, 1, 3, 4, 5).reshape(bs, n_heads, t_q, head_dim)
        return (
            dq, dk, dv,
            jnp.zeros_like(k_c), jnp.zeros_like(v_c), jnp.zeros_like(c_b),
            d_beta_tot.astype(beta_1d.dtype), d_inv_tau_tot.astype(inv_tau_1d.dtype),
            jnp.zeros(allow_a_v.shape, dtype=jax.dtypes.float0),
            jnp.zeros(mask_b_v.shape, dtype=jax.dtypes.float0),
        )

    _banded_fa2.defvjp(_fwd, _bwd)
    return _banded_fa2


# --- T1-3: Case B Cross-Attention FA2 `@jax.custom_vjp` (trainable dK_tilde/dV_tilde + block-0 NaN guard) ---

def _make_case_b_cross_fa2_fn(
    *, bs_k: int, n_views: int, n_b: int, slot_len: int, l_a: int,
    h_b: int, h_a: int, scale: float, use_cross_d4: bool, compute_dtype: Any,
):
    eff_c = max(d for d in range(1, min(8, n_b) + 1) if n_b % d == 0)
    b_c = n_b // eff_c
    scale_log2 = scale * LOG2E

    @jax.custom_vjp
    def _cross_fa2(q_unrot, k_tilde, v_tilde, gate_f32, w_dil, inv_tau_a, c_blk, allow_a_v):
        out, _ = _fwd(q_unrot, k_tilde, v_tilde, gate_f32, w_dil, inv_tau_a, c_blk, allow_a_v)
        return out

    def _fwd(q_unrot, k_tilde, v_tilde, gate_f32, w_dil, inv_tau_a, c_blk, allow_a_v):
        bs, _, t_q, d_hb = q_unrot.shape
        q_ch = (
            q_unrot.astype(compute_dtype)
            .reshape(n_views, bs_k, h_b, eff_c, b_c, slot_len, d_hb)
            .transpose(3, 1, 2, 0, 4, 5, 6)
        )
        al_ch = allow_a_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, l_a).transpose(2, 0, 1, 3, 4, 5)
        if use_cross_d4:
            u_a = jnp.log1p(jnp.maximum(c_blk.astype(jnp.float32), 0.0) * inv_tau_a[None, :, None, None])
            # Pure-VPU head-mix (avoids 0.88%-eff 12x12 f32x32 MXU GEMM!)
            bias_l2 = -LOG2E * jnp.sum(w_dil[None, :, :, None, None] * u_a[:, None, :, :, :], axis=2)
            bb_ch = bias_l2.reshape(bs_k, h_b, eff_c, b_c, l_a).transpose(2, 0, 1, 3, 4)
        else:
            bb_ch = jnp.zeros((eff_c, 1), dtype=jnp.float32)

        key0_mask = (jnp.arange(l_a) == 0)[None, None, :]
        gate_c = gate_f32.astype(compute_dtype)
        ql_c = n_views * b_c * slot_len

        def _chunk(_c, it):
            qc, alc, bbc = it
            sp2 = base._bmm_attn(qc.reshape(bs_k, h_b, ql_c, d_hb), k_tilde, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True) * scale_log2
            if use_cross_d4:
                sp2 = (
                    sp2.reshape(bs_k, h_b, n_views, b_c, slot_len, l_a) + bbc[:, :, None, :, None, :]
                ).reshape(bs_k, h_b, ql_c, l_a)
            alc_flat = alc.reshape(bs_k, ql_c, l_a)
            has_prior = jnp.any(alc_flat, axis=-1)
            safe_allow = alc_flat | ((~has_prior)[:, :, None] & key0_mask)
            sa_4d = safe_allow[:, None, :, :]
            sp2_m = jnp.where(sa_4d, sp2, jnp.float32(-1e30))
            m2 = jnp.max(sp2_m, axis=-1, keepdims=True)
            ep = jnp.where(sa_4d, jnp.exp2(jnp.where(sa_4d, sp2_m - m2, jnp.float32(-1e30))), jnp.float32(0.0))
            denom = jnp.sum(ep, axis=-1, keepdims=True)
            lse2_c = (m2 + jnp.log2(denom)).squeeze(-1)
            attn = (ep / denom).astype(compute_dtype)
            o_raw = base._bmm_attn(attn, v_tilde, "bhqk,bhkd->bhqd", compute_dtype, out_f32=False)
            return None, (o_raw, lse2_c)

        _, (o_raw_ch, lse2_ch) = jax.lax.scan(_chunk, None, (q_ch, al_ch, bb_ch))
        o_raw_ch = checkpoint_name(o_raw_ch, "attn_y")
        lse2_ch = checkpoint_name(lse2_ch, "attn_lse2")
        has_prior_ch = jnp.any(al_ch, axis=-1).reshape(eff_c, bs_k, 1, ql_c, 1).astype(compute_dtype)
        out = (
            (has_prior_ch * gate_c[None] * o_raw_ch)
            .reshape(eff_c, bs_k, h_b, n_views, b_c, slot_len, d_hb)
            .transpose(3, 1, 2, 0, 4, 5, 6)
            .reshape(bs, h_b, t_q, d_hb)
        )
        return out, (q_unrot, k_tilde, v_tilde, gate_f32, w_dil, inv_tau_a, c_blk, allow_a_v, o_raw_ch, lse2_ch)

    def _bwd(res, dy):
        q_unrot, k_tilde, v_tilde, gate_f32, w_dil, inv_tau_a, c_blk, allow_a_v, o_raw_ch, lse2_ch = res
        bs, _, t_q, d_hb = q_unrot.shape
        q_ch = (
            q_unrot.astype(compute_dtype)
            .reshape(n_views, bs_k, h_b, eff_c, b_c, slot_len, d_hb)
            .transpose(3, 1, 2, 0, 4, 5, 6)
        )
        dy_ch = (
            dy.astype(jnp.float32)
            .reshape(n_views, bs_k, h_b, eff_c, b_c, slot_len, d_hb)
            .transpose(3, 1, 2, 0, 4, 5, 6)
        )
        al_ch = allow_a_v.reshape(bs_k, n_views, eff_c, b_c, slot_len, l_a).transpose(2, 0, 1, 3, 4, 5)
        cb_ch = (
            c_blk.astype(jnp.float32).reshape(bs_k, h_a, eff_c, b_c, l_a).transpose(2, 0, 1, 3, 4)
            if use_cross_d4
            else jnp.zeros((eff_c, 1), dtype=jnp.float32)
        )
        ql_c = n_views * b_c * slot_len

        def _chunk_bwd(carry, it):
            acc_dkt, acc_dvt, acc_dgate, acc_dwdil, acc_dinv_tau = carry
            qc, dyc, orawc, lse2c, alc, cbc = it

            alc_flat = alc.reshape(bs_k, ql_c, l_a)
            has_prior = jnp.any(alc_flat, axis=-1)
            hp_f32 = has_prior[:, None, :, None].astype(jnp.float32)

            dy_flat = dyc.reshape(bs_k, h_b, ql_c, d_hb)
            oraw_f32 = orawc.astype(jnp.float32)
            acc_dgate = acc_dgate + jnp.sum(dy_flat * hp_f32 * oraw_f32, axis=(0, 2, 3), keepdims=True)
            do_raw_f32 = dy_flat * hp_f32 * gate_f32
            do_raw_c = do_raw_f32.astype(compute_dtype)
            d_vec = jnp.sum(do_raw_f32 * oraw_f32, axis=-1, keepdims=True)

            q_flat = qc.reshape(bs_k, h_b, ql_c, d_hb)
            sp2 = base._bmm_attn(q_flat, k_tilde, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True) * scale_log2
            if use_cross_d4:
                c_pos = jnp.maximum(cbc, 0.0)
                x_a = c_pos * inv_tau_a[None, :, None, None]
                u_a = jnp.log1p(x_a)
                bbc_l2 = -LOG2E * jnp.sum(w_dil[None, :, :, None, None] * u_a[:, None, :, :, :], axis=2)
                sp2 = (
                    sp2.reshape(bs_k, h_b, n_views, b_c, slot_len, l_a) + bbc_l2[:, :, None, :, None, :]
                ).reshape(bs_k, h_b, ql_c, l_a)

            # Strict `alc_4d` double-where prevents NaN when `has_prior=False` and `sp2[key0] > 128`
            alc_4d = alc_flat[:, None, :, :]
            lse2_safe = jnp.where(has_prior[:, None, :], lse2c, jnp.float32(0.0))
            p = jnp.where(
                alc_4d,
                jnp.exp2(jnp.where(alc_4d, sp2 - lse2_safe[:, :, :, None], jnp.float32(-1e30))),
                jnp.float32(0.0),
            )
            acc_dvt = acc_dvt + base._bmm_attn(p.astype(compute_dtype), do_raw_c, "bhqk,bhqd->bhkd", compute_dtype, out_f32=True)
            dp = base._bmm_attn(do_raw_c, v_tilde, "bhqd,bhkd->bhqk", compute_dtype, out_f32=True)
            ds = p * (dp - d_vec)

            dq_c = (base._bmm_attn(ds, k_tilde, "bhqk,bhkd->bhqd", compute_dtype, out_f32=True) * scale).reshape(
                bs_k, h_b, n_views, b_c, slot_len, d_hb
            ).astype(q_unrot.dtype)
            acc_dkt = acc_dkt + base._bmm_attn(ds, q_flat, "bhqk,bhqd->bhkd", compute_dtype, out_f32=True) * scale

            if use_cross_d4:
                g_bias = jnp.sum(ds.reshape(bs_k, h_b, n_views, b_c, slot_len, l_a), axis=(2, 4))
                gb_flat = g_bias.reshape(bs_k, h_b, b_c * l_a)
                ua_flat = u_a.reshape(bs_k, h_a, b_c * l_a)
                acc_dwdil = acc_dwdil - jnp.einsum("bhn,ban->ha", gb_flat, ua_flat)
                g_ua = -jnp.einsum("ha,bhn->ban", w_dil, gb_flat).reshape(bs_k, h_a, b_c, l_a)
                acc_dinv_tau = acc_dinv_tau + jnp.sum(g_ua * (c_pos / (1.0 + x_a)), axis=(0, 2, 3))

            return (acc_dkt, acc_dvt, acc_dgate, acc_dwdil, acc_dinv_tau), dq_c

        init_c = (
            jnp.zeros((bs_k, h_b, l_a, d_hb), dtype=jnp.float32),
            jnp.zeros((bs_k, h_b, l_a, d_hb), dtype=jnp.float32),
            jnp.zeros_like(gate_f32),
            jnp.zeros((h_b, h_a), dtype=jnp.float32),
            jnp.zeros((h_a,), dtype=jnp.float32),
        )
        (dkt, dvt, dgate, dwdil, dinv_tau), dq_ch = jax.lax.scan(
            _chunk_bwd, init_c, (q_ch, dy_ch, o_raw_ch, lse2_ch, al_ch, cb_ch)
        )
        dq = dq_ch.transpose(3, 1, 2, 0, 4, 5, 6).reshape(bs, h_b, t_q, d_hb)
        return (
            dq,
            dkt.astype(k_tilde.dtype),
            dvt.astype(v_tilde.dtype),
            dgate.astype(gate_f32.dtype),
            dwdil.astype(w_dil.dtype),
            dinv_tau.astype(inv_tau_a.dtype),
            jnp.zeros_like(c_blk),
            jnp.zeros(allow_a_v.shape, dtype=jax.dtypes.float0),
        )

    _cross_fa2.defvjp(_fwd, _bwd)
    return _cross_fa2


def _bridge_forward_cross_pass3_jax(
    q_unrot: jax.Array,
    k_a: jax.Array,
    v_a: jax.Array,
    allow_a_v: jax.Array,
    bridge_w: Mapping[str, jax.Array],
    cfg: base.TwoTowerConfig,
    scale: float,
    c_blk: jax.Array | None,
    n_b: int,
    slot_len: int,
    compute_dtype: Any,
    *,
    use_fa2: bool = True,
    remat: bool = True,
) -> jax.Array:
    if not use_fa2:
        return base._bridge_forward_cross_layer_jax(
            q_unrot, k_a, v_a, allow_a_v, bridge_w, cfg, scale, c_blk, n_b, slot_len, compute_dtype, remat=remat
        )
    bs, _, t_q, _ = q_unrot.shape
    bs_k, _, l_a, _ = k_a.shape
    n_views = bs // bs_k
    d_a = cfg.tower_a.d_model
    h_a = cfg.tower_a.n_heads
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

    k_flat = _norm_kv(k_a, bridge_w["gamma_k"]).transpose(0, 2, 1, 3).reshape(bs_k, l_a, d_a)
    v_flat = _norm_kv(v_a, bridge_w["gamma_v"]).transpose(0, 2, 1, 3).reshape(bs_k, l_a, d_a)
    k_tilde = base._linear(base._linear(k_flat, bridge_w["a_k"].T, None, compute_dtype), bridge_w["b_k"].T, None, compute_dtype).reshape(bs_k, l_a, h_b, d_hb).transpose(0, 2, 1, 3)
    v_tilde = base._linear(base._linear(v_flat, bridge_w["a_v"].T, None, compute_dtype), bridge_w["b_v"].T, None, compute_dtype).reshape(bs_k, l_a, h_b, d_hb).transpose(0, 2, 1, 3)

    use_cross_d4 = (cfg.bridge_mode == "b2_r64_d4") and (c_blk is not None)
    gate_f32 = jnp.tanh(bridge_w["alpha"].astype(jnp.float32))
    w_dil = jax.nn.softplus(bridge_w["u_dil"].astype(jnp.float32)) if use_cross_d4 else jnp.zeros((h_b, h_a), jnp.float32)
    inv_tau_a = jnp.exp(-jnp.clip(bridge_w["u_tau"].astype(jnp.float32), -6.0, 6.0)) if use_cross_d4 else jnp.ones((h_a,), jnp.float32)
    cb_arg = c_blk if use_cross_d4 else jnp.zeros((1,), dtype=jnp.float32)

    fn = _make_case_b_cross_fa2_fn(
        bs_k=bs_k, n_views=n_views, n_b=n_b, slot_len=slot_len, l_a=l_a,
        h_b=h_b, h_a=h_a, scale=scale, use_cross_d4=use_cross_d4, compute_dtype=compute_dtype,
    )
    return fn(q_unrot, k_tilde, v_tilde, gate_f32, w_dil, inv_tau_a, cb_arg, allow_a_v)


# =============================================================================
# 5. Pass 3 Tower B Forward & Loss Functions
# =============================================================================

def tower_b_forward_pass3_jax(
    params_b: dict[str, jax.Array],
    cfg: base.TwoTowerConfig,
    dct_phi: jax.Array | None,
    z_in: jax.Array,
    kv_a: list[dict[str, jax.Array]] | Mapping[str, jax.Array],
    doc_id: jax.Array,
    valid: jax.Array,
    block_size: int,
    *,
    a_in_anchor: jax.Array | None = None,
    causal_in_block: bool = False,
    remat: bool = True,
    compute_dtype: Any = jnp.bfloat16,
    pass3_cfg: Pass3Config | None = None,
) -> jax.Array:
    """Pass 3 Tower B forward accepting stacked `kv_a` (zero copy!) or legacy `list[dict]`."""
    p3 = pass3_cfg or Pass3Config.from_preset("r4_full_gspmd")
    bs, seq_len = z_in.shape
    n_b = seq_len // block_size
    cfg_b = cfg.tower_b
    d_model, n_heads, head_dim = cfg_b.d_model, cfg_b.n_heads, cfg_b.head_dim
    scale = 1.0 / math.sqrt(head_dim)
    use_bridge = cfg.bridge_mode in ("b2_r64_d0", "b2_r64_d4")
    use_d4 = (cfg.dilution_mode == "d4") and (not use_bridge)

    is_stacked_kv = isinstance(kv_a, Mapping)
    if is_stacked_kv:
        ks = kv_a["k"]
        vs = kv_a["v"]
        has_cb = (use_d4 or cfg.bridge_mode == "b2_r64_d4") and ("c_blk" in kv_a)
        cbs = kv_a["c_blk"] if has_cb else jnp.zeros((cfg_b.n_layers, 1), dtype=jnp.float32)
        bs_k = int(ks.shape[1])
    else:
        bs_k = int(kv_a[0]["k"].shape[0])
        ks = jnp.stack([kv_a[i]["k"] for i in range(cfg_b.n_layers)], axis=0)
        vs = jnp.stack([kv_a[i]["v"] for i in range(cfg_b.n_layers)], axis=0)
        has_cb = (use_d4 or cfg.bridge_mode == "b2_r64_d4") and ("c_blk" in kv_a[0])
        cbs = (
            jnp.stack([kv_a[i]["c_blk"] for i in range(cfg_b.n_layers)], axis=0)
            if has_cb
            else jnp.zeros((cfg_b.n_layers, 1), dtype=jnp.float32)
        )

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
        b_ids, q_doc, q_val = z_in, doc_id, valid
        pos_1 = (
            (jnp.arange(seq_len, dtype=jnp.int32) % block_size)[None, :]
            if use_bridge
            else jnp.arange(seq_len, dtype=jnp.int32)[None, :]
        )

    t_q = n_b * slot_len
    pos_ids_b = jnp.broadcast_to(pos_1, (bs, t_q))
    pre_rope_b = (
        base.precompute_rope_cos_sin_jax(pos_ids_b, head_dim, cfg_b.rope_theta) if cfg_b.positional != "none" else None
    )
    x = params_b["tower_b.transformer.wte.weight"][b_ids].astype(compute_dtype)

    if cfg.slot_mode == "dct_resid":
        assert dct_phi is not None
        slot_tbl = (
            jnp.matmul(dct_phi[:slot_len], params_b["dct_slot.w_slot"].astype(jnp.float32))
            + params_b["dct_slot.delta"][:slot_len].astype(jnp.float32)
        ).astype(compute_dtype)
        x = x + slot_tbl[jnp.arange(t_q, dtype=jnp.int32) % slot_len][None, :, :]
    elif cfg.slot_mode == "naive":
        slot_tbl = params_b["slot_emb"][:slot_len].astype(compute_dtype)
        x = x + slot_tbl[jnp.arange(t_q, dtype=jnp.int32) % slot_len][None, :, :]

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
            return base._rms_norm(h_in, w, cfg_b.norm_eps)
        return base._layer_norm(h_in, w, b, cfg_b.norm_eps)

    def _mlp_lw(h_in: jax.Array, lw: Mapping[str, jax.Array]) -> jax.Array:
        if cfg_b.mlp == "swiglu":
            gate = base._linear(h_in, lw["mlp.gate_proj.weight"], lw.get("mlp.gate_proj.bias"), compute_dtype)
            up = base._linear(h_in, lw["mlp.up_proj.weight"], lw.get("mlp.up_proj.bias"), compute_dtype)
            act = jax.nn.silu(gate.astype(jnp.float32)).astype(compute_dtype) * up
            return base._linear(act, lw["mlp.down_proj.weight"], lw.get("mlp.down_proj.bias"), compute_dtype)
        fc = base._linear(h_in, lw["mlp.c_fc.weight"], lw.get("mlp.c_fc.bias"), compute_dtype)
        return base._linear(jax.nn.gelu(fc, approximate=False), lw["mlp.c_proj.weight"], lw.get("mlp.c_proj.bias"), compute_dtype)

    # Pre-construct custom_vjp callables once outside layer scan
    fa2_shared_fn = None
    if (not use_bridge) and p3.tower_b_mode == "fa2_qchunk16":
        fa2_shared_fn = _make_tower_b_fa2_qchunk16_fn(
            bs_k=bs_k, n_views=n_views, n_b=n_b, slot_len=slot_len, seq_len=seq_len,
            scale=scale, use_d4=use_d4, compute_dtype=compute_dtype, n_qchunks=16,
        )
    elif (not use_bridge) and p3.tower_b_mode in ("anchor_split_4band_fma", "anchor_split_8band_fma"):
        fa2_shared_fn = _make_tower_b_anchor_split_fa2_fn(
            bs_k=bs_k, n_views=n_views, n_b=n_b, block_size=block_size, slot_len=slot_len, seq_len=seq_len,
            scale=scale, use_d4=use_d4, compute_dtype=compute_dtype,
            n_real_bands=(4 if p3.tower_b_mode == "anchor_split_4band_fma" else 8),
            k_align=p3.k_align,
        )

    def _block_core(x_in, lw, bw, k_c, v_c, c_b, d4_b, d4_t, use_rope_i):
        xn = _norm_lw(x_in, lw["ln_1.weight"], lw.get("ln_1.bias"))
        qkv = base._linear(xn, lw["attn.c_attn.weight"], lw.get("attn.c_attn.bias"), compute_dtype)
        q_u, k_u, v_b = jnp.split(qkv, 3, axis=-1)
        shp = (bs, t_q, n_heads, head_dim)
        q_u = q_u.reshape(shp).transpose(0, 2, 1, 3)
        k_u = k_u.reshape(shp).transpose(0, 2, 1, 3)
        v_b = v_b.reshape(shp).transpose(0, 2, 1, 3)

        if use_rope_i:
            q_r = base.apply_rope_with_positions_jax(q_u, pos_ids_b, head_dim, cfg_b.rope_theta, cfg_b.rope_traditional, pre_rope_b)
            k_r = base.apply_rope_with_positions_jax(k_u, pos_ids_b, head_dim, cfg_b.rope_theta, cfg_b.rope_traditional, pre_rope_b)
        else:
            q_r, k_r = q_u, k_u

        if use_bridge:
            assert bw is not None and mask_b_loc_4d is not None
            q_loc = q_r.astype(compute_dtype).reshape(bs, n_heads, n_b, slot_len, head_dim)
            k_loc = k_r.astype(compute_dtype).reshape(bs, n_heads, n_b, slot_len, head_dim)
            v_loc = v_b.astype(compute_dtype).reshape(bs, n_heads, n_b, slot_len, head_dim)
            m_tot = bs * n_heads * n_b
            sl_skm = base._vpu_local_qk_skm(q_loc, k_loc, scale)
            mb_skm = (
                jnp.broadcast_to(mask_b_loc_4d, (bs, n_heads, n_b, slot_len, slot_len))
                .reshape(m_tot, slot_len, slot_len)
                .transpose(1, 2, 0)
            )
            sl_m = jnp.where(mb_skm, sl_skm, jnp.float32(-1e9))
            m_loc = jax.lax.stop_gradient(jnp.max(sl_m, axis=1, keepdims=True))
            el = jnp.where(mb_skm, jnp.exp(sl_m - m_loc), jnp.float32(0.0))
            a_skm = el / jnp.sum(el, axis=1, keepdims=True)
            y_self = base._vpu_local_av_skm(a_skm, v_loc, compute_dtype).reshape(bs, n_heads, t_q, head_dim).astype(compute_dtype)
            y_cross = _bridge_forward_cross_pass3_jax(
                q_u, k_c, v_c, allow_a_v, bw, cfg, scale, c_b, n_b, slot_len, compute_dtype,
                use_fa2=p3.case_b_fa2, remat=remat,
            )
            y = y_self + y_cross
        elif fa2_shared_fn is not None:
            if use_d4 and c_b is not None and d4_b is not None and d4_t is not None:
                beta_1d = jax.nn.softplus(d4_b.astype(jnp.float32))
                inv_tau_1d = jnp.exp(-jnp.clip(d4_t.astype(jnp.float32), -6.0, 6.0))
                cb_arg = c_b
            else:
                beta_1d = jnp.zeros((n_heads,), dtype=jnp.float32)
                inv_tau_1d = jnp.ones((n_heads,), dtype=jnp.float32)
                cb_arg = jnp.zeros((1,), dtype=jnp.float32)
            y = fa2_shared_fn(q_r, k_r, v_b, k_c, v_c, cb_arg, beta_1d, inv_tau_1d, allow_a_v, mask_b_v)
        elif p3.tower_b_mode == "stopgrad_mmax":
            y = _tower_b_stopgrad_mmax_attn_jax(
                q_r, k_r, v_b, k_c, v_c, c_b, d4_b, d4_t, allow_a_v, mask_b_v,
                bs_k=bs_k, n_views=n_views, n_b=n_b, slot_len=slot_len, seq_len=seq_len,
                scale=scale, use_d4=use_d4, remat=remat, compute_dtype=compute_dtype,
                prevent_cse=p3.prevent_cse,
            )
        else:
            y = base._tower_b_vmem_qchunk16_attn_jax(
                q_r, k_r, v_b, k_c, v_c, c_b, d4_b, d4_t, allow_a_v, mask_b_v,
                bs_k=bs_k, n_views=n_views, n_b=n_b, slot_len=slot_len, seq_len=seq_len,
                scale=scale, use_d4=use_d4, remat=remat, compute_dtype=compute_dtype,
            )

        attn_out = base._linear(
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
    has_any_bias = any(
        f"tower_b.transformer.h.0.{k}" in params_b
        for k in ("ln_1.bias", "ln_2.bias", "attn.c_attn.bias", "attn.c_proj.bias", "mlp.gate_proj.bias", "mlp.c_fc.bias")
    )
    can_scan = (cfg_b.positional in ("none", "rope")) and (not has_any_bias)

    # T1-9 policy applies only when an FA2 custom_vjp kernel tags `attn_y` & `attn_lse2` inside `_fwd`
    has_fa2_tags = (fa2_shared_fn is not None) or (use_bridge and p3.case_b_fa2)
    ckpt_policy = (
        jax.checkpoint_policies.save_only_these_names("attn_y", "attn_lse2")
        if (remat and p3.use_attn_io_remat and has_fa2_tags)
        else None
    )

    if can_scan:
        stacked_lw = {
            s: (
                jnp.stack([params_b[f"tower_b.transformer.h.{i}.{s}"] for i in range(cfg_b.n_layers)], axis=0).astype(compute_dtype)
                if (p3.ce_bf16_preset and not s.startswith("ln_"))
                else jnp.stack([params_b[f"tower_b.transformer.h.{i}.{s}"] for i in range(cfg_b.n_layers)], axis=0)
            )
            for s in base_sufs
        }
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
                xc, lw_i, bw_i if use_bridge else None, ki, vi,
                cbi if has_cb else None, dbi if use_d4 else None, dti if use_d4 else None, use_rope_all,
            )

        step_fn = (
            jax.checkpoint(_scan_body_fn, policy=ckpt_policy, prevent_cse=p3.prevent_cse)
            if remat
            else _scan_body_fn
        )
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
            cb_i = cbs[i] if has_cb else None
            db_i = params_b["d4_u_beta"][i] if use_d4 else None
            dt_i = params_b["d4_u_tau"][i] if use_d4 else None
            use_rope_i = cfg_b.layer_uses_rope(i)

            def _blk_fn(xc, lw_, bw_, kc_, vc_, cb_, db_, dt_, _ur=use_rope_i):
                return _block_core(xc, lw_, bw_, kc_, vc_, cb_, db_, dt_, _ur)

            fn_i = (
                jax.checkpoint(_blk_fn, policy=ckpt_policy, prevent_cse=p3.prevent_cse)
                if remat
                else _blk_fn
            )
            x = fn_i(x, lw_i, bw_i, ks[i], vs[i], cb_i, db_i, dt_i)

    x = base._apply_norm(x, params_b, "tower_b.transformer.ln_f", cfg_b)
    if is_opt2c:
        x = x.reshape(bs, n_b, slot_len, d_model)[:, :, :block_size, :].reshape(bs, seq_len, d_model)
    return x


def compute_stage1_cm_loss_pass3_jax(
    trainable_params: dict[str, jax.Array],
    frozen_params_a: dict[str, jax.Array],
    cfg: base.TwoTowerConfig,
    dct_phi: jax.Array | None,
    mb: dict[str, jax.Array],
    block_size: int,
    *,
    cdlm_lambda: float = 0.5,
    use_prerope_reindex: bool = True,
    apply_plausible: bool = True,
    remat: bool = True,
    compute_dtype: Any = jnp.bfloat16,
    pass3_cfg: Pass3Config | None = None,
) -> jax.Array:
    """Pass 3 Stage-1 CM + Plausible CDLM microbatch loss (strictly iso-math with `5d53ace`)."""
    p3 = pass3_cfg or Pass3Config.from_preset("r4_full_gspmd")
    a_out = tower_a_prefill_pass3_jax(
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
        return_stacked_kv=True,
        tower_a_mode=p3.tower_a_mode,
        b_q=p3.tower_a_bq,
        compute_dtype=compute_dtype,
    )
    kv_u = jax.lax.stop_gradient(a_out["kv_stacked"])
    z_in = mb["z_in"]
    if apply_plausible:
        wte_a_full = frozen_params_a["transformer.wte.weight"]
        z_in = jax.lax.stop_gradient(
            base.apply_plausible_cdlm_on_device_jax(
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

    a_anchor = mb["a_in_2"] if cfg.logit_mode == "option2c" else None
    hidden = tower_b_forward_pass3_jax(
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
        pass3_cfg=p3,
    )
    w_out_full = (
        trainable_params["tower_b.lm_head.weight"]
        if not cfg.tower_b.tie_word_embeddings
        else trainable_params["tower_b.transformer.wte.weight"]
    )
    if "sup_flat_idx" in mb:
        d_m = hidden.shape[-1]
        h_sup = hidden.reshape(-1, d_m)[mb["sup_flat_idx"]]
        ce_sup = chunked_clamped_ce_loss_pass3_jax(
            h_sup, mb["sup_targets"], w_out_full, compute_dtype,
            remat=remat, v_real=cfg.v_real, ce_bf16_preset=p3.ce_bf16_preset, prevent_cse=p3.prevent_cse,
        )
        mw, cw = mb["sup_mask_w"], mb["sup_corr_w"]
        l_mask = jnp.sum(ce_sup * mw) / (jnp.sum(mw) + 1e-8)
        n_c = jnp.sum(cw)
        l_corr = jnp.where(n_c > 0.0, jnp.sum(ce_sup * cw) / (n_c + 1e-8), jnp.float32(0.0))
        return l_mask + float(cdlm_lambda) * l_corr

    ce_all = chunked_clamped_ce_loss_pass3_jax(
        hidden, mb["x_all"], w_out_full, compute_dtype,
        remat=remat, v_real=cfg.v_real, ce_bf16_preset=p3.ce_bf16_preset, prevent_cse=p3.prevent_cse,
    )
    mw, cw = mb["mask_w"], mb["corr_w"]
    l_mask = jnp.sum(ce_all * mw) / (jnp.sum(mw) + 1e-8)
    n_c = jnp.sum(cw)
    l_corr = jnp.where(n_c > 0.0, jnp.sum(ce_all * cw) / (n_c + 1e-8), jnp.float32(0.0))
    return l_mask + float(cdlm_lambda) * l_corr


def compute_case_b_ar_loss_pass3_jax(
    trainable_bridges: dict[str, jax.Array],
    frozen_tower_b: dict[str, jax.Array],
    frozen_params_a: dict[str, jax.Array],
    cfg: base.TwoTowerConfig,
    mb: dict[str, jax.Array],
    block_size: int,
    *,
    remat: bool = True,
    compute_dtype: Any = jnp.bfloat16,
    pass3_cfg: Pass3Config | None = None,
) -> jax.Array:
    p3 = pass3_cfg or Pass3Config.from_preset("r4_full_gspmd")
    a_out = tower_a_prefill_pass3_jax(
        frozen_params_a, cfg.tower_a, mb["a_in"], mb["doc_u"], mb["val_u"],
        mb["chunk_id"], mb["is_spliced"], block_size=block_size,
        use_prerope_reindex=False, return_logits=False, return_stacked_kv=True,
        tower_a_mode=p3.tower_a_mode, b_q=p3.tower_a_bq, compute_dtype=compute_dtype,
    )
    kv_u = jax.lax.stop_gradient(a_out["kv_stacked"])
    merged_b = {**frozen_tower_b, **trainable_bridges}
    hidden = tower_b_forward_pass3_jax(
        merged_b, cfg, None, mb["z_in"], kv_u, mb["doc_u"], mb["val_u"],
        block_size=block_size, a_in_anchor=None, causal_in_block=True,
        remat=remat, compute_dtype=compute_dtype, pass3_cfg=p3,
    )
    w_out_full = (
        frozen_tower_b["tower_b.lm_head.weight"]
        if not cfg.tower_b.tie_word_embeddings
        else frozen_tower_b["tower_b.transformer.wte.weight"]
    )
    ce_all = chunked_clamped_ce_loss_pass3_jax(
        hidden, mb["targets"], w_out_full, compute_dtype,
        remat=remat, v_real=cfg.v_real, ce_bf16_preset=p3.ce_bf16_preset, prevent_cse=p3.prevent_cse,
    )
    w = mb["ar_w"]
    return jnp.sum(ce_all * w) / (jnp.sum(w) + 1e-8)


# =============================================================================
# 6. T1-8: Unified `pmap` vs `jit + GSPMD + vmap(per_chip_loss)` Step Builder
# =============================================================================

def make_gspmd_shardings(devices: list[Any]):
    mesh = jax.sharding.Mesh(np.array(devices), ("data",))
    P = jax.sharding.PartitionSpec
    return mesh, jax.sharding.NamedSharding(mesh, P()), jax.sharding.NamedSharding(mesh, P("data"))


def shard_batch_for_gspmd(batch_np: dict[str, np.ndarray], devices: list[Any], sh_data: Any) -> dict[str, jax.Array]:
    """Place `(n_dev, accum, ...)` host batch cleanly onto per-chip `P('data')` sharding."""
    def _put(arr: Any) -> jax.Array:
        a = np.asarray(arr)
        return jax.make_array_from_single_device_arrays(
            a.shape, sh_data, [jax.device_put(a[i : i + 1], d) for i, d in enumerate(devices)]
        )
    return jax.tree_util.tree_map(_put, batch_np)


def build_train_step_pass3(
    cfg_model: base.TwoTowerConfig,
    cfg: base.TrainConfig,
    tx: optax.GradientTransformation,
    *,
    block_size: int,
    accum_steps: int,
    compute_dtype: Any,
    pass3_cfg: Pass3Config,
    devices: list[Any],
):
    """Build either `jit + GSPMD + vmap` (`T1-8`) or `pmap` step with exact per-chip ratio parity."""

    def _per_dev_accum_loss(p, fa, fb, phi, mbs_dev):
        def _mb_loss(mb):
            if cfg.case_b_stage1_ar:
                return compute_case_b_ar_loss_pass3_jax(
                    p, fb, fa, cfg_model, mb, block_size=block_size,
                    remat=cfg.remat, compute_dtype=compute_dtype, pass3_cfg=pass3_cfg,
                )
            return compute_stage1_cm_loss_pass3_jax(
                p, fa, cfg_model, phi, mb, block_size=block_size,
                cdlm_lambda=cfg.cdlm_lambda,
                use_prerope_reindex=cfg.use_prerope_reindex,
                apply_plausible=(cfg.cdlm_plausible_frac > 0.0),
                remat=cfg.remat,
                compute_dtype=compute_dtype,
                pass3_cfg=pass3_cfg,
            )

        if accum_steps == 1:
            return _mb_loss(jax.tree_util.tree_map(lambda a: a[0], mbs_dev))

        def _accum_body(l_acc, mb):
            return l_acc + _mb_loss(mb), None

        l_sum, _ = jax.lax.scan(_accum_body, jnp.float32(0.0), mbs_dev)
        return l_sum * jnp.float32(1.0 / float(accum_steps))

    if pass3_cfg.use_gspmd:
        _, sh_rep, sh_data = make_gspmd_shardings(devices)

        def _gspmd_step(params, ema, opt_state, fa, fb, phi, step_arr, mbs_sharded):
            def _global_loss(p):
                # vmap over leading n_dev axis preserves exact per-chip ratio mean (`0.00e+00` vs pmap!)
                per_dev = jax.vmap(lambda mb_d: _per_dev_accum_loss(p, fa, fb, phi, mb_d), in_axes=0)(mbs_sharded)
                return jnp.mean(per_dev)

            loss_val, grads = jax.value_and_grad(_global_loss)(params)
            grad_norm = optax.global_norm(grads)
            updates, new_opt_state = tx.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)

            s1 = step_arr.astype(jnp.float32) + 1.0
            beta_ema = jnp.minimum(jnp.float32(cfg.ema_max), (1.0 + s1) / (10.0 + s1))
            new_ema = jax.tree_util.tree_map(lambda e, p: beta_ema * e + (1.0 - beta_ema) * p, ema, new_params)
            return new_params, new_ema, new_opt_state, loss_val, grad_norm

        return jax.jit(
            _gspmd_step,
            in_shardings=(sh_rep, sh_rep, sh_rep, sh_rep, sh_rep, sh_rep, sh_rep, sh_data),
            out_shardings=(sh_rep, sh_rep, sh_rep, sh_rep, sh_rep),
            donate_argnums=(0, 1, 2),
        )

    # Classic `jax.pmap` mode (for isolated Rung 0..3 benchmarking & fallback)
    def _single_dev_step(params, ema, opt_state, fa, fb, phi, step_arr, microbatches):
        def _mb_loss(p, mb):
            if cfg.case_b_stage1_ar:
                return compute_case_b_ar_loss_pass3_jax(
                    p, fb, fa, cfg_model, mb, block_size=block_size,
                    remat=cfg.remat, compute_dtype=compute_dtype, pass3_cfg=pass3_cfg,
                )
            return compute_stage1_cm_loss_pass3_jax(
                p, fa, cfg_model, phi, mb, block_size=block_size,
                cdlm_lambda=cfg.cdlm_lambda,
                use_prerope_reindex=cfg.use_prerope_reindex,
                apply_plausible=(cfg.cdlm_plausible_frac > 0.0),
                remat=cfg.remat,
                compute_dtype=compute_dtype,
                pass3_cfg=pass3_cfg,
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

        grads = jax.lax.pmean(grads, axis_name="data")
        loss_val = jax.lax.pmean(loss_val, axis_name="data")

        grad_norm = optax.global_norm(grads)
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        s1 = step_arr.astype(jnp.float32) + 1.0
        beta_ema = jnp.minimum(jnp.float32(cfg.ema_max), (1.0 + s1) / (10.0 + s1))
        new_ema = jax.tree_util.tree_map(lambda e, p: beta_ema * e + (1.0 - beta_ema) * p, ema, new_params)
        return new_params, new_ema, new_opt_state, loss_val, grad_norm

    return jax.pmap(_single_dev_step, axis_name="data", donate_argnums=(0, 1, 2))


# =============================================================================
# 7. Pass 3 Full Production Training Loop & Entrypoint (100% HF/MLX Key Compat)
# =============================================================================

def train_twotower_tpu_pass3_jax(
    cfg_model: base.TwoTowerConfig,
    frozen_a_np: dict[str, np.ndarray],
    frozen_b_np: dict[str, np.ndarray],
    trainable_np: dict[str, np.ndarray],
    packer: base.BlockAlignedDocPacker,
    cfg: base.TrainConfig,
    *,
    pass3_cfg: Pass3Config,
    out_dir: pathlib.Path,
    ema_filename: str,
    resume_prefix: str,
    hf_repo: str = "",
    hf_token: str | None = None,
    compute_dtype: Any = jnp.bfloat16,
    session_start_time: float | None = None,
) -> dict[str, Any]:
    """Static-shape Pass 3 training loop (supports both `pmap` and `jit+GSPMD+vmap`)."""
    t_sess0 = time.perf_counter() if session_start_time is None else session_start_time
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = jax.local_devices()
    n_dev = len(devices)

    micro_u = cfg.micro_batch_unique_per_dev
    if cfg.unique_seqs_per_step % (n_dev * micro_u) != 0:
        for cand in (micro_u, 8, 4, 2, 1):
            if cfg.unique_seqs_per_step % (n_dev * cand) == 0:
                micro_u = cand
                break
    accum_steps = cfg.unique_seqs_per_step // (n_dev * micro_u)
    assert n_dev * accum_steps * micro_u == cfg.unique_seqs_per_step

    tx, scheds = base.build_optax_optimizer(trainable_np, cfg)
    params_host = {k: np.asarray(v, dtype=np.float32) for k, v in trainable_np.items()}
    ema_host = {k: np.asarray(v, dtype=np.float32).copy() for k, v in trainable_np.items()}
    opt_state_host = jax.tree_util.tree_map(np.asarray, tx.init(params_host))
    rng = np.random.default_rng(cfg.seed + 777)

    ema_path = out_dir / ema_filename
    res_w_path = out_dir / f"{resume_prefix}_weights.safetensors"
    res_m_path = out_dir / f"{resume_prefix}_meta.json"
    metrics_path = out_dir / f"{cfg.run_name}_metrics.jsonl"
    summary_path = out_dir / f"{cfg.run_name}_summary.json"

    start_step = 0
    total_den_tokens = 0
    loss_history: list[float] = []

    if (not res_w_path.is_file() or not res_m_path.is_file()) and hf_repo and hf_token:
        dl_m = base.hf_try_download_file(f"resume/{res_m_path.name}", hf_repo, hf_token, out_dir / "_hf_dl")
        dl_w = base.hf_try_download_file(f"resume/{res_w_path.name}", hf_repo, hf_token, out_dir / "_hf_dl")
        if dl_m is not None and dl_w is not None:
            os.replace(dl_m, res_m_path)
            os.replace(dl_w, res_w_path)
            print(f"[Resume] Downloaded JAX resume checkpoint from {hf_repo}", flush=True)
        dl_log = base.hf_try_download_file(f"logs/{metrics_path.name}", hf_repo, hf_token, out_dir / "_hf_dl")
        if dl_log is not None and not metrics_path.is_file():
            os.replace(dl_log, metrics_path)

    if res_w_path.is_file() and res_m_path.is_file():
        meta, params_host, ema_host, opt_state_host = base.load_jax_resume_checkpoint(
            res_w_path, res_m_path, params_host, opt_state_host, packer, rng
        )
        start_step = int(meta["step_done"])
        total_den_tokens = int(meta["total_den_tokens"])
        loss_history = [float(x) for x in meta.get("loss_history", [])]
        print(
            f"[Resume:{cfg.run_name}] Resuming from step {start_step}/{cfg.total_steps} ({total_den_tokens:,} den-tok) on {n_dev} device(s)!",
            flush=True,
        )

    slot_cap = cfg_model.max_block_size + (1 if cfg_model.logit_mode == "option2c" else 0)
    dct_phi_np = base.build_dct2_basis_numpy(slot_cap) if cfg_model.slot_mode == "dct_resid" else np.zeros((1, 1), dtype=np.float32)

    if pass3_cfg.use_gspmd:
        _, sh_rep, sh_data = make_gspmd_shardings(devices)
        params_state = jax.device_put(params_host, sh_rep)
        ema_state = jax.device_put(ema_host, sh_rep)
        opt_state = jax.device_put(opt_state_host, sh_rep)
        fa_state = jax.device_put(frozen_a_np, sh_rep)
        fb_state = jax.device_put(frozen_b_np, sh_rep)
        phi_state = jax.device_put(dct_phi_np, sh_rep)

        def _unrep(tree: Any) -> Any:
            return jax.tree_util.tree_map(lambda a: np.asarray(a), tree)
    else:
        sh_rep = sh_data = None
        params_state = base._replicate(params_host, devices)
        ema_state = base._replicate(ema_host, devices)
        opt_state = base._replicate(opt_state_host, devices)
        fa_state = base._replicate(frozen_a_np, devices)
        fb_state = base._replicate(frozen_b_np, devices)
        phi_state = base._replicate(dct_phi_np, devices)

        def _unrep(tree: Any) -> Any:
            return base._unreplicate(tree)

    del params_host, ema_host, opt_state_host
    gc.collect()

    n_trainable = sum(int(np.asarray(v).size) for v in trainable_np.values())
    print(
        f"[train-pass3:{cfg.run_name}] preset={pass3_cfg.name} gspmd={pass3_cfg.use_gspmd} "
        f"ta={pass3_cfg.tower_a_mode} tb={pass3_cfg.tower_b_mode} attn_io_remat={pass3_cfg.use_attn_io_remat} "
        f"devices={n_dev} ({devices[0].platform}) steps={start_step}->{cfg.total_steps} trainable={n_trainable:,} "
        f"accum={accum_steps}x{micro_u}/dev logit={cfg_model.logit_mode} dil={cfg_model.dilution_mode}",
        flush=True,
    )

    compiled_steps: dict[int, Any] = {}

    def _get_step(b_sz: int):
        if b_sz not in compiled_steps:
            compiled_steps[b_sz] = build_train_step_pass3(
                cfg_model, cfg, tx,
                block_size=b_sz, accum_steps=accum_steps, compute_dtype=compute_dtype,
                pass3_cfg=pass3_cfg, devices=devices,
            )
        return compiled_steps[b_sz]

    def _build_sharded_step_batch(step_0idx: int, b_sz: int) -> dict[str, np.ndarray]:
        mbs: list[dict[str, np.ndarray]] = []
        for _ in range(n_dev * accum_steps):
            x_np, doc_np, val_np = packer.sample_batch(micro_u)
            if cfg.case_b_stage1_ar:
                mb = base.prepare_case_b_ar_microbatch_static_np(
                    x_np, doc_np, val_np,
                    block_size=b_sz,
                    apply_copy_align=(step_0idx < cfg.copy_align_steps),
                    copy_align_prob=cfg.copy_align_prob, rng=rng,
                )
            else:
                mb = base.prepare_stage1_microbatch_static_np(
                    x_np, doc_np, val_np,
                    block_size=b_sz, mask_id=cfg_model.mask_token_id,
                    v_real=cfg_model.v_real, eot_id=cfg_model.eot_id,
                    logit_mode=cfg_model.logit_mode,
                    p_splice=cfg.p_splice, cdlm_alpha=cfg.cdlm_alpha,
                    cdlm_plausible_frac=cfg.cdlm_plausible_frac,
                    cdlm_clean_weight=cfg.cdlm_clean_weight,
                    cdlm_clean_subsample=cfg.cdlm_clean_subsample, rng=rng,
                )
            mbs.append(mb)
        out = {}
        for k in mbs[0].keys():
            stacked = np.stack([m[k] for m in mbs], axis=0)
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

    def _run_staged_commit(stage_dir, files_to_commit, commit_msg, *, do_squash, squash_msg) -> bool:
        try:
            ok = base.hf_commit_files_safe(files_to_commit, hf_repo, hf_token, commit_msg)
            if ok and do_squash:
                base.hf_squash_history_safe(hf_repo, hf_token, squash_msg)
            return ok
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def _save_all(step_done: int, *, upload_resume: bool, reason: str, blocking: bool = False, extra_files=None, force_squash: bool = False) -> None:
        nonlocal upload_fut, resume_uploads_done
        _wait_inflight_upload()
        p_h = _unrep(params_state)
        e_h = _unrep(ema_state)
        o_h = _unrep(opt_state)
        base.save_mlx_compatible_ema_safetensors_jax(e_h, ema_path)
        base.save_jax_resume_checkpoint(
            res_w_path, res_m_path,
            step_done=step_done, total_den_tokens=total_den_tokens,
            params_host=p_h, ema_host=e_h, opt_state_host=o_h,
            packer=packer, rng=rng, loss_history=loss_history,
        )
        del p_h, e_h, o_h
        print(f"[ckpt:{cfg.run_name}] Saved step {step_done}/{cfg.total_steps} ({reason}) -> {ema_path.name}", flush=True)
        if not (hf_repo and hf_token):
            return

        stage_dir = out_dir / f"_hf_stage_step{step_done}_{uuid.uuid4().hex[:6]}"
        files_to_commit: list[tuple[pathlib.Path, str]] = [
            (_stage_file(ema_path, stage_dir / ema_path.name, copy_bytes=False), ema_filename),
        ]
        if metrics_path.is_file():
            files_to_commit.append((_stage_file(metrics_path, stage_dir / metrics_path.name, copy_bytes=True), f"logs/{metrics_path.name}"))
        include_resume = bool(upload_resume and step_done < cfg.total_steps)
        if include_resume:
            files_to_commit.append((_stage_file(res_m_path, stage_dir / res_m_path.name, copy_bytes=False), f"resume/{res_m_path.name}"))
            files_to_commit.append((_stage_file(res_w_path, stage_dir / res_w_path.name, copy_bytes=False), f"resume/{res_w_path.name}"))
            resume_uploads_done += 1
        if extra_files:
            for lp, rp in extra_files:
                if lp.is_file():
                    files_to_commit.append((_stage_file(lp, stage_dir / lp.name, copy_bytes=True), rp))

        do_squash = bool(force_squash or (include_resume and cfg.hf_squash_every_uploads > 0 and resume_uploads_done % cfg.hf_squash_every_uploads == 0))
        commit_msg = f"{cfg.run_name}: step {step_done}/{cfg.total_steps} ({reason}{', +resume' if include_resume else ''})"
        squash_msg = f"{cfg.run_name}: squash history at step {step_done}/{cfg.total_steps}"

        if blocking:
            ok = _run_staged_commit(stage_dir, files_to_commit, commit_msg, do_squash=do_squash, squash_msg=squash_msg)
            if ok:
                print(f"[HF][SAFE TO CLOSE] Step {step_done}/{cfg.total_steps} atomically committed to {hf_repo}!", flush=True)
        else:
            print(f"[HF] Queued background atomic commit for step {step_done} ({len(files_to_commit)} files)...", flush=True)
            upload_fut = upload_pool.submit(_run_staged_commit, stage_dir, files_to_commit, commit_msg, do_squash=do_squash, squash_msg=squash_msg)

    def _snap():
        return (int(packer._cursor), packer._order, copy.deepcopy(packer.rng.bit_generator.state), copy.deepcopy(rng.bit_generator.state))

    def _restore(snap):
        packer._cursor, packer._order, pk_s, tr_s = snap
        packer.rng.bit_generator.state = pk_s
        rng.bit_generator.state = tr_s

    step_den_toks = cfg.unique_seqs_per_step * cfg.seq_len if cfg.case_b_stage1_ar else 2 * cfg.unique_seqs_per_step * cfg.seq_len
    t_window = time.perf_counter()
    t_last_resume_upload = time.perf_counter()
    toks_window = 0
    stopped_for_time = stopped_for_interrupt = stopped_for_sentinel = False
    stop_sentinel_path = out_dir / "STOP_NOW"
    last_completed_step = start_step
    last_completed_stream_state = _snap()
    prev_b_sz = -1

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            next_fut = None
            if start_step < cfg.total_steps:
                next_fut = pool.submit(_build_sharded_step_batch, start_step, base._resolve_block_size(start_step, cfg))

            for step in range(start_step, cfg.total_steps):
                b_sz = base._resolve_block_size(step, cfg)
                assert next_fut is not None
                batch_np = next_fut.result()
                post_step_stream_state = _snap()

                s1 = step + 1
                now_t = time.perf_counter()
                hit_time_guard = cfg.max_hours > 0 and (now_t - t_sess0) >= cfg.max_hours * 3600.0
                hit_stop_sentinel = stop_sentinel_path.is_file()
                hit_periodic_step = cfg.checkpoint_every > 0 and s1 % cfg.checkpoint_every == 0
                hit_periodic_min = cfg.upload_resume_every_min > 0 and (now_t - t_last_resume_upload) >= cfg.upload_resume_every_min * 60.0
                will_save_or_stop = (s1 == cfg.total_steps) or hit_periodic_step or hit_periodic_min or hit_time_guard or hit_stop_sentinel

                if (s1 < cfg.total_steps) and (not will_save_or_stop):
                    next_fut = pool.submit(_build_sharded_step_batch, s1, base._resolve_block_size(s1, cfg))
                else:
                    next_fut = None

                if b_sz != prev_b_sz:
                    print(f"[XLA:{cfg.run_name}] Compiling/running Pass 3 static graph for B={b_sz} (step {s1})...", flush=True)
                    prev_b_sz = b_sz

                step_fn = _get_step(b_sz)
                if pass3_cfg.use_gspmd:
                    step_in = jax.device_put(jnp.asarray(step, dtype=jnp.int32), sh_rep)
                    batch_in = shard_batch_for_gspmd(batch_np, devices, sh_data)
                else:
                    step_in = jnp.full((n_dev,), step, dtype=jnp.int32)
                    batch_in = batch_np

                params_state, ema_state, opt_state, loss_out, gnorm_out = step_fn(
                    params_state, ema_state, opt_state, fa_state, fb_state, phi_state, step_in, batch_in
                )

                total_den_tokens += step_den_toks
                toks_window += step_den_toks
                last_completed_step = s1
                last_completed_stream_state = post_step_stream_state

                should_log = (s1 == start_step + 1) or (s1 % cfg.log_every == 0) or (s1 == cfg.total_steps) or will_save_or_stop
                if should_log:
                    lv = float(np.asarray(loss_out)) if pass3_cfg.use_gspmd else float(np.asarray(loss_out[0]))
                    gn = float(np.asarray(gnorm_out)) if pass3_cfg.use_gspmd else float(np.asarray(gnorm_out[0]))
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
                        "pass3_preset": pass3_cfg.name,
                    }
                    if cfg_model.dilution_mode == "d4" and not cfg.case_b_stage1_ar:
                        p_d4 = params_state if pass3_cfg.use_gspmd else jax.tree_util.tree_map(lambda a: a[0], params_state)
                        b_arr = np.asarray(jax.nn.softplus(p_d4["d4_u_beta"]))
                        t_arr = np.asarray(np.exp(np.clip(np.asarray(p_d4["d4_u_tau"]), -6.0, 6.0)))
                        rec["d4_beta_mean"] = round(float(b_arr.mean()), 4)
                        rec["d4_beta_lt_005_frac"] = round(float((b_arr < 0.05).mean()), 4)
                        rec["d4_tau_mean"] = round(float(t_arr.mean()), 4)
                    loss_history.append(lv)
                    with open(metrics_path, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                    print(f"[train-pass3:{cfg.run_name}] {rec}", flush=True)
                    t_window = time.perf_counter()
                    toks_window = 0

                if hit_time_guard or hit_stop_sentinel:
                    stopped_for_time = hit_time_guard
                    stopped_for_sentinel = hit_stop_sentinel
                    _save_all(s1, upload_resume=True, reason="time_guard" if hit_time_guard else "stop_sentinel", blocking=True, force_squash=True)
                    break

                if (hit_periodic_step or hit_periodic_min) and s1 < cfg.total_steps:
                    do_res_up = bool((cfg.upload_resume_every > 0 and s1 % cfg.upload_resume_every == 0) or hit_periodic_min)
                    _save_all(s1, upload_resume=do_res_up, reason="periodic", blocking=False)
                    if do_res_up:
                        t_last_resume_upload = time.perf_counter()
                    if next_fut is None:
                        next_fut = pool.submit(_build_sharded_step_batch, s1, base._resolve_block_size(s1, cfg))

    except KeyboardInterrupt:
        stopped_for_interrupt = True
        print(f"\n[Interrupt:{cfg.run_name}] Saving safe resumable checkpoint at step {last_completed_step}...", flush=True)
        _restore(last_completed_stream_state)
        _save_all(last_completed_step, upload_resume=True, reason="interrupt", blocking=True, force_squash=True)

    final_step = last_completed_step
    completed = (final_step >= cfg.total_steps) and (not stopped_for_time) and (not stopped_for_interrupt) and (not stopped_for_sentinel)
    summary = {
        "run_name": cfg.run_name,
        "pass3_preset": pass3_cfg.name,
        "completed": completed,
        "last_step": final_step,
        "total_steps": cfg.total_steps,
        "total_den_tokens": total_den_tokens,
        "trainable_params": n_trainable,
        "n_devices": n_dev,
        "wall_seconds_this_session": round(time.perf_counter() - t_sess0, 2),
        "stopped_for_time": stopped_for_time,
        "stopped_for_sentinel": stopped_for_sentinel,
        "stopped_for_interrupt": stopped_for_interrupt,
        "ema_checkpoint": str(ema_path),
        "initial_loss": round(loss_history[0], 5) if loss_history else None,
        "final_loss": round(loss_history[-1], 5) if loss_history else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    try:
        if completed:
            _save_all(
                final_step, upload_resume=False, reason="final", blocking=True,
                extra_files=[(summary_path, f"logs/{summary_path.name}")], force_squash=True,
            )
    finally:
        _wait_inflight_upload()
        upload_pool.shutdown(wait=True)
    return summary


def run_phase3_tpu_pass3(
    *,
    arm: str,
    pass3_preset: str = "r4_full_gspmd",
    compile_cache_dir: str = "/kaggle/working/jax_cache",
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
    checkpoint_every: int = 2000,
    upload_resume_every: int = 4000,
    upload_resume_every_min: float = 30.0,
    hf_squash_every_uploads: int = 5,
    out_dir: str = "./twotower_tpu_out",
    seed: int = 1337,
    remat: bool = True,
) -> dict[str, Any]:
    """Press-play Pass 3 runner (supports `arm1_rope`, `arm2_nope`, `arm2_nope_option2c`, `arm3_dilution`, `case_b`)."""
    enable_persistent_compile_cache(compile_cache_dir)
    p3 = Pass3Config.from_preset(pass3_preset)
    session_t0 = time.perf_counter()
    preset = ARM_PRESETS_PASS3[arm]
    eff_steps = int(preset["default_steps"]) if total_steps is None else int(total_steps)
    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    devs = jax.local_devices()
    plat = devs[0].platform
    compute_dtype = jnp.bfloat16 if plat in ("tpu", "gpu") else jnp.float32
    print(f"=== Small-TwoTower Pass 3 TPU Runner ({arm} | preset={p3.name}) ===", flush=True)
    print(f"Devices: {len(devs)}x {devs[0].device_kind} ({plat}) | Compute dtype: {compute_dtype}", flush=True)
    print(f"Target steps: {eff_steps} ({eff_steps * 65536 / 1e6:.1f}M den-tok) | Max hours: {max_hours}h", flush=True)

    if hf_repo and hf_token:
        base.hf_ensure_repo(hf_repo, hf_token)
        print(f"HF Sync ENABLED -> {hf_repo} (private)", flush=True)

    val_u16 = base.open_llmc_uint16_shard(base.download_fineweb_shard(base.FINEWEB_VAL_SHARD))
    train_arrs = [
        np.asarray(base.open_llmc_uint16_shard(base.download_fineweb_shard(base.fineweb_train_shard_name(i))))
        for i in range(1, n_train_shards + 1)
    ]
    train_u16 = np.concatenate(train_arrs, axis=0)
    del train_arrs

    sd_a, cfg_a = base.load_royer_pretrained_jax(preset["repo_a"])
    sd_b, cfg_b = (sd_a, cfg_a) if preset["repo_b"] == preset["repo_a"] else base.load_royer_pretrained_jax(preset["repo_b"])

    if run_gate0:
        print("[Gate 0] Running untuned Tower A AR NLL parity check (256 val seqs, seed=9999)...", flush=True)
        x_val, doc_val, valid_val = base.build_eval_batches(val_u16, n_seqs=256, seed=9999)
        g0 = base.eval_gate0_tower_a_ar_nll_jax(
            sd_a, cfg_a, x_val, doc_val, valid_val, batch_size=8, block_size=16, compute_dtype=compute_dtype
        )
        ref = base.GATE0_AR_NLL_REFS.get(preset["repo_a"])
        if ref is not None:
            diff = abs(g0["ar_nll_all"] - ref)
            print(f"[Gate 0] Measured ar_nll_all={g0['ar_nll_all']:.5f} vs Mac Studio ref={ref:.5f} (|diff|={diff:.5f})", flush=True)
            if diff >= 0.005:
                raise RuntimeError(f"GATE 0 PARITY FAILED: |diff|={diff:.5f} >= 0.005 nats!")
            print("[Gate 0] PASS (< 0.005 nats parity confirmed!)", flush=True)
        else:
            print(f"[Gate 0] Measured ar_nll_all={g0['ar_nll_all']:.5f}", flush=True)
            if not (2.5 < g0["ar_nll_all"] < 3.5):
                raise RuntimeError(f"GATE 0 SANITY FAILED: {g0['ar_nll_all']}")

    warm_ckpt_path = case_b_warm_ckpt_local
    if arm == "case_b":
        default_warm = out_p / "probe_b2_r256_d4_frozen_b_ema.safetensors"
        if (not warm_ckpt_path) and default_warm.is_file():
            warm_ckpt_path = str(default_warm)
        if (not warm_ckpt_path) and hf_repo and hf_token:
            dl_w = base.hf_try_download_file("probe_b2_r256_d4_frozen_b_ema.safetensors", hf_repo, hf_token, out_p / "_hf_dl")
            if dl_w is not None and dl_w.is_file():
                os.replace(dl_w, default_warm)
                warm_ckpt_path = str(default_warm)
                print(f"[case_b] Downloaded warm-start bridge from HF -> {default_warm}", flush=True)
        if (not warm_ckpt_path) and auto_case_b_warmstart:
            w_model_cfg = base.TwoTowerConfig(
                tower_a=cfg_a, tower_b=cfg_b, block_size=16, max_block_size=16,
                mask_token_id=cfg_b.mask_id, v_real=cfg_b.v_real, eot_id=cfg_b.eot_id,
                freeze_tower_a=True, logit_mode="unshifted", dilution_mode="d0",
                slot_mode="none", bridge_mode="b2_r64_d4", bridge_rank=256,
            )
            fa_w, fb_w, tr_w = base.init_twotower_params_np(w_model_cfg, sd_a, sd_b, seed=seed, case_b_stage1_ar=True)
            warm_packer = base.BlockAlignedDocPacker(train_u16, eot_id=base.GPT2_EOT_ID, v_real=base.GPT2_V_REAL, seq_len=1024, align=16, seed=seed)
            warm_tcfg = base.TrainConfig(
                run_name="probe_b2_r256_d4_frozen_b", total_steps=case_b_warm_steps, seq_len=1024, block_size=16,
                unique_seqs_per_step=64, micro_batch_unique_per_dev=max(2, micro_batch_per_dev * 2),
                complementary_masking=False, lr_backbone=1.0e-4, lr_bridge_alpha=1.0e-2, lr_bridge_alpha_min=5.0e-4,
                lr_bridge_ab=1.0e-3, lr_bridge_ab_min=1.0e-4, ema_max=0.990, seed=seed, log_every=25,
                checkpoint_every=200, upload_resume_every=200, upload_resume_every_min=upload_resume_every_min,
                hf_squash_every_uploads=hf_squash_every_uploads, max_hours=max_hours, remat=remat,
                case_b_stage1_ar=True, copy_align_steps=152, copy_align_prob=0.10,
            )
            w_sum = train_twotower_tpu_pass3_jax(
                w_model_cfg, fa_w, fb_w, tr_w, warm_packer, warm_tcfg,
                pass3_cfg=p3, out_dir=out_p,
                ema_filename="probe_b2_r256_d4_frozen_b_ema.safetensors",
                resume_prefix="probe_b2_r256_d4_frozen_b_jax_resume",
                hf_repo=hf_repo, hf_token=hf_token, compute_dtype=compute_dtype, session_start_time=session_t0,
            )
            if not w_sum["completed"]:
                return w_sum
            warm_ckpt_path = str(default_warm)

    tt_cfg = base.TwoTowerConfig(
        tower_a=cfg_a, tower_b=cfg_b, block_size=16, max_block_size=16,
        mask_token_id=cfg_b.mask_id, v_real=cfg_b.v_real, eot_id=cfg_b.eot_id,
        freeze_tower_a=True,
        logit_mode=preset["logit_mode"], dilution_mode=preset["dilution_mode"],
        slot_mode=preset["slot_mode"], bridge_mode=preset["bridge_mode"],
        bridge_rank=int(preset["bridge_rank"]), d4_tau_init=float(preset["d4_tau_init"]),
    )
    fa_np, fb_np, tr_np = base.init_twotower_params_np(
        tt_cfg, sd_a, sd_b, seed=seed, case_b_warm_ckpt=warm_ckpt_path, case_b_stage1_ar=False
    )
    del sd_a, sd_b
    gc.collect()

    s_b8 = max(1, int(round(eff_steps * 0.10)))
    s_b16 = max(s_b8 + 1, int(round(eff_steps * 0.30)))
    packer = base.BlockAlignedDocPacker(train_u16, eot_id=base.GPT2_EOT_ID, v_real=base.GPT2_V_REAL, seq_len=1024, align=16, seed=seed)

    tcfg = base.TrainConfig(
        run_name=f"phase3_{arm}_s1",
        total_steps=eff_steps,
        seq_len=1024,
        block_size=16,
        block_schedule=((0, 4), (s_b8, 8), (s_b16, 16)),
        unique_seqs_per_step=32,
        micro_batch_unique_per_dev=micro_batch_per_dev,
        complementary_masking=True,
        cdlm_alpha=0.1, cdlm_lambda=0.5, cdlm_clean_weight=1.0, cdlm_clean_subsample=0.25,
        cdlm_plausible_frac=float(preset["cdlm_plausible_frac"]),
        p_splice=0.5, use_prerope_reindex=True,
        lr_backbone=1.0e-4, lr_slot_mult=5.0, lr_d4=5.0e-4,
        lr_bridge_alpha=3.0e-4, lr_bridge_alpha_min=3.0e-5, lr_bridge_ab=2.0e-4, lr_bridge_ab_min=2.0e-5,
        ema_max=0.999, seed=seed, log_every=log_every,
        checkpoint_every=checkpoint_every, upload_resume_every=upload_resume_every,
        upload_resume_every_min=upload_resume_every_min, hf_squash_every_uploads=hf_squash_every_uploads,
        max_hours=max_hours, remat=remat, case_b_stage1_ar=False,
    )
    return train_twotower_tpu_pass3_jax(
        tt_cfg, fa_np, fb_np, tr_np, packer, tcfg,
        pass3_cfg=p3, out_dir=out_p,
        ema_filename=f"phase3_{arm}_stage1_ema.safetensors",
        resume_prefix=f"phase3_{arm}_stage1_jax_resume",
        hf_repo=hf_repo, hf_token=hf_token, compute_dtype=compute_dtype, session_start_time=session_t0,
    )
