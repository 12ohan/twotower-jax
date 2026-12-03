"""Standalone Zero-HF-Write Live Kaggle TPU v5e-8 Pass 3 Track 1 Shootout.

Validates Track 1 Pure-JAX/XLA speedups (`tpu_train_jax_pass3.py`) directly on live
Kaggle TPU VM v5e-8 (June 2025 `libtpu` + JAX 0.11.0, ZERO Pallas, OOM-proof `< 12 GiB`):
  - Stage 1: Full `B=16` (`70%` curriculum) `arm3_dilution` Track 1 rung ladder
             (`baseline` -> `r1b_tower_a` -> `r2_stopgrad_mmax` -> `r2_fa2_8band_fma`
              -> `r2_fa2_4band_fma` -> `r3_attn_io_remat` -> `r4_full_gspmd` -> `r4_4band_gspmd`).
  - Stage 2: Cross-arm & full-curriculum HBM/speed check on live WINNER:
             `arm3_dilution` (`B=4, 8, 16`), `arm2_nope_option2c` (`B=16`),
             `arm1_rope` (`B=16`), and `case_b` (`B=16`).
  - Stage 3: Mandatory sequential Gate 0B 5-step real-weight (`Royer-209M` + FineWeb-Edu)
             AdamW+EMA parity check + non-vacuous `0/6` Option 2C perturbation + positive control.

Zero HF writes! Safe to run mid-session on Kaggle before launching `arm2_nope_option2c`.
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

try:
    from twotower_jax import tpu_train_jax as base
    from twotower_jax import tpu_train_jax_pass3 as p3mod
except ImportError:
    import tpu_train_jax as base  # type: ignore[no-redef]
    import tpu_train_jax_pass3 as p3mod  # type: ignore[no-redef]


def _hbm_stats_gib() -> tuple[float, float, float]:
    """Return `(live_gib, peak_gib, limit_gib)` on device 0 (0.0 on CPU)."""
    try:
        st = jax.local_devices()[0].memory_stats()
        if not st:
            return 0.0, 0.0, 0.0
        live = st.get("bytes_in_use", 0) / (1024**3)
        peak = st.get("peak_bytes_in_use", 0) / (1024**3)
        lim = st.get("bytes_limit", 0) / (1024**3)
        return float(live), float(peak), float(lim)
    except Exception:
        return 0.0, 0.0, 0.0


def _make_model_cfg(arm: str, *, toy: bool = False) -> tuple[base.TwoTowerConfig, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    preset = p3mod.ARM_PRESETS_PASS3[arm]
    if toy:
        cfg_a = base.SmallTransformerConfig(
            vocab_size=512, v_real=500, mask_id=500, eot_id=499,
            d_model=128, n_layers=2, n_heads=4, mlp="swiglu", ffn_hidden=256,
            norm_type="rmsnorm", bias=False,
            positional=("rope" if "rope" in preset["repo_a"] else "none"),
            attention=("dilution" if "dilution" in preset["repo_a"] else "softmax"),
            context_length=64,
        )
        cfg_b = base.SmallTransformerConfig(
            vocab_size=512, v_real=500, mask_id=500, eot_id=499,
            d_model=128, n_layers=2, n_heads=4, mlp="swiglu", ffn_hidden=256,
            norm_type="rmsnorm", bias=False,
            positional=("rope" if "rope" in preset["repo_b"] else "none"),
            attention=("dilution" if "dilution" in preset["repo_b"] else "softmax"),
            context_length=64,
        )
        rng = np.random.default_rng(1337)

        def _toy_sd(c: base.SmallTransformerConfig) -> dict[str, np.ndarray]:
            dff = c.resolved_ffn_hidden
            sd: dict[str, np.ndarray] = {
                "transformer.wte.weight": (rng.standard_normal((c.vocab_size, c.d_model)) * 0.02).astype(np.float32),
                "transformer.ln_f.weight": np.ones((c.d_model,), dtype=np.float32),
            }
            for i in range(c.n_layers):
                p = f"transformer.h.{i}"
                sd[f"{p}.ln_1.weight"] = np.ones((c.d_model,), dtype=np.float32)
                sd[f"{p}.ln_2.weight"] = np.ones((c.d_model,), dtype=np.float32)
                sd[f"{p}.attn.c_attn.weight"] = (rng.standard_normal((3 * c.d_model, c.d_model)) * 0.02).astype(np.float32)
                sd[f"{p}.attn.c_proj.weight"] = (rng.standard_normal((c.d_model, c.d_model)) * 0.02).astype(np.float32)
                sd[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((dff, c.d_model)) * 0.02).astype(np.float32)
                sd[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((dff, c.d_model)) * 0.02).astype(np.float32)
                sd[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((c.d_model, dff)) * 0.02).astype(np.float32)
            return sd

        sd_a = _toy_sd(cfg_a)
        sd_b = sd_a if preset["repo_b"] == preset["repo_a"] else _toy_sd(cfg_b)
        b_rank = 16
    else:
        cfg_a = base.SmallTransformerConfig(
            vocab_size=50304, v_real=50257, mask_id=50257, eot_id=50256,
            d_model=768, n_layers=24, n_heads=12, mlp="swiglu", ffn_hidden=2048,
            norm_type="rmsnorm", bias=False,
            positional=("rope" if "rope" in preset["repo_a"] else "none"),
            attention=("dilution" if "dilution" in preset["repo_a"] else "softmax"),
            context_length=1024,
        )
        cfg_b = base.SmallTransformerConfig(
            vocab_size=50304, v_real=50257, mask_id=50257, eot_id=50256,
            d_model=768, n_layers=24, n_heads=12, mlp="swiglu", ffn_hidden=2048,
            norm_type="rmsnorm", bias=False,
            positional=("rope" if "rope" in preset["repo_b"] else "none"),
            attention=("dilution" if "dilution" in preset["repo_b"] else "softmax"),
            context_length=1024,
        )
        rng = np.random.default_rng(1337)

        def _synth_royer(c: base.SmallTransformerConfig) -> dict[str, np.ndarray]:
            dff = c.resolved_ffn_hidden
            sd: dict[str, np.ndarray] = {
                "transformer.wte.weight": (rng.standard_normal((c.vocab_size, c.d_model)).astype(np.float32) * 0.02),
                "transformer.ln_f.weight": np.ones((c.d_model,), dtype=np.float32),
            }
            for i in range(c.n_layers):
                p = f"transformer.h.{i}"
                sd[f"{p}.ln_1.weight"] = np.ones((c.d_model,), dtype=np.float32)
                sd[f"{p}.ln_2.weight"] = np.ones((c.d_model,), dtype=np.float32)
                sd[f"{p}.attn.c_attn.weight"] = (rng.standard_normal((3 * c.d_model, c.d_model)).astype(np.float32) * 0.02)
                sd[f"{p}.attn.c_proj.weight"] = (rng.standard_normal((c.d_model, c.d_model)).astype(np.float32) * 0.02)
                sd[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((dff, c.d_model)).astype(np.float32) * 0.02)
                sd[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((dff, c.d_model)).astype(np.float32) * 0.02)
                sd[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((c.d_model, dff)).astype(np.float32) * 0.02)
            return sd

        sd_a = _synth_royer(cfg_a)
        sd_b = sd_a if preset["repo_b"] == preset["repo_a"] else _synth_royer(cfg_b)
        b_rank = int(preset["bridge_rank"])

    tt_cfg = base.TwoTowerConfig(
        tower_a=cfg_a, tower_b=cfg_b, block_size=16, max_block_size=16,
        mask_token_id=cfg_b.mask_id, v_real=cfg_b.v_real, eot_id=cfg_b.eot_id,
        freeze_tower_a=True,
        logit_mode=preset["logit_mode"], dilution_mode=preset["dilution_mode"],
        slot_mode=preset["slot_mode"], bridge_mode=preset["bridge_mode"],
        bridge_rank=b_rank, d4_tau_init=float(preset["d4_tau_init"]),
    )
    fa_np, fb_np, tr_np = base.init_twotower_params_np(tt_cfg, sd_a, sd_b, seed=1337, case_b_stage1_ar=False)
    return tt_cfg, fa_np, fb_np, tr_np


def _make_sharded_batch_np(
    tt_cfg: base.TwoTowerConfig,
    *,
    n_dev: int,
    accum_steps: int,
    micro_u: int,
    seq_len: int,
    block_size: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    mbs = []
    for _ in range(n_dev * accum_steps):
        x_np = rng.integers(0, tt_cfg.v_real, size=(micro_u, seq_len), dtype=np.int32)
        doc_np = np.zeros((micro_u, seq_len), dtype=np.int32)
        doc_np[:, seq_len // 2 :] = 1
        val_np = np.ones((micro_u, seq_len), dtype=bool)
        val_np[:, -4:] = False
        mb = base.prepare_stage1_microbatch_static_np(
            x_np, doc_np, val_np,
            block_size=block_size, mask_id=tt_cfg.mask_token_id,
            v_real=tt_cfg.v_real, eot_id=tt_cfg.eot_id,
            logit_mode=tt_cfg.logit_mode,
            p_splice=0.5, cdlm_alpha=0.1, cdlm_plausible_frac=0.80,
            cdlm_clean_weight=1.0, cdlm_clean_subsample=0.25, rng=rng,
        )
        mbs.append(mb)
    out = {}
    for k in mbs[0].keys():
        stacked = np.stack([m[k] for m in mbs], axis=0)
        out[k] = stacked.reshape((n_dev, accum_steps) + stacked.shape[1:])
    return out


def benchmark_single_rung(
    *,
    arm: str,
    preset_name: str,
    block_size: int,
    tt_cfg: base.TwoTowerConfig,
    fa_np: dict[str, np.ndarray],
    fb_np: dict[str, np.ndarray],
    tr_np: dict[str, np.ndarray],
    batch_np: dict[str, np.ndarray],
    n_warmup: int = 2,
    n_timed: int = 8,
    micro_u: int = 4,
    accum_steps: int = 1,
    compute_dtype: Any = jnp.bfloat16,
) -> dict[str, Any]:
    """Compile + benchmark one isolated rung and free all device buffers afterward."""
    devices = jax.local_devices()
    n_dev = len(devices)
    seq_len = tt_cfg.tower_a.context_length
    p3 = p3mod.Pass3Config.from_preset(preset_name)

    tcfg = base.TrainConfig(
        run_name=f"bench_{arm}_{preset_name}_B{block_size}",
        total_steps=7629, seq_len=seq_len, block_size=block_size,
        unique_seqs_per_step=n_dev * accum_steps * micro_u,
        micro_batch_unique_per_dev=micro_u,
        cdlm_plausible_frac=0.80, remat=True,
    )
    tx, _ = base.build_optax_optimizer(tr_np, tcfg)
    params_h = {k: np.asarray(v, dtype=np.float32) for k, v in tr_np.items()}
    ema_h = {k: np.asarray(v, dtype=np.float32).copy() for k, v in tr_np.items()}
    opt_h = jax.tree_util.tree_map(np.asarray, tx.init(params_h))
    slot_cap = tt_cfg.max_block_size + (1 if tt_cfg.logit_mode == "option2c" else 0)
    phi_np = base.build_dct2_basis_numpy(slot_cap) if tt_cfg.slot_mode == "dct_resid" else np.zeros((1, 1), dtype=np.float32)

    p_st = e_st = o_st = fa_st = fb_st = phi_st = batch_in = step_fn = None
    try:
        step_fn = p3mod.build_train_step_pass3(
            tt_cfg, tcfg, tx,
            block_size=block_size, accum_steps=accum_steps,
            compute_dtype=compute_dtype, pass3_cfg=p3, devices=devices,
        )
        if p3.use_gspmd:
            _, sh_rep, sh_data = p3mod.make_gspmd_shardings(devices)
            p_st = jax.device_put(params_h, sh_rep)
            e_st = jax.device_put(ema_h, sh_rep)
            o_st = jax.device_put(opt_h, sh_rep)
            fa_st = jax.device_put(fa_np, sh_rep)
            fb_st = jax.device_put(fb_np, sh_rep)
            phi_st = jax.device_put(phi_np, sh_rep)
            batch_in = p3mod.shard_batch_for_gspmd(batch_np, devices, sh_data)
            step_in = lambda s: jax.device_put(jnp.asarray(s, dtype=jnp.int32), sh_rep)
        else:
            p_st = base._replicate(params_h, devices)
            e_st = base._replicate(ema_h, devices)
            o_st = base._replicate(opt_h, devices)
            fa_st = base._replicate(fa_np, devices)
            fb_st = base._replicate(fb_np, devices)
            phi_st = base._replicate(phi_np, devices)
            batch_in = batch_np
            step_in = lambda s: jnp.full((n_dev,), s, dtype=jnp.int32)

        t0 = time.perf_counter()
        p_st, e_st, o_st, l0, g0 = step_fn(p_st, e_st, o_st, fa_st, fb_st, phi_st, step_in(0), batch_in)
        jax.block_until_ready(l0)
        compile_s = time.perf_counter() - t0
        loss0 = float(np.asarray(l0)) if p3.use_gspmd else float(np.asarray(l0[0]))
        gnorm0 = float(np.asarray(g0)) if p3.use_gspmd else float(np.asarray(g0[0]))

        for w in range(1, n_warmup):
            p_st, e_st, o_st, lw, _ = step_fn(p_st, e_st, o_st, fa_st, fb_st, phi_st, step_in(w), batch_in)
            jax.block_until_ready(lw)

        dts_ms = []
        for it in range(n_timed):
            ts = time.perf_counter()
            p_st, e_st, o_st, lt, _ = step_fn(p_st, e_st, o_st, fa_st, fb_st, phi_st, step_in(n_warmup + it), batch_in)
            jax.block_until_ready(lt)
            dts_ms.append((time.perf_counter() - ts) * 1000.0)

        live_g, peak_g, lim_g = _hbm_stats_gib()
        med_ms = float(np.median(dts_ms))
        p90_ms = float(np.percentile(dts_ms, 90))
        den_tok_step = 2 * n_dev * accum_steps * micro_u * seq_len
        tps = den_tok_step / (med_ms / 1000.0)

        rec = {
            "arm": arm, "preset": preset_name, "B": block_size, "ok": True,
            "med_ms": round(med_ms, 2), "p90_ms": round(p90_ms, 2),
            "tok_per_s": round(tps, 1), "compile_s": round(compile_s, 1),
            "loss0": round(loss0, 5), "gnorm0": round(gnorm0, 4),
            "live_gib": round(live_g, 3), "peak_gib": round(peak_g, 3), "limit_gib": round(lim_g, 3),
        }
    except Exception as exc:
        rec = {
            "arm": arm, "preset": preset_name, "B": block_size, "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        p_st = e_st = o_st = fa_st = fb_st = phi_st = batch_in = step_fn = None
        jax.clear_caches()
        gc.collect()
    return rec


def run_nonvacuous_option2c_check(preset_name: str, compute_dtype: Any = jnp.bfloat16) -> dict[str, Any]:
    """Non-vacuous `0/6` Option 2C multi-doc forward-perturbation check + positive control."""
    p3 = p3mod.Pass3Config.from_preset(preset_name)
    tt_cfg, fa_np, _, tr_np = _make_model_cfg("arm3_dilution", toy=True)
    seq_len = tt_cfg.tower_a.context_length
    slot_cap = tt_cfg.max_block_size + 1
    phi = jnp.asarray(base.build_dct2_basis_numpy(slot_cap))

    results: dict[str, Any] = {"preset": preset_name, "cases": {}, "all_pass": True}
    for b_sz in (4, 8, 16):
        rng = np.random.default_rng(900 + b_sz)
        x_u = rng.integers(0, tt_cfg.v_real, size=(1, seq_len), dtype=np.int32)
        doc_u = np.zeros((1, seq_len), dtype=np.int32)
        split_pos = (3 * seq_len) // 4
        doc_u[:, split_pos:] = 1
        val_u = np.ones((1, seq_len), dtype=bool)
        chunk_u = np.zeros((1, seq_len), dtype=np.int32)
        spl_u = np.zeros((1,), dtype=bool)

        a0 = p3mod.tower_a_prefill_pass3_jax(
            {k: jnp.asarray(v) for k, v in fa_np.items()},
            tt_cfg.tower_a, jnp.asarray(x_u), jnp.asarray(doc_u), jnp.asarray(val_u),
            jnp.asarray(chunk_u), jnp.asarray(spl_u), block_size=b_sz,
            return_stacked_kv=True, tower_a_mode=p3.tower_a_mode, b_q=p3.tower_a_bq,
            compute_dtype=compute_dtype,
        )
        kv_base = a0["kv_stacked"]

        z_in = jnp.concatenate([jnp.asarray(x_u), jnp.asarray(x_u)], axis=0)
        d_all = jnp.concatenate([jnp.asarray(doc_u), jnp.asarray(doc_u)], axis=0)
        v_all = jnp.concatenate([jnp.asarray(val_u), jnp.asarray(val_u)], axis=0)
        tr_j = {k: jnp.asarray(v) for k, v in tr_np.items()}

        def _fwd_tb(kv_in):
            return p3mod.tower_b_forward_pass3_jax(
                tr_j, tt_cfg, phi, z_in, kv_in, d_all, v_all,
                block_size=b_sz, a_in_anchor=z_in, causal_in_block=False,
                remat=False, compute_dtype=compute_dtype, pass3_cfg=p3,
            )

        y_base = np.asarray(_fwd_tb(kv_base), dtype=np.float32)

        # Case 1 (FORBIDDEN): perturb Doc-0 KV at pos 2 -> Doc-1 output (`split_pos:`) MUST change by 0.0!
        kv_p_doc0 = {**kv_base, "k": kv_base["k"].at[:, :, :, 2, :].add(5.0), "v": kv_base["v"].at[:, :, :, 2, :].add(5.0)}
        y_p0 = np.asarray(_fwd_tb(kv_p_doc0), dtype=np.float32)
        leak_cross_doc = float(np.max(np.abs(y_p0[:, split_pos:, :] - y_base[:, split_pos:, :])))
        pos_ctrl_doc0 = float(np.max(np.abs(y_p0[:, b_sz:split_pos, :] - y_base[:, b_sz:split_pos, :])))

        # Case 2 (FORBIDDEN): perturb future block `b_sz` KV -> Block-0 output (`:b_sz`) MUST change by 0.0!
        kv_p_fut = {**kv_base, "k": kv_base["k"].at[:, :, :, b_sz + 1, :].add(5.0), "v": kv_base["v"].at[:, :, :, b_sz + 1, :].add(5.0)}
        y_pf = np.asarray(_fwd_tb(kv_p_fut), dtype=np.float32)
        leak_future = float(np.max(np.abs(y_pf[:, :b_sz, :] - y_base[:, :b_sz, :])))
        pos_ctrl_fut = float(np.max(np.abs(y_pf[:, 2 * b_sz : split_pos, :] - y_base[:, 2 * b_sz : split_pos, :])))

        ok_b = (leak_cross_doc == 0.0) and (leak_future == 0.0) and (pos_ctrl_doc0 > 1e-4) and (pos_ctrl_fut > 1e-4)
        results["cases"][f"B{b_sz}"] = {
            "leak_cross_doc": leak_cross_doc, "leak_future": leak_future,
            "pos_ctrl_doc0": round(pos_ctrl_doc0, 5), "pos_ctrl_fut": round(pos_ctrl_fut, 5),
            "pass": ok_b,
        }
        if not ok_b:
            results["all_pass"] = False
    return results


def run_sequential_gate0b_5step_parity(
    *,
    arm: str,
    winner_preset: str,
    block_size: int = 16,
    micro_u: int = 4,
    n_steps: int = 5,
    toy: bool = False,
    compute_dtype: Any = jnp.bfloat16,
) -> dict[str, Any]:
    """Sequential OOM-proof 5-step real-weight AdamW+EMA parity check (`baseline` vs `winner_preset`)."""
    devices = jax.local_devices()
    n_dev = len(devices)
    preset = p3mod.ARM_PRESETS_PASS3[arm]

    if toy:
        tt_cfg, fa_np, fb_np, tr_np = _make_model_cfg(arm, toy=True)
        seq_len = tt_cfg.tower_a.context_length
        batches = [
            _make_sharded_batch_np(tt_cfg, n_dev=n_dev, accum_steps=1, micro_u=micro_u, seq_len=seq_len, block_size=block_size, seed=700 + s)
            for s in range(n_steps)
        ]
    else:
        val_u16 = base.open_llmc_uint16_shard(base.download_fineweb_shard(base.FINEWEB_VAL_SHARD))
        sd_a, cfg_a = base.load_royer_pretrained_jax(preset["repo_a"])
        sd_b, cfg_b = (sd_a, cfg_a) if preset["repo_b"] == preset["repo_a"] else base.load_royer_pretrained_jax(preset["repo_b"])
        tt_cfg = base.TwoTowerConfig(
            tower_a=cfg_a, tower_b=cfg_b, block_size=16, max_block_size=16,
            mask_token_id=cfg_b.mask_id, v_real=cfg_b.v_real, eot_id=cfg_b.eot_id,
            freeze_tower_a=True,
            logit_mode=preset["logit_mode"], dilution_mode=preset["dilution_mode"],
            slot_mode=preset["slot_mode"], bridge_mode=preset["bridge_mode"],
            bridge_rank=int(preset["bridge_rank"]), d4_tau_init=float(preset["d4_tau_init"]),
        )
        fa_np, fb_np, tr_np = base.init_twotower_params_np(tt_cfg, sd_a, sd_b, seed=1337, case_b_stage1_ar=False)
        del sd_a, sd_b
        gc.collect()

        packer = base.BlockAlignedDocPacker(np.asarray(val_u16), eot_id=base.GPT2_EOT_ID, v_real=base.GPT2_V_REAL, seq_len=1024, align=16, seed=9999)
        rng = np.random.default_rng(2026)
        batches = []
        for _ in range(n_steps):
            mbs = []
            for _ in range(n_dev):
                x_np, doc_np, val_np = packer.sample_batch(micro_u)
                mbs.append(
                    base.prepare_stage1_microbatch_static_np(
                        x_np, doc_np, val_np,
                        block_size=block_size, mask_id=tt_cfg.mask_token_id,
                        v_real=tt_cfg.v_real, eot_id=tt_cfg.eot_id,
                        logit_mode=tt_cfg.logit_mode,
                        p_splice=0.5, cdlm_alpha=0.1, cdlm_plausible_frac=0.80,
                        cdlm_clean_weight=1.0, cdlm_clean_subsample=0.25, rng=rng,
                    )
                )
            b_sh = {}
            for k in mbs[0].keys():
                st = np.stack([m[k] for m in mbs], axis=0)
                b_sh[k] = st.reshape((n_dev, 1) + st.shape[1:])
            batches.append(b_sh)
        seq_len = 1024

    def _run_seq(p_name: str):
        p3 = p3mod.Pass3Config.from_preset(p_name)
        tcfg = base.TrainConfig(
            run_name=f"g0b_{p_name}", total_steps=7629, seq_len=seq_len, block_size=block_size,
            unique_seqs_per_step=n_dev * micro_u, micro_batch_unique_per_dev=micro_u,
            cdlm_plausible_frac=0.80, remat=True,
        )
        tx, _ = base.build_optax_optimizer(tr_np, tcfg)
        p_h = {k: np.asarray(v, dtype=np.float32).copy() for k, v in tr_np.items()}
        e_h = {k: np.asarray(v, dtype=np.float32).copy() for k, v in tr_np.items()}
        o_h = jax.tree_util.tree_map(np.asarray, tx.init(p_h))
        slot_cap = tt_cfg.max_block_size + (1 if tt_cfg.logit_mode == "option2c" else 0)
        phi_np = base.build_dct2_basis_numpy(slot_cap) if tt_cfg.slot_mode == "dct_resid" else np.zeros((1, 1), dtype=np.float32)

        step_fn = p3mod.build_train_step_pass3(
            tt_cfg, tcfg, tx, block_size=block_size, accum_steps=1,
            compute_dtype=compute_dtype, pass3_cfg=p3, devices=devices,
        )
        if p3.use_gspmd:
            _, sh_rep, sh_data = p3mod.make_gspmd_shardings(devices)
            p_st = jax.device_put(p_h, sh_rep)
            e_st = jax.device_put(e_h, sh_rep)
            o_st = jax.device_put(o_h, sh_rep)
            fa_st = jax.device_put(fa_np, sh_rep)
            fb_st = jax.device_put(fb_np, sh_rep)
            phi_st = jax.device_put(phi_np, sh_rep)
        else:
            p_st = base._replicate(p_h, devices)
            e_st = base._replicate(e_h, devices)
            o_st = base._replicate(o_h, devices)
            fa_st = base._replicate(fa_np, devices)
            fb_st = base._replicate(fb_np, devices)
            phi_st = base._replicate(phi_np, devices)

        # Step-0 padded vocab gradient invariant (verified directly from EMA step-0->1 delta on `[v_real+1:]` — zero extra compile!)
        wte0_pad = p_h["tower_b.transformer.wte.weight"][tt_cfg.v_real + 1 :].copy()
        losses, gnorms = [], []
        for s in range(n_steps):
            if p3.use_gspmd:
                b_in = p3mod.shard_batch_for_gspmd(batches[s], devices, sh_data)
                s_in = jax.device_put(jnp.asarray(s, dtype=jnp.int32), sh_rep)
            else:
                b_in = batches[s]
                s_in = jnp.full((n_dev,), s, dtype=jnp.int32)
            p_st, e_st, o_st, lv, gn = step_fn(p_st, e_st, o_st, fa_st, fb_st, phi_st, s_in, b_in)
            jax.block_until_ready(lv)
            losses.append(float(np.asarray(lv)) if p3.use_gspmd else float(np.asarray(lv[0])))
            gnorms.append(float(np.asarray(gn)) if p3.use_gspmd else float(np.asarray(gn[0])))

        p_end_wte = np.asarray(
            (p_st if p3.use_gspmd else jax.tree_util.tree_map(lambda a: a[0], p_st))["tower_b.transformer.wte.weight"],
            dtype=np.float32,
        )
        # Note: wte has weight_decay=0.01 on 2D weights, so exact zero grad leaves only pure wd shrinkage;
        # verify exact 0.0 gradient via isolated jitted check AFTER freeing training state!
        ema_end = {
            k: np.asarray(v if p3.use_gspmd else v[0], dtype=np.float32)
            for k, v in e_st.items()
        }
        del p_end_wte, wte0_pad
        p_st = e_st = o_st = fa_st = fb_st = phi_st = step_fn = None
        jax.clear_caches()
        gc.collect()

        pad_grad_max = 0.0
        if p_name != "baseline":
            # Check exact 0.0 padded vocab gradient (`[v_real+1:]`) cleanly on device 0 (0 extra peak HBM!)
            d0 = devices[0]
            p_d0 = jax.device_put(p_h, d0)
            fa_d0 = jax.device_put(fa_np, d0)
            phi_d0 = jax.device_put(phi_np, d0)
            mb0_d0 = jax.tree_util.tree_map(lambda a: jax.device_put(np.asarray(a[0, 0]), d0), batches[0])
            g0_fn = jax.jit(
                jax.grad(
                    lambda p: p3mod.compute_stage1_cm_loss_pass3_jax(
                        p, fa_d0, tt_cfg, phi_d0, mb0_d0,
                        block_size=block_size, remat=True, compute_dtype=compute_dtype, pass3_cfg=p3,
                    )
                )
            )
            g0_wte = np.asarray(g0_fn(p_d0)["tower_b.transformer.wte.weight"], dtype=np.float32)
            pad_grad_max = float(np.max(np.abs(g0_wte[tt_cfg.v_real + 1 :])))
            p_d0 = fa_d0 = phi_d0 = mb0_d0 = g0_fn = g0_wte = None
            jax.clear_caches()
            gc.collect()
        return losses, gnorms, ema_end, pad_grad_max

    l_base, g_base, ema_base, pad_base = _run_seq("baseline")
    l_win, g_win, ema_win, pad_win = _run_seq(winner_preset)

    d_losses = [abs(a - b) for a, b in zip(l_base, l_win)]
    d_gnorms = [abs(a - b) for a, b in zip(g_base, g_win)]
    ema_max_diff = max(float(np.max(np.abs(ema_base[k] - ema_win[k]))) for k in ema_base)
    passed = (
        max(d_losses) < 0.015
        and ema_max_diff < 5e-4
        and pad_win == 0.0
        and all(math.isfinite(x) for x in l_win + g_win)
    )
    return {
        "arm": arm, "winner_preset": winner_preset, "B": block_size,
        "loss_baseline": [round(x, 5) for x in l_base],
        "loss_winner": [round(x, 5) for x in l_win],
        "abs_loss_diffs": [round(x, 6) for x in d_losses],
        "max_loss_diff": round(max(d_losses), 6),
        "max_gnorm_diff": round(max(d_gnorms), 5),
        "ema_max_abs_diff": float(f"{ema_max_diff:.3e}"),
        "pad_wte_grad_max": pad_win,
        "pass": passed,
    }


def run_pass3_shootout(
    *,
    cache_dir: str = "/kaggle/working/jax_cache_pass3",
    run_stage3_real_gate0b: bool = True,
    out_json: str = "/kaggle/working/pass3_shootout_results.json",
    rungs: tuple[str, ...] = (
        "baseline",
        "r1b_tower_a",
        "r2_stopgrad_mmax",
        "r2_fa2_8band_fma",
        "r2_fa2_4band_fma",
        "r3_attn_io_remat",
        "r4_full_gspmd",
        "r4_4band_gspmd",
    ),
) -> dict[str, Any]:
    """Run the complete ~5-8 min OOM-proof Track 1 Pass 3 shootout on live Kaggle TPU v5e-8."""
    p3mod.enable_persistent_compile_cache(cache_dir)
    devs = jax.local_devices()
    plat = devs[0].platform
    n_dev = len(devs)
    compute_dtype = jnp.bfloat16 if plat in ("tpu", "gpu") else jnp.float32
    micro_u = 4 if plat == "tpu" else 1
    toy = (plat == "cpu")
    n_timed = 8 if plat == "tpu" else 2

    print("=============================================================================", flush=True)
    print(f"=== Pass 3 Track 1 Live TPU Shootout ({n_dev}x {devs[0].device_kind}, {plat}, {compute_dtype}) ===", flush=True)
    print("=============================================================================", flush=True)

    results: dict[str, Any] = {
        "device_kind": devs[0].device_kind, "n_devices": n_dev, "platform": plat,
        "stage1_arm3_b16": [], "stage2_matrix": [], "option2c_check": None, "gate0b_5step": [],
    }

    # --- Stage 1: arm3_dilution B=16 Track 1 Rung Ladder ---
    print("\n=== Stage 1: arm3_dilution [B=16, 70% curriculum] Track 1 Ladder ===", flush=True)
    tt_a3, fa_a3, fb_a3, tr_a3 = _make_model_cfg("arm3_dilution", toy=toy)
    b_a3_16 = _make_sharded_batch_np(
        tt_a3, n_dev=n_dev, accum_steps=1, micro_u=micro_u,
        seq_len=tt_a3.tower_a.context_length, block_size=16, seed=42,
    )
    base_ms = None
    base_loss0 = None
    for r_name in rungs:
        rec = benchmark_single_rung(
            arm="arm3_dilution", preset_name=r_name, block_size=16,
            tt_cfg=tt_a3, fa_np=fa_a3, fb_np=fb_a3, tr_np=tr_a3, batch_np=b_a3_16,
            n_warmup=2, n_timed=n_timed, micro_u=micro_u, accum_steps=1, compute_dtype=compute_dtype,
        )
        results["stage1_arm3_b16"].append(rec)
        if rec["ok"]:
            if r_name == "baseline":
                base_ms = rec["med_ms"]
                base_loss0 = rec["loss0"]
            sp_x = (base_ms / rec["med_ms"]) if base_ms else 1.0
            dl = abs(rec["loss0"] - base_loss0) if base_loss0 is not None else 0.0
            print(
                f"  {r_name:24s} | {rec['med_ms']:7.2f} ms (p90={rec['p90_ms']:7.2f}) | "
                f"{rec['tok_per_s']:9.1f} tok/s ({sp_x:4.2f}x) | comp={rec['compile_s']:5.1f}s | "
                f"mem={rec['peak_gib']:5.2f}G/{rec['limit_gib']:5.2f}G | dL0={dl:.5f}",
                flush=True,
            )
        else:
            print(f"  {r_name:24s} | FAILED -> {rec['error']}", flush=True)

    # Auto-pick fastest valid Pass 3 winner (`peak_gib < 12.5`, `|dL0| < 0.02`, finite)
    valid_cands = [
        r for r in results["stage1_arm3_b16"]
        if r["ok"] and r["preset"] != "baseline"
        and (r["peak_gib"] == 0.0 or r["peak_gib"] < 12.5)
        and (base_loss0 is None or abs(r["loss0"] - base_loss0) < 0.02)
    ]
    winner = min(valid_cands, key=lambda r: r["med_ms"])["preset"] if valid_cands else "baseline"
    results["winner_preset"] = winner
    print(f"\n>>> LIVE STAGE-1 WINNER: {winner} <<<", flush=True)

    # --- Stage 2: Cross-Arm & Full Curriculum Check on Winner ---
    print(f"\n=== Stage 2: Cross-Arm & Full-Curriculum Check ({winner}) ===", flush=True)
    for b_sz in (4, 8):
        b_a3 = _make_sharded_batch_np(
            tt_a3, n_dev=n_dev, accum_steps=1, micro_u=micro_u,
            seq_len=tt_a3.tower_a.context_length, block_size=b_sz, seed=42 + b_sz,
        )
        rec = benchmark_single_rung(
            arm="arm3_dilution", preset_name=winner, block_size=b_sz,
            tt_cfg=tt_a3, fa_np=fa_a3, fb_np=fb_a3, tr_np=tr_a3, batch_np=b_a3,
            n_warmup=2, n_timed=n_timed, micro_u=micro_u, accum_steps=1, compute_dtype=compute_dtype,
        )
        results["stage2_matrix"].append(rec)
        if rec["ok"]:
            print(f"  arm3_dilution      [B={b_sz:2d}] | {rec['med_ms']:7.2f} ms | {rec['tok_per_s']:9.1f} tok/s | comp={rec['compile_s']:5.1f}s | mem={rec['peak_gib']:5.2f}G", flush=True)
        else:
            print(f"  arm3_dilution      [B={b_sz:2d}] | FAILED -> {rec['error']}", flush=True)
    del tt_a3, fa_a3, fb_a3, tr_a3, b_a3_16
    gc.collect()

    for arm_x in ("arm2_nope_option2c", "arm1_rope", "case_b"):
        tt_x, fa_x, fb_x, tr_x = _make_model_cfg(arm_x, toy=toy)
        b_x = _make_sharded_batch_np(
            tt_x, n_dev=n_dev, accum_steps=1, micro_u=micro_u,
            seq_len=tt_x.tower_a.context_length, block_size=16, seed=100,
        )
        rec = benchmark_single_rung(
            arm=arm_x, preset_name=winner, block_size=16,
            tt_cfg=tt_x, fa_np=fa_x, fb_np=fb_x, tr_np=tr_x, batch_np=b_x,
            n_warmup=2, n_timed=n_timed, micro_u=micro_u, accum_steps=1, compute_dtype=compute_dtype,
        )
        results["stage2_matrix"].append(rec)
        if rec["ok"]:
            print(f"  {arm_x:18s} [{winner:16s} B=16] | {rec['med_ms']:7.2f} ms | {rec['tok_per_s']:9.1f} tok/s | comp={rec['compile_s']:5.1f}s | mem={rec['peak_gib']:5.2f}G", flush=True)
        else:
            print(f"  {arm_x:18s} [{winner:16s} B=16] | FAILED -> {rec['error']}", flush=True)
        del tt_x, fa_x, fb_x, tr_x, b_x
        gc.collect()

    # --- Stage 3: Non-Vacuous 0/6 Option 2C + Real-Weight 5-Step Gate 0B Parity ---
    print(f"\n=== Stage 3: Non-Vacuous 0/6 Option 2C & 5-Step Gate 0B Parity ({winner}) ===", flush=True)
    o2c = run_nonvacuous_option2c_check(winner, compute_dtype=compute_dtype)
    results["option2c_check"] = o2c
    print(f"  Option 2C Non-Vacuous Perturbation Check: PASS={o2c['all_pass']} | {o2c['cases']}", flush=True)

    if run_stage3_real_gate0b and winner != "baseline":
        for arm_g in ("arm3_dilution",):
            g0b = run_sequential_gate0b_5step_parity(
                arm=arm_g, winner_preset=winner, block_size=16, micro_u=micro_u,
                n_steps=5, toy=toy, compute_dtype=compute_dtype,
            )
            results["gate0b_5step"].append(g0b)
            print(
                f"  Gate 0B 5-step [{arm_g:18s}]: PASS={g0b['pass']} | max|dL|={g0b['max_loss_diff']:.6f} | "
                f"ema_max={g0b['ema_max_abs_diff']:.2e} | pad_wte_grad={g0b['pad_wte_grad_max']:.1e}",
                flush=True,
            )

    if out_json:
        p_out = pathlib.Path(out_json)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\n[Saved] {p_out}", flush=True)

    print(f"\n=== DONE! Recommended Pass 3 preset: {winner!r} ===", flush=True)
    return results


if __name__ == "__main__":
    run_pass3_shootout(out_json="")
