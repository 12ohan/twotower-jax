"""CPU parity, non-vacuous 0/6 anti-leakage, HLO, and shootout tests for Pass 3 Track 1."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")

from twotower_jax import pass3_bench_v5e8 as bench
from twotower_jax import tpu_train_jax as base
from twotower_jax import tpu_train_jax_pass3 as p3mod


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


@pytest.mark.parametrize("arm", ["arm1_rope", "arm2_nope", "arm2_nope_option2c", "arm3_dilution", "case_b"])
@pytest.mark.parametrize("block_size", [4, 8, 16])
def test_pass3_full_loss_and_grad_parity_all_arms(arm: str, block_size: int) -> None:
    """Every Pass 3 arm (incl. arm2_nope_option2c & case_b) matches 5d53ace FP32 loss & grads."""
    tt_cfg, fa_np, _, tr_np = bench._make_model_cfg(arm, toy=True)
    seq_len = tt_cfg.tower_a.context_length
    slot_cap = tt_cfg.max_block_size + (1 if tt_cfg.logit_mode == "option2c" else 0)
    phi = jnp.asarray(base.build_dct2_basis_numpy(slot_cap)) if tt_cfg.slot_mode == "dct_resid" else jnp.zeros((1, 1), dtype=jnp.float32)

    batch_sh = bench._make_sharded_batch_np(
        tt_cfg, n_dev=1, accum_steps=1, micro_u=2, seq_len=seq_len, block_size=block_size, seed=101 + block_size
    )
    mb = {k: jnp.asarray(v[0, 0]) for k, v in batch_sh.items()}
    fa_j = {k: jnp.asarray(v) for k, v in fa_np.items()}
    tr_j = {k: jnp.asarray(v) for k, v in tr_np.items()}

    l_ref, g_ref = jax.value_and_grad(
        lambda p: base.compute_stage1_cm_loss_jax(
            p, fa_j, tt_cfg, phi, mb, block_size=block_size, remat=True, compute_dtype=jnp.float32
        )
    )(tr_j)

    presets_to_check = ["r2_stopgrad_mmax", "r2_fa2_qchunk16", "r3_4band_attn_io_remat", "r4_full_gspmd"]
    for pname in presets_to_check:
        p3 = p3mod.Pass3Config.from_preset(pname)
        l_c, g_c = jax.value_and_grad(
            lambda p: p3mod.compute_stage1_cm_loss_pass3_jax(
                p, fa_j, tt_cfg, phi, mb, block_size=block_size, remat=True, compute_dtype=jnp.float32, pass3_cfg=p3
            )
        )(tr_j)
        dl = abs(float(l_ref) - float(l_c))
        assert dl < 2e-4, f"[{arm} B={block_size} {pname}] loss diff={dl:.3e}"
        # Verify padded vocab rows `[v_real+1:]` receive EXACT 0.0 gradient
        wte_g = np.asarray(g_c["tower_b.transformer.wte.weight"], dtype=np.float32)
        assert float(np.max(np.abs(wte_g[tt_cfg.v_real + 1 :]))) == 0.0
        for k in ("tower_b.transformer.wte.weight", "tower_b.transformer.h.0.attn.c_attn.weight"):
            c_val = _cos(g_ref[k], g_c[k])
            assert c_val > 0.9999, f"[{arm} B={block_size} {pname}] grad cos({k})={c_val:.6f}"
        if arm == "arm3_dilution":
            for k in ("d4_u_beta", "d4_u_tau"):
                c_val = _cos(g_ref[k], g_c[k])
                assert c_val > 0.9999, f"[{arm} B={block_size} {pname}] grad cos({k})={c_val:.6f}"
        if arm == "case_b":
            # Verify alpha==0 has finite non-zero gradients and trainable bridge K/V/u_dil/u_tau match
            for k in ("bridges.0.alpha", "bridges.0.a_k", "bridges.0.a_v", "bridges.0.u_dil", "bridges.0.u_tau"):
                arr = np.asarray(g_c[k], dtype=np.float32)
                assert np.all(np.isfinite(arr)), f"Non-finite grad in {k}"
                c_val = _cos(g_ref[k], g_c[k])
                assert c_val > 0.9995, f"[case_b B={block_size} {pname}] grad cos({k})={c_val:.6f}"


def test_pass3_case_b_block0_extreme_sp2_no_nan() -> None:
    """Stress test Case B cross-FA2 backward with `alpha==0.0` AND `sp2[key0] > 200` (no NaN!)."""
    tt_cfg, fa_np, _, tr_np = bench._make_model_cfg("case_b", toy=True)
    # Amplify K_A and Q weights to drive raw sp2 > 200 on block 0 (`has_prior=False`)
    tr_np = {**tr_np, "bridges.0.a_k": tr_np["bridges.0.a_k"] * 40.0, "bridges.0.b_k": tr_np["bridges.0.b_k"] * 40.0}
    tr_np["bridges.0.alpha"] = np.zeros_like(tr_np["bridges.0.alpha"])
    phi = jnp.asarray(base.build_dct2_basis_numpy(tt_cfg.max_block_size))
    batch_sh = bench._make_sharded_batch_np(
        tt_cfg, n_dev=1, accum_steps=1, micro_u=2, seq_len=tt_cfg.tower_a.context_length, block_size=16, seed=555
    )
    mb = {k: jnp.asarray(v[0, 0]) for k, v in batch_sh.items()}
    fa_j = {k: jnp.asarray(v) for k, v in fa_np.items()}
    tr_j = {k: jnp.asarray(v) for k, v in tr_np.items()}
    p3 = p3mod.Pass3Config.from_preset("r4_full_gspmd")

    lv, grads = jax.value_and_grad(
        lambda p: p3mod.compute_stage1_cm_loss_pass3_jax(
            p, fa_j, tt_cfg, phi, mb, block_size=16, remat=True, compute_dtype=jnp.float32, pass3_cfg=p3
        )
    )(tr_j)
    assert np.isfinite(float(lv))
    for k, v in grads.items():
        assert np.all(np.isfinite(np.asarray(v))), f"NaN/Inf in Case B grad {k}"


@pytest.mark.parametrize("preset_name", ["r2_stopgrad_mmax", "r2_fa2_qchunk16", "r3_4band_attn_io_remat", "r4_full_gspmd"])
def test_pass3_nonvacuous_option2c_leakage(preset_name: str) -> None:
    """Non-vacuous `0/6` Option 2C forward perturbation + positive control across B={4,8,16}."""
    res = bench.run_nonvacuous_option2c_check(preset_name, compute_dtype=jnp.float32)
    assert res["all_pass"], f"Option 2C check failed for {preset_name}: {res}"


def test_pass3_t1_9_attn_io_remat_reduces_dot_ops_in_hlo() -> None:
    """Verify internal `checkpoint_name('attn_y', 'attn_lse2')` cuts outer-remat recompute dots."""
    tt_cfg, fa_np, _, tr_np = bench._make_model_cfg("arm3_dilution", toy=True)
    phi = jnp.asarray(base.build_dct2_basis_numpy(tt_cfg.max_block_size + 1))
    batch_sh = bench._make_sharded_batch_np(
        tt_cfg, n_dev=1, accum_steps=1, micro_u=1, seq_len=tt_cfg.tower_a.context_length, block_size=16, seed=77
    )
    mb = {k: jnp.asarray(v[0, 0]) for k, v in batch_sh.items()}
    fa_j = {k: jnp.asarray(v) for k, v in fa_np.items()}
    tr_j = {k: jnp.asarray(v) for k, v in tr_np.items()}

    def _dot_count(preset_name: str) -> int:
        p3 = p3mod.Pass3Config.from_preset(preset_name)
        fn = jax.jit(
            jax.value_and_grad(
                lambda p: p3mod.compute_stage1_cm_loss_pass3_jax(
                    p, fa_j, tt_cfg, phi, mb, block_size=16, remat=True, compute_dtype=jnp.bfloat16, pass3_cfg=p3
                )
            )
        )
        txt = fn.lower(tr_j).as_text()
        return txt.count("stablehlo.dot_general")

    dots_r2 = _dot_count("r2_fa2_8band_fma")
    dots_r3 = _dot_count("r3_attn_io_remat")
    assert dots_r3 < dots_r2, f"Expected T1-9 to cut dot_general ops ({dots_r3} vs {dots_r2})"


def test_pass3_t1_8_gspmd_8dev_unequal_mask_parity_subprocess() -> None:
    """Verify `jit + GSPMD + vmap(per_chip_loss)` matches `pmap` across 8 simulated devices with unequal masks."""
    code = r"""
import os
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
import jax, jax.numpy as jnp, numpy as np
from twotower_jax import tpu_train_jax as base, tpu_train_jax_pass3 as p3mod, pass3_bench_v5e8 as bench

devs = jax.local_devices()
assert len(devs) == 8
tt_cfg, fa_np, fb_np, tr_np = bench._make_model_cfg("arm3_dilution", toy=True)
batch_np = bench._make_sharded_batch_np(tt_cfg, n_dev=8, accum_steps=1, micro_u=1, seq_len=64, block_size=16, seed=321)
# Deliberately make per-chip mask counts unequal so global-ratio bugs would show up!
batch_np["sup_mask_w"][0] = batch_np["sup_mask_w"][0] * 0.25
batch_np["sup_mask_w"][1] = batch_np["sup_mask_w"][1] * 2.0

tcfg = base.TrainConfig(run_name="t18_test", total_steps=100, seq_len=64, block_size=16, unique_seqs_per_step=8, micro_batch_unique_per_dev=1, remat=True)
tx, _ = base.build_optax_optimizer(tr_np, tcfg)
phi_np = base.build_dct2_basis_numpy(17)
p_h = {k: np.asarray(v, dtype=np.float32) for k, v in tr_np.items()}
e_h = {k: np.asarray(v, dtype=np.float32).copy() for k, v in tr_np.items()}
o_h = jax.tree_util.tree_map(np.asarray, tx.init(p_h))

# pmap reference (`r3_attn_io_remat`)
p_pmap = p3mod.build_train_step_pass3(tt_cfg, tcfg, tx, block_size=16, accum_steps=1, compute_dtype=jnp.float32, pass3_cfg=p3mod.Pass3Config.from_preset("r3_attn_io_remat"), devices=devs)
p1, e1, _, l1, g1 = p_pmap(
    base._replicate(p_h, devs), base._replicate(e_h, devs), base._replicate(o_h, devs),
    base._replicate(fa_np, devs), base._replicate(fb_np, devs), base._replicate(phi_np, devs),
    jnp.full((8,), 0, dtype=jnp.int32), batch_np,
)
# GSPMD candidate (`r4_full_gspmd`)
_, sh_rep, sh_data = p3mod.make_gspmd_shardings(devs)
p_gspmd = p3mod.build_train_step_pass3(tt_cfg, tcfg, tx, block_size=16, accum_steps=1, compute_dtype=jnp.float32, pass3_cfg=p3mod.Pass3Config.from_preset("r4_full_gspmd"), devices=devs)
p2, e2, _, l2, g2 = p_gspmd(
    jax.device_put(p_h, sh_rep), jax.device_put(e_h, sh_rep), jax.device_put(o_h, sh_rep),
    jax.device_put(fa_np, sh_rep), jax.device_put(fb_np, sh_rep), jax.device_put(phi_np, sh_rep),
    jax.device_put(jnp.asarray(0, dtype=jnp.int32), sh_rep), p3mod.shard_batch_for_gspmd(batch_np, devs, sh_data),
)
dl = abs(float(l1[0]) - float(l2))
dg = abs(float(g1[0]) - float(g2))
dp = max(float(np.max(np.abs(np.asarray(p1[k][0]) - np.asarray(p2[k])))) for k in p_h)
print(f"8dev_gspmd_vs_pmap: dl={dl:.3e} dg={dg:.3e} dp={dp:.3e}")
assert dl < 1e-5 and dg < 1e-4 and dp < 1e-5
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"8-dev GSPMD parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_pass3_shootout_cpu_smoke() -> None:
    """End-to-end CPU smoke test of the live Kaggle shootout runner."""
    res = bench.run_pass3_shootout(
        cache_dir="",
        run_stage3_real_gate0b=True,
        out_json="",
        rungs=("baseline", "r1b_tower_a", "r2_stopgrad_mmax", "r4_full_gspmd"),
    )
    assert all(r["ok"] for r in res["stage1_arm3_b16"]), f"Stage 1 failed: {res['stage1_arm3_b16']}"
    assert all(r["ok"] for r in res["stage2_matrix"]), f"Stage 2 failed: {res['stage2_matrix']}"
    assert res["option2c_check"]["all_pass"]
    if res["gate0b_5step"]:
        assert all(g["pass"] for g in res["gate0b_5step"]), f"Gate 0B failed: {res['gate0b_5step']}"
