"""Parity, Jacobian anti-leakage & atomic-checkpoint tests for the TPU JAX speedups.

Pure-Python sync/capacity tests run anywhere (including the MLX `.venv` without JAX).
JAX numerical & gradient parity tests auto-run whenever `jax` + `optax` are available
(e.g., `uv run --no-project --with jax --with optax --with numpy --with pytest pytest ...`).
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import unittest

import numpy as np

HAS_JAX = (
    importlib.util.find_spec("jax") is not None
    and importlib.util.find_spec("optax") is not None
)

@unittest.skipUnless(HAS_JAX, "JAX + Optax not installed in this environment")
class TestTPUJAXSpeedupsParity(unittest.TestCase):
    @staticmethod
    def _make_toy_sd(cfg, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        d = cfg.d_model
        ffn = cfg.resolved_ffn_hidden
        sd = {
            "transformer.wte.weight": (rng.standard_normal((cfg.vocab_size, d)) * 0.05).astype(np.float32),
            "transformer.ln_f.weight": (1.0 + rng.standard_normal((d,)) * 0.05).astype(np.float32),
        }
        for i in range(cfg.n_layers):
            p = f"transformer.h.{i}"
            sd[f"{p}.ln_1.weight"] = (1.0 + rng.standard_normal((d,)) * 0.05).astype(np.float32)
            sd[f"{p}.ln_2.weight"] = (1.0 + rng.standard_normal((d,)) * 0.05).astype(np.float32)
            sd[f"{p}.attn.c_attn.weight"] = (rng.standard_normal((3 * d, d)) * 0.05).astype(np.float32)
            sd[f"{p}.attn.c_proj.weight"] = (rng.standard_normal((d, d)) * 0.05).astype(np.float32)
            sd[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((ffn, d)) * 0.05).astype(np.float32)
            sd[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((ffn, d)) * 0.05).astype(np.float32)
            sd[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((d, ffn)) * 0.05).astype(np.float32)
        return sd

    @staticmethod
    def _make_multidoc_batch(bs_u: int, seq_len: int, v_real: int, seed: int):
        rng = np.random.default_rng(seed)
        x = rng.integers(0, v_real - 1, size=(bs_u, seq_len), dtype=np.int32)
        doc = np.zeros((bs_u, seq_len), dtype=np.int32)
        val = np.ones((bs_u, seq_len), dtype=np.bool_)
        cut = seq_len // 2
        doc[:, cut:] = 1
        val[:, cut - 3 : cut] = False
        doc[:, cut - 3 : cut] = -1
        # Force index 0 invalid on seq 0 to catch pad-query or gathered-index-0 gradient leaks
        val[0, 0] = False
        doc[0, 0] = -1
        return x, doc, val

    @staticmethod
    def _dense_tower_b_reference(
        tpu_mod,
        params_b,
        cfg,
        dct_phi,
        z_in,
        kv_a_full,
        doc_id,
        valid,
        block_size: int,
        *,
        a_in_anchor=None,
        causal_in_block: bool = False,
        compute_dtype=None,
    ):
        """Original unoptimized dense `[L + t_q]` reference for Tower B parity verification."""
        import jax
        import jax.numpy as jnp

        if compute_dtype is None:
            compute_dtype = jnp.float32
        bs, seq_len = z_in.shape
        n_b = seq_len // block_size
        cfg_b = cfg.tower_b
        d_model, n_heads, head_dim = cfg_b.d_model, cfg_b.n_heads, cfg_b.head_dim
        scale = 1.0 / math.sqrt(head_dim)
        use_bridge = cfg.bridge_mode in ("b2_r64_d0", "b2_r64_d4")

        is_opt2c = a_in_anchor is not None
        if is_opt2c:
            slot_len = block_size + 1
            anc_blk = a_in_anchor.reshape(bs, n_b, block_size)[:, :, 0:1]
            b_ids = jnp.concatenate([anc_blk, z_in.reshape(bs, n_b, block_size)], axis=2).reshape(bs, n_b * slot_len)
            d_blk = doc_id.reshape(bs, n_b, block_size)
            v_blk = valid.reshape(bs, n_b, block_size)
            q_doc = jnp.concatenate([d_blk[:, :, 0:1], d_blk], axis=2).reshape(bs, n_b * slot_len)
            q_val = jnp.concatenate([v_blk[:, :, 0:1], v_blk], axis=2).reshape(bs, n_b * slot_len)
            b_starts = (jnp.arange(n_b, dtype=jnp.int32) * block_size)[:, None]
            pos_1 = (b_starts + jnp.arange(slot_len, dtype=jnp.int32)[None, :]).reshape(1, n_b * slot_len)
        else:
            slot_len = block_size
            b_ids, q_doc, q_val = z_in, doc_id, valid
            pos_1 = ((jnp.arange(seq_len, dtype=jnp.int32) % block_size) if use_bridge else jnp.arange(seq_len, dtype=jnp.int32))[None, :]

        t_q = n_b * slot_len
        pos_ids_b = jnp.broadcast_to(pos_1, (bs, t_q))
        x = params_b["tower_b.transformer.wte.weight"][b_ids].astype(compute_dtype)

        if cfg.slot_mode == "dct_resid":
            slot_tbl = (
                jnp.matmul(dct_phi[:slot_len], params_b["dct_slot.w_slot"].astype(jnp.float32))
                + params_b["dct_slot.delta"][:slot_len].astype(jnp.float32)
            ).astype(compute_dtype)
            x = x + slot_tbl[jnp.arange(t_q, dtype=jnp.int32) % slot_len][None, :, :]

        ar_q = jnp.arange(t_q, dtype=jnp.int32)
        ar_l = jnp.arange(seq_len, dtype=jnp.int32)
        q_blk = (ar_q // slot_len)[:, None]
        ka_blk = (ar_l // block_size)[None, :]
        kb_blk = (ar_q // slot_len)[None, :]
        eye_b = ar_q[:, None] == ar_q[None, :]
        allow_a = (ka_blk < q_blk)[None] & (q_doc[:, :, None] == doc_id[:, None, :]) & q_val[:, :, None] & valid[:, None, :]
        if causal_in_block:
            in_blk = (kb_blk == q_blk) & ((ar_q % slot_len)[None, :] <= (ar_q % slot_len)[:, None])
        else:
            in_blk = kb_blk == q_blk
        mask_b_safe = (
            in_blk[None] & (q_doc[:, :, None] == q_doc[:, None, :]) & q_val[:, :, None] & q_val[:, None, :]
        ) | (eye_b[None] & (~q_val[:, :, None]))
        bool_full = jnp.concatenate([allow_a, mask_b_safe], axis=2)[:, None, :, :]

        for i in range(cfg_b.n_layers):
            pref = f"tower_b.transformer.h.{i}"
            xn = tpu_mod._apply_norm(x, params_b, f"{pref}.ln_1", cfg_b)
            qkv = tpu_mod._linear(xn, params_b[f"{pref}.attn.c_attn.weight"], params_b.get(f"{pref}.attn.c_attn.bias"), compute_dtype)
            q_u, k_u, v_b = jnp.split(qkv, 3, axis=-1)
            shp = (bs, t_q, n_heads, head_dim)
            q_u = q_u.reshape(shp).transpose(0, 2, 1, 3)
            k_u = k_u.reshape(shp).transpose(0, 2, 1, 3)
            v_b = v_b.reshape(shp).transpose(0, 2, 1, 3)
            if cfg_b.layer_uses_rope(i):
                q_r = tpu_mod.apply_rope_with_positions_jax(q_u, pos_ids_b, head_dim, cfg_b.rope_theta, cfg_b.rope_traditional)
                k_r = tpu_mod.apply_rope_with_positions_jax(k_u, pos_ids_b, head_dim, cfg_b.rope_theta, cfg_b.rope_traditional)
            else:
                q_r, k_r = q_u, k_u

            k_c, v_c, c_b = kv_a_full[i]["k"], kv_a_full[i]["v"], kv_a_full[i].get("c_blk")
            if use_bridge:
                y_self = tpu_mod._mxu_fp32_attn(q_r, k_r, v_b, scale, bool_mask=mask_b_safe[:, None, :, :], compute_dtype=compute_dtype)
                y_cross = tpu_mod._bridge_forward_cross_jax(q_u, k_c, v_c, allow_a, params_b, i, cfg, scale, c_b, slot_len, compute_dtype)
                y = y_self + y_cross
            else:
                k_cat = jnp.concatenate([k_c.astype(compute_dtype), k_r], axis=2)
                v_cat = jnp.concatenate([v_c.astype(compute_dtype), v_b], axis=2)
                layer_bias = None
                if cfg.dilution_mode == "d4" and c_b is not None:
                    beta = jax.nn.softplus(params_b["d4_u_beta"][i].astype(jnp.float32))[None, :, None, None]
                    inv_tau = jnp.exp(-jnp.clip(params_b["d4_u_tau"][i].astype(jnp.float32), -6.0, 6.0))[None, :, None, None]
                    bias_blk = -beta * jnp.log1p(jnp.maximum(c_b.astype(jnp.float32), 0.0) * inv_tau)
                    d4_pref = jnp.repeat(bias_blk, slot_len, axis=2)
                    d4_zero = jnp.zeros((bs, n_heads, t_q, t_q), dtype=jnp.float32)
                    layer_bias = jnp.concatenate([d4_pref, d4_zero], axis=-1)
                y = tpu_mod._mxu_fp32_attn(q_r, k_cat, v_cat, scale, bool_mask=bool_full, additive_bias_fp32=layer_bias, compute_dtype=compute_dtype)

            attn_out = tpu_mod._linear(y.transpose(0, 2, 1, 3).reshape(bs, t_q, d_model), params_b[f"{pref}.attn.c_proj.weight"], params_b.get(f"{pref}.attn.c_proj.bias"), compute_dtype)
            x = x + attn_out
            x = x + tpu_mod._mlp_forward(tpu_mod._apply_norm(x, params_b, f"{pref}.ln_2", cfg_b), params_b, f"{pref}.mlp", cfg_b, compute_dtype)

        x = tpu_mod._apply_norm(x, params_b, "tower_b.transformer.ln_f", cfg_b)
        if is_opt2c:
            x = x.reshape(bs, n_b, slot_len, d_model)[:, :, :block_size, :].reshape(bs, seq_len, d_model)
        return x

    def test_speedup1_block_factored_tower_b_matches_dense_all_arms(self) -> None:
        import jax
        import jax.numpy as jnp
        from twotower_jax import tpu_train_jax as mod

        seq_len, v_real = 64, 128
        arms = [
            ("arm1_rope", "softmax", "rope", "softmax", "rope", "unshifted", "d0", "none", "none", False),
            ("arm2_nope", "softmax", "none", "softmax", "none", "unshifted", "d0", "dct_resid", "none", False),
            ("arm3_dilution", "dilution", "none", "dilution", "none", "option2c", "d4", "dct_resid", "none", False),
            ("case_b_s2", "dilution", "none", "softmax", "rope", "unshifted", "d0", "dct_resid", "b2_r64_d4", False),
            ("case_b_s1_ar", "dilution", "none", "softmax", "rope", "unshifted", "d0", "none", "b2_r64_d4", True),
        ]
        for name, att_a, pos_a, att_b, pos_b, lmode, dmode, smode, bmode, causal in arms:
            cfg_a = mod.SmallTransformerConfig(vocab_size=144, n_layers=2, d_model=64, n_heads=4, context_length=seq_len, attention=att_a, positional=pos_a, v_real=v_real, eot_id=v_real - 1, mask_id=v_real)
            cfg_b = mod.SmallTransformerConfig(vocab_size=144, n_layers=2, d_model=64, n_heads=4, context_length=seq_len, attention=att_b, positional=pos_b, v_real=v_real, eot_id=v_real - 1, mask_id=v_real)
            tt_cfg = mod.TwoTowerConfig(tower_a=cfg_a, tower_b=cfg_b, block_size=16, max_block_size=16, mask_token_id=v_real, v_real=v_real, eot_id=v_real - 1, logit_mode=lmode, dilution_mode=dmode, slot_mode=smode, bridge_mode=bmode, bridge_rank=16, d4_tau_init=0.05)

            sd_a = self._make_toy_sd(cfg_a, 101)
            sd_b = self._make_toy_sd(cfg_b, 202)
            fa_np, _, tr_np = mod.init_twotower_params_np(tt_cfg, sd_a, sd_b, seed=77)
            for k in tr_np:
                if k.endswith(".alpha"):
                    tr_np[k] = np.full_like(tr_np[k], 0.35)

            fa_j = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in fa_np.items()}
            tr_j = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in tr_np.items()}
            phi = jnp.asarray(mod.build_dct2_basis_numpy(17 if lmode == "option2c" else 16), dtype=jnp.float32) if smode == "dct_resid" else None

            for b_sz in (4, 8, 16):
                x, doc, val = self._make_multidoc_batch(2, seq_len, v_real, 300 + b_sz)
                a_in = mod.build_option2c_anchor_numpy(x, doc, v_real - 1) if lmode == "option2c" else x
                a_out = mod.tower_a_prefill_safe_jax(
                    fa_j, cfg_a, jnp.asarray(a_in), jnp.asarray(doc), jnp.asarray(val),
                    jnp.zeros((2, seq_len), dtype=jnp.int32), jnp.zeros((2,), dtype=jnp.bool_),
                    block_size=b_sz, compute_dtype=jnp.float32,
                )
                kv_u = jax.lax.stop_gradient(a_out["kv"])
                if causal:
                    kv_full, z_in, d_in, v_in, anc = kv_u, jnp.asarray(x), jnp.asarray(doc), jnp.asarray(val), None
                else:
                    kv_full = [{k: jnp.concatenate([v, v], axis=0) for k, v in lk.items()} for lk in kv_u]
                    z_in = jnp.asarray(np.concatenate([x, x[:, ::-1]], axis=0))
                    d_in = jnp.asarray(np.concatenate([doc, doc], axis=0))
                    v_in = jnp.asarray(np.concatenate([val, val], axis=0))
                    anc = jnp.asarray(np.concatenate([a_in, a_in], axis=0)) if lmode == "option2c" else None

                l_ref, g_ref = jax.value_and_grad(
                    lambda p: jnp.mean(self._dense_tower_b_reference(mod, p, tt_cfg, phi, z_in, kv_full, d_in, v_in, b_sz, a_in_anchor=anc, causal_in_block=causal, compute_dtype=jnp.float32) ** 2)
                )(tr_j)
                l_opt, g_opt = jax.value_and_grad(
                    lambda p: jnp.mean(mod.tower_b_forward_blocks_hidden_jax(p, tt_cfg, phi, z_in, kv_u, d_in, v_in, b_sz, a_in_anchor=anc, causal_in_block=causal, remat=True, compute_dtype=jnp.float32) ** 2)
                )(tr_j)

                self.assertLess(abs(float(l_ref) - float(l_opt)), 2e-6, f"{name} B={b_sz} loss mismatch")
                max_g = max(float(jnp.max(jnp.abs(g_ref[k] - g_opt[k]))) for k in g_ref)
                self.assertLess(max_g, 2e-5, f"{name} B={b_sz} grad mismatch: {max_g}")

    def test_speedup2_dilution_tower_a_mxu_parity(self) -> None:
        import jax
        import jax.numpy as jnp
        from twotower_jax import tpu_train_jax as mod

        rng = np.random.default_rng(19)
        bs, h, L, dh = 2, 4, 64, 16
        q = jnp.asarray(rng.standard_normal((bs, h, L, dh)), dtype=jnp.bfloat16)
        k = jnp.asarray(rng.standard_normal((bs, h, L, dh)), dtype=jnp.bfloat16)
        v = jnp.asarray(rng.standard_normal((bs, h, L, dh)), dtype=jnp.bfloat16)
        _, doc, val = self._make_multidoc_batch(bs, L, 128, 21)
        cid = np.zeros((bs, L), dtype=np.int32)
        isp = np.zeros((bs,), dtype=np.bool_)

        # Exact FP32 reference
        o_fp32, c_fp32 = mod.dilution_tower_a_layer_prefill_jax(
            q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32),
            jnp.asarray(doc), jnp.asarray(val), jnp.asarray(cid), jnp.asarray(isp),
            block_size=16, compute_dtype=jnp.float32,
        )
        o_bf16, c_bf16 = mod.dilution_tower_a_layer_prefill_jax(
            q, k, v,
            jnp.asarray(doc), jnp.asarray(val), jnp.asarray(cid), jnp.asarray(isp),
            block_size=16, compute_dtype=jnp.bfloat16,
        )
        # c_blk MUST be identical because q, k are BF16 values promoted losslessly by MXU -> FP32 scores/cumsum
        self.assertEqual(c_bf16.dtype, jnp.float32)
        self.assertLess(float(jnp.max(jnp.abs(c_fp32 - c_bf16))), 2e-6)
        self.assertLess(float(jnp.max(jnp.abs(o_fp32 - o_bf16.astype(jnp.float32)))), 3e-2)

    def test_speedup3_gathered_ce_exact_parity_and_capacity_stress(self) -> None:
        import jax
        import jax.numpy as jnp
        from twotower_jax import tpu_train_jax as mod

        # 1) Exact static capacity checks for production microbatches
        self.assertEqual(mod.static_sup_capacity(2, 1024), 3072)  # 3x1024 vs 4x1024 (-25%)
        self.assertEqual(mod.static_sup_capacity(4, 1024), 6144)  # 6x1024 vs 8x1024 (-25%)

        # 2) Zero-overflow stress test on 200 worst-case all-valid microbatches
        rng = np.random.default_rng(707)
        for micro_u in (2, 4):
            val = np.ones((micro_u, 1024), dtype=np.bool_)
            doc = np.zeros((micro_u, 1024), dtype=np.int32)
            x = np.zeros((micro_u, 1024), dtype=np.int32)
            for _ in range(100):
                mb = mod.prepare_stage1_microbatch_static_np(
                    x, doc, val, block_size=16, v_real=100, mask_id=100, eot_id=99,
                    logit_mode="unshifted", p_splice=0.0, cdlm_alpha=0.1, cdlm_plausible_frac=0.0, rng=rng,
                )
                self.assertEqual(mb["sup_flat_idx"].shape[0], mod.static_sup_capacity(micro_u, 1024))

        # 3) Exact loss & gradient parity (hidden + w_out) including index-0 unsupervised zero-grad check
        bs_u, L, dm, V = 4, 1024, 32, 256
        x = rng.integers(0, V - 1, size=(bs_u, L), dtype=np.int32)
        doc = np.zeros((bs_u, L), dtype=np.int32)
        val = np.ones((bs_u, L), dtype=np.bool_)
        val[0, 0] = False  # force index 0 unsupervised!
        mb = mod.prepare_stage1_microbatch_static_np(
            x, doc, val, block_size=16, v_real=V, mask_id=V, eot_id=V - 1,
            logit_mode="unshifted", p_splice=0.0, cdlm_alpha=0.1, cdlm_plausible_frac=0.0,
            rng=np.random.default_rng(55),
        )
        # Reconstruct dense weights from gathered arrays for exact 1:1 comparison
        mw_dense = np.zeros((2 * bs_u * L,), dtype=np.float32)
        cw_dense = np.zeros((2 * bs_u * L,), dtype=np.float32)
        nz = (mb["sup_mask_w"] > 0) | (mb["sup_corr_w"] > 0)
        mw_dense[mb["sup_flat_idx"][nz]] = mb["sup_mask_w"][nz]
        cw_dense[mb["sup_flat_idx"][nz]] = mb["sup_corr_w"][nz]
        mw_dense_2d = jnp.asarray(mw_dense.reshape(2 * bs_u, L))
        cw_dense_2d = jnp.asarray(cw_dense.reshape(2 * bs_u, L))
        x_all_2d = jnp.asarray(np.concatenate([x, x], axis=0))

        h_in = jnp.asarray(rng.standard_normal((2 * bs_u, L, dm)) * 0.2, dtype=jnp.float32)
        w_in = jnp.asarray(rng.standard_normal((V, dm)) * 0.1, dtype=jnp.float32)

        def _dense(h, w):
            ce = mod._chunked_clamped_ce_loss_jax(h, x_all_2d, w, jnp.bfloat16, remat=True)
            return jnp.sum(ce * mw_dense_2d) / (jnp.sum(mw_dense_2d) + 1e-8) + 0.5 * jnp.sum(ce * cw_dense_2d) / (jnp.sum(cw_dense_2d) + 1e-8)

        def _gathered(h, w):
            h_s = h.reshape(-1, dm)[jnp.asarray(mb["sup_flat_idx"])]
            ce = mod._chunked_clamped_ce_loss_jax(h_s, jnp.asarray(mb["sup_targets"]), w, jnp.bfloat16, remat=True)
            mw, cw = jnp.asarray(mb["sup_mask_w"]), jnp.asarray(mb["sup_corr_w"])
            return jnp.sum(ce * mw) / (jnp.sum(mw) + 1e-8) + 0.5 * jnp.sum(ce * cw) / (jnp.sum(cw) + 1e-8)

        l0, (gh0, gw0) = jax.value_and_grad(_dense, argnums=(0, 1))(h_in, w_in)
        l1, (gh1, gw1) = jax.value_and_grad(_gathered, argnums=(0, 1))(h_in, w_in)
        self.assertLess(abs(float(l0) - float(l1)), 2e-6)
        self.assertEqual(float(jnp.max(jnp.abs(gh0 - gh1))), 0.0)
        self.assertLess(float(jnp.max(jnp.abs(gw0 - gw1))), 1e-5)
        self.assertEqual(float(jnp.max(jnp.abs(gh1[0, 0]))), 0.0)

    def test_option2c_zero_multidoc_jacobian_leaks(self) -> None:
        import jax
        import jax.numpy as jnp
        from twotower_jax import tpu_train_jax as mod

        v_real = 128
        cfg_a = mod.SmallTransformerConfig(vocab_size=144, n_layers=2, d_model=64, n_heads=4, context_length=64, attention="dilution", positional="none", v_real=v_real, eot_id=v_real - 1, mask_id=v_real)
        tt_cfg = mod.TwoTowerConfig(tower_a=cfg_a, tower_b=cfg_a, block_size=16, max_block_size=16, mask_token_id=v_real, v_real=v_real, eot_id=v_real - 1, logit_mode="option2c", dilution_mode="d4", slot_mode="dct_resid", d4_tau_init=0.05)
        sd_a = self._make_toy_sd(cfg_a, 7)
        fa, _, tr = mod.init_twotower_params_np(tt_cfg, sd_a, sd_a, seed=7)
        fa_j = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in fa.items()}
        tr_j = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in tr.items()}
        phi = jnp.asarray(mod.build_dct2_basis_numpy(17), dtype=jnp.float32)

        x = np.arange(64, dtype=np.int32)[None, :] % (v_real - 2)
        doc = np.array([[0] * 32 + [1] * 32], dtype=np.int32)
        val = np.ones((1, 64), dtype=np.bool_)
        cid = np.zeros((1, 64), dtype=np.int32)
        isp = np.zeros((1,), dtype=np.bool_)
        a_in = mod.build_option2c_anchor_numpy(x, doc, v_real - 1)

        for b_sz in (4, 8, 16):
            kv_a = mod.tower_a_prefill_safe_jax(fa_j, cfg_a, jnp.asarray(a_in), jnp.asarray(doc), jnp.asarray(val), jnp.asarray(cid), jnp.asarray(isp), block_size=b_sz, compute_dtype=jnp.float32)["kv"]
            g_d1 = jax.grad(lambda kv: jnp.sum(mod.tower_b_forward_blocks_hidden_jax(tr_j, tt_cfg, phi, jnp.asarray(x), kv, jnp.asarray(doc), jnp.asarray(val), block_size=b_sz, a_in_anchor=jnp.asarray(a_in), remat=False, compute_dtype=jnp.float32)[:, 32:, :]))(kv_a)
            g_d0 = jax.grad(lambda kv: jnp.sum(mod.tower_b_forward_blocks_hidden_jax(tr_j, tt_cfg, phi, jnp.asarray(x), kv, jnp.asarray(doc), jnp.asarray(val), block_size=b_sz, a_in_anchor=jnp.asarray(a_in), remat=False, compute_dtype=jnp.float32)[:, :32, :]))(kv_a)
            self.assertEqual(max(float(jnp.max(jnp.abs(l["k"][:, :, :32, :]))) for l in g_d1), 0.0)
            self.assertEqual(max(float(jnp.max(jnp.abs(l["k"][:, :, 32:, :]))) for l in g_d0), 0.0)

    def test_atomic_resume_checkpoint_integrity_and_legacy_compat(self) -> None:
        import tempfile
        from unittest import mock

        import jax.numpy as jnp
        from safetensors.numpy import save_file as np_save_file

        from twotower_jax import tpu_train_jax as mod

        # Minimal synthetic token shard with 4 docs of 20 tokens each
        toks = np.concatenate([np.concatenate([np.arange(1, 21, dtype=np.uint16), np.array([mod.GPT2_EOT_ID], dtype=np.uint16)]) for _ in range(4)])
        packer = mod.BlockAlignedDocPacker(toks, seq_len=32, align=16, seed=11)
        rng = np.random.default_rng(22)
        params = {"w": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)}
        ema = {"w": np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float32)}
        opt_state = {"mu": jnp.zeros((2, 2), dtype=jnp.float32), "count": jnp.array(519, dtype=jnp.int32)}

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            w_path = td_p / "resume_weights.safetensors"
            m_path = td_p / "resume_meta.json"

            # 1) Save & load new format (binary packer_order + meta::step + ckpt_uuid)
            ckpt_uuid = mod.save_jax_resume_checkpoint(
                w_path, m_path, step_done=519, total_den_tokens=34_013_184,
                params_host=params, ema_host=ema, opt_state_host=opt_state,
                packer=packer, rng=rng, loss_history=[{"step": 519, "loss": 4.6}],
            )
            meta_obj = json.loads(m_path.read_text(encoding="utf-8"))
            self.assertEqual(meta_obj["ckpt_uuid"], ckpt_uuid)
            self.assertNotIn("packer_order", meta_obj)

            packer2 = mod.BlockAlignedDocPacker(toks, seq_len=32, align=16, seed=99)
            rng2 = np.random.default_rng(99)
            step_r, den_r, p_r, e_r, o_r, hist_r = mod.load_jax_resume_checkpoint(
                w_path, m_path, params_template=params, opt_state_template=opt_state, packer=packer2, rng=rng2,
            )
            self.assertEqual(step_r, 519)
            self.assertEqual(den_r, 34_013_184)
            self.assertTrue(np.array_equal(p_r["w"], params["w"]))
            self.assertTrue(np.array_equal(e_r["w"], ema["w"]))
            self.assertEqual(int(o_r["count"]), 519)
            self.assertEqual(len(hist_r), 1)

            # 2) Torn-checkpoint detection: mismatch step -> RuntimeError!
            meta_bad_step = dict(meta_obj, step=1000)
            m_bad = td_p / "bad_step.json"
            m_bad.write_text(json.dumps(meta_bad_step), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "TORN RESUME CHECKPOINT"):
                mod.load_jax_resume_checkpoint(
                    w_path, m_bad, params_template=params, opt_state_template=opt_state, packer=packer2, rng=rng2,
                )

            # 3) Torn-checkpoint detection: mismatch ckpt_uuid -> RuntimeError!
            meta_bad_uuid = dict(meta_obj, ckpt_uuid="0000deadbeef0000")
            m_bad_u = td_p / "bad_uuid.json"
            m_bad_u.write_text(json.dumps(meta_bad_uuid), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "TORN RESUME CHECKPOINT"):
                mod.load_jax_resume_checkpoint(
                    w_path, m_bad_u, params_template=params, opt_state_template=opt_state, packer=packer2, rng=rng2,
                )

            # 4) Backward compatibility with legacy step-249 checkpoint (JSON packer_order, no meta::step/uuid)
            leg_w = td_p / "legacy_weights.safetensors"
            leg_m = td_p / "legacy_meta.json"
            np_save_file(
                {"p::w": params["w"], "e::w": ema["w"], "opt::0": np.array(249, dtype=np.int32), "opt::1": np.zeros((2, 2), dtype=np.float32)},
                str(leg_w),
            )
            pk_st = packer.state_dict()
            leg_m.write_text(
                json.dumps({
                    "step": 249, "n_opt_leaves": 2, "total_den_tokens": 16_318_464,
                    "packer_cursor": int(pk_st["cursor"]), "packer_order": pk_st["order"].tolist(),
                    "packer_rng_state": pk_st["rng_state"], "train_rng_state": rng.bit_generator.state,
                    "loss_history": [],
                }),
                encoding="utf-8",
            )
            step_l, den_l, _, _, _, _ = mod.load_jax_resume_checkpoint(
                leg_w, leg_m, params_template=params, opt_state_template=opt_state, packer=packer2, rng=rng2,
            )
            self.assertEqual(step_l, 249)
            self.assertEqual(den_l, 16_318_464)

            # 5) Atomic commit packs all files into ONE create_commit call
            fake_api = mock.MagicMock()
            with mock.patch.object(mod, "_hf_api", return_value=fake_api):
                ok = mod.hf_commit_files_safe(
                    [(w_path, "resume/w.safetensors"), (m_path, "resume/m.json")],
                    "example/test-repo", "tok", "atomic test",
                )
            self.assertTrue(ok)
            self.assertEqual(fake_api.create_commit.call_count, 1)
            ops = fake_api.create_commit.call_args.kwargs["operations"]
            self.assertEqual(len(ops), 2)

    def test_pass2_sentinel_idx0_masked50304_and_caseb_vec(self) -> None:
        """Verify Pass 2 Index-0 CDLM sentinel fix, 50304-masked zero pad-vocab grad, and vectorized Case B prep."""
        import jax
        import jax.numpy as jnp
        from twotower_jax import tpu_train_jax as mod

        # 1) Index-0 scatter sentinel fix + v_real clamping
        v_pad, v_real, d_m = 64, 50, 16
        rng = np.random.default_rng(777)
        h_a = jnp.asarray(rng.standard_normal((2, 8, d_m)), jnp.bfloat16)
        wte = jnp.asarray(rng.standard_normal((v_pad, d_m)), jnp.float32)
        # Put huge weights on padded rows [50:] so any unmasked top_k would wrongly pick >= 50
        wte = wte.at[v_real:].set(100.0)
        z_in = jnp.full((4, 8), 7, dtype=jnp.int32)
        cp = jnp.zeros((16,), dtype=jnp.int32)
        cz = jnp.zeros((16,), dtype=jnp.int32)  # row 0 writes idx 0; padded rows 1..15 also have idx 0!
        co = jnp.full((16,), 7, dtype=jnp.int32)
        ck = jnp.zeros((16,), dtype=jnp.int32)
        cv = jnp.zeros((16,), dtype=jnp.bool_).at[0].set(True)
        z_out = mod.apply_plausible_cdlm_on_device_jax(
            z_in, h_a, wte, cp, cz, co, ck, cv, compute_dtype=jnp.bfloat16, v_real=v_real,
        )
        tok0 = int(z_out.ravel()[0])
        self.assertNotEqual(tok0, 7, "Padded rows clobbered genuinely corrupted token 0!")
        self.assertLess(tok0, v_real, f"Clamped top_k picked padded vocab id {tok0} >= {v_real}")
        self.assertTrue(bool(jnp.all(z_out.ravel()[1:] == 7)))

        # 2) Masked 50304-aligned CE produces exact 0.0 gradient on [v_real:] and exact parity with sliced [:v_real]
        h_sup = jnp.asarray(rng.standard_normal((32, d_m)), jnp.bfloat16)
        tgts = jnp.asarray(rng.integers(0, v_real, size=(32,)), jnp.int32)
        w_ce = jnp.asarray(rng.standard_normal((v_pad, d_m)) * 0.1, jnp.float32)

        l_ref, (dh_ref, dw_ref) = jax.value_and_grad(
            lambda hh, ww: jnp.mean(mod._chunked_clamped_ce_loss_jax(hh, tgts, ww[:v_real], jnp.bfloat16, remat=True)),
            argnums=(0, 1),
        )(h_sup, w_ce)
        l_50304, (dh_50304, dw_50304) = jax.value_and_grad(
            lambda hh, ww: jnp.mean(mod._chunked_clamped_ce_loss_jax(hh, tgts, ww, jnp.bfloat16, remat=True, v_real=v_real)),
            argnums=(0, 1),
        )(h_sup, w_ce)
        self.assertLess(abs(float(l_ref) - float(l_50304)), 1e-6)
        self.assertEqual(float(jnp.max(jnp.abs(dw_50304[v_real:]))), 0.0)
        self.assertLess(float(jnp.max(jnp.abs(dh_ref.astype(jnp.float32) - dh_50304.astype(jnp.float32)))), 1e-6)

        # 3) Vectorized Case B prep matches reference nested loop bit-for-bit
        x, doc, val = self._make_multidoc_batch(4, 64, v_real, seed=99)
        mb_vec = mod.prepare_case_b_ar_microbatch_static_np(
            x, doc, val, block_size=8, apply_copy_align=True, copy_align_prob=0.5, rng=np.random.default_rng(1234),
        )
        # Naive reference with identical RNG
        rng_ref = np.random.default_rng(1234)
        xm, dm, vm = x.copy(), doc.copy(), val.copy()
        for u in range(4):
            if rng_ref.random() < 0.5 and bool(np.all(vm[u, :32])):
                xm[u, 32:] = xm[u, :32]
                dm[u, :] = 0
                vm[u, :] = True
        sw_ref = np.zeros((4, 64), dtype=np.float32)
        for u in range(4):
            for b in range(1, 8):
                bs_t = b * 8
                for t in range(bs_t, min(bs_t + 8, 63)):
                    if vm[u, t] and vm[u, t + 1] and dm[u, t] == dm[u, t + 1]:
                        if bool(np.any(vm[u, :bs_t] & (dm[u, :bs_t] == dm[u, t]))):
                            sw_ref[u, t] = 1.0
        np.testing.assert_array_equal(mb_vec["sup_w"], sw_ref)
        np.testing.assert_array_equal(mb_vec["x"], xm)
        self.assertEqual(mod.static_corr_capacity(4, 1024), 704)


if __name__ == "__main__":
    unittest.main()
