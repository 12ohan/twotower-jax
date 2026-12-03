# Small-TwoTower TPU `v5e-1` / `v5e-8` Performance Audit & Benchmark Plan

**Date:** 2026-12-01 · **Target Hardware:** Colab `TPU v5e-1` (profiling lab) → Kaggle `TPU v5e-8` (production `500M`-tok Phase 3 runs) & GCP `TPU v6e-1` (Trillium).

## 1. Observed Live Baseline on Colab `TPU v5e-1` (`arm3_dilution`, `B=4`, `option2c + D4`)

| Version | Config (`arm3_dilution`, `B=4`) | Measured Speed | Step Time (`65,536` den-tok) | Est. MFU (`197 TFLOP/s` v5e) | Source |
|---|---|---:|---:|---:|---|
| **v1 (original)** | `micro_u=2`, `accum=16`, dense `[1280×2304]` + `d4_zero`, FP32 Tower A matmuls, dense LM head | `6,897.7 tok/s` | `9.50 s/step` | `~8%` | `[Measured: Colab v5e-1 Cell 07 log, steps 25–225]` |
| **v2 (current `be97a8e`)** | `micro_u=4`, `accum=8`, block-diag `einsum("bhmsd,bhmkd->bhmsk")` + concat `[1029]`, BF16 Tower A MXU, gathered `6144` LM head | `7,925.0 tok/s` | `8.27 s/step` | `~9.6%` | `[Measured: Colab v5e-1 live run, step 275]` |

**Key Diagnostic Clue:**
- CPU host batch prep (`prepare_stage1_microbatch_static_np`, `32` seqs, `B=4`) was benchmarked at `44.5 ms/step` on M5 Ultra (`~150–200 ms` on Colab CPU, overlapped asynchronously) → **NOT CPU-bound** `[Measured: local benchmark]`.
- Gate 0 (`256` val seqs = `8×` one training step's Tower A `DilutionAttention` + `lm_head`) passed identically (`3.03124` vs `3.03132`, `|diff| = 0.00008`) in only a few seconds → **Tower A is `< 0.5 s/step`** `[Measured: live v5e-1 Gate 0]`.
- Therefore, **`~7.5+ s/step` (`> 90%` of step time) is inside Tower B forward/backward + LM-head backward on TPU.**

---

## 2. Root-Cause Findings (Verified Directly in Lowered StableHLO & JAX Pallas Source)

Lowering 1 layer of Tower B (`arm3_dilution`, `B=4`, `micro_u=4`) and `_chunked_clamped_ce_loss_jax` via `jax.jit(jax.value_and_grad(...)).lower(...).as_text()` exposed **exact compiler-level root causes** `[Measured: JAX 0.12.1 StableHLO dump]`:

### P0-1 (Biggest Cross-Version Root Cause — Affects Both v1 & v2): `preferred_element_type=jnp.float32` Promoted 100% of Backward Matmuls to `f32 × f32 → f32`
- **Code:** [`tpu_train_jax.py:655`](../twotower_jax/tpu_train_jax.py#L650-L660) (`_linear`), `:1228` (`scores_pref`), `:1244` (`scores_loc`), `:1254-1255` (`y_pref`, `y_loc`), `:1307` (`_chunk_ce`), `:734-745` (`_mxu_fp32_attn`).
- **StableHLO Proof:**
  - Every forward linear/MLP matmul emitted `tensor<...xbf16> @ tensor<...xbf16> -> tensor<...xf32>` followed by `.astype(bf16)`.
  - Because the forward output was `f32`, JAX's transpose rule promoted **all 16 backward `dot_general` ops per layer** (`dQKV`, `dO`, `dGate`, `dUp`, `dDown`, `dQ/dK/dV/dAttn`) **and both `50,257`-way LM-head backward `dot_general` ops** to **`tensor<...xf32> @ tensor<...xf32> -> tensor<...xf32>`**!
- **Why it hurts on TPU `v5e`:** TPU hardware MXUs **natively accumulate `bf16 × bf16 → bf16` in exact FP32 registers** without needing `preferred_element_type=jnp.float32` `[Official Google Cloud TPU / JAX docs]`. Forcing `f32 × f32 → f32` across the entire backward pass (67% of all training FLOPs) doubles activation/gradient HBM traffic (`f32` vs `bf16`) and adds `bf16↔f32` conversion / multi-pass precision overhead.
- **Exact Fix to Benchmark:**
  - **Variant A (`native_bf16`):** Remove `preferred_element_type=jnp.float32` on `_linear` (exact native MXU FP32 accum -> `bf16` output & `bf16` backward).
  - **Variant B (`custom_vjp_bf16_fp32_dw`):** Forward `bf16 × bf16 → bf16`, backward `dX` in `bf16 × bf16 → bf16` and `dW` in `bf16 × bf16 → f32` (keeps exact FP32 weight gradients for AdamW master weights while eliminating 100% of `f32 × f32` matmuls!). Same for `lm_head`: forward `bf16 × bf16 → f32` logits (exact FP32 `logsumexp`), backward casts `d_logits` to `bf16` before `d_h` (`bf16`) and `d_w` (`f32`)!

### P0-2 (v2 Regression That Ate Our Speedup): `24,576` Tiny `[5, 64] @ [64, 5]` Batched MXU `DotGeneral`s (`0.15%` MXU Eff + `41×` HBM Bloat)
- **Code:** [`tpu_train_jax.py:1244, 1255`](../twotower_jax/tpu_train_jax.py#L1236-L1260).
- **StableHLO Proof:**
  - `tensor<4x12x512x5x64xbf16> @ tensor<4x12x512x5x64xbf16> -> tensor<4x12x512x5x5xf32>` (plus 4 `f32` backward `dot_general`s of the same `[4, 12, 512, 5, 5]` shape!).
- **Why it hurts on TPU `v5e`:** Every `dot_general` batch slice (`4 × 12 × 512 = 24,576` per layer!) is padded onto the `128 × 128` MXU (`[5, 64] → [128, 128]`), and TPU's `(8, 128)` minor-two-dimension tile layout pads `(5, 5)` to `(8, 128)` (**`40.96×` HBM bloat**).
- **Exact Fix to Benchmark (`vpu_local`):** Put the `m = bs_k * H * n_views * n_b = 24,576` (`192 × 128`) block dimension on the **minor (last) axis** (`(slot_len, head_dim, m)`) and compute the `5×5` (or `9×9`/`17×17`) local dot products and value sums with pure elementwise multiply-sum on the **TPU VPU** (100% of all 128 lanes utilized, zero MXU padding, zero `(5,5)→(8,128)` HBM bloat).

### P0-3 (v2 Layout Padding Trap): Concatenating `[1024] + [5] → (..., 5, 1029)` Causes `1.80×` HBM Padding Bloat
- **Code:** [`tpu_train_jax.py:1248`](../twotower_jax/tpu_train_jax.py#L1246-L1256).
- **StableHLO Proof:** `tensor<4x12x2x256x5x1029xf32>` and `tensor<4x12x2x256x5x1029xi1>` materialized in HBM.
- **Why it hurts on TPU `v5e`:** TPU pads the last two dims `(5, 1029)` to `(8, 1152)` = **`1.79×` HBM traffic bloat** across `scores_all`, `attn_all`, `bool_blk`, and backward gradients on all 24 layers × remat.
- **Exact Fix to Benchmark (`split_softmax`):** Keep `scores_pref` flat as `(bs_k, H, n_views * t_q, 1024)` (`(4, 12, 2560, 1024)` — **0% TPU padding** across all `B ∈ {4, 8, 16}`: `2560 = 20×128`, `2304 = 18×128`, `2176 = 17×128`!) and perform exact 2-part split softmax (`m = max(m_pref, m_loc)`, `denom = sum(e_pref) + sum(e_loc)`) without ever concatenating `[1024]` and `[slot_len]`.

### P1-1: Full-Block Activation Checkpointing (`nothing_saveable`) Recomputes All 24L of QKV + MLP + Attention
- **Code:** [`tpu_train_jax.py:1285`](../twotower_jax/tpu_train_jax.py#L1284-L1288).
- **Analysis:** Full `jax.checkpoint(_block_fn)` recomputes the entire forward pass (`+33–45%` FLOPs). Saving linear matmul outputs (`jax.checkpoint_policies.dots_with_no_batch_dims_saveable` — saves QKV/O_proj/MLP gate+up, only recomputes attention scores/softmax) takes only `~3.9 GB` at `micro_u=4` (`~1.95 GB` at `micro_u=2`), fitting inside `16 GB` HBM (`~11 GB` total)!
- **Benchmark:** Compare live `tok/s` and `memory_stats()` peak HBM across `nothing_saveable`, `dots_with_no_batch_dims_saveable`, and `remat=False` (at `micro_u=2` and `4`).

### P1-2: Pallas VMEM-Fused Attention (`splash_attention` for D0 arms; `flash_attention` for D4)
- **Verified directly in JAX Pallas TPU source (`jax.experimental.pallas.ops.tpu`):**
  - `splash_attention_kernel.py` natively supports `head_dim = 64` (`pl.cdiv(head_dim_v, 128)`), arbitrary static boolean block-sparse masks, dynamic `SegmentIds` (document boundaries), and `save_residuals=True`! For **`arm1_rope` and `arm2_nope` (D0)**, a single `1024 × 2048` TwoTower block-sparse `SplashAttention` mask skips `~75%` of tiles and eliminates `100%` of `O(L^2)` HBM materialization!
  - `flash_attention.py` natively supports `head_dim = 64`, `ab` additive bias (`(bs, H, q_len, kv_len)`), `segment_ids`, and exact `d_ab` backward gradient (`return dq, dk, dv, ds, None`) — worth benchmarking head-to-head against pure-JAX `vpu_local + split_softmax` on `arm3_dilution`!

### P1-3 (`v5e-8` Scaling & Compile Speed): `jax.lax.scan` Over 24 Layers, `accum_steps == 1` Fast Path & `shard_map` / XLA Flags
- **24-layer unroll (`tpu_train_jax.py:1185`):** Caused `~88s` one-time XLA compile for `B=4` (`~4.5 min` across `B=4, 8, 16`). Stacking homogeneous 24-layer weights inside the compiled step (keeping flat checkpoint/Optax keys untouched!) and running `jax.lax.scan` over layers cuts compile time `~5–8×` and lets XLA schedule cleanly (MaxText pattern).
- **`accum_steps == 1` (`tpu_train_jax.py:2109`):** On Kaggle `v5e-8` with `micro_u = 4` (`32 = 8 × 4`), skipping the `lax.scan` gradient-accumulation wrapper saves `834 MB` HBM (`init_g`) and copy overhead.
- **`v5e-8` ICI all-reduce:** Test `XLA_FLAGS="--xla_tpu_enable_data_parallel_all_reduce_opt=true"` and compare `jax.pmap` vs modern `jax.jit` + `NamedSharding` / `jax.shard_map`.

### P2-1: `50,304`-Aligned LM Head & Fused SwiGLU `[W_gate; W_up]`
- **Code:** [`tpu_train_jax.py:1435`](../twotower_jax/tpu_train_jax.py#L1431-L1436) slices `wte[:50257]` (`50257 % 128 = 81`), breaking `50304 = 393 × 128` alignment and forcing slice + repad + gradient scatter. Keeping full `(50304, 768)` and masking `logits[:, 50257:] = -1e9` before `logsumexp` is bit-identical and 128-aligned.
- Concatenating `[W_gate; W_up]` (`[4096, 768]`) fuses 2 MLP projections into 1 larger MXU GEMM.

### P1-4 (Reliability — Checkpointing Upgrades)
- Replace 4 sequential `upload_file` calls (`tpu_train_jax.py:2212-2226`, which currently have a 45s torn-checkpoint window where `meta.json` lands before `weights.safetensors`) with a **single atomic `HfApi.create_commit`** + embedded `meta::step` assertion on load + `HF_XET_HIGH_PERFORMANCE=1`.
- Run uploads in a non-blocking **background `threading.Thread`** (snapshotting `metrics.jsonl` so appends never race; `.join()` before next save/exit).
- Trigger resume uploads by **wall-clock minutes (`UPLOAD_RESUME_EVERY_MINUTES = 20`)** instead of fixed steps (adapts cleanly to both `v5e-1` and `v5e-8`), plus clean `KeyboardInterrupt` + `STOP_NOW` sentinel-file handling (preserving exact `packer`/`rng` state).

---

## 3. Dedicated `TPU v5e-1` Benchmark Matrix (`Small_TwoTower_TPU_Bench.ipynb`)

Before editing production `tpu_train_jax.py`, run a standalone ~5-minute zero-HF-side-effect benchmark notebook on Colab `v5e-1` measuring exact **compile time, steady-state `ms/step`, `tok/s`, live peak TPU HBM (`memory_stats()`), and exact loss/grad parity** for each isolated lever:

1. **Stage 1 — Component Timing Breakdown (Current v2, `arm3_dilution`, `B=4` & `B=16`):**
   - Measure isolated `ms` for: (a) Tower A prefill (`24L` dilution), (b) Tower B 1-layer fwd+bwd (`×24`), (c) LM head chunked CE (`6144 × 50257`), (d) Optimizer + EMA update.
2. **Stage 2 — P0 Ablation Ladder (`arm3_dilution`, `B=4` & `B=16`, verifying parity at every rung!):**
   - `R0`: v1 dense baseline
   - `R1`: v2 current (`be97a8e`)
   - `R2`: `R1` + **P0-1** (`custom_vjp` BF16 backward `dX` + FP32 `dW`, zero `f32 × f32` matmuls!)
   - `R3`: `R2` + **P0-2** (VPU-native local attention, zero `[5, 64] @ [64, 5]` MXU calls)
   - `R4`: `R3` + **P0-3** (flat `(2560, 1024)` exact split-softmax, zero `(5, 1029) → (8, 1152)` padding)
   - `R5`: `R4` + **P2-1** (`50304`-aligned LM head + fused SwiGLU)
   - `R6`: `R5` + **P1-1** (`dots_with_no_batch_dims_saveable` selective remat vs `nothing_saveable` vs `remat=False`)
   - `R7`: `R6` + **P1-3** (`jax.lax.scan` over 24 layers + `accum=1` check)
3. **Stage 3 — Pallas Kernel Head-to-Head (`arm1_rope`/`arm2_nope` & `arm3_dilution`):**
   - `arm1_rope` / `arm2_nope` (D0): `R6` vs **Pallas `splash_attention`** (`1024 × 2048` block-sparse TwoTower mask + `SegmentIds`)
   - `arm3_dilution` (D4): `R6` vs **Pallas `flash_attention(ab=...)` prefix + VPU local**
4. **Promotion Rule:** Only promote levers that show a **verified wall-clock speedup on live `v5e-1`**, stay safely `< 13.5 GB` peak TPU HBM (leaving headroom on 16 GB `v5e-1`/`v5e-8`), and pass exact loss/gradient + Gate 0 + `0/6` Option 2C parity!
