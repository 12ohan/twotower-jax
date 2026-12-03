# twotower-jax

Pure-JAX Cloud TPU training stack, custom attention kernels, and benchmarks for **Two-Tower Block-Diffusion Language Models**.

Inspired by NVIDIA's [Nemotron-Labs-TwoTower](https://arxiv.org/abs/2606.26493v2) architecture—which pairs an untied, frozen autoregressive context encoder (**Tower A**) with a parallel bidirectional block-diffusion denoiser (**Tower B**)—this codebase provides a controlled dense-Transformer TPU workbench for studying sink-free attention (`DilutionAttention`), modular KV cache splicing, cross-architecture bridges, and revisable block decoding (`CDLM`, `S2D2`, `EDLM`, `K=2 MBE`).

## Repository Contents

* [`twotower_jax/tpu_train_jax.py`](twotower_jax/tpu_train_jax.py) — Production pure-JAX/Optax TPU trainer (`v5e-1` / `v5e-8` / `v6e`) with VMEM-resident block-factored attention (`vmem_qchunk16`), causal `DilutionAttention` (`bh_chunk_g2_unroll2`), 24-layer `jax.lax.scan`, exact-count complementary masking, calibrated plausible `CDLM`, and atomic Spot-resilient checkpointing.
* [`twotower_jax/tpu_train_jax_pass3.py`](twotower_jax/tpu_train_jax_pass3.py) — Custom-VJP pure-JAX FlashAttention-2 skipping frozen Tower A `dK`/`dV`, Anchor-Split 8-band/4-band causal `K`-slicing + pure-VPU FMA local attention, selective `attn_y`/`attn_lse2` remat, `BF16_BF16_F32` aligned LM-head CE, and `jax.jit` + GSPMD `NamedSharding` (`k_align` 128/256 for `v5e`/`v6e`).
* [`twotower_jax/pass3_bench_v5e8.py`](twotower_jax/pass3_bench_v5e8.py) — Standalone zero-HF-write TPU benchmark & Gate-0 parity shootout harness.
* [`docs/TPU_V5E_OPTIMIZATION_AUDIT.md`](docs/TPU_V5E_OPTIMIZATION_AUDIT.md) — StableHLO-verified TPU `v5e` compiler/memory audit documenting the speedup ladder.
* [`tests/`](tests/) — 29 CPU/JAX parity, non-vacuous `0/6` anti-leakage, HLO dot-count, 8-device GSPMD, and atomic-checkpoint tests.

## Preliminary `500M`-Token TPU `v5e-8` Results (`209M`, $L=1{,}024$)

Four matched arms trained from Apache-2.0 `Royer-Research-Labs` 209M backbones on `500M` denoiser tokens (`B=4→8→16`, `50/50` chunk splicing, plausible `CDLM`):

| Arm (`209M`, `500M` tok) | Steady `tok/s` (`v5e-8`) | Contig / `4×256` Spliced NLL ↓ | Chunk-Start Sinks ↓ | Spliced / Reord. NIAH ↑ | `K=2 MBE` Net Repair ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 1** (`softmax-rope`, `prerope_reindex`) | `195.1k` | **3.980 / 3.994** (`+0.014`) | `6.59%` | `99.5% / 99.5%` | **`+35.0 pp`** |
| **Arm 2** (`softmax-nope`, naive splice) | `221.8k` | 4.073 / 4.365 (`+0.293`) | `5.01%` | `98.5% / 98.5%` | `0.0 pp` (zero-right) |
| **Arm 3** (`dilution-nope` + `option2c` + `D4`) | `141.0k` | 4.135 / **4.232** (`+0.096`) | **`0.68%`** (`7.4×`↓) | **`100% / 100%`** (`0.0005` drift) | `-40.0 pp` (zero-right) |
| **Case B** (`dilution-nope` A → `B2-r256` → `rope` B) | `155.8k` | 4.251 / 4.368 (`+0.117`) | *(split-softmax)* | `77.5% / 76.5%` | **`+18.0 pp`** (`+58 pp` vs Arm 3) |

## Quickstart & Tests

```bash
uv run --with pytest pytest -v
```

Run the standalone Pass 3 benchmark shootout on a TPU VM:

```python
from twotower_jax import pass3_bench_v5e8 as bench
bench.run_pass3_shootout(out_json="pass3_shootout.json")
```

## Next Roadmap (Cloud TPU)

1. **$O(L)$-memory Pallas/Mosaic TPU kernels** for causal `DilutionAttention` (`c_running` resident in VMEM) and fused Two-Tower `Option D4` FlashAttention.
2. **Long-context (`16K → 32K`) controlled study** comparing `softmax-rope`, `softmax-nope`, `dilution-nope`, and alternating `RoPE-Softmax / NoPE-Dilution` hybrids (`alt6`).
3. **`~1.7B` GSPMD FSDP scaling** (`SmolLM2-1.7B`, `L=8K`) for multi-hop modular KV splicing and revisable decoding.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
