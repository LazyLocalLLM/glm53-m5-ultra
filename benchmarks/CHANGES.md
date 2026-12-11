# What increased decode speed

These are successive development builds on the primary coding workload. Some rows combine several changes. The rate in a row belongs to the full configuration tested there. The final quality-selected configuration omits the output-changing sparse attention split.

| Configuration milestone | Generated tok/s | What changed |
|---|---:|---|
| Stock oMLX, then native serial | 24.27 → 27.10 | TensorFold's native Metal path lowered the cost of an ordinary target step. |
| Native three-token MTP | 36.89 | GLM's own prediction head proposed continuations and the target checked several positions in one pass. All six greedy primary replies matched the native serial control at this stage. |
| Verification with prompt copies, then shared expert reads | 40.88 → 42.12 | Prompt copies supplied longer candidates when available. Rows selecting the same expert could reuse its weights. |
| Layer- and width-specific execution | 44.90 | Index scoring overlapped latent-query work. The engine used projection and attention kernels chosen for the short windows observed in generation. |
| Learned draft depth, then coefficient tables | 46.22 → 47.04 | Draft depth responded to acceptance and measured verifier cost. Per-bank tables reproduced the original BF16 scale and bias, reducing bytes read per weight group at a 21.15 GiB resident-memory cost. |
| Recurrent draft pairs | 49.47 | The head computed only the needed final catch-up query and submitted confident predictions in pairs on the GPU. |
| GPU token selection and English-code draft vocabulary | 49.98 → 50.58 | Device selection removed host work. The narrower auxiliary projection starts with 101,984 rows, while the target scores all 154,880. |

## Individual switches

The development record includes the prompt and reply hashes, run identifiers, and input and output lengths for the three largest gains, the finalist and its reserved prompts. The bandwidth study records each kernel repeat and the estimated weights and cache bytes read per token. [Per-prompt coding measurements](evidence/coding-milestones.csv) · [Bandwidth measurements and estimates](evidence/bandwidth-ceiling.json)

Each gain is a difference of calibration medians over three prompts relative to the stated prerequisite configuration. A single launch per row limits the precision of small differences. Primary and screen columns count whole replies matching native serial. The shipping composition reached 47.49 tok/s on calibration and 46.02 on the six primary prompts. Selecting a composition by calibration speed can exaggerate the expected independent gain.

| Switch | Control | Calibration change (tok/s) | Primary exact / 6 | Screen exact / 24 |
|---|---|---:|---:|---:|
| baseline | baseline | +0.00 | 6 | 24 |
| draft_only | baseline | +1.55 | 6 | 24 |
| sparse_parts | baseline | +1.42 | 0 | 20 |
| m5u_attention | baseline | -0.13 | 6 | 24 |
| head_geometry | m5u_attention | +0.41 | 6 | 24 |
| head_bank | m5u_attention | +0.05 | 6 | 24 |
| value_simds | m5u_attention | +0.01 | 6 | 24 |
| value_four_only | value_simds | +0.48 | 6 | 24 |
| short_router | m5u_attention | +0.65 | 6 | 24 |
| index_overlap | m5u_attention | +0.70 | 6 | 24 |
| norm_tile | baseline | +0.85 | 6 | 24 |
| index_scan | baseline | +0.91 | 6 | 24 |
| output_plan | baseline | +0.86 | 6 | 24 |
| dense_table | m5u_attention | +0.92 | 6 | 24 |
| wide_members | baseline | +0.54 | 6 | 24 |
| wide_stages | dense_table | +0.07 | 6 | 24 |

[Individual measurements and executable hashes](evidence/flag-ladder.json) · [Selected composition and reserved cohorts](evidence/finalist.json)

## Comparison with the published GLM port

Drowzeys already supplied working Metal and speculative decode. On a separate matched six-request, 4K-target DSpark test with the same drafter and confidence threshold, the unmodified tf43 release measured 37.29 generated tok/s and the local port measured 43.61 (+17.0%). Including prompt processing gave 27.62 and 28.15 tok/s. DSpark is a separate experimental configuration. On the original three short-code prompts, the one-draft reproduction measured 39.7 tok/s and an original-attention profile measured 43.6 in two runs with identical output tokens. The 2.05× holdout comparison uses stock oMLX as the baseline.

## Candidate for faster cold prefill

Upstream drowzeys and the finalist use byte-identical source for the full-GLM prompt routine `expertsByExpert` (function SHA-256 `1658b21677335c70148117248b9eb7b4b7af267fe21009c35d63db6c757a9f72`). Each 2,048-token chunk produces 16,384 assignments across eight experts per token. Per routed layer, the routine writes 192 MiB of sorted BF16 input (6,144 values per assignment), then 64 MiB each for the gate and up projections (2,048 values each). This totals **320 MiB of logical temporary writes per layer**, or 23.44 GiB across 75 layers per chunk. The buffers are reused. Physical memory traffic and the share of the measured latency gap attributable to those writes remain unknown. [Pinned upstream implementation](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit/blob/7446f691692717e07dfaa238c275f1e5bdc62ad0/zig/src/families/glm_ax/forward.zig) · [Paired latency measurements](evidence/matched-4k-prefill.csv)

TensorFold’s LFM2-MoE and GLM Flash Metal paths already read inputs by row map and fuse gate/up projection with activation. The experimental full-GLM implementation adapted this traversal, preserving BF16 projection rounding and FP32 SwiGLU, skipping unused prompt-side MTP outputs, and assigning a SIMD group per expert for parallel sorting. These changes were subsequently superseded and folded into the unified [`opt-v8b` patch](../engine/opt-v8b.patch). [TensorFold LFM2-MoE implementation](https://github.com/ashhart/TensorFold/blob/v1.3.4/zig/src/families/lfm2_moe/forward.zig) · [TensorFold GLM Flash implementation](https://github.com/ashhart/TensorFold/blob/v1.3.4/zig/src/families/glm/prompt.zig)

### Measured cold 4K experiment

Each configuration received the same six 4,096-token prompts, one stream, with zero cached tokens, greedy low-effort generation and 512 output tokens. We repeated the five configurations in reverse launch order. Each displayed rate or latency is the median across the six prompts after averaging each prompt’s two observations. Savings are median within-prompt differences in engine prefill time, computed separately by launch order.

| Configuration | Engine prompt tok/s | Client TTFT | Decode tok/s | Paired engine seconds saved, forward / reverse |
|---|---:|---:|---:|---:|
| Original finalist | 572.26 | 7.158 s | 45.74 | Reference |
| Fused routed experts | 594.59 | 6.890 s | 45.91 | 0.253 / 0.283 |
| Cache-only prompt MTP | 584.68 | 7.006 s | 45.97 | 0.159 / 0.126 |
| Fusion and cache-only MTP | 607.32 | 6.745 s | 45.65 | 0.432 / 0.398 |
| Both plus stable parallel sorting | **623.47** | **6.570 s** | 45.75 | **0.608 / 0.580** |

The combined configuration raised engine prompt throughput by **8.95%**. Its savings in each order exceeded the 0.048 s control-to-control variation. Adding parallel sorting to the other two changes saved a further 0.170 and 0.183 s. All 60 serving responses matched the original finalist’s generated token IDs and joint reasoning/answer text for their prompt. This early prototype was subsequently superseded by `opt-v8b` (`1,009.8` input tok/s at 4K, `951.0` at 32K, `784.4` at 262K, `673.2` at 512K, and `522.6–527.3` at 1M pure BF16, all `n = 3` medians). [Current `opt-v8b` results](RESULTS.md) · [Build and serve `opt-v8b`](../README.md#build-and-serve)

To regenerate the six measured request bodies, run the following from the release checkout. The generator verifies the normalized source corpus and all six prompt hashes before writing JSONL in the original order. Use the cold-cache launch settings in the README and send one request at a time. [Aider benchmark snapshot](https://github.com/Aider-AI/polyglot-benchmark/tree/7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f)

```sh
git clone https://github.com/Aider-AI/polyglot-benchmark.git "$GLM_CACHE_DIR/polyglot-benchmark"
git -C "$GLM_CACHE_DIR/polyglot-benchmark" checkout --detach 7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f
python3 benchmarks/rebuild_prefill.py "$GLM_CACHE_DIR/polyglot-benchmark" "$GLM_CACHE_DIR/prefill-requests.jsonl"
```
