# Full GLM-5.3 DFlash2 versus native MTP on the qualified finalist

**Native MTP won all six tickets in both launch orders.** Its median decode rate was 47.19 tok/s versus 37.97 for DFlash2, a 24.3% advantage comparing the two medians. DFlash2 reached the first token 0.08 s earlier, but the median completed request took 1.42 s longer. All 12 paired comparisons matched on both generated token IDs and combined reasoning and answer text. Every visible implementation passed, and every reply finished before the generation cap.

| Single-stream metric | Native MTP | DFlash2 |
|---|---:|---:|
| Median decode, tok/s | 47.19 | 37.97 |
| Mean decode, tok/s | 48.26 | 39.13 |
| Median engine prefill, input tok/s | 574.89 | 581.33 |
| Median client time to first token, s | 7.126 | 7.047 |
| Median whole request, s | 13.67 | 15.09 |
| Passed requests, six tickets run twice | 12/12 | 12/12 |
| Generated tokens per verifier round | 3.77 | 3.25 |
| Accepted / proposed tokens across launches | 2,747 / 3,614 | 2,580 / 3,360 |
| Verifier rounds for 3,728 generated tokens | 988 | 1,148 |

DFlash2 accepted a slightly greater share of the proposals the scheduler submitted, 76.8% versus 76.0%. It submitted fewer proposals per round and needed 160 more rounds for the same output. Average verifier calls were shorter with DFlash2, 67.54 ms versus 76.16 ms. Its runtime also recorded 18.18 ms between calls, which includes external drafting. Native MTP recorded 4.58 ms of internal drafting per verifier round and 0.03 ms between calls. These timings and counts describe the complete serving configurations, including their proposal scheduling.

| Fresh 4K ticket | Output tokens | MTP decode tok/s | DFlash2 decode tok/s |
|---|---:|---:|---:|
| `aligned_gaps` | 497 | 45.59 | 36.81 |
| `fold_revisions` | 368 | 47.41 | 36.86 |
| `peak_spans` | 334 | 45.24 | 36.48 |
| `split_manifest` | 137 | 56.79 | 46.11 |
| `bucket_debits` | 257 | 46.97 | 39.07 |
| `overlay_cells` | 271 | 47.58 | 39.43 |

The launch medians in chronological order were 46.97, 37.97, 37.98 and 47.30 decode tok/s. The median of the six paired DFlash2/MTP speed ratios was 0.810. Quality and speed evidence here covers six new greedy, low-effort Python tasks on the qualified verifier. The separate experimental prefill builds, concurrent clients and sampling at higher temperatures were outside this comparison.

## Protocol

We froze six new Python tickets and their executable tests before collecting either arm. Each prompt contains a seeded code excerpt followed by the ticket. The engine tokenized each rendered request to exactly 4,096 tokens. Both arms used the same input token IDs, greedy decoding, low reasoning effort, one stream, zero cached input tokens and a 1,024-token output cap. The background code comes from Exercism via the [Aider polyglot benchmark](https://github.com/Aider-AI/polyglot-benchmark/tree/7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f).

The machine is an 80-GPU-core M5 Ultra. Both arms use the original qualified finalist, engine commit `90249e31aae34ddd345f396fdf7a3b1248bf887c`, executable SHA-256 `14ab02830e7143ddb57cbf8d022ee1077d91f42e2471bfebbe44bc8738dfff99`, and the same full GLM-5.3 4-bit target weights. The MTP arm uses the finalist defaults. The external arm sets `GLM_AX_DFLASH2` to the pinned drafter and `GLM_AX_DFLASH2_DEPTH=7`. The benchmark checks the loaded drafter in the startup log and records verifier proposal counts. Drafter credit goes to [InCo](https://huggingface.co/incoai/GLM-5.3-DFlash2/tree/8f02251dc71a9da2053dfc15bfa293fbee5579b0).

An initial DFlash2 warm-up stopped with `NoDraftProbabilities`. The draft scheduler requires a probability vector whenever `GLM_AX_MTP_CONFIDENCE` is present, including the finalist value of 0.0. Removing only the confidence floor triggered the initialization guard for the native MTP cost policy. The external arm therefore unsets four MTP-only options together: confidence floor, draft cost policy, ready-pair inspection and device draft. The exact variable names appear in each DFlash2 launch receipt. Native MTP keeps its qualified setting. This change applies to proposal scheduling. Both arms still verify using the pinned target.

Each launch takes the shared GPU lock, warms up the server with a separate short prompt, serves all six tickets, and releases the GPU. The precommitted order is MTP, DFlash2, DFlash2, MTP. The runner yields between launches for the separate prefill experiments. First-token latency includes cold prompt processing on a loaded server. Decode throughput uses completion tokens minus one divided by the interval between first and last streamed text, including reasoning. End-to-end latency includes the full client request. For each metric we average the two launches per ticket and take the median of those six values.

We grade the visible Python implementation against withheld executable tests. We also compare SHA-256 digests of the complete generated token IDs and the combined reasoning and visible answer. Positive and negative grader controls cover every ticket. The six tasks measure performance on this workload at batch size one.

The benchmark commit is `0d250c5f1976bbb5a55f59c6b8de97a363444e0c`. The evidence file includes prompt and model pins, the six tickets and tests, both arm configurations, per-request timings and output hashes. The test uses the external-head integration from TensorFold and [Drowzeys’ full-GLM Apple Silicon port](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit/tree/5e810eddf3db402990f4fce3f42af78c0b9fd8b3). [Paired evidence](evidence/finalist-dflash2-4k.json)
