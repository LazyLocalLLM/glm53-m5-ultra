# Results, Quality, and Scope (`opt-v8b`)

For the tracking checklist of published evidence and remaining open benchmarks, see [EVIDENCE.md](EVIDENCE.md). All measurements below were collected on a single **512 GB Apple M5 Ultra Mac Studio (80-core GPU)** under forced maximum fans with continuous thermal, power-state, and hardware health recording (`0` kernel panics, `0` GPU resets, `0` ECC/IOGPU faults across the entire multi-day campaign).

---

## 1. Three-Way Hard-6 MMLU-Pro (`n = 1,024`, `reasoning_effort = "max"`)

To anchor both our engine (`opt-v8b` vs stock `oMLX 0.8.5`) and the underlying `mlx-community/GLM-5.3-4bit` checkpoint against Z.ai’s hosted `glm-5.3` API, all three were evaluated on the **exact same 1,024 stratified Hard-6 MMLU-Pro test questions** (`math`, `physics`, `chemistry`, `engineering`, `computer science`, `law`; `TIGER-Lab/MMLU-Pro` pinned at `b189ec765aa7ed75c8acfea42df31fdae71f97be`, official 5-shot prompts, `1,494,027` identical input tokens, `T = 1.0`, `top_p = 0.95`, `reasoning_effort = "max"`, `cap = 131,072`, `context = 135,168`).

Every question ID, subject, answer key, and `prompt_sha256` digest verified 100% identical across all three runs. Local runs alternated arms in 32-question blocks under forced max fans. [Full 3-way evidence JSON](evidence/hard6-mmlu-pro-1024.json) · [Official API graded receipts](evidence/hard6-mmlu-pro-1024-api.jsonl)

| Engine / Endpoint | Accuracy (95% Wilson CI) | vs Official API (Paired 95% CI) | W / L vs API | McNemar `p` | Pass Agree | Median Decode | Correct / Req-Hr | Length Cutoffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Z.ai `glm-5.3` API** *(precision unspecified)* | **903 / 1,024 (88.18%)** `[86.06, 90.02]` | Reference | — | — | — | — | — | `1` (1 unparsed) |
| **Stock `oMLX 0.8.5`** *(MLX 4-bit)* | **903 / 1,024 (88.18%)** `[86.06, 90.02]` | **`+0.00 pp`** `[-1.27, +1.27]` | `22 / 22` | **`1.0000`** | **95.70%** | `25.17 tok/s` | `19.41 / hr` (`46.52 h`) | `2` (0 unparsed) |
| **`opt-v8b`** *(MLX 4-bit, `GLM_AX_K8=idx`)* | **893 / 1,024 (87.21%)** `[85.02, 89.11]` | **`-0.98 pp`** `[-2.24, +0.29]` | `17 / 27` | **`0.1742`** | **95.70%** | **`46.04 tok/s`** (`1.83×`) | **`37.58 / hr`** (`1.94×`, `23.76 h`) | **`0`** (0 unparsed) |

- **Direct `opt-v8b` vs `oMLX 0.8.5`**: `-0.98 pp` (two-sided paired 95% CI `[-2.30, +0.35] pp`, conservative Clopper-Pearson one-sided lower bound `-2.92 pp`, `W = 19, L = 29`, exact McNemar `p = 0.1934`, `95.31%` pass agreement). Across the `814` matched pairs with zero thermal throttling on either arm, median decode is **`45.98` vs `25.14 tok/s`** (`1.83×`) and correct/request-hour is **`36.60` vs `19.24`** (`1.90×`).
- **3-way unanimous agreement**: `956 / 1,024` (`93.36%`: `863` all-correct, `93` all-wrong).
- **Dense (`<= 2K`) vs sparse (`> 2K`) context split**:
  - `<= 2K` total tokens (`n = 420`, dense attention only): `oMLX` matched API `403 / 420` vs `403 / 420` (`p = 1.000`, `99.05%` exact letter match); `opt-v8b` matched API `401 / 420` vs `403 / 420` (`W = 0, L = 2`, `p = 0.500`, **`99.52%` exact letter match**).
  - `> 2K` total tokens (`n = 604`, sparse indexing active): `oMLX` matched API `500 / 604` vs `500 / 604` (`p = 1.000`); `opt-v8b` scored `492 / 604` vs `500 / 604` (`W = 17, L = 25`, `p = 0.280`).
- **Scope note**: This covers the first 1,024 pre-ordered Hard-6 STEM/Law questions (`math`, `physics`, `chemistry`, `engineering`, `computer science`, `law`), not all 12,032 MMLU-Pro test items; the full 12,032-question split remains pending.

### Per-Subject 3-Way Breakdown (`n = 1,024`)

| Subject (`n`) | Official Z.ai API | `oMLX 0.8.5` (4-bit) | `opt-v8b` (4-bit) | `opt-v8b` vs API (`W/L`, `p`) |
|---|---:|---:|---:|---:|
| Math (`221`) | 211 (95.48%) | 208 (94.12%) | **210 (95.02%)** | `2 / 3`, `p = 1.000` |
| Physics (`212`) | 196 (92.45%) | 195 (91.98%) | 194 (91.51%) | `1 / 3`, `p = 0.625` |
| Chemistry (`185`) | 171 (92.43%) | 171 (92.43%) | 169 (91.35%) | `1 / 3`, `p = 0.625` |
| Engineering (`159`) | **141 (88.68%)** | 136 (85.53%) | 136 (85.53%) | `3 / 8`, `p = 0.227` |
| Computer Science (`67`) | 57 (85.07%) | **59 (88.06%)** | **58 (86.57%)** | `2 / 1`, `p = 1.000` |
| Law (`180`) | **127 (70.56%)** | 134 (74.44%) | **126 (70.00%)** | `8 / 9`, `p = 1.000` |

---

## 2. Seven-Checkpoint `quality64` Paired Pareto Suite (`n = 128` per checkpoint)

All seven checkpoints were evaluated on the identical 64-task stratified unseen holdout (`32` function writing, `16` code editing, `8` structured output, `8` multilingual) in both **greedy (`T = 0.0`)** and **sampled (`T = 1.0, top_p = 0.95, seed = 29113`)** modes (`896` total graded runs, 100% `clean = True, throttled_share = 0.0`).

- [Pareto CI JSON](evidence/opt-v8b-quality64-pareto.json) · [Interactive HTML dashboard](evidence/opt-v8b-pareto-charts.html)
- [Quality vs Decode SVG](evidence/opt-v8b-quality-vs-decode.svg) · [Quality vs Prefill SVG](evidence/opt-v8b-quality-vs-prefill.svg)

| Checkpoint | Combined Quality (95% Wilson CI) | Greedy / Sampled (`n = 64` ea) | McNemar `p` vs Champion | Greedy Decode | Sampled Decode | 4K+32K Prefill Mean | 256K Prefill Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oMLX 0.8.5` (Stock MLX) | 100/128 (78.1%) `[70.2, 84.4]` | 52/64 · 48/64 | `p = 0.774` | `25.60 tok/s` | `25.64 tok/s` | `802.7 tok/s` | `521.1 tok/s` |
| `Drowzeys` (Baseline Native) | 100/128 (78.1%) `[70.2, 84.4]` | 51/64 · 49/64 | `p = 0.754` | `42.61 tok/s` | `40.07 tok/s` | `743.3 tok/s` | `543.4 tok/s` |
| `prefill-8192` (Prior Champion) | 102/128 (79.7%) `[71.9, 85.7]` | 52/64 · 50/64 | ref | `54.11 tok/s` | `48.78 tok/s` | `853.1 tok/s` | `658.9 tok/s` |
| `opt-v6` | 101/128 (78.9%) `[71.0, 85.1]` | 52/64 · 49/64 | `p = 1.000` | `51.79 tok/s` | `49.21 tok/s` | `997.5 tok/s` | `739.8 tok/s` |
| `opt-v7` | 101/128 (78.9%) `[71.0, 85.1]` | 52/64 · 49/64 | `p = 1.000` | `58.39 tok/s` | `53.56 tok/s` | `979.6 tok/s` | `739.8 tok/s` |
| **`opt-v8b`** *(released)* | **101/128 (78.9%)** `[71.0, 85.1]` | **52/64 · 49/64** | **`p = 1.000`** | **`59.04 tok/s`** | **`54.64 tok/s`** | **`990.8 tok/s`** | **`795.1 tok/s`** |
| `opt-v9` *(experimental)* | 101/128 (78.9%) `[71.0, 85.1]` | 52/64 · 49/64 | `p = 1.000` | `58.17 tok/s` | `54.20 tok/s` | `979.4 tok/s` | **`810.0 tok/s`** |

---

## 3. Speed Across Context Lengths (`4K` → `1,046,531` Pure-BF16 Latent KV)

All runs below used forced maximum fans with continuous sensor logging (`iogpu.wired_limit_mb=495000` for the full 1M pure-BF16 runs). [Full 4K–1M speed JSON](evidence/opt-v8b-speed-4k-to-1m.json)

| Context & Workload | `oMLX 0.8.5` (prefill / decode) | `Drowzeys` | `prefill-8192` | **`opt-v8b`** *(exact binary `fd8b985e`)* | Thermal `clean` |
|---|---:|---:|---:|---:|---|
| **4,096** `code` greedy (`n = 3`, `512` out) | `746.70 / 24.63` (`ttft 5.582s`) | `761.50 / 36.02` | `880.26 / 45.92` | **`1,009.77 / 49.12`** (`wall 14.46s`, `n = 3`) | `True` *(3/3)* |
| **4,096** `code` sampled (`n = 3`, `512` out) | `747.80 / 24.54` (`ttft 5.576s`) | `760.75 / 33.67` | `877.37 / 41.50` | **`1,009.43 / 40.46`** (`wall 16.69s`, `n = 3`) | `True` *(3/3)* |
| **4,096** `prose` greedy (`512` out, `v8`) | `747.61 / 24.63` (`ttft 5.576s`) | `760.79 / 34.09` | `873.61 / 40.05` | **`1,006.27 / 41.60`** (`ttft 4.137s`, `wall 16.42s`) | `True` |
| **32,768** `code` greedy (`n = 3`, `512` out) | `860.99 / 23.37` (`ttft 38.16s`) | `723.28 / 34.23` | `821.08 / 41.97` | **`951.01 / 45.90`** (`wall 45.54s`, `n = 3`) | `True` *(3/3)* |
| **32,768** `code` sampled (`n = 3`, `512` out) | `860.35 / 23.28` (`ttft 38.19s`) | `729.93 / 32.24` | `820.92 / 38.55` | **`949.70 / 43.37`** (`wall 46.23s`, `n = 3`) | `True` *(3/3)* |
| **32,768** `prose` greedy (`512` out, `v8`) | `860.82 / 23.37` (`ttft 38.16s`) | `722.38 / 33.80` | `820.11 / 39.92` | **`969.48 / 42.68`** (`ttft 33.86s`, `wall 45.84s`) | `True` |
| **262,144** `code` greedy (`n = 3`, `512` out) | `518.36* / 20.94` (`ttft 505.7s`) | `543.62 / 24.80` | `654.70 / 33.96` | **`784.37 / 40.34`** (`wall 346.9s`, `n = 3`) | `True` *(3/3)* |
| **262,144** `code` sampled (`n = 3`, `512` out) | `517.31* / 21.16` (`ttft 506.7s`) | `543.31 / 23.66` | `656.51 / 30.94` | **`782.85 / 41.01`** (`wall 347.6s`, `n = 3`) | `True` *(3/3)* |
| **524,288** `code` greedy (`n = 3`, `512` out) | `282.84* / 18.68` (`3/3` clean) | `423.27 / 19.59` (`3/3` clean) | — | **`673.19 / 41.93`** (`n = 3`, **4/4** checks each) | `2/3` *(0, 0, 12.9%)* |
| **524,288** `code` sampled (`n = 3`, `512` out) | `282.96* / 18.64` (`3/3` clean) | `423.17 / 18.89` (`3/3` clean) | — | **`673.89 / 43.90`** (`n = 3`, **4/4** checks each) | `2/3` *(0, 0.09, 0%)* |
| **1,047,552** `code` greedy (`n = 3`, `512` cap) | OOM *(preflight 484.28 GB > 483.57 GB)* | OOM *(fits 644,522 tok)* | OOM | **`522.63 / 38.11`** (`n = 3`, **4/4** checks) | `2/3` *(0, 0, 49.3%)* |
| **1,047,552** `code` sampled (`n = 3`, `512` cap) | OOM *(preflight 484.28 GB > 483.57 GB)* | OOM *(fits 644,522 tok)* | OOM | **`527.28 / 38.76`** (`n = 3`, **4/4** checks) | `1/3` *(0, 0.97, 79.7%)* |
| **522,209** multi-NIAH greedy (retrieval check) | — | — | OOM | **`675.10 / 55.17`** (`v8b`, **4/4**, `773.5s`) | `True` |
| **1,046,531** multi-NIAH greedy (retrieval check) | OOM | OOM | OOM | **`513.96 / 48.49`** (`v8b`, **4/4**, `33.9 min`) · **`520.74 / 48.49`** (`v9`, **4/4**, `33.5 min`, clean) | `v9: True` |

*\*Stock `oMLX 0.8.5` at 256K reports client input throughput through first token (`262144 / ttft_s`).*

### Full 1M (`1,048,576`) Pure-BF16 Latent KV Budget
Under `iogpu.wired_limit_mb=495000` (`483.4 GiB` GPU working set):
- `373.8 GiB` packed 4-bit weights + `5.40 GiB` flat scratch + **`91.66 GiB` 100% pure BF16 latent KV** (with `Q8` indexer keys only via `GLM_AX_K8=idx`) leaves `4.34 GiB` headroom.
- Both `opt-v8b` and `opt-v9` passed **4/4 (100%)** on multi-depth NIAH + cross-context arithmetic (`10%`, `50%`, `90%` needle recovery + `4729 + 3816 = 8545` spanning ~840K tokens) — **2.27× faster cold prefill** (`33.5 min` vs `76.3 min`) and **1.47× faster decode** (`48.49` vs `32.97 tok/s`) than the earlier 1M Q8-KV experimental build ([packed-q8-1m.json](evidence/packed-q8-1m.json)), with zero latent KV quantization.

### Calibrated Verifier Row Latencies (Hardware Floor)

| Verify Width | `prefill-8192` | `opt-v6` | `opt-v7` | **`opt-v8b`** | Gain vs `prefill-8192` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 row** | `39.74 ms` | `39.65 ms` | `35.15 ms` | **`34.46 ms`** | **`-5.28 ms` (-13.3%)** |
| **2 rows** | `44.02 ms` | `44.11 ms` | `44.82 ms` | **`43.89 ms`** | `-0.13 ms` |
| **3 rows** | `53.84 ms` | `53.34 ms` | `54.81 ms` | **`53.46 ms`** | `-0.38 ms` |
| **4 rows** | `67.04 ms` | `66.54 ms` | `68.33 ms` | **`67.63 ms`** | `~parity` |
| **5 rows** | `90.17 ms` | `77.04 ms` | `79.57 ms` | **`78.18 ms`** | **`-11.99 ms` (-13.3%)** |
| **6 rows** | `101.87 ms` | `87.62 ms` | `88.58 ms` | **`88.34 ms`** | **`-13.53 ms` (-13.3%)** |
| **7 rows** | `114.27 ms` | `98.84 ms` | `98.22 ms` | **`98.98 ms`** | **`-15.29 ms` (-13.4%)** |
| **8 rows** | `126.69 ms` | `108.31 ms` | `110.17 ms` | **`107.82 ms`** | **`-18.87 ms` (-14.9%)** |

---

## 4. Architecture of `opt-v8b`

All source changes are packaged in a single standalone patch [engine/opt-v8b.patch](../engine/opt-v8b.patch) applied directly to Drowzeys’ pinned commit `7446f691692717e07dfaa238c275f1e5bdc62ad0` (verified Zig tree `5c226061d67bbb65d6267a1f080e8b984ca15c93`), with runtime flags in [engine/opt-v8b-env.json](../engine/opt-v8b-env.json):

1. **Fused 2-pass FP16 (`hi+lo`) NAX sparse MLA (`GLM_AX_PROMPT_FUSED_FP16_MLA=1`) + FP16 decode PV (`GLM_AX_DECODE_FP16_PV=1`)**: eliminates 4.29 GB/chunk DRAM score spill (+85–100 tok/s prefill).
2. **Direct-`cooperative_tensor` + `0x4300` bitwise-dequant `BM=128` MoE FFN (`GLM_AX_PROMPT_SEG128=128`)**: skips all 3 banks of `expandPairMetadata` and routed `tf_affine_row_sums` (+135 tok/s @ 32K).
3. **Unlimited-context bit-exact radix + bitonic prefill filter (`GLM_AX_PREFILL_FILTER=16384`, `need=176`, `1M+4096` `FilterPlan` cap)**: eliminated `286,894` cutoff retries at 512K–1M (`86,016 / 86,016` 100% fast-path hits).
4. **Hybrid Q8 indexer keys + 100% BF16 latent KV (`GLM_AX_K8=idx`) + batched 32-head NAX decode indexer (`GLM_AX_INDEX_HEAD_TILES=2`, `gx_index_head_tiles_v2`) + `radix tiles <= 512`**: coalesced `char4` TG load (`17.4 KB`) shared across all `1..8` verify rows; M5 Ultra’s SLC absorbs the score writes so `HT2 v2 + radix` runs at `114.21 ms` GPU per verify pass even at 1M (beating `opt-v9`’s `HT2 v3` filtered decode top-k by `5.1 ms`).
5. **1-row fused dictionary decode MoE (`GLM_AX_SINGLE_DICT=1`) + pure-MTP speculative decoding (`GLM_AX_DISABLE_COPY=1`, `GLM_AX_VERIFY_AHEAD=2`) + GPU sampled verification (`GLM_AX_GPU_SAMPLE=1`) + per-buffer barriers (`GLM_AX_ENCODER_MODE=5`) + fast 1–3 row routers (`GLM_AX_SHORT_ROUTER=3`)**.

---

## 5. Full Frozen 968-Task Greedy Holdout (`Current champion` vs `oMLX 0.8.3`) & Numerical Parity

**Current champion (`opt-v8b`, binary `fd8b985e...`)** was graded across the complete frozen 968-task mixed greedy holdout (`448` MBPP, `159` HumanEval, `119` BigCodeBench, `121` GSM8K, `121` CMMLU; low reasoning effort, 1,024-token cap, **100% clean / 0.0% throttled** under forced max fans) against `oMLX 0.8.3`:
- **Pass rate**: **`790 / 968` (81.61%)** vs `789 / 968` (81.51%), exact two-sided McNemar **`p = 1.000`** (`21` wins, `20` losses, `+0.10 pp`, conservative one-sided 95% lower bound `−1.83 pp`). Per subset: MBPP `353/448` (`78.79%`, `p = 1.000`), HumanEval `153/159` (`96.23%`, `p = 1.000`), BigCodeBench `68/119` (`57.14%`, `p = 0.727`), GSM8K `112/121` (`92.56%`, `p = 1.000`), CMMLU `104/121` (`85.95%`, `p = 0.500`).
- **Throughput**: **`60.70`** vs `25.99 tok/s` (**`2.34×`** median paired decode across `865` jointly timed prompts), **`1,509`** vs `810` correct tasks/hour (**`31.40 min`** vs `58.44 min`). [Current champion 968-task summary](evidence/holdout968-v8b-summary.json) · [Paired records (`opt-v8b`)](evidence/paired-tasks-v8b.csv) · [Earlier finalist paired records](evidence/paired-tasks.csv) · [Holdout manifest](evidence/holdout-manifest.json) · [Holdout grader](grade_holdout.py)
- **Earlier 32K finalist & short-prompt KL parity**: The earlier 32K finalist (`finalist.json`) scored `783 / 968` (80.89%, `p = 0.451`, `53.16 tok/s`, `1,344` correct/hr). On 512 stock-generated prefix positions across 8 short prompts, mean `KL(stock || finalist)` was `0.01224 nats` (97.07% top-token agreement). [KL probe evidence](evidence/stock-to-finalist-kl.json) · [Verifier widths](verifier-kl.md) · [DFlash2 comparison](dflash2.md)
- **Full official suites**: Instructions to freeze and grade the full 12,032-item MMLU-Pro and 1,055-problem LiveCodeBench v6 splits are in [OFFICIAL.md](OFFICIAL.md).
