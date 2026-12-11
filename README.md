# Our goal is to maximise single-stream inference performance and minimise quality loss for [`mlx-community/GLM-5.3-4bit`](https://huggingface.co/mlx-community/GLM-5.3-4bit/tree/81ad9b73c6188f808737dbb52458f082d249dcbe) (by bibproj) on one 512 GB M5 Ultra Mac Studio with an 80-core GPU.

Our **Current champion** (`opt-v8b`) serves the exact same `mlx-community/GLM-5.3-4bit` checkpoint by bibproj.

Its speed by context length on cold `code` prompts (greedy; `1M` shows both greedy and non-greedy), shown as prefill / decode:

- **4K**: **1,009.8 tok/s prefill / 49.1 tok/s decode**. That is **+35.2%** prefill and **1.99×** decode vs. `oMLX 0.8.5`.
- **32K**: **951.0 / 45.9 tok/s**.
- **262K**: **784.4 / 40.3 tok/s**. That is **+51.3%** / **1.93×** vs. `oMLX 0.8.5`.
- **512K**: **673.2 / 41.9 tok/s**.
  - **2.38×** / **2.24×** vs. `oMLX 0.8.5`.
  - **1.59×** / **2.14×** vs. Drowzeys.
- **1M**: a **full 1M (`1,047,552` tokens) window in 100% pure BF16 latent KV**.
  - Prefill: **522.6 tok/s greedy / 527.3 tok/s non-greedy**.
  - Decode: **38.1 / 38.8 tok/s**.

Every figure is a median of `n = 3` distinct frozen cold `code` prompts (`512`-token replies, `low` reasoning effort) under forced maximum fans.

[LazyLocalLLM full-model benchmarks](https://github.com/LazyLocalLLM/m5-ultra-512-benchmarks#glm-53) · [drowzeys’ decode benchmarks](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit#decode-tokens-per-second)

On our quality benchmarks, **Current champion** matches baseline accuracy with **no statistically significant difference**. Decode speed on these runs varies with reasoning effort and sampling mode.

- **1,024 max-effort non-greedy Hard-6 MMLU-Pro questions**
  - Score: **87.21% (893/1,024)**.
  - vs. **Official Z.ai `glm-5.3` API (88.18%, `p = 0.174`)**.
  - vs. **`oMLX 0.8.5` (88.18%, `p = 0.193`)**.
  - Speed: **46.04 median decode tok/s**. That is **1.83×** `oMLX 0.8.5`, with **1.94×** correct answers/request-hour.
- **968-question short-prompt greedy mixed holdout**
  - Score: **81.61% (790/968)**.
  - vs. **`oMLX 0.8.3` (81.51%, `p = 1.000`)**.
  - Speed: **60.70 median decode tok/s**. That is **2.34×** `oMLX 0.8.3`, at **1,509** correct tasks/hour.

> **This engine is likely to thermally throttle. Force maximum fans, or at least watch GPU throttling, before you trust any speed number:**
>
> - Under stock fan curves, macOS thermally caps this Mac’s GPU roughly two minutes into sustained load (median `128.7 s`, range `109.7–180.7 s`). See [mac-gpu-thermal-cap](https://github.com/LazyLocalLLM/mac-gpu-thermal-cap).
> - An earlier build of this engine spent `27.3%–79.4%` of each run throttled on stock fans vs. `0.0%–5.0%` under forced maximum fans. Prompts starting `240 s` or more into a run lost `15.6%–17.8%` of prefill speed.
> - Maximum fans are not always enough. At `512K` and `1M`, some of our own runs still throttled (see Thermal & run notes).
> - So every benchmark here was run with forced maximum fans and continuous GPU thermal/throttling telemetry.
> - If you cannot force fans, log `GPU_CLTM` during the run and report the throttled share next to your numbers.

> **1M context with an unquantized BF16 KV cache on one 512 GB Mac:**
>
> - **The problem.** Both baselines run out of memory with a 1M BF16 cache on a 512 GB M5 Ultra.
>   - **Drowzeys’ baseline**: `caches fit 644,522 tokens`.
>   - **`mlx-community/GLM-5.3-4bit` served with `oMLX 0.8.5`**: `~484.28 GB peak > 483.57 GB dynamic ceiling / 444.89 GB prefill limit`.
> - **The old way.** Fitting 1M context previously required quantizing the KV cache down to 8-bit (`228.9 tok/s` prefill, `33.0 tok/s` decode, `2/3` pass).
> - **What we changed.** We quantize only the sparse indexer keys (`GLM_AX_K8=idx`) and trim scratch to `5.40 GiB` under `iogpu.wired_limit_mb=495000`.
> - **The result.** **Current champion** fits a full **1M (`1,047,552` tokens) window with a 100% pure 16-bit BF16 latent KV cache** (`91.66 GiB`).
>   - Prefill: **522.6 tok/s greedy / 527.3 tok/s non-greedy** (`n = 3` medians; **2.28×–2.30×** faster prefill).
>   - Decode: **38.1 / 38.8 tok/s** (**1.15×–1.18×** faster decode on apples-to-apples `code`).
>   - Plus a **4/4** multi-needle NIAH pass at `514.0 / 48.5 tok/s`.

> **Demo video** · [Watch before/after speed comparison (`glm53_before_after.mp4`)](media/glm53_before_after.mp4)

All three local engines (`oMLX 0.8.5`, `Drowzeys`, and **Current champion** / `opt-v8b`) serve the exact same original **`mlx-community/GLM-5.3-4bit` checkpoint by bibproj**.

**Current champion** builds on drowzeys’ full-GLM port of Ash Hart’s TensorFold. It adds a single standalone patch plus Inferencer Labs’ MTP head.

[Upstream GLM port](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit) · [MLX checkpoint (bibproj)](https://huggingface.co/mlx-community/GLM-5.3-4bit/tree/81ad9b73c6188f808737dbb52458f082d249dcbe)

## Before and after

### Speed by input length (cold `code` prompts)

![Prefill speed by context length](media/chart_prefill.png)

![Decode speed by context length](media/chart_decode.png)

| Context (`n`) | oMLX 0.8.5<br>(greedy, code) | oMLX 0.8.5<br>(non-greedy, code) | Drowzeys<br>(greedy, code) | Drowzeys<br>(non-greedy, code) | Current champion<br>(greedy, code) | Current champion<br>(non-greedy, code) |
|---|---|---|---|---|---|---|
| **4K** (`4,096`)<br>`n = 3` | Prefill: 746.7 tok/s<br>Decode: 24.6 tok/s | Prefill: 747.8 tok/s<br>Decode: 24.5 tok/s | Prefill: 761.5 tok/s<br>Decode: 36.0 tok/s | Prefill: 760.7 tok/s<br>Decode: 33.7 tok/s | **Prefill: 1,009.8 tok/s**<br>**Decode: 49.1 tok/s** | **Prefill: 1,009.4 tok/s**<br>**Decode: 40.5 tok/s** |
| **32K** (`32,768`)<br>`n = 3` | Prefill: 861.0 tok/s<br>Decode: 23.4 tok/s | Prefill: 860.4 tok/s<br>Decode: 23.3 tok/s | Prefill: 723.3 tok/s<br>Decode: 34.2 tok/s | Prefill: 729.9 tok/s<br>Decode: 32.2 tok/s | **Prefill: 951.0 tok/s**<br>**Decode: 45.9 tok/s** | **Prefill: 949.7 tok/s**<br>**Decode: 43.4 tok/s** |
| **262K** (`262,144`)<br>`n = 3` | Prefill: 518.4 tok/s\*<br>Decode: 20.9 tok/s | Prefill: 517.3 tok/s\*<br>Decode: 21.2 tok/s | Prefill: 543.6 tok/s<br>Decode: 24.8 tok/s | Prefill: 543.3 tok/s<br>Decode: 23.7 tok/s | **Prefill: 784.4 tok/s**<br>**Decode: 40.3 tok/s** | **Prefill: 782.9 tok/s**<br>**Decode: 41.0 tok/s** |
| **512K** (`524,288`)<br>`n = 3` | Prefill: 282.8 tok/s\*<br>Decode: 18.7 tok/s | Prefill: 283.0 tok/s\*<br>Decode: 18.6 tok/s | Prefill: 423.3 tok/s<br>Decode: 19.6 tok/s | Prefill: 423.2 tok/s<br>Decode: 18.9 tok/s | **Prefill: 673.2 tok/s**<br>**Decode: 41.9 tok/s** | **Prefill: 673.9 tok/s**<br>**Decode: 43.9 tok/s** |
| **1M** (`1,047,552`)<br>`n = 3` | OOM *(BF16 KV)* | OOM *(BF16 KV)* | OOM *(BF16 KV)* | OOM *(BF16 KV)* | **Prefill: 522.6 tok/s**<br>**Decode: 38.1 tok/s** | **Prefill: 527.3 tok/s**<br>**Decode: 38.8 tok/s** |

**Definitions**

- **Model & engines**
  - Every local column serves the exact same **`mlx-community/GLM-5.3-4bit` checkpoint by bibproj**.
  - **`oMLX 0.8.5`**: `jundot/omlx` commit `b4323bc9` (`0.8.5.dev1` with custom Metal kernels, BF16 KV cache, `mtp = false`).
  - **`Drowzeys`**: latest [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit/tree/7f1c6444577d3a54203e45f30a2f1153c9e5d92a) commit `7f1c6444577d` (`tp2-tf-v0.1.0` / `v0.3.1` one-Mac `glm_ax tf54`, binary `8d725f85...`, built-in MTP default, BF16 KV cache).
  - **`Current champion` (`opt-v8b`)**: single binary `fd8b985e...`, built from [engine/opt-v8b.patch](engine/opt-v8b.patch) (applied onto earlier patch base `7446f6916927`) + Inferencer Labs’ MTP head.
- **Apples-to-apples workload**
  - Every row (`4K`, `32K`, `262K`, `512K`, `1M`) uses the same cold `code` prompt family across all three engines.
  - The prompt is an embedded long-context `LRUCache` coding task, with `low` reasoning effort, prompt cache disabled and a `512`-token output cap.
  - Every single cell across **all three engines and all five context lengths** is the median of `n = 3` runs on the exact same three distinct frozen prompts (`code-{size}-1..3`).
- **Prefill**
  - Cold prompt-processing throughput in input tokens/s.
  - `*` For `oMLX 0.8.5` at 262K and 512K, engine-internal prefill timing is not reported. Client input tok/s through first token is shown instead. It agrees with oMLX’s reported `prompt_tokens_per_second` to `0.02%`.
- **Decode**
  - Output generation throughput in output tokens/s after the first token.
  - Nearly every run wrote `512` output tokens. A few runs finished naturally with `stop` before hitting the 512 cap.
  - Every graded 512K and 1M run passed `4/4` embedded LRU requirements.
- **Greedy vs. non-greedy**
  - Greedy decoding uses `T = 0.0` (deterministic).
  - Non-greedy decoding uses GLM-5.3’s official checkpoint sampler (`T = 1.0, top_p = 0.95` with deterministic per-prompt seeds).
  - Non-greedy decode is generally slower on speculative MTP builds. Rejection sampling accepts fewer drafted tokens per verification round than greedy argmax, and it adds sampling overhead.
- **Hardware, forced max fans & KV cache precision**
  - Single 512 GB M5 Ultra Mac Studio (80-core GPU), single-stream (`--parallel 1`).
  - `sudo sysctl iogpu.wired_limit_mb=495000`.
  - Forced maximum fans, to avoid the ~2-minute stock-fan thermal cap documented in [mac-gpu-thermal-cap](https://github.com/LazyLocalLLM/mac-gpu-thermal-cap).
  - **Current champion** (`opt-v8b`) keeps all latent KV entries in **100% pure BF16**, with hybrid Q8 indexer keys (`GLM_AX_K8=idx`).
  - At `1,048,576` tokens that is `91.66 GiB` cache + `5.40 GiB` scratch + `373.8 GiB` weights.
- **Thermal & run notes**
  - Every single **Current champion** cell comes from the **exact single `opt-v8b` binary (`fd8b985e...`)**.
  - All `4K`, `32K`, `262K`, and `512K` `oMLX 0.8.5` / `Drowzeys` runs had **`0.0%` thermal throttling (`clean = 3/3`)**.
  - On `Current champion` at `512K` and `1M`, all three runs are included conservatively in the `n = 3` medians.
    - `512K`: `2/3` clean greedy `[0%, 0%, 12.9%]`, `2/3` clean non-greedy `[0%, 0.09%, 0%]`.
    - `1M`: `2/3` clean greedy `[0%, 0%, 49.3%]`, `1/3` clean non-greedy `[0%, 0.97%, 79.7%]`.
  - Separate multi-depth needle retrieval checks (multi-NIAH + cross-context arithmetic) also passed **4/4** at both lengths.
    - 512K: `675.1` prefill / `55.2` decode, `clean = True`.
    - 1M: `514.0` prefill / `48.5` decode.
  - [Complete speed & Hard-6 measurements](benchmarks/RESULTS.md) · [4K–1M speed evidence JSON](benchmarks/evidence/opt-v8b-speed-4k-to-1m.json)

### Benchmark scores

#### 1. Three-way Hard-6 MMLU-Pro (`n = 1,024`, official max-effort non-greedy sampler)

All three engines answered the identical frozen 1,024 stratified Hard-6 questions.

- **Subjects**: `math`, `physics`, `chemistry`, `engineering`, `computer science`, `law`.
- **Dataset**: pinned `TIGER-Lab/MMLU-Pro` `b189ec765aa7ed75c8acfea42df31fdae71f97be`, official 5-shot prompts.
- **Input**: `1,494,027` verified identical input tokens.
- **Settings**: `T = 1.0, top_p = 0.95`, `reasoning_effort = "max"`, `max_tokens = 131,072`.

| Engine | Accuracy (`n = 1,024`) | 95% Wilson CI | Paired Δ vs. Official API (exact McNemar) | Median decode | Correct / req-hour | Length cutoffs |
|---|---:|---:|---|---:|---:|---:|
| **Official Z.ai `glm-5.3` API** *(hosted precision unspecified)* | **903 / 1,024 (88.18%)** | 86.06%–90.02% | Reference | Hosted API | Hosted API | 1 |
| **`mlx-community/GLM-5.3-4bit` (bibproj) · oMLX 0.8.5** | **903 / 1,024 (88.18%)** | 86.06%–90.02% | **Not significant** (`+0.00 pp`, `W=22 L=22`, `p = 1.000`) | 25.17 tok/s | 19.41 / hr | 2 |
| **`mlx-community/GLM-5.3-4bit` (bibproj) · Current champion** | **893 / 1,024 (87.21%)** | 85.02%–89.11% | **Not significant** (`-0.98 pp`, `W=17 L=27`, `p = 0.174`; vs. oMLX `p = 0.193`) | **46.04 tok/s** (`1.83×`) | **37.58 / hr** (`1.94×`) | **0** |

*Per-subject accuracy (`n = 1,024`)*:

| Subject | `n` | Official Z.ai API | Stock oMLX 0.8.5 | Current champion |
|---|---:|---:|---:|---:|
| Math | 221 | 211 (95.48%) | 208 (94.12%) | **210 (95.02%)** |
| Physics | 212 | 196 (92.45%) | 195 (91.98%) | 194 (91.51%) |
| Chemistry | 185 | 171 (92.43%) | 171 (92.43%) | 169 (91.35%) |
| Engineering | 159 | 141 (88.68%) | 136 (85.53%) | 136 (85.53%) |
| Computer science | 67 | 57 (85.07%) | 59 (88.06%) | **58 (86.57%)** |
| Law | 180 | 127 (70.56%) | 134 (74.44%) | 126 (70.00%) |

We use a two-sided exact McNemar test (α = 0.05). It fits because every engine answered the exact same tasks, and each answer received a pass or fail. [Dietterich’s study on comparing ML systems](https://pubmed.ncbi.nlm.nih.gov/9744903/)

- Local MLX 4-bit (`oMLX 0.8.5`) matched Z.ai’s official `glm-5.3` API to the exact score.
  - `903/1,024` vs. `903/1,024`, `+0.00 pp`, `p = 1.000`, `95.70%` pass agreement.
- **Current champion** matched both within `-0.98 pp`.
  - Paired 95% CI `[-2.24, +0.29] pp` vs. API, `p = 0.174`.
  - `95.70%` pass agreement.
  - Within one question on Math `210` vs. `211`, CS `58` vs. `57`, and Law `126` vs. `127`, `p = 1.000`.
- It did so while running **1.83× faster decode** and **1.94× higher correct answers per request-hour** (`23.76 h` vs. `46.52 h` wall time).

[3-way Hard-6 MMLU-Pro evidence](benchmarks/evidence/hard6-mmlu-pro-1024.json)

#### 2. Mixed holdout (`968` questions, greedy — low reasoning effort)

Frozen 968-task holdout, compared against the historical stock `oMLX 0.8.3` baseline on the same `mlx-community/GLM-5.3-4bit` checkpoint.

- **Tasks**: `448` MBPP, `159` HumanEval, `119` BigCodeBench, `121` GSM8K, `121` CMMLU.
- **Settings**: low reasoning effort, 1,024-token output cap, one greedy attempt per task after warmup.
- **Thermals**: Current champion run was 100% unthrottled under forced max fans.

| Benchmark / Subset (`n`) | `GLM-5.3-4bit` · oMLX 0.8.3 (greedy) | `GLM-5.3-4bit` · Current champion (greedy) | Pass-rate difference vs. oMLX (McNemar) |
|---|---:|---:|---|
| **Mixed holdout (`n = 968`)** | 789 / 968 (81.51%) | **790 / 968 (81.61%)** | **Not significant** (`+0.10 pp`, `W=21 L=20`, `p = 1.000`) |
| ↳ MBPP (`n = 448`) | 352 / 448 (78.57%) | **353 / 448 (78.79%)** | Not significant (`p = 1.000`) |
| ↳ HumanEval (`n = 159`) | **154 / 159 (96.86%)** | 153 / 159 (96.23%) | Not significant (`p = 1.000`) |
| ↳ BigCodeBench (`n = 119`) | 66 / 119 (55.46%) | **68 / 119 (57.14%)** | Not significant (`p = 0.727`) |
| ↳ GSM8K (`n = 121`) | 111 / 121 (91.74%) | **112 / 121 (92.56%)** | Not significant (`p = 1.000`) |
| ↳ CMMLU (`n = 121`) | **106 / 121 (87.60%)** | 104 / 121 (85.95%) | Not significant (`p = 0.500`) |
| Median decode / Correct tasks per hour | 25.99 tok/s · 810 / hr (`58.44 min`) | **60.70 tok/s** (`2.34×`) · **1,509 / hr** (`31.40 min`) | One-sided 95% LB `−1.83 pp` |

*Full 12,032-item MMLU-Pro and full 1,055-problem LiveCodeBench v6 splits remain pending.*

[Current champion 968-task summary](benchmarks/evidence/holdout968-v8b-summary.json) · [Paired task records](benchmarks/evidence/paired-tasks-v8b.csv) · [Full results](benchmarks/RESULTS.md)

#### 3. One-shot 3D visual check (`n = 1` per engine, `reasoning_effort = "max"`, 262K context)

Both engines were given the exact same `8,715`-token single-file Three.js voxel pelican specification.

- **Setup**: `mlx-community/GLM-5.3-4bit` by bibproj, `T = 1.0, top_p = 0.95`, `seed = 1040753664`, `--context 262144`, `max_tokens = 250,000`, `reasoning_effort = "max"`, cold cache, forced maximum fans.
- **Thermals**: both `0%` throttled / `clean = True`.
- **Result**: both finished naturally (`stop`) and rendered untouched in the browser with `0` console errors.
- **Videos**: each 20-second `2560×1440` MP4 cycles through 10 live scene controls (time of day, cameras, speed, flair, and actions).

View the screenshots, watch both videos, or open the raw HTML files to judge for yourself.

| `mlx-community/GLM-5.3-4bit` · oMLX 0.8.5 | `mlx-community/GLM-5.3-4bit` · Current champion |
|---|---|
| ![oMLX 0.8.5 untouched one-shot 3D voxel pelican](benchmarks/pelican/omlx-0.8.5-pelican-max.png) | ![Current champion untouched one-shot 3D voxel pelican](benchmarks/pelican/current-champion-pelican-max.png) |

| Engine (`n = 1`) | Prefill | Decode | Output tokens (reasoning) | Total time | Video & untouched HTML |
|---|---:|---:|---:|---:|---|
| **`mlx-community/GLM-5.3-4bit` (bibproj) · oMLX 0.8.5** | 894.5 tok/s | 22.50 tok/s | 124,758 (97,141) | 92.6 min | [20 s MP4](benchmarks/pelican/omlx-0.8.5-pelican-max.mp4) · [Raw HTML](benchmarks/pelican/omlx-0.8.5-pelican-max.html) |
| **`mlx-community/GLM-5.3-4bit` (bibproj) · Current champion** | **898.4 tok/s** | **39.34 tok/s** (`1.75×`) | 119,001 (93,262) | **50.6 min** (`1.83×`) | [20 s MP4](benchmarks/pelican/current-champion-pelican-max.mp4) · [Raw HTML](benchmarks/pelican/current-champion-pelican-max.html) |

[One-shot 3D visual check stats JSON](benchmarks/pelican/pelican-max-stats.json)

## Method

Our priority order was strict: **Quality (no statistically significant regression) > Decode Speed > Prefill Speed**. We worked in four disciplined steps.

1. **Control hardware and thermal variance first.**
   - Raise `iogpu.wired_limit_mb=495000`.
   - Enforce single-stream exclusive GPU execution.
   - Hold forced maximum fans, avoiding the ~2-minute stock-fan thermal cap documented in [mac-gpu-thermal-cap](https://github.com/LazyLocalLLM/mac-gpu-thermal-cap).
   - Cool-start long-context launches.
   - Log `0.25 s` GPU power-state/throttling telemetry plus a post-run `4K` canary, so every headline speed cell has a measured throttled share. The runs that were not `clean = True` are listed under Thermal & run notes.
2. **Anchor baselines and hardware ceilings.**
   - Measure the M5 Ultra’s memory bandwidth roof (`1,014 GB/s`).
   - Benchmark the exact same `mlx-community/GLM-5.3-4bit` (by bibproj) checkpoint on three references:
     - stock `oMLX 0.8.5` (`jundot/omlx` `b4323bc9`, `0.8.5.dev1` custom kernels),
     - drowzeys’ latest TensorFold port (`7f1c6444577d3a54203e45f30a2f1153c9e5d92a`, `tp2-tf-v0.1.0` / `v0.3.1` one-Mac `tf54`) with Inferencer Labs’ MTP head,
     - Official Z.ai `glm-5.3` API.
   - Use identical frozen, `SHA-256`-verified prompts and tokenizations.
   - [oMLX](https://github.com/jundot/omlx) · [TensorFold](https://github.com/ashhart/TensorFold) · [drowzeys’ benchmarked port (`7f1c6444`)](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit/tree/7f1c6444577d3a54203e45f30a2f1153c9e5d92a) · [MTP head](https://huggingface.co/inferencerlabs/GLM-5.3-MTP-MLX)
3. **Iterate with roofline-guided Metal NAX & indexing profiling.**
   - Follow **0xSero**’s Ornith B390 roofline methodology and **Sybil Solutions**’ inference optimization workflow.
   - Profile per-stage cold prefill and calibrated `1..8`-row verifier latencies from `4K` to `1M`.
   - Test changes one at a time.
   - Keep only optimizations that improve measured end-to-end speed without regressing other lengths.
   - [0xSero’s study](https://github.com/sybil-solutions/local-ai-registry/pull/453) · [Sybil optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc996aa23c67139c755fe541c9d4be0) · [Squid5090](https://github.com/tensorfish/squid5090) · [Strata suffix drafter](https://github.com/Niko1221/Strata/blob/a34979fc94f3d126b9bb8210f4ad311345688b52/engine/include/strata/spec/suffix_drafter.hpp) · [Magnitude draft controller](https://github.com/magnitudedev/magnitude/blob/9118fb38aaad86654940e1e86d7c03e4bbe0dde9/inference/engine/generation/src/draft_control.rs) · [mlx-serve measurements](https://github.com/ddalcu/mlx-serve/pull/1256)
4. **Gate every promotion on paired quality checks.**
   - Screen candidates on greedy + sampled smoke tests (`64` tasks).
   - Reject any change that degrades output parity.
   - Validate the final **Current champion** (`opt-v8b`) with exact two-sided McNemar tests (α = 0.05) across:
     - 1,024 max-effort Hard-6 MMLU-Pro questions (3-way vs. Official API and `oMLX 0.8.5`),
     - the 968-question mixed holdout,
     - 4/4 multi-needle NIAH at 512K and 1M,
     - an untouched one-shot 3D visual check.

## What worked

1. **Fused 2-pass FP16 NAX sparse MLA + direct-`cooperative_tensor` `BM=128` MoE FFN**
   - Settings: `GLM_AX_PROMPT_FUSED_FP16_MLA=1`, `GLM_AX_PROMPT_SEG128=128`.
   - Eliminated 4.29 GB/chunk of DRAM score spills.
   - Skipped `expandPairMetadata` + routed row-sum passes.
   - Lifted cold prefill to:
     - **1,009.8 tok/s** at 4K (**+35.2%** vs. `oMLX 0.8.5`),
     - **951.0 tok/s** at 32K,
     - **784.4 tok/s** at 262K (**+51.3%**).
2. **1-row fused dictionary decode MoE + pure-MTP speculative decoding + GPU sampled verification**
   - Settings: `GLM_AX_SINGLE_DICT=1`, `GLM_AX_DISABLE_COPY=1`, `GLM_AX_VERIFY_AHEAD=2`, `GLM_AX_GPU_SAMPLE=1`, `GLM_AX_ENCODER_MODE=5`, `GLM_AX_SHORT_ROUTER=3`.
   - Cut 1-row calibrated verifier latency by **-5.28 ms (-13.3%)** (`34.46 ms`).
   - Cut 5–8-row latency by **-12.0 to -18.9 ms (-14.9%)**.
   - Pushed decode to:
     - **49.1 tok/s** at 4K greedy (**1.99×** `oMLX 0.8.5`),
     - **60.70 tok/s** across the 968-question holdout (**2.34×** `oMLX 0.8.3`),
     - **46.04 tok/s** across 1,024 max-effort Hard-6 MMLU-Pro questions (**1.83×** `oMLX 0.8.5`).
3. **Hybrid Q8 indexer keys + 100% pure BF16 latent KV + batched 32-head NAX decode indexer + unlimited-context prefill cutoff fix**
   - Settings: `GLM_AX_K8=idx`, `GLM_AX_INDEX_HEAD_TILES=2`, `gx_index_head_tiles_v2`, `need=176`.
   - Eliminated all `286,894` prefill filter retries at 512K–1M (`100.0%` fast path).
   - Held 1M verify GPU latency to `114.21 ms`.
   - Removed the need to quantize the KV cache to 8-bit for 1M context.
   - Unlocked **512K `code` at 673.2 / 41.9 tok/s greedy** (`673.9 / 43.9 tok/s` non-greedy). That is **2.38×** prefill and **2.24×–2.36×** decode vs. `oMLX 0.8.5`, `n = 3`.
   - Unlocked **true 1M (`1,047,552` tokens) in pure 16-bit BF16 latent KV** at **522.6 tok/s prefill / 38.1 tok/s decode greedy** (`527.3 / 38.8 tok/s` non-greedy, `n = 3`). This is on one 512 GB M5 Ultra where both Drowzeys and `oMLX 0.8.5` run OOM.

[Full results & architecture breakdown](benchmarks/RESULTS.md) · [Historical finalist switch checks](benchmarks/CHANGES.md)

## Theoretical ceiling

We measured **1,014 GB/s** of memory bandwidth on this 80-core M5 Ultra (`qmv_mxfp8` median; `1,007.5 GB/s` on `qmv_mxfp4`).

Each serial token reads **22.84 GB** of active 4-bit weights:

- `9.56 GB` shared/dense layers,
- `12.74 GB` active routed experts,
- `0.54 GB` output head.

That gives a weight-only serial decode roof of **44.40 tok/s** (**43.65–44.00 tok/s** including 4K KV reads).

Speculative MTP verification (**Current champion**) clears that serial roof:

- **49.1 tok/s** on 4K `code`,
- **60.70 tok/s** across the 968-question holdout,
- **46.04 tok/s** across 1,024 max-effort Hard-6 MMLU-Pro questions.

How it clears the roof:

- It amortizes the `10.10 GB` of shared layers, output head, and KV reads across verified draft tokens.
- Each drafted token still activates mostly distinct routed experts (`~12.74 GB`/row).
- So multi-row verifier latency scales with verify width (`34.5 ms` at 1 row → `107.8 ms` at 8 rows).
- That places `~46–61 tok/s` near the practical MoE speculative ceiling for this MTP head.

On cold prefill, our fused FP16 NAX sparse MLA + `BM=128` MoE FFN reaches **1,009.8 tok/s** at 4K and **951.0 tok/s** at 32K. That is well above the `673.9 / 639.6 tok/s` half-peak compute estimates.

[Bandwidth measurements and traffic assumptions](benchmarks/evidence/bandwidth-ceiling.json) · [Earlier 4K decode ceiling](benchmarks/evidence/finalist-4k-decode-ceiling.json)

## What didn’t work

- **`GLM_AX_FAST_NORM=1`**
  - Caused 2 greedy flips on our 64-task internal smoke holdout (`50/64` vs. `52/64`).
  - Slowed decode (`56.46` vs. `59.04 tok/s`).
  - Retired in favor of bit-exact norms (`p = 1.000`).
- **Filtered decode top-k (`HT2 v3` in `opt-v9`) vs. `HT2 v2 + radix` at 1M**
  - On M5 Ultra, `~5` verify rows × `1M` FP32 scores (`~20 MB`/layer) stay resident in SLC.
  - So **Current champion**’s simpler `gx_index_head_tiles_v2` + 4-pass radix beat `HT2 v3` by `5.1 ms`/verify (`114.21` vs. `119.30 ms`) at 1M.
- **Quantizing the latent KV cache to 8-bit for 1M (`packed-q8-1m`)**
  - Only reached `228.9` prefill / `33.0` decode and `2/3` NIAH.
  - Trimming scratch to `5.40 GiB` and quantizing only the sparse indexer keys (`GLM_AX_K8=idx`) kept 100% pure BF16 latent KV.
  - That route ran at **2.28×–2.30×** faster prefill (`522.6–527.3 tok/s`) and passed **4/4** NIAH.
- **`GLM_AX_DICT_TILES=5555555` / `0055500`**
  - Trimmed 4–6-row calibrated latency by `0.5–1.15 ms`.
  - But slowed width 8 (`+1.20 ms`) and reduced short-prompt median decode by `-0.5 to -0.9 tok/s`.
  - Left unset.
- **`GLM_AX_PAIR_DICT=1` on `n = 2..8`**
  - Halved threadgroup concurrency on 80 GPU cores (`+2.7 to +4.3 ms`).
  - Narrowed to `n = 1` only (`GLM_AX_SINGLE_DICT=1`, `-5.28 ms`).
- **Replacing native MTP with DFlash2**
  - Native MTP reached **47.19 output tok/s** against **37.97 output tok/s** for DFlash2 on identical outputs.
  - DFlash2 needed 160 more verifier rounds.
  - [Paired timings and round counts](benchmarks/dflash2.md)
- **Splitting sparse attention / folding the final 2 prompt tokens into bulk prefill**
  - Both changed greedy replies vs. native serial and were rejected.
  - [Switch checks](benchmarks/CHANGES.md)

## Build and serve

**Requirements**

- macOS on an M5 Ultra (512 GB unified memory)
- Xcode Metal toolchain
- Git
- **Zig 0.17.0**
- Python 3
- Hugging Face CLI
- `~420 GB` disk for model assets + build cache

**Required before serving — raise the macOS GPU wired memory limit to 495 GB** (`sudo sysctl iogpu.wired_limit_mb=495000`).

- macOS defaults to a lower wired cap.
- That cap can block model admission or force paging once weights (~374 GiB), scratch, and pure-BF16 KV cache are allocated, especially at 256K–1M context.
- This setting resets on reboot, so re-run it after restarts.

**Also before benchmarking — force maximum fans, or watch GPU throttling.**

- On stock fans, expect macOS to throttle the GPU about two minutes into sustained load, and expect lower numbers than the tables above.
- We held both fans at `3,625 rpm` with a private tool that we do not ship. Writing fan settings needs administrator rights. Off-the-shelf fan apps are untested.
- To watch throttling without changing anything, build the read-only logger from [mac-gpu-thermal-cap](https://github.com/LazyLocalLLM/mac-gpu-thermal-cap) (`make`, no `sudo`) and run it during the load. Any non-zero capped `GPU_CLTM` state means that run was throttled.
- [Check your own Mac](https://github.com/LazyLocalLLM/mac-gpu-thermal-cap/blob/main/CHECK_YOUR_MAC.md) · [macOS GPU/memory health monitor](benchmarks/health_watch.py)

`./scripts/build.sh` does four things:

1. Fetches Drowzeys’ pinned GLM port (`7446f691692717e07dfaa238c275f1e5bdc62ad0`).
2. Applies the single standalone [engine/opt-v8b.patch](engine/opt-v8b.patch).
3. Verifies the exact Zig source tree (`5c226061d67bbb65d6267a1f080e8b984ca15c93`).
4. Builds `tensorfold-native`.

```sh
# 1. Raise macOS IOGPU wired limit to 495 GB (required; resets on reboot)
sudo sysctl iogpu.wired_limit_mb=495000

# 2. Build Current champion (opt-v8b) and prepare merged MLX 4-bit + MTP weights
./scripts/build.sh
export GLM_CACHE_DIR="${GLM_CACHE_DIR:-$HOME/.cache/glm53-m5-ultra}"
hf download mlx-community/GLM-5.3-4bit --revision 81ad9b73c6188f808737dbb52458f082d249dcbe --local-dir "$GLM_CACHE_DIR/base"
hf download inferencerlabs/GLM-5.3-MTP-MLX --revision f1187efee8cf60319a7d782c3488cfd96017c5ce --local-dir "$GLM_CACHE_DIR/head"
python3 "$GLM_CACHE_DIR/tools/merge_mtp_head.py" merge --base "$GLM_CACHE_DIR/base" --head "$GLM_CACHE_DIR/head" --out "$GLM_CACHE_DIR/merged"
python3 scripts/draft_vocab.py "$GLM_CACHE_DIR/base/tokenizer.json" "$GLM_CACHE_DIR/draft-ids.u32"

# 3. Verify and serve
python3 scripts/serve.py --model "$GLM_CACHE_DIR/merged" --check
export TENSORFOLD_API_KEY="$(openssl rand -hex 32)"
python3 scripts/serve.py --model "$GLM_CACHE_DIR/merged"
```

- The server listens on `http://127.0.0.1:18453/v1/chat/completions` (`model: "glm53-mlx-4bit"`).
- The default is `--context 32768`.
- Pass `--cache-gib 8` for interactive prefix caching.

**Full 1M (`1,048,576`) pure-BF16 latent KV serving**

- With `iogpu.wired_limit_mb=495000` active, pass `--context 1048576`.
- `scripts/serve.py` then automatically applies the 1M pure-BF16 overrides from [engine/opt-v8b-env.json](engine/opt-v8b-env.json).
- Under a lower `480000` MB wired limit, pass `--context 917504 --load-limit-gb 503` for up to ~916K in pure BF16 latent KV.

## Reproducibility

- **Standalone patch**: [engine/opt-v8b.patch](engine/opt-v8b.patch)
  - `sha256: f6a71fbff335ac084dbffb99449fd92f99970211e0c852041f30806b84e530f8`
  - Applied cleanly onto `7446f691692717e07dfaa238c275f1e5bdc62ad0`, it reproduces exact Zig source tree `5c226061d67bbb65d6267a1f080e8b984ca15c93`.
- **Launch configuration**: [engine/opt-v8b-env.json](engine/opt-v8b-env.json)
  - Measured `opt-v8b` binary SHA-256: `fd8b985e5e38ee18675bec5e3b33ed7ccb163a0f0002d5188f7bdb37c7011775`.
- **Benchmarked baseline builds**
  - `Drowzeys`: latest upstream commit `7f1c6444577d3a54203e45f30a2f1153c9e5d92a` (`tp2-tf-v0.1.0` / `v0.3.1` one-Mac `glm_ax tf54`), binary SHA-256 `8d725f85d44b5d0d2ed1ed10c45aa9abdb81337fe0a55c53d6714310e10e59ce` (note: newer than the `7446f691` patch base above).
  - `oMLX 0.8.5`: `jundot/omlx` commit `b4323bc9abe607af4a08ed2f173e60b677651fb2` (`0.8.5.dev1` custom-kernels wheel SHA-256 `4cdf349b...`).
- **Standalone tools**
  - [Hard-6 MMLU-Pro runner](benchmarks/run_hard6_mmlu.py)
  - [Pareto SVG/HTML renderer](benchmarks/plot_pareto.py)
  - [macOS GPU/memory health monitor](benchmarks/health_watch.py)
- **Evidence**
  - [3-way Hard-6 MMLU-Pro (`n = 1,024`)](benchmarks/evidence/hard6-mmlu-pro-1024.json)
  - [Current champion 968-task holdout](benchmarks/evidence/holdout968-v8b-summary.json)
  - [One-shot 3D visual check](benchmarks/pelican/pelican-max-stats.json)
  - [4K–1M speed & NIAH](benchmarks/evidence/opt-v8b-speed-4k-to-1m.json)
  - [Evidence checklist](benchmarks/EVIDENCE.md)

## Credits

- **Neon & Astra**: optimization, engineering, and benchmarking behind this project.
- **0xSero & Sybil Solutions**
  - Roofline benchmarking methodology ([0xSero’s Ornith B390 study](https://github.com/sybil-solutions/local-ai-registry/pull/453)).
  - Iterative inference optimization workflow ([Sybil inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc996aa23c67139c755fe541c9d4be0)).
- **Ash Hart & TensorFold contributors**: Zig/Metal inference engine, server, quantized projections, scheduling, and speculative-decoding infrastructure. [TensorFold](https://github.com/ashhart/TensorFold)
- **drowzeys**: full GLM-5.3 TensorFold port, GLM Metal kernels, MTP integration, and head-merge tooling. [Pinned GLM port](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit/tree/7446f691692717e07dfaa238c275f1e5bdc62ad0)
- **Z.ai, bibproj (`mlx-community`), & Inferencer Labs**
  - [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)
  - [`mlx-community/GLM-5.3-4bit`](https://huggingface.co/mlx-community/GLM-5.3-4bit/tree/81ad9b73c6188f808737dbb52458f082d249dcbe) by bibproj
  - The compatible [GLM-5.3 MTP head](https://huggingface.co/inferencerlabs/GLM-5.3-MTP-MLX)
- **Apple MLX, mlx-lm, & oMLX contributors**: reference MLX framework and the [oMLX](https://github.com/jundot/omlx) stock serving baseline.
- **Kernel & benchmarking inspiration**
  - **LazyLocalLLM** ([M5 Ultra benchmarks](https://github.com/LazyLocalLLM/m5-ultra-512-benchmarks#glm-53) · [mac-gpu-thermal-cap](https://github.com/LazyLocalLLM/mac-gpu-thermal-cap))
  - **TensorFish** ([Squid5090](https://github.com/tensorfish/squid5090))
  - **Strata**, **Magnitude**, and **mlx-serve**
- **Evaluation suites**: MMLU-Pro (`TIGER-Lab`), MBPP, HumanEval, BigCodeBench, GSM8K, CMMLU, Aider / Exercism, and LiveCodeBench.
- Full provenance, upstream modification notes, and third-party notices are in [CREDITS.md](CREDITS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

[Results & quality analysis](benchmarks/RESULTS.md) · [Historical switch checks](benchmarks/CHANGES.md) · [Full credits & provenance](CREDITS.md) · [License](LICENSE)

All local measurements come from one 512 GB M5 Ultra Mac Studio. Independent reproduction on another Mac is open.
