# Evidence Checklist

This checklist tracks published evidence and remaining open items for [README.md](../README.md) and [RESULTS.md](RESULTS.md).

## Published Evidence (`opt-v8b` + Reference Baselines)

| Claim / Benchmark | Published Public Artifact | Status |
|---|---|---|
| Standalone `opt-v8b` source & launch config | [opt-v8b.patch](../engine/opt-v8b.patch) (`sha256: f6a71fbff335ac08...`, verified Zig tree `5c226061d67bbb65d6267a1f080e8b984ca15c93`), [opt-v8b-env.json](../engine/opt-v8b-env.json), [build.sh](../scripts/build.sh), [serve.py](../scripts/serve.py) | Published & verified |
| **3-Way Hard-6 MMLU-Pro (`n = 1,024`, max effort)** | [hard6-mmlu-pro-1024.json](evidence/hard6-mmlu-pro-1024.json), [Official Z.ai API receipts](evidence/hard6-mmlu-pro-1024-api.jsonl), and standalone [run_hard6_mmlu.py](run_hard6_mmlu.py): Official API `903/1,024 (88.18%)`, Stock `oMLX 0.8.5` `903/1,024 (88.18%, p = 1.000)`, `opt-v8b` `893/1,024 (87.21%, p = 0.174 vs API / p = 0.193 vs stock, 46.04 vs 25.17 tok/s)` | Published (`1,024` Hard-6 pairs) |
| **7-Checkpoint `quality64` Pareto CI suite** | [opt-v8b-quality64-pareto.json](evidence/opt-v8b-quality64-pareto.json), [plot_pareto.py](plot_pareto.py), [interactive charts](evidence/opt-v8b-pareto-charts.html), [Quality vs Decode SVG](evidence/opt-v8b-quality-vs-decode.svg), [Quality vs Prefill SVG](evidence/opt-v8b-quality-vs-prefill.svg) (`896` total graded runs, greedy + sampled, 100% unthrottled) | Published |
| **4K → 1M apples-to-apples pure-BF16 speed & NIAH** | [opt-v8b-speed-4k-to-1m.json](evidence/opt-v8b-speed-4k-to-1m.json): matched `oMLX 0.8.5` / `Drowzeys` / `Current champion` (`opt-v8b`, exact single binary `fd8b985e`) on `n = 3` distinct frozen `code` prompts (`512` out) across **every** context length (`4K`, `32K`, `262K`, `512K`, and `1M`: `Current champion` `673.2/41.9` greedy & `673.9/43.9` non-greedy at 512K; `522.6/38.1` greedy & `527.3/38.8` non-greedy at 1M; verified OOM receipts for both `Drowzeys` and `oMLX 0.8.5`), plus 4/4 multi-NIAH at 512K & 1M | Published & verified |
| **968-question mixed holdout (`Current champion`)** | [holdout968-v8b-summary.json](evidence/holdout968-v8b-summary.json) & [paired-tasks-v8b.csv](evidence/paired-tasks-v8b.csv): `790/968 (81.61%)` vs Stock `oMLX 0.8.3` `789/968 (81.51%, p = 1.000)`, `60.70` vs `25.99 tok/s` (`2.34×`), `1,509` vs `810` correct/hr (`31.40` vs `58.44 min`), `clean = True` | Published & verified |
| **One-shot 3D visual check (`reasoning_effort = "max"`, 262K)** | [pelican-max-stats.json](pelican/pelican-max-stats.json), [oMLX 0.8.5 MP4](pelican/omlx-0.8.5-pelican-max.mp4) & [HTML](pelican/omlx-0.8.5-pelican-max.html) (`894.5` prefill / `22.50` decode, `124,758` out, `92.6 min`, `0` errors), [Current champion MP4](pelican/current-champion-pelican-max.mp4) & [HTML](pelican/current-champion-pelican-max.html) (`898.4` prefill / `39.34` decode, `119,001` out, `50.6 min`, `0` errors); both `clean = True` | Published & verified |
| Historical 968-task greedy holdout & KL parity | [paired-tasks.csv](evidence/paired-tasks.csv), [holdout-manifest.json](evidence/holdout-manifest.json), [stock-to-finalist-kl.json](evidence/stock-to-finalist-kl.json), [verifier-kl.md](verifier-kl.md), [dflash2.md](dflash2.md) | Published |
| Hardware bandwidth ceiling & 1M Q8 historical ref | [bandwidth-ceiling.json](evidence/bandwidth-ceiling.json), [finalist-4k-decode-ceiling.json](evidence/finalist-4k-decode-ceiling.json), [packed-q8-1m.json](evidence/packed-q8-1m.json) | Published |

## Open / Pending Benchmarks

| Benchmark | What is still pending |
|---|---|
| **Full 12,032-item MMLU-Pro split** | Only the first 1,024 stratified Hard-6 STEM/Law questions are complete (`hard6-mmlu-pro-1024.json`). The full 12,032-item split remains pending. |
| **Full 1,055-problem LiveCodeBench v6** | Frozen manifest & hidden-test grader are documented in [OFFICIAL.md](OFFICIAL.md); paired greedy & sampled runs remain pending. |
| **Independent reproduction on a second Mac** | All local measurements come from one 512 GB M5 Ultra Mac Studio. Independent reproduction on another machine is open. |
