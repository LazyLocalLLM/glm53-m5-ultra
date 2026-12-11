# Full paired evaluation

The measured candidate is the shipped 32K preset with the prompt cache off. The stock control runs the original, unmerged MLX model through oMLX 0.8.3 with MTP and the prompt cache off. See the package versions and tree digests in [the stock receipt](evidence/stock-runtime.json). Both arms use one local request at a time, one greedy completion, low reasoning effort and the same byte-identical structured messages. LCB uses a 2,000-token completion cap and MMLU-Pro uses the official OpenAI-style 4,000-token cap. The score counts only the visible answer. A cutoff or an empty answer stays in the denominator. Training contamination on public benchmarks is unknown.

## Freeze the inputs

Install `huggingface_hub`, `pyarrow` and `numpy` in a local Python environment. The scoring example uses macOS, the same environment for the isolated Python grader, and no external inference service. Run from the repository root. Private prompts, model answers and hidden tests belong outside version control.

```sh
export RUN="$PWD/runs/official"
mkdir -p "$RUN/data"
hf download TIGER-Lab/MMLU-Pro --repo-type dataset --revision b189ec765aa7ed75c8acfea42df31fdae71f97be --include 'data/*.parquet' --local-dir "$RUN/data/mmlu"
hf download livecodebench/code_generation_lite --repo-type dataset --revision 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 --include 'test*.jsonl' --local-dir "$RUN/data/lcb"
git clone https://github.com/LiveCodeBench/LiveCodeBench.git "$RUN/lcb"
git -C "$RUN/lcb" checkout --detach 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
python3 benchmarks/prepare.py "$RUN/data" "$RUN/inputs"
python3 benchmarks/grade_lcb.py "$RUN/lcb" --self-check
```

The input hashes below cover the frozen local manifest bytes. They also bind the public/private test record lookup for each LCB problem. MMLU-Pro prepares category-specific validation examples and the original prompt/answer extraction logic from its API evaluator revision `f418b116db00b065c2aea046518d8fcf74d39872`. LiveCodeBench uses its generic OpenAI chat prompt and all six data files declared by v6.

| Suite | Test items | Manifest SHA-256 |
|---|---:|---|
| MMLU-Pro | 12,032 | `2f76b4d245edb99d6063dbf01eedd5225753435ce9581b355bdfd8c842a915b9` |
| LiveCodeBench v6 | 1,055 | `5710e9496251ca8432188d3553e4c37e5afca392edf805902e6e7e5df54a75d1` |

## Generate and score

Launch the stock arm in the reference oMLX environment with `python3 scripts/serve_stock.py --model "$GLM_CACHE_DIR/base"` and `EVAL_API_KEY` set. Launch the finalist in a separate run with the README command and set `EVAL_API_KEY` to its `TENSORFOLD_API_KEY`. Start one engine at a time, and run the following with `ARM=stock` or `ARM=finalist`. Repeat for the other engine. Set `--url` and `--model` if your stock server uses a different local port or model name. The collector saves a receipt after every task. Rerunning the same arm resumes completed requests with matching identities.

```sh
for suite in lcb mmlu; do
  python3 benchmarks/run_official.py --inputs "$RUN/inputs" --out "$RUN/answers" --arm "$ARM" --suite "$suite"
  python3 benchmarks/score_official.py "$RUN/inputs" "$RUN/answers" "$ARM" "$suite"
done
python3 benchmarks/grade_lcb.py "$RUN/lcb" --data "$RUN/data/lcb" --manifest "$RUN/inputs/lcb.jsonl" --outputs "$RUN/answers/$ARM/lcb-official-input.json"
```

For non-greedy results, repeat both arms with `--sampled` on the collection command and use `"$RUN/answers-sampled"` throughout collection and scoring. This requests one completion per item with temperature 1.0 and top-p 0.95. No sampling seed is supplied. Each arm’s receipt directory records its sampling settings. Use a separate aggregate directory for the sampled results.

The LCB scorer uses the official generic fenced-code extraction and the pinned official `testing_util.run_test` on all public and hidden cases. Each submission gets a separate OS-sandboxed interpreter and the official six-second per-case timeout. The exported `question_id` and `code_list` records can also be consumed by the upstream custom evaluator in an isolated environment. [Upstream evaluator](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/runner/custom_evaluator.py) · [MMLU-Pro API evaluator](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/f418b116db00b065c2aea046518d8fcf74d39872/evaluate_from_api.py)

## Direct numerical comparison

`benchmarks/stock_kl.py` freezes eight original prompts and up to 64 stock-selected continuation tokens per prompt. The two engines run sequentially. For each width one through eight, compare the full 154,880-entry distributions at the same teacher-forced positions with natural logarithms and float64 normalization. The additional probe patch modifies only the test bridge output. The serving forward implementation is the finalist source. Arithmetic parity on these short prompts is a diagnostic and makes no claim about long-context task quality.

```sh
./scripts/build.sh --kl-probe
python3 benchmarks/stock_kl.py stock --model "$GLM_CACHE_DIR/base" --out "$RUN/kl"
python3 benchmarks/stock_kl.py native --model "$GLM_CACHE_DIR/merged" --out "$RUN/kl" --bridge "$GLM_CACHE_DIR/build/bin/tf-glm-ax-bridge" --draft-ids "$GLM_CACHE_DIR/draft-ids.u32"
```

After both complete grade sets exist, generate the paired counts and shareable per-task CSV with `python3 benchmarks/paired_official.py "$RUN/answers" "$RUN/inputs" "$RUN/aggregate" lcb`. Repeat with `mmlu`. The reducer verifies manifest hashes, task identities and both denominators.

## Maximum-quality three-engine run

Use the same frozen splits for `stock`, `drowzeys` and `champion`. Start each build with at least 135,168 context positions, a single stream and the prompt cache disabled. Configure the native servers with `--reasoning-effort max`. The freshly built stock launcher accepts `--context 135168 --wheel-sha256 "$WHEEL_SHA"` in the Python environment containing that wheel.

Collect each suite with `--max-quality --build-id "$BUILD_ID"` in a fresh answer directory. Use the installed wheel or executable SHA-256 as the build identifier. The collector requests maximum reasoning, checkpoint sampling (temperature 1.0, top-p 0.95) and one completion per item. This experiment allows up to 131,072 generated tokens per answer and records early stops and length cutoffs. Maximum effort follows the [model author's benchmark guidance](https://huggingface.co/zai-org/GLM-5.3#note).

Score each arm and run the LiveCodeBench grader as above, using the new answers directory. Add `--three-way` to the paired summary command for each suite. The per-question CSV ties each grade to its streamed request, including time to first output, time to first visible answer, decode rate and elapsed time. The summary reports timing coverage and correct answers per hour of request time. Input tokens per second through the first streamed output include server and delivery overhead. Native engine prefill is a separate measurement where the engine exposes it.
