"""Collect one full evaluation arm against a local OpenAI-compatible server."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

HASH = {"mmlu": "2f76b4d245edb99d6063dbf01eedd5225753435ce9581b355bdfd8c842a915b9",
        "lcb": "5710e9496251ca8432188d3553e4c37e5afca392edf805902e6e7e5df54a75d1"}
COUNT = {"mmlu": 12032, "lcb": 1055}
CAP = {"mmlu": 4000, "lcb": 2000}
GREEDY = {"temperature": 0, "top_p": 1}
CHECKPOINT_SAMPLER = {"temperature": 1.0, "top_p": 0.95}
COMPARISON_ARMS = ("stock", "drowzeys", "champion", "cache_bf16", "cache_q8")
ARMS = (*COMPARISON_ARMS, "finalist")
QUALITY_CAP = 131072
SEED_RULE = "low 31 bits of the first four SHA-256 bytes, read big-endian"


def prompt_seed(digest):
    return int(digest[:8], 16) & 0x7fffffff


def timed_answer(request):
    epoch = time.time()
    start = time.monotonic()
    first = last = first_visible = None
    visible = []
    usage, native = {}, {}
    finish = response_id = None
    runtime_at = None
    done = False
    with urllib.request.urlopen(request, timeout=1200) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            item = json.loads(payload)
            if item.get("error"):
                raise RuntimeError(str(item["error"]))
            response_id = item.get("id") or response_id
            usage = item.get("usage") or usage
            if item.get("tensorfold"):
                native.update(item["tensorfold"])
                runtime_at = time.monotonic()
            for choice in item.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content or delta.get("reasoning_content") or delta.get("reasoning"):
                    last = time.monotonic()
                    if first is None:
                        first = last
                if content:
                    if first_visible is None:
                        first_visible = last
                    visible.append(content)
    end = time.monotonic()
    generated = usage.get("completion_tokens", 0)
    if not done or finish not in ("stop", "length") or generated < 1 or usage.get("prompt_tokens", 0) < 1:
        raise ValueError("Incomplete streamed official response")
    wall = end - start
    ttft = first - start if first is not None else None
    decode = (generated - 1) / (last - first) if first is not None and last > first and generated > 1 else None
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    engine_s = native.get("prefill_seconds")
    engine_rate = None
    if engine_s and engine_s > 0 and cached is not None and 0 <= cached <= usage["prompt_tokens"]:
        engine_rate = (usage["prompt_tokens"] - cached) / engine_s
    return dict(visible="".join(visible), finish=finish, usage=usage, response_id=response_id,
                t_request=epoch, t_first_token=epoch+ttft if ttft is not None else None, t_end=epoch+wall,
                wall_s=wall, ttft_s=ttft, time_to_answer_s=first_visible-start if first_visible is not None else None,
                input_tps_through_ttft=usage["prompt_tokens"]/ttft if ttft and ttft>0 else None,
                engine_prefill_s=engine_s, engine_prompt_tps=engine_rate, decode_tps=decode,
                server_ttft_s=native.get("time_to_first_token", usage.get("time_to_first_token")),
                server_decode_tps=native.get("tokens_per_second", usage.get("generation_tokens_per_second")),
                server_decode_s=native.get("seconds", usage.get("generation_duration")),
                t_runtime=epoch+runtime_at-start if runtime_at is not None else None,
                reported_effort=native.get("reasoning_effort"), reported_sampling=native.get("sampling"),
                reported_seed=native.get("seed"),
                end_to_end_tps=generated/wall if wall>0 else None)

def collect(args, *, measure=None, first_item=1, last_item=None, time_limit=None, indices=None):
    high_quality = getattr(args, "max_quality", False)
    sampling = CHECKPOINT_SAMPLER if args.sampled or high_quality else GREEDY
    effort = "max" if high_quality else "low"
    paired_seeds = getattr(args, "paired_seeds", False)
    cap = QUALITY_CAP if high_quality else CAP[args.suite]
    inputs = args.inputs / (args.suite + ".jsonl")
    contents = inputs.read_bytes()
    if hashlib.sha256(contents).hexdigest() != HASH[args.suite]:
        raise ValueError("Frozen input manifest mismatch")
    if indices is not None:
        indices = list(indices)
        last_index = COUNT[args.suite] if last_item is None else min(last_item, COUNT[args.suite])
        if len(indices) != len(set(indices)) or any(
                type(i) is not int or not max(1, first_item) <= i <= last_index for i in indices):
            raise ValueError("Selected question indices must be unique and inside the requested range")
        lines = contents.splitlines()
        if len(lines) != COUNT[args.suite]:
            raise ValueError("Unexpected question count")
        selected = ((i, lines[i - 1]) for i in indices)
    else:
        selected = enumerate(contents.splitlines(), 1)
    out = args.out / args.arm / args.suite
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        quality_path = out / "quality-profile.json"
        if high_quality:
            profile = dict(reasoning_effort=effort, cap=cap, sampling=sampling, stream=True,
                           build_id=args.build_id, model=args.model, manifest_sha256=HASH[args.suite])
            if paired_seeds:
                profile["seed_rule"] = SEED_RULE
            if quality_path.exists():
                if json.loads(quality_path.read_text()) != profile:
                    raise ValueError("A different build or quality profile owns this output directory")
            elif any(out.glob("[0-9]*.json")):
                raise ValueError("Use a fresh directory for a maximum-quality run")
            else:
                temporary = quality_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(profile)+"\n")
                temporary.replace(quality_path)
        elif quality_path.exists():
            raise ValueError("This output directory contains a maximum-quality run")
        protocol = out / "sampling.json"
        if protocol.exists():
            if json.loads(protocol.read_text()) != sampling:
                raise ValueError("Choose a separate output directory for each sampling mode")
        else:
            if sampling != GREEDY and any(out.glob("[0-9]*.json")):
                raise ValueError("Historical runs used greedy decoding. Choose a new output directory.")
            temporary = protocol.with_suffix(".tmp")
            temporary.write_text(json.dumps(sampling) + "\n")
            temporary.replace(protocol)
        for i, line in selected:
            if i < first_item:
                continue
            if (last_item is not None and i > last_item) or (time_limit is not None and time.monotonic() >= time_limit):
                break
            item = json.loads(line)
            dest = out / f"{i:05}.json"
            identity = dict(id=item["id"], prompt_sha256=item["prompt_sha256"], arm=args.arm, suite=args.suite,
                            model=args.model, cap=cap, manifest_sha256=HASH[args.suite])
            if high_quality:
                identity.update(reasoning_effort=effort, build_id=args.build_id)
            if paired_seeds:
                identity["seed"] = prompt_seed(item["prompt_sha256"])
            if dest.exists():
                prior = json.loads(dest.read_text())
                if (any(prior.get(k) != v for k, v in identity.items())
                        or prior.get("sampling", GREEDY) != sampling):
                    raise ValueError(f"Receipt mismatch at {i}")
                continue
            body = dict(model=args.model, messages=item["messages"], **sampling, stream=high_quality,
                        reasoning_effort=effort, chat_template_kwargs={"reasoning_effort":effort},
                        max_tokens=cap)
            if high_quality:
                body["stream_options"] = {"include_usage": True}
            if paired_seeds:
                body["seed"] = identity["seed"]
            req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                        {"Authorization": "Bearer " + os.environ["EVAL_API_KEY"],
                                         "Content-Type": "application/json"})
            if high_quality:
                timing = timed_answer(req) if measure is None else measure(req, dict(identity, sampling=sampling, index=i))
                row = dict(identity, sampling=sampling, **timing)
                if row["reported_effort"] not in (None, effort) or row["reported_sampling"] == "greedy":
                    raise ValueError(f"Server applied different quality settings at {i}")
                if paired_seeds and row.get("reported_seed") not in (None, identity["seed"]):
                    raise ValueError(f"Server reported a different sampling seed at {i}")
            else:
                start = time.monotonic()
                with urllib.request.urlopen(req, timeout=1200) as response:
                    result = json.load(response)
                choice = result["choices"][0]
                if choice["finish_reason"] not in ("stop", "length") or result["usage"]["completion_tokens"] < 1:
                    raise ValueError(f"Incomplete response at {i}")
                text = choice["message"].get("content") or ""
                row = dict(identity, sampling=sampling, visible=text, finish=choice["finish_reason"], usage=result["usage"],
                           wall_s=time.monotonic()-start, response_id=result.get("id"))
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n")
            tmp.replace(dest)
            if i == 1 or i % 25 == 0:
                print(f"{args.arm} {args.suite} {i}/{COUNT[args.suite]}", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--suite", choices=COUNT, required=True)
    p.add_argument("--url", default="http://127.0.0.1:18453/v1")
    p.add_argument("--model", default="glm53-mlx-4bit")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sampled", action="store_true",
                   help="Use the checkpoint sampler (temperature 1, top-p 0.95) in a separate output directory.")
    mode.add_argument("--max-quality", action="store_true",
                      help="Use maximum reasoning, checkpoint sampling, a 131072-token output allowance and streamed timings.")
    p.add_argument("--build-id", help="Immutable build identifier for a maximum-quality evaluation.")
    p.add_argument("--paired-seeds", action="store_true", help="Use one reproducible sampling seed per prompt for matched cache comparisons.")
    args = p.parse_args()
    if args.max_quality and not args.build_id:
        p.error("--max-quality needs --build-id to resume the same build")
    collect(args)
