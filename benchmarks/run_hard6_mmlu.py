"""Standalone Hard-6 MMLU-Pro (n = 1,024) reproduction and paired comparison harness.

Reproduces the exact 1,024 stratified Hard-6 MMLU-Pro questions (math, physics, chemistry,
engineering, computer science, law) from the pinned TIGER-Lab/MMLU-Pro snapshot prepared by
benchmarks/prepare.py, runs them against any OpenAI-compatible server (local opt-v8b,
oMLX, or hosted API), grades with the official MMLU-Pro parser, and computes exact 95%
Wilson CIs and paired two-sided exact McNemar tests against the bundled Official Z.ai
glm-5.3 API reference (benchmarks/evidence/hard6-mmlu-pro-1024-api.jsonl).
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_official import CHECKPOINT_SAMPLER, COUNT, HASH, QUALITY_CAP, prompt_seed, timed_answer
from score_holdout import exact_mcnemar
from score_official import score_item

SEED = "GLM-5.3 full paired MMLU-Pro 2026-12-04 v1"
HARD_SUBJECTS = frozenset({"math", "physics", "chemistry", "engineering", "computer science", "law"})
DEFAULT_REF = HERE / "evidence/hard6-mmlu-pro-1024-api.jsonl"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half)))


def order_hard6_questions(questions):
    """Exact stratified interleaving across the 6 Hard-6 STEM/Law subjects."""
    by_subject = defaultdict(list)
    for index, row in enumerate(questions, 1):
        if row["category"] not in HARD_SUBJECTS:
            continue
        key = hashlib.sha256(f"{SEED}|{row['category']}|{row['id']}".encode()).hexdigest()
        by_subject[row["category"]].append((key, index, row))
    scheduled = []
    for subject in sorted(by_subject):
        rows = by_subject[subject]
        for rank, (key, index, row) in enumerate(sorted(rows)):
            position = (rank + 0.5) / len(rows)
            scheduled.append((position, key, index, row))
    return [(index, row) for _, _, index, row in sorted(scheduled)]


def load_frozen_mmlu(inputs_dir: Path):
    path = inputs_dir / "mmlu.jsonl"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HASH["mmlu"]:
        raise ValueError(f"Frozen mmlu.jsonl SHA-256 mismatch: {digest} != {HASH['mmlu']}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != COUNT["mmlu"]:
        raise ValueError(f"Unexpected MMLU-Pro count: {len(rows)} != {COUNT['mmlu']}")
    return rows


def load_reference_jsonl(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def summarize(selected, out_dir: Path, ref_rows=None):
    graded = []
    decs, walls, prompt_toks, out_toks = [], [], 0, 0
    cutoffs = unparsed = 0
    for idx, item in selected:
        rec_path = out_dir / "answers" / f"{idx:05d}.json"
        if not rec_path.is_file():
            continue
        rec = json.loads(rec_path.read_text())
        if rec["id"] != item["id"] or rec["prompt_sha256"] != item["prompt_sha256"]:
            raise ValueError(f"Receipt identity mismatch at {rec_path}")
        g = score_item("mmlu", item, rec["visible"])
        g["finish_reason"] = rec.get("finish")
        g["decode_tps"] = rec.get("decode_tps")
        g["wall_s"] = rec.get("wall_s")
        g["prompt_sha256"] = item["prompt_sha256"]
        g["label"] = item["label"]
        graded.append(g)
        if rec.get("decode_tps") is not None:
            decs.append(float(rec["decode_tps"]))
        if rec.get("wall_s") is not None:
            walls.append(float(rec["wall_s"]))
        usage = rec.get("usage") or {}
        prompt_toks += int(usage.get("prompt_tokens", 0))
        out_toks += int(usage.get("completion_tokens", 0))
        if rec.get("finish") == "length":
            cutoffs += 1
        if g["parsed_answer"] is None:
            unparsed += 1

    n = len(graded)
    correct = sum(1 for g in graded if g["pass"])
    lo, hi = wilson_ci(correct, n)
    req_hours = sum(walls) / 3600.0 if walls else 0.0
    by_subj = defaultdict(lambda: {"n": 0, "correct": 0})
    for g in graded:
        by_subj[g["category"]]["n"] += 1
        by_subj[g["category"]]["correct"] += int(g["pass"])

    summary = {
        "n": n,
        "correct": correct,
        "accuracy_pct": 100.0 * correct / n if n else 0.0,
        "wilson_95_ci": [lo, hi],
        "input_tokens": prompt_toks,
        "output_tokens": out_toks,
        "length_cutoffs": cutoffs,
        "unparsed": unparsed,
        "median_decode_tps": median(decs) if decs else None,
        "request_hours": req_hours,
        "correct_per_request_hour": (correct / req_hours) if req_hours > 0 else None,
        "by_subject": dict(sorted(by_subj.items())),
    }

    if ref_rows:
        ref_by_id = {r["id"]: r for r in ref_rows}
        matched = 0
        wins = losses = both_pass = both_fail = ans_match = 0
        for g in graded:
            rr = ref_by_id.get(g["id"])
            if not rr:
                continue
            if rr["prompt_sha256"] != g["prompt_sha256"] or rr["label"] != g["label"]:
                raise ValueError(f"Reference prompt/label mismatch on id={g['id']}")
            matched += 1
            a, b = bool(g["pass"]), bool(rr["pass"])
            if a and b:
                both_pass += 1
            elif a and not b:
                wins += 1
            elif b and not a:
                losses += 1
            else:
                both_fail += 1
            if g["parsed_answer"] == rr.get("parsed_answer"):
                ans_match += 1
        if matched:
            delta_pp = 100.0 * (wins - losses) / matched
            summary["paired_vs_reference"] = {
                "matched": matched,
                "wins": wins,
                "losses": losses,
                "both_pass": both_pass,
                "both_fail": both_fail,
                "delta_pp": delta_pp,
                "exact_mcnemar_p": exact_mcnemar(wins, losses),
                "pass_agree_pct": 100.0 * (both_pass + both_fail) / matched,
                "ans_agree_pct": 100.0 * ans_match / matched,
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "graded.jsonl").open("w") as f:
        for g in graded:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True,
                   help="Directory containing frozen mmlu.jsonl produced by benchmarks/prepare.py")
    p.add_argument("--out", type=Path, help="Output directory for resumable receipts and summary.json")
    p.add_argument("--base-url", default="http://127.0.0.1:18453/v1",
                   help="OpenAI-compatible API base URL (default: http://127.0.0.1:18453/v1)")
    p.add_argument("--model", default="glm53-mlx-4bit", help="Model name for chat completions")
    p.add_argument("--api-key-env", default="TENSORFOLD_API_KEY",
                   help="Environment variable holding the Bearer API key (default: TENSORFOLD_API_KEY)")
    p.add_argument("--max-pairs", type=int, default=1024,
                   help="Number of stratified Hard-6 questions to run (default: 1024)")
    p.add_argument("--reference", type=Path, default=DEFAULT_REF,
                   help="Reference graded JSONL for paired McNemar comparison (default: Official Z.ai API 1,024)")
    p.add_argument("--verify-only", action="store_true",
                   help="Verify frozen mmlu.jsonl ordering and SHA-256 checksums against --reference and exit")
    p.add_argument("--summary-only", action="store_true",
                   help="Grade existing receipts in --out without sending new requests")
    args = p.parse_args()

    questions = load_frozen_mmlu(args.inputs)
    ordered = order_hard6_questions(questions)
    selected = ordered[: args.max_pairs]
    ref_rows = load_reference_jsonl(args.reference) if args.reference and args.reference.is_file() else None

    if args.verify_only:
        if not ref_rows:
            p.error(f"Reference file not found: {args.reference}")
        if len(selected) != len(ref_rows):
            raise ValueError(f"Count mismatch: selected={len(selected)} vs reference={len(ref_rows)}")
        for (idx, item), rr in zip(selected, ref_rows):
            if (item["id"], item["category"], item["label"], item["prompt_sha256"]) != (
                rr["id"], rr["category"], rr["label"], rr["prompt_sha256"]
            ):
                raise ValueError(f"Order/checksum mismatch at question {item['id']} vs {rr['id']}")
        print(f"Verified exact 100% match across all {len(selected)} Hard-6 MMLU-Pro prompts and SHA-256 digests.")
        return

    if not args.out:
        p.error("--out is required unless --verify-only is set")
    ans_dir = args.out / "answers"
    ans_dir.mkdir(parents=True, exist_ok=True)

    if not args.summary_only:
        api_key = os.environ.get(args.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        endpoint = args.base_url.rstrip("/") + "/chat/completions"

        for pos, (idx, item) in enumerate(selected, 1):
            dest = ans_dir / f"{idx:05d}.json"
            if dest.is_file():
                continue
            body = {
                "model": args.model,
                "messages": item["messages"],
                "max_tokens": QUALITY_CAP,
                "stream": True,
                "stream_options": {"include_usage": True},
                "reasoning_effort": "max",
                "seed": prompt_seed(item["prompt_sha256"]),
                **CHECKPOINT_SAMPLER,
            }
            req = urllib.request.Request(endpoint, data=json.dumps(body).encode(), headers=headers)
            rec = timed_answer(req)
            rec.update(
                index=idx,
                id=item["id"],
                category=item["category"],
                prompt_sha256=item["prompt_sha256"],
                manifest_sha256=HASH["mmlu"],
                model=args.model,
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp.replace(dest)
            g = score_item("mmlu", item, rec["visible"])
            dec_s = f"{rec['decode_tps']:.2f} tok/s" if rec.get("decode_tps") else "n/a"
            print(f"[{pos}/{len(selected)}] id={item['id']} ({item['category']}) pass={g['pass']} ({g['parsed_answer']}/{item['label']}) dec={dec_s}", flush=True)

    summary = summarize(selected, args.out, ref_rows=ref_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
