"""Produce public paired results only from complete, graded official suites."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from run_official import CAP, COUNT, HASH, GREEDY, CHECKPOINT_SAMPLER, QUALITY_CAP, SEED_RULE, prompt_seed
from score_holdout import exact_mcnemar

def grades(root, arm, suite):
    folder = root / arm
    if suite == "mmlu":
        data = json.loads((folder/"mmlu-scores.json").read_text())
        pairs = [(str(r["id"]),r["pass"]) for r in data]
    else:
        graded = [json.loads(p.read_text()) for p in sorted((folder/"lcb-graded").glob("*.json"))]
        answers = json.loads((folder/"lcb-official-input.json").read_text())
        digests = {a["question_id"]: hashlib.sha256(a["code_list"][0].encode()).hexdigest() for a in answers}
        if any(digests.get(r["id"]) != r["code_sha256"] for r in graded):
            raise ValueError("Official grade belongs to a different response")
        pairs = [(str(r["id"]),r["passed"]) for r in graded]
    out = dict(pairs)
    if len(pairs)!=len(out) or len(out)!=COUNT[suite] or not all(type(x) is bool for x in out.values()):
        raise ValueError(f"Missing, duplicate or invalid {suite} grades for {arm}")
    return out

WORKLOAD_METRICS = ("ttft_s", "time_to_answer_s", "engine_prompt_tps", "input_tps_through_ttft",
                    "decode_tps", "server_ttft_s", "server_decode_tps")


def workload_totals(rows, arm):
    wall = sum(row[arm+"_wall_s"] for row in rows)
    passed = sum(row[arm+"_pass"] for row in rows)
    result = dict(passed=passed, tasks=len(rows), score=passed/len(rows), request_seconds=wall,
                  correct_per_request_hour=3600*passed/wall,
                  end_to_end_output_tps=sum(row[arm+"_completion_tokens"] for row in rows)/wall)
    for metric in WORKLOAD_METRICS:
        values = [row[arm+"_"+metric] for row in rows if row[arm+"_"+metric] is not None]
        result[metric] = {"median":median(values) if values else None, "measured":len(values)}
    return result


def cache_difference(pairs, full_count):
    """Score the same questions on one binary with each cache setting."""
    counts = {(True, True):0, (True, False):0, (False, True):0, (False, False):0}
    for bf16, q8 in pairs:
        if type(bf16) is not bool or type(q8) is not bool:
            raise ValueError("Invalid paired grade")
        counts[bf16, q8] += 1
    n = sum(counts.values())
    both, losses = counts[True, True], counts[True, False]
    gains = counts[False, True]
    return dict(n=n, expected=full_count, both_correct=both, both_wrong=counts[False, False],
                bf16_only=losses, q8_only=gains,
                bf16_pct=(100*(both+losses)/n if n else None),
                q8_pct=(100*(both+gains)/n if n else None),
                q8_minus_bf16_pp=(100*(gains-losses)/n if n else None),
                exact_mcnemar_p=(exact_mcnemar(gains,losses) if n and n==full_count else None))


def summarize(root, inputs, dest, suite, three_way=False, *, matched_arms=None):
    raw = (inputs/(suite+".jsonl")).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASH[suite]: raise ValueError("Frozen inputs differ")
    items = [json.loads(line) for line in raw.splitlines()]
    arms = matched_arms or (("stock","drowzeys","champion") if three_way else ("stock","finalist"))
    measured = three_way or matched_arms is not None
    profiles = {}
    if measured:
        for arm in arms:
            profile = json.loads((root/arm/suite/"quality-profile.json").read_text())
            if (profile["reasoning_effort"],profile["sampling"],profile["cap"],profile["stream"],profile["manifest_sha256"]) != (
                    "max",CHECKPOINT_SAMPLER,QUALITY_CAP,True,HASH[suite]) or not profile["build_id"]:
                raise ValueError(f"Unexpected quality protocol for {arm}")
            profiles[arm] = profile
    scored = {a:grades(root,a,suite) for a in arms}
    rows = []
    sampling = None
    generation_settings = None
    for index,item in enumerate(items,1):
        row = {"id":item["id"],"prompt_sha256":item["prompt_sha256"]}
        for arm in arms:
            reply=json.loads((root/arm/suite/f"{index:05}.json").read_text())
            if (reply['arm'],reply['suite'],reply['id'],reply['prompt_sha256'])!=(arm,suite,item['id'],item['prompt_sha256']):
                raise ValueError("Frozen prompt/answer pairing changed")
            params = reply.get("sampling", GREEDY)
            if params not in (GREEDY, CHECKPOINT_SAMPLER) or (sampling is not None and params != sampling):
                raise ValueError("Sampling settings differ within the paired suite")
            sampling = params
            settings = (reply.get("reasoning_effort", "low"), reply.get("cap", CAP[suite]))
            if generation_settings is not None and settings != generation_settings:
                raise ValueError("Reasoning effort or output allowance differs within the paired suite")
            generation_settings = settings
            row[arm+"_pass"]=scored[arm][item["id"]]
            row[arm+"_finish"]=reply["finish"]
            row[arm+"_wall_s"]=reply["wall_s"]
            row[arm+"_completion_tokens"]=reply["usage"]["completion_tokens"]
            if measured:
                profile=profiles[arm]
                if any(reply.get(k)!=profile[k] for k in ("build_id","model","manifest_sha256","reasoning_effort","cap","sampling")):
                    raise ValueError(f"Wrong build or quality settings for {arm}, item {index}")
                if reply["wall_s"] <= 0:
                    raise ValueError(f"Invalid request duration for {arm}, item {index}")
                if matched_arms is not None and (profile.get("seed_rule") != SEED_RULE or
                        reply.get("seed") != prompt_seed(item["prompt_sha256"])):
                    raise ValueError(f"Different sampling seed for {arm}, item {index}")
                row[arm+"_prompt_tokens"]=reply["usage"]["prompt_tokens"]
                for metric in WORKLOAD_METRICS:
                    row[arm+"_"+metric]=reply[metric]
        rows.append(row)
    dest.mkdir(exist_ok=True,parents=True)
    prefix = suite+"-matched" if matched_arms is not None else (suite+"-three-way" if three_way else suite)
    with (dest/(prefix+"-paired.csv")).open("w") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    totals = {"n":len(rows),"manifest_sha256":HASH[suite], "sampling":sampling}
    if measured:
        totals["arms"]={arm:workload_totals(rows,arm) for arm in arms}
        totals["profiles"]=profiles
        if {"cache_bf16","cache_q8"}.issubset(arms):
            if profiles["cache_bf16"]["build_id"] != profiles["cache_q8"]["build_id"]:
                raise ValueError("The BF16 and INT8 answers came from different builds")
            totals["cache_comparison"] = cache_difference(
                ((row["cache_bf16_pass"],row["cache_q8_pass"]) for row in rows), COUNT[suite])
    else:
        totals.update(stock_passed=sum(scored["stock"].values()), finalist_passed=sum(scored["finalist"].values()),
                      candidate_only=sum(r["finalist_pass"] and not r["stock_pass"] for r in rows),
                      stock_only=sum(r["stock_pass"] and not r["finalist_pass"] for r in rows))
        totals["two_sided_exact_mcnemar_p"] = exact_mcnemar(totals["candidate_only"], totals["stock_only"])
        totals["significant_at_0.05"] = totals["two_sided_exact_mcnemar_p"] < 0.05
    totals["length_cutoffs"] = {arm:sum(r[arm+"_finish"] == "length" for r in rows) for arm in arms}
    if suite == "mmlu":
        for arm in arms:
            scores = json.loads((root/arm/"mmlu-scores.json").read_text())
            if all("parsed_answer" in r for r in scores):
                totals.setdefault("unparsed_answers", {})[arm] = sum(r["parsed_answer"] is None for r in scores)
    else:
        totals["empty_code_submissions"] = {
            arm:sum(not r["code_list"][0].strip() for r in json.loads((root/arm/"lcb-official-input.json").read_text()))
            for arm in arms}
    (dest/(prefix+"-summary.json")).write_text(json.dumps(totals,indent=2)+"\n")
    print(json.dumps(totals))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("answers",type=Path)
    p.add_argument("inputs",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("suite",choices=COUNT)
    p.add_argument("--three-way", action="store_true", help="Score full maximum-quality runs for stock, Drowzeys and champion with their streamed timings.")
    args=p.parse_args()
    summarize(args.answers,args.inputs,args.destination,args.suite,args.three_way)
