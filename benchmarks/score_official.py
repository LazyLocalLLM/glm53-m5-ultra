"""Score a complete MMLU-Pro run or export full v6 completions for official LiveCodeBench grading."""
import argparse
import contextlib
import io
import json
from pathlib import Path
from official_prompts import extract_answer
from run_official import ARMS, COUNT, HASH
import hashlib

def score_item(suite, item, visible):
    if suite == "mmlu":
        with contextlib.redirect_stdout(io.StringIO()):
            predicted = extract_answer(visible.replace("**", ""))
        return {"id": item["id"], "category": item["category"], "pass": predicted == item["label"],
                "parsed_answer": predicted}
    lines = visible.split("\n")
    fences = [index for index, line in enumerate(lines) if "```" in line]
    code = "\n".join(lines[fences[-2] + 1:fences[-1]]) if len(fences) >= 2 else ""
    return {"question_id": item["id"], "code_list": [code]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("suite", choices=COUNT)
    args=p.parse_args()
    inputs=(args.inputs / (args.suite + ".jsonl")).read_bytes()
    if hashlib.sha256(inputs).hexdigest()!=HASH[args.suite]:
        raise ValueError("Input manifest mismatch")
    rows=[]
    for i,line in enumerate(inputs.splitlines(),1):
        item=json.loads(line)
        reply=json.loads((args.out/args.arm/args.suite/f"{i:05}.json").read_text())
        if (item["id"], item["prompt_sha256"], args.arm, HASH[args.suite]) != (
                reply["id"], reply["prompt_sha256"], reply["arm"], reply["manifest_sha256"]):
            raise ValueError("Response belongs to a different evaluation")
        rows.append(score_item(args.suite, item, reply["visible"]))
    if len(rows)!=COUNT[args.suite]:
        raise ValueError("Incomplete official split")
    dest=args.out/args.arm/(args.suite+"-scores.json" if args.suite=="mmlu" else "lcb-official-input.json")
    dest.write_text(json.dumps(rows)+"\n")
    if args.suite=="mmlu": print(sum(r["pass"] for r in rows),"/",len(rows))
    else: print(dest)

if __name__=="__main__":
    main()
