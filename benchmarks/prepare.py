"""Freeze all official test prompts from pinned public snapshots into a private run directory."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pyarrow.parquet as pq
from official_prompts import PromptConstants, format_example, get_generic_question_template_answer, preprocess

REVISIONS = {"mmlu": "b189ec765aa7ed75c8acfea42df31fdae71f97be", "lcb": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"}

def prompt_hash(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def mmlu(data):
    def read(split):
        return preprocess(pq.read_table(data / "data" / f"{split}-00000-of-00001.parquet").to_pylist())
    validation = read("validation")
    for category, questions in read("test").items():
        intro = (f"The following are multiple choice questions (with answers) about {category}. Think step by "
                 'step and then output the answer in the format of "The answer is (X)" at the end.\n\n')
        intro += "".join(format_example(x["question"], x["options"], x["cot_content"]) for x in validation[category])
        for x in questions:
            text = intro + format_example(x["question"], x["options"])
            yield {"id": str(x["question_id"]), "category": category, "label": x["answer"],
                   "messages": [{"role": "user", "content": text}]}

def lcb(data):
    for filename in ["test.jsonl", *(f"test{i}.jsonl" for i in range(2, 7))]:
        with (data / filename).open("rb") as f:
            while True:
                at = f.tell()
                line = f.readline()
                if not line: break
                x = json.loads(line)
                question = SimpleNamespace(question_content=x["question_content"], starter_code=x["starter_code"])
                yield {"id": str(x["question_id"]), "test_file": filename, "offset": at,
                       "messages": [{"role": "system", "content": PromptConstants.SYSTEM_MESSAGE_GENERIC},
                                    {"role": "user", "content": get_generic_question_template_answer(question)}]}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for suite, loader, expected in [("mmlu", mmlu, 12032), ("lcb", lcb, 1055)]:
        rows = sorted(loader(args.data / suite), key=lambda r: r["id"])
        if len(rows) != expected or len({r["id"] for r in rows}) != expected:
            raise ValueError(f"Unexpected {suite} coverage: {len(rows)}")
        dest = args.out / (suite + ".jsonl")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w") as stream:
            for r in rows:
                r["prompt_sha256"] = prompt_hash(r["messages"])
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(dest)
        print(suite, len(rows), hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)

if __name__ == "__main__":
    main()
