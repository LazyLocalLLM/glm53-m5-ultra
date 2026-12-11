"""Grade visible holdout answers using the historical macOS sandbox and per-task seed."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PROFILE = """(version 1)(allow default)(deny file-write*)(deny network*)(deny process-fork)
(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp") (subpath "/private/var/folders"))
(deny process-exec)(allow process-exec (subpath "/Applications/Xcode.app/Contents/Developer/Library/Frameworks/Python3.framework"))"""
WORKER = """import json,resource,sys
resource.setrlimit(resource.RLIMIT_CPU,(2,2))
resource.setrlimit(resource.RLIMIT_FSIZE,(32768,32768))
code, tests, seed = json.load(sys.stdin)
if seed is not None:
    import random
    random.seed(seed)
space = {"__name__":"candidate"}
exec(compile(code,"<answer>","exec"),space)
if seed is not None:
    random.seed(seed)
exec(compile(tests,"<tests>","exec"),space)
sys.stderr.write("TESTS_COMPLETE")
"""


def run_tests(code, tests, *, seed=None):
    with tempfile.TemporaryFile() as err:
        try:
            child = subprocess.run(["/usr/bin/sandbox-exec", "-p", PROFILE, sys.executable, "-I", "-S", "-c", WORKER],
                                   input=json.dumps([code, tests, seed]).encode(), stdout=subprocess.DEVNULL, stderr=err,
                                   timeout=5, cwd="/private/tmp", env={"LC_ALL": "C"})
        except subprocess.TimeoutExpired:
            return False
        err.seek(0)
        msg = err.read(16384)
        if b"sandbox_apply" in msg or b"Fatal Python error" in msg:
            raise RuntimeError(msg[:400].decode(errors="replace"))
        return child.returncode == 0 and msg.endswith(b"TESTS_COMPLETE")


def grade(kind, text, tests, *, seed=None):
    text = text.strip()
    if kind == "multilingual":
        return text.strip("*(). 。").upper() == tests
    if kind == "structured":
        try:
            from decimal import Decimal
            obj=json.loads(text,parse_int=Decimal,parse_float=Decimal)
            return isinstance(obj,dict) and set(obj)=={"answer"} and isinstance(obj["answer"],Decimal) and obj["answer"]==Decimal(tests)
        except (ValueError,ArithmeticError):
            return False
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```",text,re.IGNORECASE|re.DOTALL)
    return run_tests(blocks[-1] if blocks else text, tests, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path, help="JSONL created by rebuild_holdout.py")
    parser.add_argument("answers", type=Path, help="JSONL with id, prompt_sha256 and visible content")
    parser.add_argument("output", type=Path, help="Destination for per-task grades")
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines()]
    answers = [json.loads(line) for line in args.answers.read_text().splitlines()]
    manifest = json.loads((Path(__file__).parent/"evidence/holdout-manifest.json").read_text())
    by_id = {row["id"]: row for row in answers}
    if len(tasks) != len(manifest) or len(answers) != len(by_id) or set(by_id) != {r["id"] for r in manifest}:
        raise ValueError("Expected one answer for every frozen holdout task")
    if not grade("function", "def double(x): return 2*x", "assert double(3)==6", seed=1):
        raise RuntimeError("The positive grading control failed")
    if grade("function", "def double(x): return x", "assert double(3)==6", seed=1):
        raise RuntimeError("The negative grading control passed")
    grades = []
    for item, pin in zip(tasks, manifest):
        if any(item[k] != v for k,v in pin.items()):
            raise ValueError("Holdout manifest mismatch")
        answer = by_id[item["id"]]
        for field in ("prompt", "test"):
            if hashlib.sha256(item[field].encode()).hexdigest() != item[field+"_sha256"]:
                raise ValueError(f"Frozen {field} differs for {item['id']}")
        if answer["prompt_sha256"] != item["prompt_sha256"]:
            raise ValueError("Answer prompt hash differs")
        passed = grade(item["kind"], answer["content"], item["test"], seed=int(pin["prompt_sha256"], 16))
        grades.append(dict(id=item["id"], passed=passed, content_sha256=hashlib.sha256(answer["content"].encode()).hexdigest()))
    temporary = args.output.with_suffix(args.output.suffix+".tmp")
    temporary.write_text(json.dumps(grades, indent=2)+"\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
