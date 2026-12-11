"""Grade full v6 generations with LiveCodeBench's pinned run_test in isolated macOS processes."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import sysconfig
import zlib

class StringOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Unexpected object in private tests")

def sample(row):
    private = row["private_test_cases"]
    try:
        tests = json.loads(private)
    except json.JSONDecodeError:
        packed = zlib.decompress(base64.b64decode(private))
        decoded = StringOnly(io.BytesIO(packed)).load()
        if not isinstance(decoded, (str,bytes)): raise ValueError("Expected serialized JSON")
        tests = json.loads(decoded)
    cases = json.loads(row["public_test_cases"]) + tests
    if not cases or not tests: raise ValueError("Missing public/private test coverage")
    return {"input_output": json.dumps({"inputs":[x["input"] for x in cases], "outputs":[x["output"] for x in cases],
            "fn_name":json.loads(row["metadata"]).get("func_name")})}, len(cases)

WORKER = """
import contextlib, json, os, resource, sys
harness, sample, solution, site = json.load(sys.stdin)
sys.path.insert(0, site)
space = {"__name__": "lcb_testing_util"}
with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    exec(compile(harness, "<official testing_util.py>", "exec"), space)
    result, metadata = space["run_test"](sample, solution, timeout=6)
    ok = bool(result) and all(x == True for x in result)
print(json.dumps({"passed":bool(ok)}))
"""

def grade(harness, data, code, n):
    # The official harness guard serves a different purpose from OS confinement.
    policy = """(version 1)(allow default)(deny network*)(deny file-write*)(deny process-fork)
    (deny process-exec)(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp") (subpath "/private/var/folders"))
    (allow file-write* (literal "/dev/null"))"""
    for directory in {sys.prefix, sys.base_prefix}:
        policy += f"(allow file-read-data (subpath {json.dumps(os.path.realpath(directory))}))"
    python = str(Path(sys.base_prefix) / "Resources/Python.app/Contents/MacOS/Python")
    if not Path(python).is_file(): python = os.path.realpath(sys.executable)
    python = os.path.realpath(python)
    for executable in (python,):
        policy += f"(allow process-exec (literal {json.dumps(executable)}))"
    try:
        r = subprocess.run(["/usr/bin/sandbox-exec","-p",policy,python,"-I","-B","-c",WORKER],
              input=json.dumps([harness,data,code,sysconfig.get_path("purelib")]), text=True, capture_output=True, cwd="/",
              env={"PATH":"/usr/bin:/bin","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
              timeout=7*n+5, check=True)
    except subprocess.TimeoutExpired:
        return False
    return json.loads(r.stdout)["passed"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--outputs",type=Path)
    p.add_argument("--self-check",action="store_true")
    a=p.parse_args()
    harness=(a.checkout/"lcb_runner/evaluation/testing_util.py").read_text()
    if hashlib.sha256(harness.encode()).hexdigest() != "b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2":
        raise ValueError("Unexpected official test harness revision")
    example={"input_output": json.dumps({"inputs":["1"],"outputs":["2"],"fn_name":None})}
    if not grade(harness,example,"print(int(input()) + 1)",1) or grade(harness,example,"print(0)",1):
        raise RuntimeError("Grader controls failed")
    if a.self_check:
        print("Official grader passed positive and negative controls")
        return
    from run_official import HASH
    if hashlib.sha256(a.manifest.read_bytes()).hexdigest()!=HASH["lcb"]:
        raise ValueError("Unexpected v6 question set")
    answers={r["question_id"]:r["code_list"][0] for r in json.loads(a.outputs.read_text())}
    manifest=[json.loads(line) for line in a.manifest.open()]
    if len(manifest)!=1055 or set(answers)!={x["id"] for x in manifest}: raise ValueError("Incomplete release")
    dest=a.outputs.parent/"lcb-graded"
    dest.mkdir(exist_ok=True)
    for i,m in enumerate(manifest,1):
        path=dest/f"{i:04}.json"
        digest=hashlib.sha256(answers[m["id"]].encode()).hexdigest()
        if path.exists():
            prior=json.loads(path.read_text())
            if (prior["id"], prior["code_sha256"]) != (m["id"],digest): raise ValueError("Stale grade")
            continue
        with (a.data/m["test_file"]).open("rb") as f:
            f.seek(m["offset"])
            row=json.loads(f.readline())
        if str(row["question_id"])!=m["id"]: raise ValueError("V6 test index changed")
        data,n=sample(row)
        result=grade(harness,data,answers[m["id"]],n)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(id=m["id"],passed=result,tests=n,code_sha256=digest))+"\n")
        tmp.replace(path)
    print(sum(json.loads(p.read_text())["passed"] for p in dest.glob("*.json")), "/ 1055")

if __name__=="__main__":
    main()
