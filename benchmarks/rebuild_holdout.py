"""Rebuild the 968 original prompts and grader fixtures, verifying every manifest hash."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIN="ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def records(DATA, MBPP):
    if digest(MBPP.read_bytes()) != PIN:
        raise ValueError("Incorrect upstream MBPP data")
    full_mbpp = {r["task_id"]: r for r in map(json.loads, MBPP.read_text().splitlines())}
    for suite in ("humaneval", "mbpp", "gsm8k_test", "cmmlu_test"):
        source = DATA / (suite + ".jsonl")
        for i, r in enumerate(map(json.loads, source.read_text().splitlines())):
            if suite == "humaneval":
                prompt = "Complete the Python function below. Return the complete Python code.\n\n" + r["prompt"]
                yield "function", suite, i, prompt, r["test"] + "\ncheck(" + r["entry_point"] + ")"
            elif suite == "mbpp":
                src = full_mbpp[int(r["task_id"])]
                if src["test_list"] != r["test_list"] or src["text"].strip() != r["prompt"].strip():
                    continue
                try:
                    tree = ast.parse(src["code"])
                except SyntaxError:
                    continue
                funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
                if not funcs:
                    continue
                # Split by underlying problem so edits and fresh functions cannot share a solution.
                kind = "edit" if int(digest(str(r["task_id"]).encode())[:8], 16) % 2 else "function"
                check = "\n".join([src.get("test_setup_code", ""), *r["test_list"], *src.get("challenge_test_list", [])])
                if kind == "function":
                    signatures = "\n".join(f"def {f.name}({ast.unparse(f.args)}):" for f in funcs)
                    prompt = "Implement this specification in Python. Return code only.\n" + r["prompt"] + "\nSignatures:\n" + signatures
                else:
                    # A real missing return expression in a complete implementation. Keep all grading cases private.
                    candidates = [n for n in ast.walk(tree) if isinstance(n, ast.Return) and n.value is not None]
                    if not candidates:
                        continue
                    candidates[-1].value = ast.Constant(None)
                    prompt = "Repair the missing return expression. Return the complete corrected Python code.\n" + r["prompt"] + "\n\n" + ast.unparse(tree)
                yield kind, suite, i, prompt, check
            elif suite == "gsm8k_test":
                prompt = r["question"] + '\nReturn a JSON object with a single numeric field named "answer".'
                yield "structured", suite, i, prompt, r["answer"].split("####")[-1].strip().replace(",", "")
            elif suite == "cmmlu_test":
                prompt = r["question"] + "\n" + "\n".join(k + ". " + v for k,v in zip("ABCD", r["choices"])) + "\n只回答正确选项的字母。"
                yield "multilingual", suite, i, prompt, r["answer"]

def case(r,kind):
    golden=r["code_prompt"]+r["canonical_solution"]
    tree=ast.parse(golden)
    if kind=="function":
        prompt="Return the complete Python implementation.\n"+r["instruct_prompt"]+"\n\n"+r["code_prompt"]
        broken=""
    else:
        returns=[n for n in ast.walk(tree) if isinstance(n,ast.Return) and n.value is not None]
        if not returns:
            return None
        returns[-1].value=ast.Constant(None)
        broken=ast.unparse(tree)
        prompt="Repair the missing return expression. Return the complete corrected Python code.\n"+r["instruct_prompt"]+"\n\n"+broken
    # The reference tests use unittest discovery. Require actual executed tests with zero skips.
    tests=r["test"]+"""
import unittest, io
_suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCases)
assert _suite.countTestCases() > 0
_result = unittest.TextTestRunner(stream=io.StringIO()).run(_suite)
assert _result.wasSuccessful() and not _result.skipped
"""
    idx=int(r["task_id"].split("/")[-1])
    return (kind,"bigcodebench",idx,prompt,tests),golden,broken
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--omlx-data",required=True,type=Path)
    p.add_argument("--mbpp",required=True,type=Path)
    p.add_argument("--bigcodebench",required=True,type=Path,help="BigCodeBench v0.1.4 JSONL converted from the pinned Parquet")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if digest(a.bigcodebench.read_bytes())!="6f3442384e576147f71875242068ce217885e0f761603cfb62175736e0331abd":
        raise ValueError("Unexpected BigCodeBench version or JSONL serialization")
    tasks={(suite,idx):(kind,msg,test) for kind,suite,idx,msg,test in records(a.omlx_data,a.mbpp)}
    big={int(row["task_id"].split("/")[-1]):row for row in map(json.loads,a.bigcodebench.open())}
    result=[]
    for spec in json.loads((ROOT/"evidence/holdout-manifest.json").read_text()):
        suite, index=spec["id"].split(":")
        if suite=="bigcodebench":
            (kind,_,_,msg,test),_,_=case(big[int(index)],spec["kind"])
        else:
            kind,msg,test=tasks[suite,int(index)]
        if (kind,digest(msg.encode()),digest(test.encode()))!=(spec["kind"],spec["prompt_sha256"],spec["test_sha256"]):
            raise ValueError(f"Frozen input or test differs at {spec['id']}. Use the documented Python version.")
        result.append(dict(**spec,prompt=msg,test=test))
    a.output.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in result))
    print(f"Verified {len(result)} original prompts and tests")
