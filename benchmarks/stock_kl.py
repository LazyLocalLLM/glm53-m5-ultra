"""Paired full-vocabulary KL on stock-generated prefixes. Run the two stages separately."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np

PROBES = [
    "Write and explain a Python function that groups consecutive integers into closed intervals. Include boundary cases.",
    "Describe how to design an experiment comparing two sorting algorithms on repeated keys, including correctness checks.",
    "用中文详细解释如何用不变式验证二分查找，并给出一个边界条件的例子。",
    "Implement a small SVG generator in Python. Explain how its output remains valid when labels contain quotes and ampersands.",
    "Explain in detail when caching a prefix saves time in a multistep inference service.",
    "Write unit tests for a text editor's undo and redo stack. Include examples of branching history.",
    "Walk through a proof of the identity for the sum of the first n odd integers in two different ways.",
    "Explain three ways of measuring database query latency and how each changes under concurrent load.",
]
V = 154880

def stock(model_dir, out):
    import mlx.core as mx
    from mlx_lm.generate import wired_limit
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.utils.model_loading import lm_load_compat, maybe_apply_pre_load_patches
    maybe_apply_pre_load_patches(str(model_dir))
    model, tok = lm_load_compat(str(model_dir))
    model.eval()
    with wired_limit(model):
        for i, text in enumerate(PROBES):
            ids = tok.apply_chat_template([{"role":"user","content":text}], tokenize=True,
                                          add_generation_prompt=True, reasoning_effort="low")
            ids = list(ids["input_ids"] if hasattr(ids,"keys") else ids)
            cache=make_prompt_cache(model)
            logits=model(mx.array([ids]),cache=cache)[0,-1]
            selected=[]
            rows=[]
            for _ in range(64):
                pick=int(mx.argmax(logits).item())
                if pick in tok.eos_token_ids: break
                selected.append(pick)
                logits=model(mx.array([[pick]]),cache=cache)[0,-1]
                rows.append(np.asarray(logits.astype(mx.float32)).copy())
            if len(rows)<8: raise RuntimeError("Probe produced fewer than eight reference positions")
            np.save(out/f"{i}.npy", np.stack(rows))
            (out/f"{i}.json").write_text(json.dumps(dict(ids=ids,continuation=selected)))
            print("stock probe",i,len(rows),flush=True)

def forward(proc,op,pos,ids):
    proc.stdin.write(struct.pack("<3I",op,pos,len(ids))+np.asarray(ids,dtype="<u4").tobytes())
    proc.stdin.flush()
    n=len(ids) if op==2 else 1
    raw=proc.stdout.read(2*n*V)
    if len(raw)!=2*n*V: raise RuntimeError("Truncated verifier logits")
    return (np.frombuffer(raw,dtype="<u2").astype(np.uint32)<<16).view(np.float32).reshape(n,V)

def compare(ref,cand):
    x=ref.astype(np.float64); y=cand.astype(np.float64)
    x-=x.max(); y-=y.max()
    p=np.exp(x); z=p.sum()
    kl=(p*(x-y)).sum()/z + np.log(np.exp(y).sum())-np.log(z)
    return float(kl), bool(x.argmax()==y.argmax())

def native(args):
    root=Path(__file__).resolve().parents[1]
    env={k:v for k,v in os.environ.items() if not k.startswith("GLM_AX_")}
    env.update(json.loads((root/"engine/environment.json").read_text()))
    env["GLM_AX_DRAFT_ID_FILE"]=str(args.draft_ids.resolve())
    results={}
    with (args.out/"native.log").open("w") as log, subprocess.Popen(
            [str(args.bridge),str(args.model),"--parity"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,env=env) as proc:
        try:
            if proc.stdout.read(4)!=b"GLP1": raise RuntimeError("Verifier failed to load")
            for width in (1,2,3,4,5,6,7,8):
                scores=[]
                for i in range(len(PROBES)):
                    spec=json.loads((args.out/f"{i}.json").read_text())
                    ids=spec["ids"]; cont=spec["continuation"]; ref=np.load(args.out/f"{i}.npy")
                    forward(proc,0,0,ids)
                    for at in range(0,len(cont),width):
                        part=cont[at:at+width]
                        candidate=forward(proc,2,len(ids)+at,part)
                        scores.extend(compare(ref[at+j],row) for j,row in enumerate(candidate))
                kls,top=map(np.array,zip(*scores))
                results[str(width)]=dict(positions=len(top),top1=float(top.mean()),mean_kl=float(kls.mean()),
                                           p99_kl=float(np.percentile(kls,99)))
            (args.out/"stock-to-finalist.json").write_text(json.dumps(results,indent=2)+"\n")
        finally:
            proc.stdin.close()
            proc.wait(timeout=90)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["stock","native"])
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bridge",type=Path)
    p.add_argument("--draft-ids",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage=="stock": stock(args.model,args.out)
    else: native(args)
