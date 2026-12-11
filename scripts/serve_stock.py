"""Launch the stock oMLX control used for paired evaluation."""
import argparse
import hashlib
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Original, unmerged mlx-community checkpoint")
    p.add_argument("--port", type=int, default=18453)
    p.add_argument("--context", type=int, default=131072, help="Total context for the original MLX checkpoint")
    p.add_argument("--wheel-sha256", help="Use an installed local oMLX wheel with this SHA-256 for a fresh build")
    p.add_argument("--prefill-clock", type=Path, help="Record the stock scheduler's naturally completed prompt rows")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if not 1 <= args.context <= 1048576:
        p.error("--context must be between 1 and 1048576 tokens")
    if args.wheel_sha256:
        origin = json.loads(distribution("omlx").read_text("direct_url.json") or "{}")
        digest = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not digest or digest != args.wheel_sha256:
            p.error("The installed oMLX wheel does not match the requested SHA-256")
    else:
        expected = json.loads((root / "benchmarks/evidence/stock-runtime.json").read_text())["packages"]
        for name, package in expected.items():
            if version(name) != package["version"]:
                p.error(f"Install {name}=={package['version']} in the oMLX environment")
    model = args.model.resolve()
    manifest = json.loads((root / "engine/base-manifest.json").read_text())["sha256"]
    for name in ("config.json","tokenizer.json","model.safetensors.index.json"):
        if hashlib.sha256((model / name).read_bytes()).hexdigest() != manifest[name]:
            p.error(f"Original target metadata mismatch: {name}")
    key = os.environ.get("EVAL_API_KEY")
    if not key: p.error("Set EVAL_API_KEY to a local secret")
    if args.wheel_sha256:
        command = [sys.executable, "-m", "omlx.cli"]
    else:
        engine = shutil.which("omlx")
        if not engine: p.error("Activate the stock oMLX environment")
        command = [engine]
    if args.prefill_clock:
        os.environ["GLM_BENCH_PHASE_FILE"] = str(args.prefill_clock.resolve())
        command = [sys.executable, str(Path(__file__).with_name("stock_prefill_clock.py"))]
    with tempfile.TemporaryDirectory(prefix="glm53-stock-") as tmp:
        home = Path(tmp)
        models = home / "models"
        models.mkdir()
        (models / "glm53-mlx-4bit").symlink_to(model,target_is_directory=True)
        (home/"settings.json").write_text(json.dumps({"version":"1.0","auth":{"api_key":key},"cache":{"enabled":False}}))
        (home/"model_settings.json").write_text(json.dumps({"version":2,"models":{"glm53-mlx-4bit":{
            "max_context_window":args.context,"is_default":True,"trust_remote_code":False,
            "a8_prefill_enabled":False,"activation_fp16_enabled":False,"mtp_enabled":False}}}))
        subprocess.run([*command,"serve","--model-dir",str(models),"--base-path",str(home),"--host","127.0.0.1",
                        "--port",str(args.port),"--headless","--no-cache","--max-concurrent-requests","1","--no-hf-cache"],
                       check=True)

if __name__ == "__main__":
    main()
