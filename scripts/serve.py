"""Start the measured GLM-5.3 4-bit opt-v8b server on localhost."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("GLM_CACHE_DIR", Path.home() / ".cache/glm53-m5-ultra"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wired_limit_mb():
    try:
        out = subprocess.check_output(["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"], text=True).strip()
        return int(out)
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Merged MLX target + MTP directory")
    p.add_argument("--port", type=int, default=18453)
    p.add_argument("--context", type=int, default=32768, metavar="TOKENS",
                   help="Context window, 1 to 1048576 (default: 32768; >262144 enables 1M pure-BF16-latent overrides)")
    p.add_argument("--reasoning-effort", choices=("low", "high", "max"), default="low",
                   help="Default reasoning effort for this server (official Hard-6 MMLU-Pro uses max)")
    p.add_argument("--load-limit-gb", type=float, help="Override native memory budget in decimal GB")
    p.add_argument("--cache-gib", type=int, choices=range(0, 17), default=0, metavar="0..16",
                   help="Prefix prompt cache budget in GiB (default: 0 for cold benchmarks)")
    p.add_argument("--residency", action="store_true",
                   help="Ask Metal to keep model buffers wired between requests within the load limit")
    p.add_argument("--record-prefill-phases", action="store_true",
                   help="Log the native prefill interval for thermal recording")
    p.add_argument("--check", action="store_true",
                   help="Verify executable, model metadata, shards, and draft vocabulary without using Metal")
    args = p.parse_args()

    if not 1 <= args.context <= 1_048_576:
        p.error("GLM-5.3 supports 1 through 1048576 total context tokens")
    if args.load_limit_gb is not None and not (math.isfinite(args.load_limit_gb) and args.load_limit_gb > 0):
        p.error("--load-limit-gb requires a positive finite number")

    model = args.model.resolve()
    for name, expected in {
        "config.json": "5687abdd154f87deb77e501af14db19ff1e202523c675b82606faf3bf6b1c87c",
        "model.safetensors.index.json": "7e562bdb25a1ce5619a2c6cc51c8c4abfe80f34a58247a69e46c6a82bd79b725",
        "tokenizer.json": "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
    }.items():
        if sha(model / name) != expected:
            p.error(f"Unexpected {name}. Use the pinned checkpoints and upstream merge script.")

    index = json.loads((model / "model.safetensors.index.json").read_text())
    if any(not (model / shard).is_file() for shard in set(index["weight_map"].values())):
        p.error("A model shard is missing")

    ids = CACHE / "draft-ids.u32"
    if not ids.is_file() or sha(ids) != "b1fb750f43fbfbb4f1bfa25df9b3a4add99a0054b75bb10d518f7297619e7658":
        p.error("Unexpected or missing draft vocabulary (run scripts/draft_vocab.py first)")

    build = CACHE / "build-opt-v8b"
    binary = build / "native/bin/tensorfold-native"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        p.error("Build the opt-v8b executable with ./scripts/build.sh first")

    digest = sha(binary)
    marker = build / "opt-v8b.sha256"
    if not marker.is_file() or marker.read_text().strip() != digest:
        p.error("Rebuild with ./scripts/build.sh to verify the opt-v8b binary digest")

    wl = wired_limit_mb()
    if wl is not None and wl < 495000:
        print(
            f"WARNING: iogpu.wired_limit_mb is {wl} MB (< 495000 MB). "
            "Run `sudo sysctl iogpu.wired_limit_mb=495000` before serving GLM-5.3 on 512 GB M5 Ultra "
            "(required for full 1M pure-BF16 latent KV and recommended for all contexts).",
            file=sys.stderr,
        )

    if args.check:
        mode = "1M pure-BF16 latent KV + Q8 indexer (requires iogpu.wired_limit_mb=495000 at 1M)" if args.context > 262144 else "pure-BF16 latent KV + Q8 indexer"
        print(f"Verified opt-v8b binary ({digest[:16]}), model shards, and draft vocabulary for context={args.context} ({mode}).")
        return

    if not os.environ.get("TENSORFOLD_API_KEY"):
        p.error("Set TENSORFOLD_API_KEY to a local secret")

    profile = json.loads((ROOT / "engine/opt-v8b-env.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("GLM_AX_")}
    env.update({k: str(v) for k, v in profile["env"].items()})

    if args.context > 262144:
        ov = profile["maxctx_1m_bf16_overrides"]
        for key in ov.get("unset", []):
            env.pop(key, None)
        env["GLM_AX_PREFILL_ROWS"] = str(ov["GLM_AX_PREFILL_ROWS"])
        env["GLM_AX_LOAD_LIMIT_GB"] = str(ov["GLM_AX_LOAD_LIMIT_GB"])

    if args.load_limit_gb is not None:
        env["GLM_AX_LOAD_LIMIT_GB"] = str(args.load_limit_gb)

    env["GLM_AX_DRAFT_ID_FILE"] = str(ids.resolve())
    if args.record_prefill_phases:
        env["GLM_AX_PROMPT_PHASES"] = "1"
    if args.residency:
        env["GLM_AX_RESIDENCY"] = "1"

    os.execve(
        binary,
        [
            str(binary), "serve", str(model),
            "--name", "glm53-mlx-4bit",
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--context", str(args.context),
            "--parallel", "1",
            "--reasoning-effort", args.reasoning_effort,
            "--temperature", "0.0",
            "--prompt-cache-gib", str(args.cache_gib),
            "--no-update-check",
        ],
        env,
    )


if __name__ == "__main__":
    main()
