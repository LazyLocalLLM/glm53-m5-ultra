"""Rebuild the six cold 4K GLM requests from the Aider polyglot checkout."""
import argparse
import hashlib
import json
from pathlib import Path


EXTENSIONS = set(".py .js .ts .go .rs .java .cpp .h .hpp .c .cs .rb .kt .swift".split())
ASK = "Write a new Python module, with unit tests, that reimplements the most important function above in a cleaner way. Write it in full."


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--warmup-output", type=Path, help="Also write the unscored 16-token warm-up request")
    args = p.parse_args()
    parts = []
    for file in sorted(args.checkout.rglob("*"), key=lambda f: f.relative_to(args.checkout).as_posix()):
        name = file.relative_to(args.checkout)
        if file.suffix.lower() not in EXTENSIONS or file.name.startswith(".") or not file.is_file():
            continue
        if any(n.startswith(".") and n not in {".docs", ".meta"} for n in name.parts[:-1]):
            continue
        if file.stat().st_size > 200 * 1024:
            continue
        try:
            contents = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        parts.append(f"\n### FILE: {name.as_posix()}\n{contents}\n")
    corpus = "".join(parts)
    if digest(corpus) != "23f31f1d8febbd69caeafa4f340b0d48ddec96169be2e7c967052dddb6df88f2":
        p.error("Corpus differs from the measured Aider checkout")
    pins = Path(__file__).parent / "evidence/experimental-prefill.json"
    requests = []
    for index, fixture in json.loads(pins.read_text())["fixtures"].items():
        offset = fixture["offset_chars"]
        excerpt = corpus[offset:offset + fixture["length_chars"]]
        session = digest(str(4096000 + int(index)))[:32]
        msg = f"Session {session}\n\n{excerpt}\n\n{ASK}"
        if digest(msg) != fixture["prompt_sha256"]:
            p.error(f"Prompt {index} differs from the measured text")
        requests.append(dict(model="glm53-mlx-4bit", messages=[dict(role="user", content=msg)],
                             temperature=0, reasoning_effort="low", max_tokens=512, stream=True,
                             stream_options={"include_usage": True}, return_token_ids=True))
    args.output.write_text("".join(json.dumps(row) + "\n" for row in requests), encoding="utf-8")
    if args.warmup_output:
        excerpt = corpus[544862:544862 + 14336]
        session = digest("4095999")[:32]
        message = f"Session {session}\n\n{excerpt}\n\n{ASK}"
        if digest(message) != "1490ac3bb957827b8bc00fd51329fad81a95c80f6ffb598d01817760cf19d83e":
            p.error("Warm-up differs from the measured text")
        warmup = dict(requests[0], messages=[dict(role="user", content=message)], max_tokens=16)
        args.warmup_output.write_text(json.dumps(warmup) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
