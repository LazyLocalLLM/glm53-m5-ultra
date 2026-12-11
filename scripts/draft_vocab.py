"""Select original GLM draft-head rows from the checkpoint's byte-level BPE vocabulary."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def byte_alphabet():
    # ByteLevel represents whitespace and control bytes with extra Unicode characters.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table = {chr(b): b for b in visible}
    for i, byte in enumerate(b for b in range(256) if b not in visible):
        table[chr(256 + i)] = byte
    return table


def select(tokenizer, common_ascii):
    if tokenizer["model"]["type"] != "BPE" or tokenizer["decoder"]["type"] != "ByteLevel":
        raise ValueError("Expected the GLM byte-level BPE tokenizer")
    alphabet = byte_alphabet()
    selected = {t["id"] for t in tokenizer["added_tokens"]}
    ascii_count = 0
    for token, idx in sorted(tokenizer["model"]["vocab"].items(), key=lambda entry: entry[1]):
        token_bytes = bytes(alphabet[ch] for ch in token)
        if len(token_bytes) == 1:
            selected.add(idx)
        if token_bytes.isascii():
            if common_ascii is None or ascii_count < common_ascii or len(token_bytes) <= 4:
                selected.add(idx)
            ascii_count += 1
    # The packed affine kernel accepts multiples of eight rows.
    for idx in sorted(tokenizer["model"]["vocab"].values()):
        if len(selected) % 8 == 0:
            break
        selected.add(idx)
    return sorted(selected), ascii_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--common-ascii", type=int, help="Keep this many BPE-ranked ASCII tokens plus every ASCII token up to four bytes")
    args = parser.parse_args()
    if args.common_ascii is not None and args.common_ascii < 1:
        parser.error("--common-ascii must be positive")
    raw = args.tokenizer.read_bytes()
    ids, ascii_count = select(json.loads(raw), args.common_ascii)
    data = struct.pack(f"<{len(ids)}I", *ids)
    args.output.write_bytes(data)
    print(json.dumps(dict(rows=len(ids), ascii_tokens=ascii_count, common_ascii=args.common_ascii,
                          tokenizer_sha256=hashlib.sha256(raw).hexdigest(),
                          ids_sha256=hashlib.sha256(data).hexdigest()), indent=2))
