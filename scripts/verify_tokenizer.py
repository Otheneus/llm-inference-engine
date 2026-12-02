"""Check the C++ tokenizer against the HF fast tokenizer, id for id.

    python scripts/verify_tokenizer.py <model_dir> <lie-tokenize binary> [--wikitext file]
"""
import argparse
import json
import subprocess
import sys

from transformers import AutoTokenizer

CASES = [
    "Hello world",
    "Hello, world! How are you today?",
    " leading space and  double  spaces",
    "trailing space ",
    "newlines\nand\ttabs\n\n",
    "unicode: héllo wörld — ünïcödé ✓ 東京 🤖",
    "numbers 1234567890 3.14159 1e-5",
    "code: def f(x):\n    return x**2  # square",
    "<|user|>\nWhat is RoPE?</s>\n<|assistant|>\n",
    "special </s> in the middle<s>and start",
    "",
    "a",
    "The quick brown fox jumps over the lazy dog. " * 20,
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("binary")
    ap.add_argument("--wikitext", help="text file; every non-empty line becomes a case")
    ap.add_argument("--max-lines", type=int, default=2000)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    cases = list(CASES)
    if a.wikitext:
        with open(a.wikitext, encoding="utf-8") as f:
            cases += [l.rstrip("\n") for l in f if l.strip()][: a.max_lines]

    inp = "".join(json.dumps(c) + "\n" for c in cases)
    out = subprocess.run([a.binary, a.model_dir + "/tokenizer.json"], input=inp.encode(),
                         capture_output=True, check=True).stdout.decode().splitlines()
    bad = 0
    for c, line in zip(cases, out):
        mine = [int(x) for x in line.split()]
        ref = tok(c).input_ids
        if mine != ref:
            bad += 1
            if bad <= 5:
                print("MISMATCH:", repr(c[:80]))
                print("  ref :", ref[:40])
                print("  mine:", mine[:40])
    # decode round trip
    dec_in = "".join(" ".join(map(str, tok(c).input_ids)) + "\n" for c in cases)
    dec = subprocess.run([a.binary, a.model_dir + "/tokenizer.json", "--decode"], input=dec_in.encode(),
                         capture_output=True, check=True).stdout.decode().splitlines()
    dbad = 0
    for c, line in zip(cases, dec):
        ref = tok.decode(tok(c).input_ids, skip_special_tokens=True)
        if json.loads(line) != ref:
            dbad += 1
            if dbad <= 3:
                print("DECODE MISMATCH:", repr(ref[:60]), "vs", repr(json.loads(line)[:60]))
    print(f"encode: {len(cases) - bad}/{len(cases)} identical, decode: {len(cases) - dbad}/{len(cases)} identical")
    sys.exit(1 if bad or dbad else 0)


if __name__ == "__main__":
    main()
