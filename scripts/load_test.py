"""Concurrent streaming load test against lie-server (stdlib only).

    python scripts/load_test.py [--url http://127.0.0.1:8080] [--clients 1,4,8,16] [--requests 32] [--max-tokens 128]

Each client loops: POST /generate (stream), reads SSE until done. Reports
time to first token, per-request decode speed and total throughput.
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPTS = [
    "Explain how a CPU cache works.",
    "Write a short poem about the sea.",
    "What is the difference between TCP and UDP?",
    "Give three tips for writing clean code.",
    "Summarise the plot of Romeo and Juliet.",
    "How does a refrigerator keep food cold?",
    "What is a hash table and why is it fast?",
    "Describe the water cycle for a ten year old.",
]


def one_request(url, prompt, max_tokens, out):
    body = json.dumps({"prompt": prompt, "chat": True, "max_tokens": max_tokens, "temperature": 0.7,
                       "top_p": 0.95, "stream": True}).encode()
    t0 = time.perf_counter()
    first = None
    n_chunks = 0
    done = None
    req = urllib.request.Request(url + "/generate", data=body, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        buf = b""
        while True:
            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(1)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                line, buf = buf.split(b"\n\n", 1)
                if not line.startswith(b"data: "):
                    continue
                m = json.loads(line[6:])
                if "text" in m:
                    if first is None:
                        first = time.perf_counter()
                    n_chunks += 1
                if m.get("done"):
                    done = m
    t1 = time.perf_counter()
    out.append({"ttft": (first or t1) - t0, "total": t1 - t0, "tokens": done["completion_tokens"] if done else 0,
                "server_tps": done["tokens_per_s"] if done else 0})


def run(url, clients, n_requests, max_tokens):
    results = []
    lock = threading.Lock()
    counter = [0]

    def worker():
        while True:
            with lock:
                if counter[0] >= n_requests:
                    return
                i = counter[0]
                counter[0] += 1
            one_request(url, PROMPTS[i % len(PROMPTS)], max_tokens, results)

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker) for _ in range(clients)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in results)
    ttft = sorted(r["ttft"] * 1e3 for r in results)
    p = lambda q: ttft[min(len(ttft) - 1, int(q * len(ttft)))]
    return {"clients": clients, "requests": len(results), "tokens": toks, "wall_s": wall,
            "throughput_tok_s": toks / wall, "ttft_p50_ms": p(0.5), "ttft_p95_ms": p(0.95),
            "per_request_tok_s": statistics.mean(r["server_tps"] for r in results)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--clients", default="1,4,8,16")
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--json")
    a = ap.parse_args()
    one_request(a.url, "warm up", 8, [])
    print(f"{'clients':>7} {'reqs':>5} {'tokens':>7} {'tok/s total':>12} {'tok/s per req':>14} {'TTFT p50':>9} "
          f"{'TTFT p95':>9}")
    rows = []
    for c in [int(x) for x in a.clients.split(",")]:
        r = run(a.url, c, max(a.requests, c), a.max_tokens)
        rows.append(r)
        print(f"{r['clients']:7d} {r['requests']:5d} {r['tokens']:7d} {r['throughput_tok_s']:12.1f} "
              f"{r['per_request_tok_s']:14.1f} {r['ttft_p50_ms']:7.1f}ms {r['ttft_p95_ms']:7.1f}ms")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
