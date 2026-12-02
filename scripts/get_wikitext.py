"""Download wikitext-2-raw test split and write it as wiki.test.raw
(same text llama.cpp's perplexity tool uses).

    python scripts/get_wikitext.py <out_dir>
"""
import io
import os
import sys

import pyarrow.parquet as pq
import requests

URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
       "wikitext-2-raw-v1/test-00000-of-00001.parquet")

out = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs(out, exist_ok=True)
r = requests.get(URL, timeout=120)
r.raise_for_status()
lines = pq.read_table(io.BytesIO(r.content)).column("text").to_pylist()
with open(os.path.join(out, "wiki.test.raw"), "w", encoding="utf-8", newline="") as f:
    f.write("".join(lines))
print("wrote", os.path.join(out, "wiki.test.raw"), sum(map(len, lines)), "chars")
